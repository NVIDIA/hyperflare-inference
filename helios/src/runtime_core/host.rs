/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host-backed CUDA VMM preserves recorded mailbox addresses when the device cannot
//! map registered host memory at the CPU virtual address (Windows WDDM, or Linux
//! devices with `HOST_REGISTER_SUPPORTED == 0` or `CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM == 0`).

use super::{Result, invalid};

/// Whether mapped host storage on `device` must use host-backed CUDA VMM
/// instead of registering host pages at an identical CPU/GPU virtual address.
///
/// # Safety
/// `driver` must be initialized and `device` must be a valid CUDA device ordinal.
pub unsafe fn use_host_vmm(driver: &super::driver::Driver, device: i32) -> Result<bool> {
    use super::driver;
    if cfg!(windows) {
        return Ok(true);
    }
    unsafe {
        let mut host_register_supported = 1;
        driver.check(
            "cuDeviceGetAttribute(HOST_REGISTER_SUPPORTED)",
            (driver.device_attribute)(
                &mut host_register_supported,
                driver::CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED,
                device,
            ),
        )?;
        let mut can_use_host_pointer = 1;
        driver.check(
            "cuDeviceGetAttribute(CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM)",
            (driver.device_attribute)(
                &mut can_use_host_pointer,
                driver::CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
                device,
            ),
        )?;
        Ok(host_register_supported == 0 || can_use_host_pointer == 0)
    }
}

fn ranges(
    allocations: impl Iterator<Item = (u64, usize)>,
    granularity: usize,
) -> Result<Vec<(u64, usize)>> {
    let granularity = granularity as u64;
    if !granularity.is_power_of_two() {
        return Err(invalid("invalid host allocation granularity"));
    }
    let mut ranges = allocations
        .map(|(address, bytes)| {
            let end = address
                .checked_add(bytes as u64)
                .and_then(|end| end.checked_add(granularity - 1))
                .ok_or_else(|| invalid("host allocation exceeds address space"))?;
            Ok((address & !(granularity - 1), end & !(granularity - 1)))
        })
        .collect::<Result<Vec<_>>>()?;
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut().filter(|last| start <= last.1) {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    Ok(merged
        .into_iter()
        .map(|(start, end)| (start, (end - start) as usize))
        .collect())
}

/// Query host-NUMA VMM allocation properties and granularity for `device`.
/// Returns `Ok(None)` when the driver reports `HOST_NUMA_VMM == 0`.
///
/// # Safety
/// `driver` must be initialized and `device` must be a valid CUDA device ordinal.
pub unsafe fn host_numa_properties(
    driver: &super::driver::Driver,
    device: i32,
) -> Result<Option<(super::AllocationProperties, usize)>> {
    use super::driver;
    unsafe {
        let mut supported = 0;
        driver.check(
            "cuDeviceGetAttribute(HOST_NUMA_VMM)",
            (driver.device_attribute)(&mut supported, driver::CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM, device),
        )?;
        if supported == 0 {
            return Ok(None);
        }
        let mut numa = 0;
        driver.check(
            "cuDeviceGetAttribute(HOST_NUMA_ID)",
            (driver.device_attribute)(&mut numa, driver::CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device),
        )?;
        let properties = super::AllocationProperties {
            kind: 1,
            handles: 0,
            location: super::Location {
                kind: 3,
                device: numa.max(0),
            },
            windows: std::ptr::null_mut(),
            flags: [0; 8],
        };
        let mut granularity = 0;
        driver.check(
            "cuMemGetAllocationGranularity(host)",
            (driver.granularity)(&mut granularity, &properties, 0),
        )?;
        if !granularity.is_power_of_two() {
            return Err(invalid(format!(
                "invalid host allocation granularity {granularity:#x}"
            )));
        }
        Ok(Some((properties, granularity)))
    }
}

impl super::NativeResources {
    pub(super) unsafe fn allocate_host(&mut self, core: &super::Core) -> Result<()> {
        use super::driver::Access;
        use super::{Location, Memory};

        if !core
            .allocations
            .iter()
            .any(|a| matches!(a.memory, Memory::MappedHost))
        {
            return Ok(());
        }
        let driver = &self.driver;
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let (properties, granularity) = host_numa_properties(driver, self.device)?
                .ok_or_else(|| invalid("mapped core storage requires host-backed CUDA VMM"))?;
            let ranges = ranges(
                core
                    .allocations
                    .iter()
                    .filter(|a| matches!(a.memory, Memory::MappedHost))
                    .map(|a| (a.address.unwrap(), a.nbytes)),
                granularity,
            )?;
            let access = [
                Access {
                    location: Location {
                        kind: properties.location.kind,
                        device: properties.location.device,
                    },
                    flags: 3,
                },
                Access {
                    location: Location {
                        kind: 1,
                        device: self.device,
                    },
                    flags: 3,
                },
            ];
            let bits = super::address_space::virtual_address_bits(self.device);
            for (address, bytes) in ranges {
                super::address_space::check_fits("host reservation", address, bytes as u64, bits)
                    .map_err(|error| invalid(format!("{error}; re-export the core for this GPU")))?;
                let mut pointer = 0;
                driver.check(
                    "cuMemAddressReserve(host)",
                    (driver.reserve)(&mut pointer, bytes, granularity, address, 0),
                )?;
                self.reservations.push((pointer, bytes));
                if pointer != address {
                    return Err(invalid(format!(
                        "host CUDA address collision at {address:#x}"
                    )));
                }
                let mut physical = 0;
                driver.check(
                    "cuMemCreate(host)",
                    (driver.physical_create)(&mut physical, bytes, &properties, 0),
                )?;
                let map_status = (driver.map)(address, bytes, 0, physical, 0);
                let release_status = (driver.physical_release)(physical);
                driver.check("cuMemMap(host)", map_status)?;
                self.host_mappings.push((address, bytes));
                driver.check("cuMemRelease(host)", release_status)?;
                driver.check(
                    "cuMemSetAccess(host)",
                    (driver.access)(address, bytes, access.as_ptr(), access.len()),
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_host_pages_share_physical_backing() {
        let base = 0xc00_0000_0000;
        let result = ranges(
            [
                (base + 4096, 4096),
                (base + 8192, 4096),
                (base + (4 << 20), 4096),
            ]
            .into_iter(),
            2 << 20,
        )
        .unwrap();
        assert_eq!(result, [(base, 2 << 20), (base + (4 << 20), 2 << 20)]);
    }

    #[test]
    fn host_range_rounding_rejects_overflow() {
        assert!(ranges([(u64::MAX - 4095, 4096)].into_iter(), 2 << 20).is_err());
        assert!(ranges([(4096, 4096)].into_iter(), 0).is_err());
    }
}
