/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Observe memory before creating CUDA contexts, so occupied limits include driver setup.

use std::ffi::{CStr, c_char, c_int};

use super::{NativeResources, driver::Driver, format::invalid, memory::MemorySnapshot};
use crate::Result;
use crate::nvml::Nvml;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// Hardware attributes and memory snapshot observed for one CUDA device before context creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCapability {
    pub architecture: [i32; 2],
    pub integrated: bool,
    pub memory: MemorySnapshot,
    pub multi_processor_count: u32,
}

fn nvml_error(operation: &str, status: c_int) -> crate::Error {
    invalid(format!(
        "occupied memory accounting: {operation} failed with NVML error {status}"
    ))
}

/// CUDA's cuMemGetInfo requires a context. NVML can observe discrete memory without one.
/// Its device is resolved by PCI address so CUDA visibility and NVML ordinals cannot disagree.
unsafe fn discrete_free(pci: &[c_char]) -> Result<u64> {
    let nvml = Nvml::load()
        .map_err(|e| invalid(format!("occupied memory limits require NVIDIA NVML: {e}")))?;
    // SAFETY: `pci` is NUL-terminated by `cuDeviceGetPCIBusId`.
    let bus_id = unsafe { CStr::from_ptr(pci.as_ptr()) };
    let handle = nvml
        .device_by_pci_bus_id(bus_id)
        .map_err(|code| nvml_error("nvmlDeviceGetHandleByPciBusId_v2", code))?;
    let memory = nvml
        .device_memory_info(handle)
        .map_err(|code| nvml_error("nvmlDeviceGetMemoryInfo", code))?;
    Ok(memory.free)
}

impl NativeResources {
    pub(super) unsafe fn memory_before_context(ordinal: i32) -> Result<MemorySnapshot> {
        Ok(unsafe { Self::device_capability_before_context_strict(ordinal, true)? }.memory)
    }

    /// Query compute capability, integrated-memory status, multiprocessor count, and current
    /// memory snapshot for CUDA device `ordinal` without creating a CUDA context.
    ///
    /// If NVML is unavailable on a discrete GPU, falls back to the device's total memory so
    /// pre-context capability selection remains usable outside NVML environments.
    pub fn device_capability_before_context(ordinal: i32) -> Result<DeviceCapability> {
        unsafe { Self::device_capability_before_context_strict(ordinal, false) }
    }

    /// Query [`DeviceCapability`] for each requested CUDA device ordinal, or for every visible
    /// CUDA device when `ordinals` is empty.
    pub fn visible_device_capabilities(ordinals: &[i32]) -> Result<Vec<DeviceCapability>> {
        let driver = Driver::load()?;
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let targets: Vec<i32> = if ordinals.is_empty() {
                let mut count = 0;
                driver.check("cuDeviceGetCount", (driver.device_count)(&mut count))?;
                (0..count).collect()
            } else {
                ordinals.to_vec()
            };
            targets
                .into_iter()
                .map(|ordinal| Self::device_capability_before_context_strict(ordinal, false))
                .collect()
        }
    }

    unsafe fn device_capability_before_context_strict(
        ordinal: i32,
        require_nvml: bool,
    ) -> Result<DeviceCapability> {
        let driver = Driver::load()?;
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let (mut device, mut integrated, mut major, mut minor, mut sms, mut total) =
                (0, 0, 0, 0, 0, 0usize);
            driver.check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
            driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (driver.device_attribute)(&mut integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, device),
            )?;
            driver.check(
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)",
                (driver.device_attribute)(
                    &mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                ),
            )?;
            driver.check(
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)",
                (driver.device_attribute)(
                    &mut minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                ),
            )?;
            driver.check(
                "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
                (driver.device_attribute)(
                    &mut sms,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    device,
                ),
            )?;
            driver.check(
                "cuDeviceTotalMem_v2",
                (driver.device_total_memory)(&mut total, device),
            )?;
            let free = if integrated == 0 {
                let mut pci = [0; 32];
                driver.check(
                    "cuDeviceGetPCIBusId",
                    (driver.device_pci_bus_id)(pci.as_mut_ptr(), pci.len() as c_int, device),
                )?;
                match discrete_free(&pci) {
                    Ok(free) => free.min(total as u64),
                    Err(err) if require_nvml => return Err(err),
                    Err(_) => total as u64,
                }
            } else {
                #[cfg(unix)]
                {
                    let info =
                        std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
                    super::memory::shared_available(&info, usize::MAX)? as u64
                }
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::SystemInformation::{
                        GlobalMemoryStatusEx, MEMORYSTATUSEX,
                    };
                    let mut status: MEMORYSTATUSEX = std::mem::zeroed();
                    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
                    if GlobalMemoryStatusEx(&mut status) == 0 {
                        return Err(std::io::Error::last_os_error().to_string().into());
                    }
                    // Windows keeps the GPU carveout outside CPU-visible physical RAM.
                    let mut pci = [0; 32];
                    driver.check(
                        "cuDeviceGetPCIBusId",
                        (driver.device_pci_bus_id)(pci.as_mut_ptr(), pci.len() as c_int, device),
                    )?;
                    let carveout = match discrete_free(&pci) {
                        Ok(free) => free,
                        Err(err) if require_nvml => return Err(err),
                        Err(_) => 0,
                    };
                    // Both remain bounded by the commit this process can obtain.
                    status
                        .ullAvailPhys
                        .saturating_add(carveout)
                        .min(total as u64)
                        .min(super::memory::commit_available()?)
                }
            };
            Ok(DeviceCapability {
                architecture: [major, minor],
                integrated: integrated != 0,
                memory: MemorySnapshot {
                    free,
                    total: total as u64,
                },
                multi_processor_count: sms.max(0) as u32,
            })
        }
    }
}
