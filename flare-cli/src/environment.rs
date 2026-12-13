//! Terminal launcher process policy.
use std::ffi::OsStr;

pub use flare::environment::{home_directory, visibility};

const MULTI_GPU_DEFAULT_MAX_CONNECTIONS: &str = "32";

/// Returns the default `CUDA_DEVICE_MAX_CONNECTIONS` value for `devices` and
/// `multi_rank`, or `None` when launching a single-GPU single-host process, no
/// devices are selected, or the caller already set a non-empty value.
///
/// Multi-GPU and multi-host TP launches that instantiate priority-scheduled
/// captured graphs alongside concurrent copy-engine or collective channels can
/// alias hardware queues under CUDA's default 8 connections; defaulting to 32
/// prevents queue aliasing while preserving explicit non-empty caller values.
fn default_max_connections(
    devices: &[i32],
    multi_rank: bool,
    inherited: Option<&OsStr>,
) -> Option<&'static str> {
    let has_explicit = inherited.is_some_and(|value| !value.to_string_lossy().trim().is_empty());
    if !devices.is_empty() && (devices.len() > 1 || multi_rank) && !has_explicit {
        Some(MULTI_GPU_DEFAULT_MAX_CONNECTIONS)
    } else {
        None
    }
}

pub fn configure(devices: &[i32], multi_rank: bool) -> Result<(), Box<dyn std::error::Error>> {
    let inherited = match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    let selected = visibility(devices, inherited.as_deref())?;
    let inherited_max_connections = std::env::var_os("CUDA_DEVICE_MAX_CONNECTIONS");
    let max_connections =
        default_max_connections(devices, multi_rank, inherited_max_connections.as_deref());
    // SAFETY: Called once from main before driver initialization or worker startup.
    unsafe {
        std::env::set_var("CUDA_VISIBLE_DEVICES", selected);
        std::env::set_var("CUDA_FORCE_PRELOAD_LIBRARIES", "0");
        std::env::set_var("CUDA_DISABLE_JIT", "1");
        if let Some(connections) = max_connections {
            std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", connections);
        }
    }
    Ok(())
}

/// Applies the multi-rank `CUDA_DEVICE_MAX_CONNECTIONS=32` default when a
/// multi-host core is identified after `CUDA_VISIBLE_DEVICES` has already been
/// narrowed, preserving any non-empty caller value without re-indexing GPUs.
pub fn ensure_multi_rank_max_connections() {
    let inherited_max_connections = std::env::var_os("CUDA_DEVICE_MAX_CONNECTIONS");
    if let Some(connections) =
        default_max_connections(&[0], true, inherited_max_connections.as_deref())
    {
        // SAFETY: Called from main before CUDA driver initialization or worker startup.
        unsafe {
            std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", connections);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_gpu_single_host_or_empty_selection_leaves_max_connections_unset() {
        assert_eq!(default_max_connections(&[], false, None), None);
        assert_eq!(default_max_connections(&[], true, None), None);
        assert_eq!(default_max_connections(&[0], false, None), None);
        assert_eq!(
            default_max_connections(&[0], false, Some(OsStr::new(""))),
            None
        );
        assert_eq!(
            default_max_connections(&[0], false, Some(OsStr::new("8"))),
            None
        );
    }

    #[test]
    fn multi_gpu_or_multi_rank_selection_defaults_max_connections_to_32_when_unset_or_blank() {
        assert_eq!(default_max_connections(&[0, 1], false, None), Some("32"));
        assert_eq!(default_max_connections(&[0, 1, 2], false, None), Some("32"));
        assert_eq!(default_max_connections(&[0], true, None), Some("32"));
        assert_eq!(
            default_max_connections(&[0], true, Some(OsStr::new(""))),
            Some("32")
        );
        assert_eq!(
            default_max_connections(&[0], true, Some(OsStr::new("   \t "))),
            Some("32")
        );
        assert_eq!(
            default_max_connections(&[0, 1], false, Some(OsStr::new(""))),
            Some("32")
        );
        assert_eq!(
            default_max_connections(&[0, 1, 2], false, Some(OsStr::new("   \t "))),
            Some("32")
        );
    }

    #[test]
    fn multi_gpu_and_multi_rank_selection_preserve_explicit_max_connections() {
        assert_eq!(
            default_max_connections(&[0], true, Some(OsStr::new("8"))),
            None
        );
        assert_eq!(
            default_max_connections(&[0], true, Some(OsStr::new("16"))),
            None
        );
        assert_eq!(
            default_max_connections(&[0, 1, 2], false, Some(OsStr::new("8"))),
            None
        );
        assert_eq!(
            default_max_connections(&[0, 1, 2], false, Some(OsStr::new("16"))),
            None
        );
        assert_eq!(
            default_max_connections(&[0, 1], false, Some(OsStr::new("32"))),
            None
        );
    }
}
