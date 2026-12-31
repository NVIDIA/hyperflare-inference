//! Shared model acquisition, trust, storage, and serving workflows.
pub mod application;
pub mod catalog;
pub mod controller;
pub mod cache_support;
pub mod download_cache;
pub mod environment;
pub(crate) mod file_lock;
pub mod hardware;
pub(crate) mod http_client;
pub mod hub;
pub mod identity;
pub mod mdns;
pub mod options;
pub mod preview;
pub mod settings;
pub mod trust;
#[cfg(windows)]
pub mod windows;

pub mod configuration;
pub mod details;
pub mod swap;
