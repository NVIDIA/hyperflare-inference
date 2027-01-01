// SPDX-License-Identifier: Apache-2.0
//! mDNS/DNS-SD advertisement for HTTP serving endpoints and Orbit agents.
//!
//! A serving process registers one `_ai-gateway._tcp.local.` instance while its HTTP listener is
//! active (including loopback-only advertisement on the loopback interface for same-machine
//! discovery), unless advertisement is disabled, following the DNS-SD profile of
//! `draft-su-ai-gateway-discovery-00`. A resident Orbit agent (`flare agent`) registers one
//! `_flare-agent._tcp.local.` instance on non-loopback addresses unless `--no-mdns` is set, and
//! `flare orbit discover` / `flare orbit pair` browse that service type. `docs/api.md` specifies
//! both profiles.

use flare_helios::{
    model::{CoreCapabilities, Modality},
    server::Server,
};
use mdns_sd::{
    DaemonStatus, IfKind, IfPredicate, Membership, ResolvedService, RunningState, ServiceDaemon,
    ServiceEvent, ServiceInfo, UnregisterStatus,
};
use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    time::{Duration, Instant},
};

/// DNS-SD service type of an HTTP endpoint that serves AI wire protocols.
pub const SERVICE_TYPE: &str = "_ai-gateway._tcp.local.";
/// DNS-SD service type of a resident Orbit agent.
pub const AGENT_SERVICE_TYPE: &str = "_flare-agent._tcp.local.";
/// Maximum length of one DNS-SD TXT entry (`key=value`).
const MAX_TXT_ENTRY_BYTES: usize = 255;
/// Value of the TXT key `txtvers`, which versions the TXT key set.
const TXT_VERSION: &str = "1";
/// The profile's tokens for text-generation routes under `/v1` and gRPC continuations.
const TEXT_PROTOCOLS: [&str; 6] = [
    "chat-completions",
    "responses",
    "messages",
    "completions",
    "count-tokens",
    "continuations-grpc",
];
/// The profile's token for the image-generation route under `/v1`.
const IMAGE_PROTOCOL: &str = "images-generations";
/// The profile's token for the video-generation route under `/v1`.
const VIDEO_PROTOCOL: &str = "videos";
/// The profile's token for the audio-speech route under `/v1`.
const AUDIO_SPEECH_PROTOCOL: &str = "audio-speech";
/// The profile's token for the embeddings route under `/v1`.
const EMBEDDINGS_PROTOCOL: &str = "embeddings";
/// The profile's token for the rerank route under `/v1`.
const RERANK_PROTOCOL: &str = "rerank";
/// The profile's token for the audio-transcriptions route under `/v1`.
const AUDIO_TRANSCRIPTION_PROTOCOL: &str = "audio-transcriptions";
/// The profile's token for the audio-translations route under `/v1`.
const AUDIO_TRANSLATION_PROTOCOL: &str = "audio-translations";
/// The profile's token for the full-duplex realtime WebSocket route under `/v1`.
const REALTIME_PROTOCOL: &str = "realtime";
/// Longest wait for the mDNS thread to report its interfaces while registering.
const REPLY_TIMEOUT: Duration = Duration::from_secs(2);
/// Longest time withdrawing an advertisement and stopping the mDNS thread takes in total, so an
/// unresponsive thread delays closing the server by no more than this.
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(1);
/// mdns-sd repeats a goodbye 120 ms after the first; stopping its thread sooner drops the repeat.
const GOODBYE_REPEAT: Duration = Duration::from_millis(150);
/// A DNS label holds 63 bytes; an instance name appends `:` and up to five port digits.
const HOST_LABEL_BYTES: usize = 57;

/// The serving endpoint one advertisement describes.
#[derive(Clone, Debug)]
pub struct Endpoint {
    /// Address the HTTP listener is bound to.
    pub address: SocketAddr,
    /// Random identifier of this server start, as response IDs carry it.
    pub run: u64,
    /// Whether the authenticated routes require the serving key.
    pub authenticated: bool,
    /// Comma-separated protocol tokens derived from the loaded core's output modalities.
    pub protocols: String,
}

/// Derives the comma-separated mDNS `protocols` value from the core's structural capabilities,
/// returning `None` if no supported HTTP serving modality is advertised.
pub fn protocols_for_capabilities(capabilities: &CoreCapabilities) -> Option<String> {
    let mut tokens = Vec::new();
    if capabilities.produces(Modality::Text) && !capabilities.is_dedicated_non_chat() {
        tokens.extend(TEXT_PROTOCOLS);
    }
    if capabilities.produces(Modality::Image) {
        tokens.push(IMAGE_PROTOCOL);
    }
    if capabilities.serves_video() {
        tokens.push(VIDEO_PROTOCOL);
    }
    if capabilities.serves_realtime() {
        tokens.push(REALTIME_PROTOCOL);
    }
    if capabilities.serves_audio_speech() {
        tokens.push(AUDIO_SPEECH_PROTOCOL);
    }
    if capabilities.serves_embeddings() {
        tokens.push(EMBEDDINGS_PROTOCOL);
    }
    if capabilities.serves_rerank() {
        tokens.push(RERANK_PROTOCOL);
    }
    if capabilities.serves_audio_transcription() {
        tokens.push(AUDIO_TRANSCRIPTION_PROTOCOL);
    }
    if capabilities.serves_audio_translation() {
        tokens.push(AUDIO_TRANSLATION_PROTOCOL);
    }
    (!tokens.is_empty()).then(|| tokens.join(","))
}

/// The addresses an advertisement publishes for a listener's bind address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// Every address of the selected families on a non-loopback interface.
    Interfaces { ipv4: bool, ipv6: bool },
    /// One address (including loopback for same-machine discovery), on the interface that holds it.
    Address(IpAddr),
}

impl Scope {
    /// Whether the advertisement publishes a local interface address. A wildcard listener
    /// publishes no IPv6 link-local address: mdns-sd assigns addresses to interfaces by prefix,
    /// and every link-local address has the same one, so each would be announced on every link.
    pub fn publishes(self, address: IpAddr) -> bool {
        match self {
            Self::Interfaces { ipv4, ipv6 } => match address {
                IpAddr::V4(address) => ipv4 && !address.is_loopback(),
                IpAddr::V6(address) => {
                    ipv6 && !address.is_loopback() && !address.is_unicast_link_local()
                }
            },
            Self::Address(bound) => address == bound,
        }
    }
}

/// The scope for a listener bound to `bind`.
///
/// Wildcard listeners (`0.0.0.0`, `::`) advertise on non-loopback interfaces; specific binds —
/// including loopback (`127.0.0.1`, `::1`) for same-machine discovery — advertise strictly on the
/// interface owning that bound address. `ipv6_wildcard_accepts_ipv4` states whether a `::`
/// listener also accepts IPv4 connections.
pub fn scope(bind: IpAddr, ipv6_wildcard_accepts_ipv4: bool) -> Option<Scope> {
    match bind.to_canonical() {
        IpAddr::V4(bind) if bind.is_unspecified() => Some(Scope::Interfaces {
            ipv4: true,
            ipv6: false,
        }),
        IpAddr::V6(bind) if bind.is_unspecified() => Some(Scope::Interfaces {
            ipv4: ipv6_wildcard_accepts_ipv4,
            ipv6: true,
        }),
        bind => Some(Scope::Address(bind)),
    }
}

/// The TXT record of an endpoint, in publication order: the profile's four required keys, then
/// its optional ones. `path` is the prefix the `/v1` routes are mounted under, and `tls` is `0`
/// because the listener speaks plain HTTP.
pub fn txt(endpoint: &Endpoint) -> [(&'static str, String); 7] {
    [
        ("txtvers", TXT_VERSION.into()),
        ("path", "/".into()),
        ("tls", "0".into()),
        (
            "auth",
            if endpoint.authenticated { "1" } else { "0" }.into(),
        ),
        ("protocols", endpoint.protocols.clone()),
        ("product", "flare".into()),
        ("id", format!("{:016x}", endpoint.run)),
    ]
}

/// A registered advertisement. Dropping it sends the goodbye and stops the mDNS thread.
pub struct Advertisement {
    daemon: ServiceDaemon,
    fullname: String,
}

impl Advertisement {
    /// Advertises the endpoint `server` serves (including loopback-only advertisement on
    /// `127.0.0.1` and `::1`). Returns `None` when the listener has no publishable scope (such as
    /// link-local IPv6) or no supported service protocols. An error leaves no mDNS thread behind
    /// and does not affect `server`.
    pub fn start(server: &Server) -> Result<Option<Self>, String> {
        let Some(protocols) = protocols_for_capabilities(server.capabilities()) else {
            return Ok(None);
        };
        Self::register(&Endpoint {
            address: server.address(),
            run: server.snapshot().session_id,
            authenticated: server.requires_api_key(),
            protocols,
        })
    }

    /// Advertises `endpoint`, or returns `None` when its address has no publishable scope (such as
    /// link-local IPv6).
    pub fn register(endpoint: &Endpoint) -> Result<Option<Self>, String> {
        let Some(scope) = scope(endpoint.address.ip(), ipv6_wildcard_accepts_ipv4()) else {
            return Ok(None);
        };
        let name = host_name()?;
        let label = host_label(&name)?;
        let port = endpoint.address.port();
        let instance = format!("{label}:{port}");
        // The operating system's mDNS responder owns `<hostname>.local.`; claiming it would
        // conflict with that responder, and probing would rename the advertised host.
        let host = format!("flare-{:016x}.local.", endpoint.run);
        let properties = txt(endpoint);
        let info = match scope {
            // The mDNS thread fills in the interface addresses and follows their changes.
            Scope::Interfaces { .. } => {
                ServiceInfo::new(SERVICE_TYPE, &instance, &host, (), port, &properties[..])
                    .map(ServiceInfo::enable_addr_auto)
            }
            Scope::Address(address) => ServiceInfo::new(
                SERVICE_TYPE,
                &instance,
                &host,
                address,
                port,
                &properties[..],
            ),
        }
        .map_err(|error| error.to_string())?;
        let fullname = info.get_fullname().to_owned();
        let daemon = ServiceDaemon::new().map_err(|error| error.to_string())?;
        if let Err(error) = publish(&daemon, scope, info) {
            // Nothing is registered, so the thread stops without a goodbye.
            stop(&daemon, Instant::now() + TEARDOWN_TIMEOUT);
            return Err(error);
        }
        Ok(Some(Self { daemon, fullname }))
    }
}

/// Limits `daemon` to the scope's addresses and registers `info` on them.
fn publish(daemon: &ServiceDaemon, scope: Scope, info: ServiceInfo) -> Result<(), String> {
    let failed = |error: mdns_sd::Error| error.to_string();
    // A later selection overrides an earlier one, so only the scope's addresses stay enabled.
    daemon.disable_interface(IfKind::All).map_err(failed)?;
    daemon
        .enable_interface(IfKind::Predicate(IfPredicate::new(move |interface| {
            scope.publishes(interface.ip())
        })))
        .map_err(failed)?;
    let status = daemon
        .status()
        .map_err(failed)?
        .recv_timeout(REPLY_TIMEOUT)
        .map_err(|_| "the mDNS thread did not report its interfaces")?;
    match status {
        DaemonStatus::Running(state) => joined(&state)?,
        _ => return Err("the mDNS thread stopped".into()),
    }
    daemon.register(info).map_err(failed)
}

/// Stops the mDNS thread, waiting for its confirmation until `deadline`.
fn stop(daemon: &ServiceDaemon, deadline: Instant) {
    if let Ok(reply) = daemon.shutdown() {
        let _ = reply.recv_timeout(deadline.saturating_duration_since(Instant::now()));
    }
}

impl Drop for Advertisement {
    fn drop(&mut self) {
        let deadline = Instant::now() + TEARDOWN_TIMEOUT;
        let left = || deadline.saturating_duration_since(Instant::now());
        // The reply arrives after the first goodbye left on every interface.
        let withdrawn = self
            .daemon
            .unregister(&self.fullname)
            .ok()
            .and_then(|reply| reply.recv_timeout(left()).ok());
        if matches!(withdrawn, Some(UnregisterStatus::OK)) {
            std::thread::sleep(GOODBYE_REPEAT.min(left()));
        }
        stop(&self.daemon, deadline);
    }
}

/// Requires one enabled interface in the mDNS multicast group; without one nothing is announced.
fn joined(state: &RunningState) -> Result<(), String> {
    let memberships = || {
        state
            .enabled_intfs()
            .iter()
            .flat_map(|interface| [interface.ipv4(), interface.ipv6()])
            .flatten()
    };
    if memberships().any(Membership::is_joined) {
        return Ok(());
    }
    let cause = [
        state.ipv4_socket().bind_error(),
        state.ipv6_socket().bind_error(),
    ]
    .into_iter()
    .flatten()
    .chain(memberships().filter_map(Membership::join_error))
    .next();
    Err(match cause {
        Some(cause) => format!("no network interface joined the mDNS multicast group: {cause}"),
        None => "no network interface that is up holds an address to advertise".into(),
    })
}

/// Whether a listener bound to `::` also accepts IPv4 connections. Helios leaves `IPV6_V6ONLY`
/// at the operating system's default: Linux takes it from `net.ipv6.bindv6only`, and Windows
/// sets it.
fn ipv6_wildcard_accepts_ipv4() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/sys/net/ipv6/bindv6only")
            .is_ok_and(|value| value.trim() == "0")
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(unix)]
fn host_name() -> Result<String, String> {
    let mut name = [0u8; 256];
    // SAFETY: gethostname writes within the given length, which keeps the last byte zero.
    if unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len() - 1) } != 0 {
        return Err(format!(
            "cannot read the host name: {}",
            std::io::Error::last_os_error()
        ));
    }
    let length = name
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(name.len());
    String::from_utf8(name[..length].to_vec()).map_err(|_| "the host name is not UTF-8".into())
}

#[cfg(windows)]
fn host_name() -> Result<String, String> {
    crate::windows::host_name().map_err(|error| format!("cannot read the host name: {error}"))
}

/// The first DNS label of the host name, cut so that an instance name with a port fits a label.
fn host_label(name: &str) -> Result<&str, String> {
    let label = name.trim().split('.').next().unwrap_or_default();
    let mut end = label.len().min(HOST_LABEL_BYTES);
    while !label.is_char_boundary(end) {
        end -= 1;
    }
    if end == 0 {
        return Err("the host name is empty".into());
    }
    Ok(&label[..end])
}

/// The Orbit agent endpoint one mDNS advertisement describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentEndpoint {
    /// Address the agent TCP listener is bound to.
    pub address: SocketAddr,
    /// Host or node name advertised for discovery and pairing.
    pub name: String,
    /// Agent wire protocol version.
    pub version: u32,
    /// Node public-key fingerprint.
    pub fingerprint: String,
    /// Whether the node holds an authorized controller set.
    pub paired: bool,
    /// GPU product name read without creating a CUDA context, or empty when absent.
    pub gpu: String,
    /// RoCE endpoints formatted as `name address/prefix` or `name -`.
    pub rails: String,
}

/// One Orbit agent resolved from `_flare-agent._tcp.local.`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredAgent {
    /// Advertised node name (instance label before any `:port` suffix).
    pub name: String,
    /// Address the advertisement reported for reaching the agent.
    pub address: SocketAddr,
    pub version: Option<u32>,
    pub fingerprint: String,
    pub paired: bool,
    pub gpu: String,
    pub rails: String,
}

/// Format encoded `roce_fabric` lines (`name ipv4/prefix lldp` or `name - -`) into the compact
/// `rails` TXT value (`name address/prefix` per device with an IPv4 GID, `name -` otherwise).
pub fn format_rails_txt(encoded_fabric: &[u8]) -> String {
    let Ok(text) = std::str::from_utf8(encoded_fabric) else {
        return String::new();
    };
    let mut parts = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(name) = fields.next() else {
            continue;
        };
        let address = fields.next().unwrap_or("-");
        if address == "-" {
            parts.push(format!("{name} -"));
        } else {
            parts.push(format!("{name} {address}"));
        }
    }
    parts.join(", ")
}

fn clamp_txt_value(key: &str, value: &str) -> String {
    let max_val = MAX_TXT_ENTRY_BYTES.saturating_sub(key.len() + 1);
    if value.len() <= max_val {
        return value.to_owned();
    }
    let mut end = max_val;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    value[..end].to_owned()
}

/// The TXT record of an Orbit agent advertisement.
pub fn agent_txt(endpoint: &AgentEndpoint) -> [(&'static str, String); 5] {
    [
        ("v", clamp_txt_value("v", &endpoint.version.to_string())),
        ("fp", clamp_txt_value("fp", &endpoint.fingerprint)),
        ("paired", if endpoint.paired { "1" } else { "0" }.to_owned()),
        ("gpu", clamp_txt_value("gpu", &endpoint.gpu)),
        ("rails", clamp_txt_value("rails", &endpoint.rails)),
    ]
}

/// Parse one `_flare-agent._tcp.local.` instance name, socket address, and TXT entries into a
/// [`DiscoveredAgent`].
pub fn parse_agent_txt<'a>(
    instance_or_fullname: &str,
    address: SocketAddr,
    properties: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> DiscoveredAgent {
    let stripped = instance_or_fullname
        .strip_suffix(AGENT_SERVICE_TYPE)
        .unwrap_or(instance_or_fullname)
        .trim_end_matches('.');
    let name = stripped
        .rsplit_once(':')
        .filter(|(_, port)| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()))
        .map_or(stripped, |(prefix, _)| prefix)
        .to_owned();

    let mut version = None;
    let mut fingerprint = String::new();
    let mut paired = false;
    let mut gpu = String::new();
    let mut rails = String::new();

    for (key, value) in properties {
        match key.to_ascii_lowercase().as_str() {
            "v" => version = value.parse::<u32>().ok(),
            "fp" => fingerprint = value.to_owned(),
            "paired" => paired = value == "1",
            "gpu" => gpu = value.to_owned(),
            "rails" => rails = value.to_owned(),
            _ => {}
        }
    }

    DiscoveredAgent {
        name,
        address,
        version,
        fingerprint,
        paired,
        gpu,
        rails,
    }
}

/// A registered Orbit agent advertisement. Dropping it sends the goodbye and stops the mDNS thread.
pub struct AgentAdvertisement {
    daemon: ServiceDaemon,
    fullname: String,
    scope: Option<Scope>,
}

fn build_agent_service_info(
    endpoint: &AgentEndpoint,
) -> Result<Option<(Scope, ServiceInfo)>, String> {
    if endpoint.address.ip().to_canonical().is_loopback() {
        return Ok(None);
    }
    let Some(scope) = scope(endpoint.address.ip(), ipv6_wildcard_accepts_ipv4()) else {
        return Ok(None);
    };
    let raw_name = if endpoint.name.trim().is_empty() {
        host_name()?
    } else {
        endpoint.name.clone()
    };
    let label = host_label(&raw_name)?;
    let port = endpoint.address.port();
    let instance = format!("{label}:{port}");
    let fp_suffix: String = endpoint
        .fingerprint
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(16)
        .collect();
    let host = if fp_suffix.is_empty() {
        format!("flare-agent-{port}.local.")
    } else {
        format!("flare-agent-{fp_suffix}.local.")
    };
    let properties = agent_txt(endpoint);
    let info = match scope {
        Scope::Interfaces { .. } => ServiceInfo::new(
            AGENT_SERVICE_TYPE,
            &instance,
            &host,
            (),
            port,
            &properties[..],
        )
        .map(ServiceInfo::enable_addr_auto),
        Scope::Address(address) => ServiceInfo::new(
            AGENT_SERVICE_TYPE,
            &instance,
            &host,
            address,
            port,
            &properties[..],
        ),
    }
    .map_err(|error| error.to_string())?;
    Ok(Some((scope, info)))
}

impl AgentAdvertisement {
    /// Advertises `endpoint` as `_flare-agent._tcp.local.`, or returns `None` when bound to a
    /// loopback address.
    pub fn register(endpoint: &AgentEndpoint) -> Result<Option<Self>, String> {
        let Some((scope, info)) = build_agent_service_info(endpoint)? else {
            return Ok(None);
        };
        let fullname = info.get_fullname().to_owned();
        let daemon = ServiceDaemon::new().map_err(|error| error.to_string())?;
        if let Err(error) = publish(&daemon, scope, info) {
            stop(&daemon, Instant::now() + TEARDOWN_TIMEOUT);
            return Err(error);
        }
        Ok(Some(Self {
            daemon,
            fullname,
            scope: Some(scope),
        }))
    }

    /// Re-registers the advertisement with refreshed TXT records (for example after pairing or
    /// controller-set changes) without restarting the mDNS daemon or disrupting unchanged scopes.
    pub fn update(&mut self, endpoint: &AgentEndpoint) -> Result<(), String> {
        let Some((scope, info)) = build_agent_service_info(endpoint)? else {
            return Err("cannot update mDNS advertisement to a loopback address".into());
        };
        let next_fullname = info.get_fullname().to_owned();
        let old_fullname = (next_fullname != self.fullname).then(|| self.fullname.clone());
        if self.scope != Some(scope) {
            // `publish` disables all interfaces before enabling `scope`, so a failed scope change
            // leaves the daemon interface set unknown; clear `self.scope` before calling `publish`
            // so any subsequent update re-enables interfaces instead of taking the fast path.
            self.scope = None;
            publish(&self.daemon, scope, info)?;
            self.scope = Some(scope);
        } else {
            self.daemon
                .register(info)
                .map_err(|error| error.to_string())?;
        }
        if let Some(old) = old_fullname {
            let _ = self.daemon.unregister(&old);
        }
        self.fullname = next_fullname;
        Ok(())
    }

    pub fn fullname(&self) -> &str {
        &self.fullname
    }
}

impl Drop for AgentAdvertisement {
    fn drop(&mut self) {
        let deadline = Instant::now() + TEARDOWN_TIMEOUT;
        let left = || deadline.saturating_duration_since(Instant::now());
        let withdrawn = self
            .daemon
            .unregister(&self.fullname)
            .ok()
            .and_then(|reply| reply.recv_timeout(left()).ok());
        if matches!(withdrawn, Some(UnregisterStatus::OK)) {
            std::thread::sleep(GOODBYE_REPEAT.min(left()));
        }
        stop(&self.daemon, deadline);
    }
}

/// Local non-loopback interface subnet derived from interface address and netmask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LocalSubnet {
    V4 { network: u32, mask: u32 },
    V6 { network: u128, mask: u128 },
}

impl LocalSubnet {
    #[cfg(any(unix, windows, test))]
    fn from_v4_netmask(addr: Ipv4Addr, netmask: Ipv4Addr) -> Option<Self> {
        if addr.is_loopback() || addr.is_unspecified() || addr.is_multicast() || addr.is_broadcast()
        {
            return None;
        }
        let mask = u32::from(netmask);
        if mask == 0 || mask.leading_ones() + mask.trailing_zeros() != 32 {
            return None;
        }
        Some(Self::V4 {
            network: u32::from(addr) & mask,
            mask,
        })
    }

    #[cfg(any(unix, windows, test))]
    fn from_v6_netmask(addr: Ipv6Addr, netmask: Ipv6Addr) -> Option<Self> {
        if addr.to_ipv4_mapped().is_some()
            || addr.is_loopback()
            || addr.is_unspecified()
            || addr.is_multicast()
            || addr.is_unicast_link_local()
        {
            return None;
        }
        let mask = u128::from(netmask);
        if mask == 0 || mask.leading_ones() + mask.trailing_zeros() != 128 {
            return None;
        }
        Some(Self::V6 {
            network: u128::from(addr) & mask,
            mask,
        })
    }

    #[cfg(any(windows, test))]
    fn mask_from_v4_prefix(prefix: u8) -> Option<Ipv4Addr> {
        if prefix == 0 || prefix > 32 {
            return None;
        }
        Some(Ipv4Addr::from(u32::MAX << (32 - u32::from(prefix))))
    }

    #[cfg(any(windows, test))]
    fn mask_from_v6_prefix(prefix: u8) -> Option<Ipv6Addr> {
        if prefix == 0 || prefix > 128 {
            return None;
        }
        Some(Ipv6Addr::from(u128::MAX << (128 - u32::from(prefix))))
    }

    #[cfg(test)]
    fn v4_cidr(addr: Ipv4Addr, prefix: u32) -> Self {
        let mask = u8::try_from(prefix)
            .ok()
            .and_then(Self::mask_from_v4_prefix)
            .map(u32::from)
            .unwrap_or(0);
        Self::V4 {
            network: u32::from(addr) & mask,
            mask,
        }
    }

    #[cfg(test)]
    fn v6_cidr(addr: Ipv6Addr, prefix: u32) -> Self {
        let mask = u8::try_from(prefix)
            .ok()
            .and_then(Self::mask_from_v6_prefix)
            .map(u128::from)
            .unwrap_or(0);
        Self::V6 {
            network: u128::from(addr) & mask,
            mask,
        }
    }
}

/// Returns whether `ip` is a valid non-loopback, non-unspecified, non-multicast,
/// non-unscoped-IPv6-link-local address belonging to at least one local subnet in `subnets`.
pub(crate) fn is_local_subnet_address(ip: IpAddr, subnets: &[LocalSubnet]) -> bool {
    let ip = ip.to_canonical();
    if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() {
        return false;
    }
    match ip {
        IpAddr::V4(v4) => {
            if v4.is_broadcast() {
                return false;
            }
            let addr = u32::from(v4);
            subnets.iter().any(|subnet| match subnet {
                LocalSubnet::V4 { network, mask } => {
                    if *mask == 0 || (addr & *mask) != *network {
                        return false;
                    }
                    let host_mask = !*mask;
                    if host_mask > 1 && (addr == *network || addr == (*network | host_mask)) {
                        return false;
                    }
                    true
                }
                LocalSubnet::V6 { .. } => false,
            })
        }
        IpAddr::V6(v6) => {
            if v6.is_unicast_link_local() {
                return false;
            }
            let addr = u128::from(v6);
            subnets.iter().any(|subnet| match subnet {
                LocalSubnet::V6 { network, mask } => *mask != 0 && (addr & *mask) == *network,
                LocalSubnet::V4 { .. } => false,
            })
        }
    }
}

#[cfg(unix)]
struct IfAddrs(*mut libc::ifaddrs);

#[cfg(unix)]
impl Drop for IfAddrs {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned by `libc::getifaddrs` and is freed once on drop.
            unsafe { libc::freeifaddrs(self.0) };
        }
    }
}

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))
))]
unsafe fn read_interface_v4(
    addr: *const libc::sockaddr,
    netmask: *const libc::sockaddr,
) -> Option<(Ipv4Addr, Ipv4Addr)> {
    // SAFETY: Caller guarantees `addr` and `netmask` are non-null `sockaddr` pointers.
    let mask_family = unsafe { std::ptr::addr_of!((*netmask).sa_family).read_unaligned() } as i32;
    if mask_family != libc::AF_INET {
        return None;
    }
    // SAFETY: Both pointers have `sa_family == AF_INET`, so each holds a `libc::sockaddr_in`.
    let addr_in = unsafe { std::ptr::read_unaligned(addr.cast::<libc::sockaddr_in>()) };
    let mask_in = unsafe { std::ptr::read_unaligned(netmask.cast::<libc::sockaddr_in>()) };
    Some((
        Ipv4Addr::from(u32::from_be(addr_in.sin_addr.s_addr)),
        Ipv4Addr::from(u32::from_be(mask_in.sin_addr.s_addr)),
    ))
}

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))
))]
unsafe fn read_interface_v6(
    addr: *const libc::sockaddr,
    netmask: *const libc::sockaddr,
) -> Option<(Ipv6Addr, Ipv6Addr)> {
    // SAFETY: Caller guarantees `addr` and `netmask` are non-null `sockaddr` pointers.
    let mask_family = unsafe { std::ptr::addr_of!((*netmask).sa_family).read_unaligned() } as i32;
    if mask_family != libc::AF_INET6 {
        return None;
    }
    // SAFETY: Both pointers have `sa_family == AF_INET6`, so each holds a `libc::sockaddr_in6`.
    let addr_in6 = unsafe { std::ptr::read_unaligned(addr.cast::<libc::sockaddr_in6>()) };
    let mask_in6 = unsafe { std::ptr::read_unaligned(netmask.cast::<libc::sockaddr_in6>()) };
    Some((
        Ipv6Addr::from(addr_in6.sin6_addr.s6_addr),
        Ipv6Addr::from(mask_in6.sin6_addr.s6_addr),
    ))
}

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
unsafe fn read_bsd_netmask_bytes<const N: usize>(
    netmask: *const libc::sockaddr,
    expected_family: i32,
    addr_offset: usize,
) -> Option<[u8; N]> {
    // SAFETY: Caller guarantees `netmask` is non-null and points to a BSD `sockaddr` header.
    let sa_len = unsafe { std::ptr::addr_of!((*netmask).sa_len).read_unaligned() } as usize;
    if sa_len <= addr_offset {
        return None;
    }
    let sa_family = unsafe { std::ptr::addr_of!((*netmask).sa_family).read_unaligned() } as i32;
    if sa_family != 0 && sa_family != expected_family {
        return None;
    }
    let available = (sa_len - addr_offset).min(N);
    let mut bytes = [0u8; N];
    // SAFETY: `sa_len > addr_offset` ensures `available` bytes exist at `netmask + addr_offset`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            netmask.cast::<u8>().add(addr_offset),
            bytes.as_mut_ptr(),
            available,
        );
    }
    Some(bytes)
}

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
unsafe fn read_interface_v4(
    addr: *const libc::sockaddr,
    netmask: *const libc::sockaddr,
) -> Option<(Ipv4Addr, Ipv4Addr)> {
    // SAFETY: Caller guarantees `addr` is non-null and points to an `AF_INET` BSD `sockaddr`.
    let addr_len = unsafe { std::ptr::addr_of!((*addr).sa_len).read_unaligned() } as usize;
    if addr_len < std::mem::size_of::<libc::sockaddr_in>() {
        return None;
    }
    let mask_bytes = unsafe {
        read_bsd_netmask_bytes::<4>(
            netmask,
            libc::AF_INET,
            std::mem::offset_of!(libc::sockaddr_in, sin_addr),
        )?
    };
    // SAFETY: `addr_len >= size_of::<sockaddr_in>()` and `sa_family == AF_INET`.
    let addr_in = unsafe { std::ptr::read_unaligned(addr.cast::<libc::sockaddr_in>()) };
    Some((
        Ipv4Addr::from(u32::from_be(addr_in.sin_addr.s_addr)),
        Ipv4Addr::from(mask_bytes),
    ))
}

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
unsafe fn read_interface_v6(
    addr: *const libc::sockaddr,
    netmask: *const libc::sockaddr,
) -> Option<(Ipv6Addr, Ipv6Addr)> {
    // SAFETY: Caller guarantees `addr` is non-null and points to an `AF_INET6` BSD `sockaddr`.
    let addr_len = unsafe { std::ptr::addr_of!((*addr).sa_len).read_unaligned() } as usize;
    if addr_len < std::mem::size_of::<libc::sockaddr_in6>() {
        return None;
    }
    let mask_bytes = unsafe {
        read_bsd_netmask_bytes::<16>(
            netmask,
            libc::AF_INET6,
            std::mem::offset_of!(libc::sockaddr_in6, sin6_addr),
        )?
    };
    // SAFETY: `addr_len >= size_of::<sockaddr_in6>()` and `sa_family == AF_INET6`.
    let addr_in6 = unsafe { std::ptr::read_unaligned(addr.cast::<libc::sockaddr_in6>()) };
    Some((
        Ipv6Addr::from(addr_in6.sin6_addr.s6_addr),
        Ipv6Addr::from(mask_bytes),
    ))
}

#[cfg(unix)]
fn local_interface_subnets() -> Vec<LocalSubnet> {
    let mut raw: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: `getifaddrs` allocates a linked list of interface addresses and stores its head in `raw`.
    if unsafe { libc::getifaddrs(&mut raw) } != 0 || raw.is_null() {
        return Vec::new();
    }
    let guard = IfAddrs(raw);
    let mut subnets = Vec::new();
    let mut cursor = guard.0;
    while !cursor.is_null() {
        // SAFETY: `cursor` traverses the null-terminated list allocated by `getifaddrs`.
        let ifa = unsafe { &*cursor };
        cursor = ifa.ifa_next;
        let flags = ifa.ifa_flags as u32;
        if (flags & libc::IFF_UP as u32) == 0 || (flags & libc::IFF_LOOPBACK as u32) != 0 {
            continue;
        }
        if ifa.ifa_addr.is_null() || ifa.ifa_netmask.is_null() {
            continue;
        }
        // SAFETY: `ifa_addr` is non-null and begins with `sa_family`.
        let family = unsafe { std::ptr::addr_of!((*ifa.ifa_addr).sa_family).read_unaligned() } as i32;
        match family {
            libc::AF_INET => {
                // SAFETY: `ifa_addr` and `ifa_netmask` are non-null and `family == AF_INET`.
                if let Some((ip, netmask)) =
                    unsafe { read_interface_v4(ifa.ifa_addr, ifa.ifa_netmask) }
                    && let Some(subnet) = LocalSubnet::from_v4_netmask(ip, netmask)
                {
                    subnets.push(subnet);
                }
            }
            libc::AF_INET6 => {
                // SAFETY: `ifa_addr` and `ifa_netmask` are non-null and `family == AF_INET6`.
                if let Some((ip, netmask)) =
                    unsafe { read_interface_v6(ifa.ifa_addr, ifa.ifa_netmask) }
                    && let Some(subnet) = LocalSubnet::from_v6_netmask(ip, netmask)
                {
                    subnets.push(subnet);
                }
            }
            _ => {}
        }
    }
    subnets
}

#[cfg(windows)]
fn local_interface_subnets() -> Vec<LocalSubnet> {
    let Ok(interfaces) = if_addrs::get_if_addrs() else {
        return Vec::new();
    };
    let mut subnets = Vec::new();
    for iface in interfaces {
        if !iface.is_oper_up() || iface.is_loopback() {
            continue;
        }
        match iface.addr {
            if_addrs::IfAddr::V4(v4) => {
                let subnet = LocalSubnet::mask_from_v4_prefix(v4.prefixlen)
                    .and_then(|mask| LocalSubnet::from_v4_netmask(v4.ip, mask))
                    .or_else(|| LocalSubnet::from_v4_netmask(v4.ip, v4.netmask));
                if let Some(subnet) = subnet {
                    subnets.push(subnet);
                }
            }
            if_addrs::IfAddr::V6(v6) => {
                let subnet = LocalSubnet::mask_from_v6_prefix(v6.prefixlen)
                    .and_then(|mask| LocalSubnet::from_v6_netmask(v6.ip, mask))
                    .or_else(|| LocalSubnet::from_v6_netmask(v6.ip, v6.netmask));
                if let Some(subnet) = subnet {
                    subnets.push(subnet);
                }
            }
        }
    }
    subnets
}

#[cfg(not(any(unix, windows)))]
fn local_interface_subnets() -> Vec<LocalSubnet> {
    Vec::new()
}

fn preferred_address_for_subnets(
    addresses: impl IntoIterator<Item = IpAddr>,
    subnets: &[LocalSubnet],
) -> Option<IpAddr> {
    let mut candidates: Vec<IpAddr> = addresses
        .into_iter()
        .map(|ip| ip.to_canonical())
        .filter(|ip| is_local_subnet_address(*ip, subnets))
        .collect();
    candidates.sort();
    candidates
        .iter()
        .copied()
        .find(IpAddr::is_ipv4)
        .or_else(|| candidates.first().copied())
}

fn preferred_address(service: &ResolvedService, subnets: &[LocalSubnet]) -> Option<IpAddr> {
    preferred_address_for_subnets(
        service.addresses.iter().map(|addr| addr.to_ip_addr()),
        subnets,
    )
}

/// Browse `_flare-agent._tcp.local.` for `timeout` and return resolved agents sorted by name and
/// address. Discovered addresses are filtered to local interface subnets.
pub fn discover_agents(timeout: Duration) -> Result<Vec<DiscoveredAgent>, String> {
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| "discovery timeout exceeds maximum representable duration".to_owned())?;
    let subnets = local_interface_subnets();
    let daemon = ServiceDaemon::new().map_err(|error| error.to_string())?;
    let receiver = daemon
        .browse(AGENT_SERVICE_TYPE)
        .map_err(|error| error.to_string())?;
    let mut seen = std::collections::BTreeMap::<(String, String), DiscoveredAgent>::new();
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if remaining.is_zero() {
            break;
        }
        match receiver.recv_timeout(remaining) {
            Ok(ServiceEvent::ServiceResolved(service)) => {
                let Some(ip) = preferred_address(&service, &subnets) else {
                    continue;
                };
                let socket = SocketAddr::new(ip, service.port);
                let props: Vec<(&str, &str)> = service
                    .txt_properties
                    .iter()
                    .map(|p| (p.key(), p.val_str()))
                    .collect();
                let discovered = parse_agent_txt(&service.fullname, socket, props);
                let key = (service.fullname.clone(), discovered.fingerprint.clone());
                seen.insert(key, discovered);
            }
            Ok(ServiceEvent::ServiceRemoved(_, fullname)) => {
                seen.retain(|(name, _), _| name != &fullname);
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    let _ = daemon.stop_browse(AGENT_SERVICE_TYPE);
    stop(&daemon, Instant::now() + TEARDOWN_TIMEOUT);
    let mut results: Vec<DiscoveredAgent> = seen.into_values().collect();
    results.sort_by(|a, b| a.name.cmp(&b.name).then(a.address.cmp(&b.address)));
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mdns_sd::{ResolvedService, ServiceEvent};
    use std::{
        net::{Ipv4Addr, Ipv6Addr, TcpListener},
        time::Instant,
    };

    const LAN_V4: IpAddr = IpAddr::V4(Ipv4Addr::new(192, 168, 1, 20));
    const LAN_V6: IpAddr = IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 0x20));

    fn endpoint(address: SocketAddr) -> Endpoint {
        Endpoint {
            address,
            run: 0x00ab_cdef_0123_4567,
            authenticated: true,
            protocols: TEXT_PROTOCOLS.join(","),
        }
    }

    /// An endpoint on `listener` with a random run, as a server start has: the advertised
    /// host name derives from the run, and concurrent test runs on one link must not share it.
    fn started(listener: &TcpListener) -> Endpoint {
        use std::hash::BuildHasher;
        Endpoint {
            run: std::collections::hash_map::RandomState::new().hash_one(0u8),
            ..endpoint(listener.local_addr().unwrap())
        }
    }

    #[test]
    fn loopback_binds_advertise_strictly_on_loopback() {
        for (raw, canonical) in [
            ("127.0.0.1", "127.0.0.1"),
            ("127.8.9.10", "127.8.9.10"),
            ("::1", "::1"),
            ("::ffff:127.0.0.1", "127.0.0.1"),
        ] {
            let bind: IpAddr = raw.parse().unwrap();
            let expected: IpAddr = canonical.parse().unwrap();
            let sc = scope(bind, true).expect("loopback scope");
            assert_eq!(sc, Scope::Address(expected), "{raw}");
            assert_eq!(scope(bind, false), Some(Scope::Address(expected)), "{raw}");
            assert!(sc.publishes(expected));
            assert!(!sc.publishes(LAN_V4));
            assert!(!sc.publishes(LAN_V6));
        }

        // End-to-end loopback registration + same-machine browse on `127.0.0.1`.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let ep = started(&listener);
        let adv = Advertisement::register(&ep)
            .expect("loopback advertisement register")
            .expect("loopback advertisement must be active");
        let browser = ServiceDaemon::new().unwrap();
        let events = browser.browse(SERVICE_TYPE).unwrap();
        let found = resolved(&events, &adv.fullname);
        assert_eq!(found.port, ep.address.port());
        assert!(
            found
                .addresses
                .iter()
                .all(|a| a.to_ip_addr() == IpAddr::V4(Ipv4Addr::LOCALHOST))
        );
        drop(adv);
        let _ = browser.shutdown();
    }

    #[test]
    fn wildcard_binds_advertise_the_families_the_listener_accepts() {
        let ipv4: IpAddr = Ipv4Addr::UNSPECIFIED.into();
        let ipv6: IpAddr = Ipv6Addr::UNSPECIFIED.into();
        for dual in [false, true] {
            assert_eq!(
                scope(ipv4, dual),
                Some(Scope::Interfaces {
                    ipv4: true,
                    ipv6: false
                })
            );
            assert_eq!(
                scope(ipv6, dual),
                Some(Scope::Interfaces {
                    ipv4: dual,
                    ipv6: true
                })
            );
        }
        let ipv4_only = scope(ipv4, true).unwrap();
        assert!(ipv4_only.publishes(LAN_V4));
        assert!(!ipv4_only.publishes(LAN_V6));
        assert!(!ipv4_only.publishes(Ipv4Addr::LOCALHOST.into()));
        let ipv6_only = scope(ipv6, false).unwrap();
        assert!(ipv6_only.publishes(LAN_V6));
        let link_local: IpAddr = "fe80::1".parse().unwrap();
        assert!(!ipv6_only.publishes(link_local));
        assert!(!scope(ipv6, true).unwrap().publishes(link_local));
        // A listener bound to one link-local address still advertises it.
        assert!(scope(link_local, true).unwrap().publishes(link_local));
        assert!(!ipv6_only.publishes(LAN_V4));
        assert!(!ipv6_only.publishes(Ipv6Addr::LOCALHOST.into()));
        let dual = scope(ipv6, true).unwrap();
        assert!(dual.publishes(LAN_V4) && dual.publishes(LAN_V6));
        assert!(!dual.publishes(Ipv4Addr::LOCALHOST.into()));
        assert!(!dual.publishes(Ipv6Addr::LOCALHOST.into()));
    }

    #[test]
    fn specific_binds_advertise_only_their_address() {
        for (bind, bound) in [
            (LAN_V4, LAN_V4),
            (LAN_V6, LAN_V6),
            ("::ffff:192.168.1.20".parse().unwrap(), LAN_V4),
        ] {
            let scope = scope(bind, true).unwrap();
            assert_eq!(scope, Scope::Address(bound));
            assert!(scope.publishes(bound));
            assert!(!scope.publishes(Ipv4Addr::new(192, 168, 1, 21).into()));
            assert!(!scope.publishes(Ipv4Addr::LOCALHOST.into()));
            assert!(!scope.publishes(if bound == LAN_V4 { LAN_V6 } else { LAN_V4 }));
        }
    }

    #[test]
    fn txt_record_follows_the_ai_gateway_profile() {
        let mut described = endpoint("0.0.0.0:8000".parse().unwrap());
        assert_eq!(
            txt(&described),
            [
                ("txtvers", "1".to_owned()),
                ("path", "/".to_owned()),
                ("tls", "0".to_owned()),
                ("auth", "1".to_owned()),
                (
                    "protocols",
                    "chat-completions,responses,messages,completions,count-tokens,continuations-grpc"
                        .to_owned(),
                ),
                ("product", "flare".to_owned()),
                ("id", "00abcdef01234567".to_owned()),
            ]
        );
        described.authenticated = false;
        described.run = u64::MAX;
        let record = txt(&described);
        assert_eq!(record[3], ("auth", "0".to_owned()));
        assert_eq!(record[6], ("id", "ffffffffffffffff".to_owned()));
        // The profile caps the TXT payload, with one length byte per string, at 400 bytes.
        let payload: usize = record
            .iter()
            .map(|(key, value)| 1 + key.len() + 1 + value.len())
            .sum();
        assert!(payload <= 400, "{payload}");

        let caps = |outputs: Vec<Modality>| CoreCapabilities {
            input_modalities: vec![Modality::Text],
            output_modalities: outputs,
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: vec![],
            video_outputs: vec![],
            audio_outputs: vec![],
            embedding_dim: None,
            score_dim: None,
            speech: None,
            transcription: None,
            step_audio_input: None,
            iteration_bounds: None,
        };
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Text])).as_deref(),
            Some("chat-completions,responses,messages,completions,count-tokens,continuations-grpc")
        );
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Image])).as_deref(),
            Some("images-generations")
        );
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Text, Modality::Image])).as_deref(),
            Some(
                "chat-completions,responses,messages,completions,count-tokens,continuations-grpc,images-generations"
            )
        );
        assert_eq!(
            protocols_for_capabilities(&caps(vec![Modality::Video])),
            None
        );
        let mut nv12_video = caps(vec![Modality::Video]);
        nv12_video
            .video_outputs
            .push(flare_helios::model::VideoOutputVariant {
                graph_name: "decode_video".into(),
                graph_index: 0,
                buffer: "video_out".into(),
                kind: flare_helios::model::contract::OutputKind::VideoNv12U8,
                width: 640,
                height: 360,
                frames: 24,
                fps: 24,
                patch_tokens: 1024,
                default_variant: true,
                audio: None,
            });
        assert_eq!(
            protocols_for_capabilities(&nv12_video).as_deref(),
            Some("videos")
        );
        assert_eq!(protocols_for_capabilities(&caps(vec![Modality::Audio])), None);

        let mut emb = caps(vec![Modality::Embedding]);
        emb.embedding_dim = Some(1024);
        assert_eq!(
            protocols_for_capabilities(&emb).as_deref(),
            Some("embeddings")
        );
        let mut rerank = caps(vec![Modality::Score]);
        rerank.score_dim = Some(1);
        assert_eq!(
            protocols_for_capabilities(&rerank).as_deref(),
            Some("rerank")
        );
        let mut both = caps(vec![Modality::Embedding, Modality::Score]);
        both.embedding_dim = Some(1024);
        both.score_dim = Some(1);
        assert_eq!(
            protocols_for_capabilities(&both).as_deref(),
            Some("embeddings,rerank")
        );
    }

    #[test]
    fn host_labels_keep_the_first_label_within_the_instance_name_limit() {
        assert_eq!(host_label("maxwell"), Ok("maxwell"));
        assert_eq!(host_label("maxwell.example.com\n"), Ok("maxwell"));
        assert_eq!(host_label(&"a".repeat(64)), Ok(&*"a".repeat(57)));
        // A two-byte character that straddles the limit is dropped whole.
        assert_eq!(
            host_label(&format!("{}é", "a".repeat(56))),
            Ok(&*"a".repeat(56))
        );
        assert!(host_label("").is_err());
        assert!(host_label(".example.com").is_err());
    }

    /// Waits for `wanted` on `events`, failing after ten seconds.
    fn expect<T>(
        events: &mdns_sd::Receiver<ServiceEvent>,
        what: &str,
        mut wanted: impl FnMut(ServiceEvent) -> Option<T>,
    ) -> T {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let event = events
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|_| {
                    panic!(
                        "{what} did not arrive within ten seconds; this test needs a \
                         non-loopback network interface that delivers multicast"
                    )
                });
            if let Some(found) = wanted(event) {
                return found;
            }
        }
    }

    fn resolved(events: &mdns_sd::Receiver<ServiceEvent>, fullname: &str) -> Box<ResolvedService> {
        expect(events, "the advertised instance", |event| match event {
            ServiceEvent::ServiceResolved(service)
                if service.fullname.eq_ignore_ascii_case(fullname) =>
            {
                Some(service)
            }
            _ => None,
        })
    }

    fn register(endpoint: &Endpoint) -> Advertisement {
        Advertisement::register(endpoint)
            .unwrap_or_else(|error| {
                panic!(
                    "{error}; this test needs a non-loopback network interface that delivers \
                     multicast"
                )
            })
            .expect("a non-loopback endpoint is advertised")
    }

    fn addresses(service: &ResolvedService) -> Vec<IpAddr> {
        service
            .addresses
            .iter()
            .map(|address| address.to_ip_addr())
            .collect()
    }

    #[test]
    fn a_browser_discovers_and_loses_the_registered_endpoint() {
        // Held listeners reserve ports, so the instance names are unique on this host.
        let listener = TcpListener::bind("0.0.0.0:0").unwrap();
        let wildcard = started(&listener);
        let advertisement = register(&wildcard);
        let fullname = advertisement.fullname.clone();
        let label = host_name().unwrap();
        let label = host_label(&label).unwrap();
        assert_eq!(
            fullname,
            format!("{label}:{}.{SERVICE_TYPE}", wildcard.address.port())
        );

        let browser = ServiceDaemon::new().unwrap();
        let events = browser.browse(SERVICE_TYPE).unwrap();
        let service = resolved(&events, &fullname);
        assert_eq!(service.ty_domain, SERVICE_TYPE);
        assert_eq!(service.port, wildcard.address.port());
        assert_eq!(service.host, format!("flare-{:016x}.local.", wildcard.run));
        let properties: Vec<_> = service
            .txt_properties
            .iter()
            .map(|property| (property.key().to_owned(), property.val_str().to_owned()))
            .collect();
        let expected: Vec<_> = txt(&wildcard)
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        assert_eq!(properties, expected);
        let published = addresses(&service);
        assert!(!published.is_empty());
        assert!(
            published
                .iter()
                .all(|address| address.is_ipv4() && !address.is_loopback()),
            "{published:?}"
        );

        drop(advertisement);
        expect(&events, "the goodbye", |event| match event {
            ServiceEvent::ServiceRemoved(_, removed) if removed.eq_ignore_ascii_case(&fullname) => {
                Some(())
            }
            _ => None,
        });

        // A listener on one address publishes that address alone.
        let bound = published[0];
        let listener = TcpListener::bind((bound, 0)).unwrap();
        let specific = started(&listener);
        let advertisement = register(&specific);
        let service = resolved(&events, &advertisement.fullname);
        assert_eq!(service.port, specific.address.port());
        assert_eq!(addresses(&service), [bound]);
        drop(advertisement);
        let _ = browser.shutdown();
    }

    #[test]
    fn discover_agents_rejects_unrepresentable_timeout_without_panicking() {
        let error = discover_agents(Duration::MAX).expect_err("Duration::MAX must return Err");
        assert!(error.contains("timeout"), "unexpected error: {error}");
    }

    #[test]
    fn agent_txt_and_parser_round_trip_and_clamp_long_values() {
        let encoded = b"rocep1s0f0 10.10.0.1/24 peer-a\nrocep1s0f1 - -\n";
        let rails = format_rails_txt(encoded);
        assert_eq!(rails, "rocep1s0f0 10.10.0.1/24, rocep1s0f1 -");

        let endpoint = AgentEndpoint {
            address: "0.0.0.0:29900".parse().unwrap(),
            name: "spark-1.local".into(),
            version: 7,
            fingerprint: "0123456789abcdef".into(),
            paired: false,
            gpu: "NVIDIA GB10".into(),
            rails: rails.clone(),
        };
        let props = agent_txt(&endpoint);
        let addr: SocketAddr = "198.51.100.20:29900".parse().unwrap();
        let parsed = parse_agent_txt(
            "spark-1:29900._flare-agent._tcp.local.",
            addr,
            props.iter().map(|(k, v)| (*k, v.as_str())),
        );
        assert_eq!(parsed.name, "spark-1");
        assert_eq!(parsed.address, addr);
        assert_eq!(parsed.version, Some(7));
        assert_eq!(parsed.fingerprint, "0123456789abcdef");
        assert!(!parsed.paired);
        assert_eq!(parsed.gpu, "NVIDIA GB10");
        assert_eq!(parsed.rails, rails);

        // DNS-SD TXT entries must not exceed 255 bytes (`key=value`).
        let long_endpoint = AgentEndpoint {
            rails: "r".repeat(400),
            ..endpoint
        };
        for (key, value) in agent_txt(&long_endpoint) {
            assert!(key.len() + 1 + value.len() <= MAX_TXT_ENTRY_BYTES);
        }
    }

    #[test]
    fn loopback_agent_is_not_advertised() {
        let endpoint = AgentEndpoint {
            address: "127.0.0.1:29900".parse().unwrap(),
            name: "local".into(),
            version: 7,
            fingerprint: "abcdef0123456789".into(),
            paired: true,
            gpu: String::new(),
            rails: String::new(),
        };
        assert!(AgentAdvertisement::register(&endpoint).unwrap().is_none());
    }

    #[test]
    fn agent_advertisement_is_discovered_and_updated_with_its_txt_fields() {
        let listener = TcpListener::bind("0.0.0.0:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let fp = format!("fp{:014x}", addr.port());
        let endpoint = AgentEndpoint {
            address: addr,
            name: format!("orbit-test-{}", addr.port()),
            version: 7,
            fingerprint: fp.clone(),
            paired: false,
            gpu: "NVIDIA GB10".into(),
            rails: "mlx5_0 10.10.0.1/24".into(),
        };
        let mut adv = AgentAdvertisement::register(&endpoint)
            .unwrap()
            .expect("wildcard agent address advertises");
        let found = discover_agents(Duration::from_secs(2)).unwrap();
        let matched = found
            .iter()
            .find(|agent| agent.fingerprint == fp)
            .unwrap_or_else(|| panic!("expected agent {fp} in {found:?}"));
        assert_eq!(matched.name, endpoint.name);
        assert_eq!(matched.address.port(), addr.port());
        assert_eq!(matched.version, Some(7));
        assert!(!matched.paired);
        assert_eq!(matched.gpu, "NVIDIA GB10");
        assert_eq!(matched.rails, "mlx5_0 10.10.0.1/24");

        // Loopback update must fail cleanly instead of silently keeping stale records.
        let loopback = AgentEndpoint {
            address: "127.0.0.1:29900".parse().unwrap(),
            ..endpoint.clone()
        };
        let loopback_err = adv
            .update(&loopback)
            .expect_err("loopback update must fail");
        assert!(loopback_err.contains("loopback"), "{loopback_err}");

        // Refreshing TXT fields (e.g. unpaired -> paired) updates the live advertisement.
        let paired_endpoint = AgentEndpoint {
            paired: true,
            ..endpoint.clone()
        };
        adv.update(&paired_endpoint).unwrap();
        let refreshed = discover_agents(Duration::from_secs(2)).unwrap();
        let matched_after = refreshed
            .iter()
            .find(|agent| agent.fingerprint == fp)
            .unwrap_or_else(|| panic!("expected updated agent {fp} in {refreshed:?}"));
        assert!(matched_after.paired);

        // Failed scope change must invalidate cached scope so restoring the original scope
        // re-enables interfaces instead of registering on a disabled daemon.
        let unreachable_scope = AgentEndpoint {
            address: "198.51.100.99:29900".parse().unwrap(),
            ..paired_endpoint.clone()
        };
        assert!(
            adv.update(&unreachable_scope).is_err(),
            "unassigned address scope update must fail"
        );
        assert_eq!(adv.scope, None);
        adv.update(&paired_endpoint).unwrap();
        assert!(adv.scope.is_some());
        let recovered = discover_agents(Duration::from_secs(2)).unwrap();
        assert!(
            recovered.iter().any(|agent| agent.fingerprint == fp && agent.paired),
            "expected recovered agent {fp} after failed scope change in {recovered:?}"
        );
        drop(adv);
    }

    #[test]
    fn parse_agent_txt_accepts_only_literal_one_for_paired() {
        let addr: SocketAddr = "10.0.0.1:29900".parse().unwrap();
        assert!(parse_agent_txt("n._flare-agent._tcp.local.", addr, [("paired", "1")]).paired);
        for raw in ["0", "", "false", "true", "yes", "2"] {
            assert!(
                !parse_agent_txt("n._flare-agent._tcp.local.", addr, [("paired", raw)]).paired,
                "unexpected paired=true for {raw:?}"
            );
        }
    }

    #[test]
    fn protocols_for_capabilities_advertises_videos_only_when_nv12_variants_exist() {
        let rgb_only = CoreCapabilities {
            input_modalities: vec![Modality::Text],
            output_modalities: vec![Modality::Video],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: Vec::new(),
            video_outputs: Vec::new(),
            audio_outputs: Vec::new(),
            embedding_dim: None,
            score_dim: None,
            speech: None,
            transcription: None,
            step_audio_input: None,
            iteration_bounds: None,
        };
        assert_eq!(protocols_for_capabilities(&rgb_only), None);

        let mut nv12 = rgb_only;
        nv12.video_outputs.push(flare_helios::model::VideoOutputVariant {
            graph_name: "decode_video".into(),
            graph_index: 0,
            buffer: "video_out".into(),
            kind: flare_helios::model::contract::OutputKind::VideoNv12U8,
            width: 640,
            height: 360,
            frames: 24,
            fps: 24,
            patch_tokens: 1024,
            default_variant: true,
            audio: None,
        });
        assert_eq!(protocols_for_capabilities(&nv12).as_deref(), Some("videos"));

        let mut asr = CoreCapabilities {
            input_modalities: vec![Modality::Text, Modality::Audio],
            output_modalities: vec![Modality::Text],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: Vec::new(),
            video_outputs: Vec::new(),
            audio_outputs: Vec::new(),
            speech: None,
            transcription: Some(flare_helios::model::TranscriptionCapabilities {
                has_transcription: true,
                has_translation: false,
                binds_language_index: false,
                dedicated: false,
            }),
            step_audio_input: None,
            iteration_bounds: None,
            embedding_dim: None,
            score_dim: None,
        };
        let tr_protocols = protocols_for_capabilities(&asr).unwrap();
        assert!(tr_protocols.split(',').any(|p| p == "chat-completions"));
        assert!(tr_protocols.split(',').any(|p| p == "audio-transcriptions"));
        assert!(!tr_protocols.split(',').any(|p| p == "audio-translations"));

        asr.transcription.as_mut().unwrap().has_translation = true;
        let tr_and_tl = protocols_for_capabilities(&asr).unwrap();
        assert!(tr_and_tl.split(',').any(|p| p == "audio-translations"));

        asr.transcription.as_mut().unwrap().dedicated = true;
        let dedicated_protocols = protocols_for_capabilities(&asr).unwrap();
        assert_eq!(
            dedicated_protocols,
            "audio-transcriptions,audio-translations"
        );

        asr.transcription.as_mut().unwrap().has_transcription = false;
        assert_eq!(
            protocols_for_capabilities(&asr).as_deref(),
            Some("audio-translations")
        );
    }

    #[test]
    fn subnet_filter_accepts_local_cidrs_and_rejects_off_subnet_or_special_addresses() {
        let subnets = vec![
            LocalSubnet::v4_cidr(Ipv4Addr::new(192, 168, 10, 5), 24),
            LocalSubnet::v6_cidr(Ipv6Addr::new(0xfd00, 0x1, 0, 0, 0, 0, 0, 0x10), 64),
        ];

        // On-subnet IPv4 and IPv6 addresses match.
        assert!(is_local_subnet_address(
            "192.168.10.42".parse().unwrap(),
            &subnets
        ));
        assert!(is_local_subnet_address(
            "fd00:1::99".parse().unwrap(),
            &subnets
        ));
        // IPv4-mapped IPv6 canonicalizes to IPv4 before matching.
        assert!(is_local_subnet_address(
            "::ffff:192.168.10.42".parse().unwrap(),
            &subnets
        ));

        // IPv4 network and subnet-directed broadcast addresses are rejected on /24,
        // while off-subnet, link-local, loopback, unspecified, multicast, and broadcast fail.
        for rejected in [
            "192.168.10.0",
            "192.168.10.255",
            "::ffff:192.168.10.0",
            "::ffff:192.168.10.255",
            "8.8.8.8",
            "192.168.11.1",
            "10.0.0.1",
            "2001:db8::1",
            "fd00:2::1",
            "fe80::1",
            "fe80::1234",
            "::ffff:8.8.8.8",
            "::ffff:192.168.11.1",
            "127.0.0.1",
            "::1",
            "::ffff:127.0.0.1",
            "0.0.0.0",
            "::",
            "224.0.0.251",
            "ff02::fb",
            "255.255.255.255",
        ] {
            assert!(
                !is_local_subnet_address(rejected.parse().unwrap(), &subnets),
                "expected rejection for {rejected}"
            );
        }

        // Unscoped IPv6 link-local is rejected even if present in synthetic subnets.
        let link_local_subnet = vec![LocalSubnet::v6_cidr("fe80::1".parse().unwrap(), 64)];
        assert!(!is_local_subnet_address(
            "fe80::1".parse().unwrap(),
            &link_local_subnet
        ));
        assert!(
            LocalSubnet::from_v6_netmask(
                "fe80::1".parse().unwrap(),
                "ffff:ffff:ffff:ffff::".parse().unwrap(),
            )
            .is_none()
        );

        // Point-to-point /31 and host /32 routes remain accepted.
        let p2p_and_host = vec![
            LocalSubnet::v4_cidr(Ipv4Addr::new(10, 0, 0, 0), 31),
            LocalSubnet::v4_cidr(Ipv4Addr::new(10, 0, 1, 7), 32),
        ];
        assert!(is_local_subnet_address(
            "10.0.0.0".parse().unwrap(),
            &p2p_and_host
        ));
        assert!(is_local_subnet_address(
            "10.0.0.1".parse().unwrap(),
            &p2p_and_host
        ));
        assert!(!is_local_subnet_address(
            "10.0.0.2".parse().unwrap(),
            &p2p_and_host
        ));
        assert!(is_local_subnet_address(
            "10.0.1.7".parse().unwrap(),
            &p2p_and_host
        ));
        assert!(!is_local_subnet_address(
            "10.0.1.8".parse().unwrap(),
            &p2p_and_host
        ));

        // Empty subnet list fails closed on all addresses.
        assert!(!is_local_subnet_address(
            "192.168.10.42".parse().unwrap(),
            &[]
        ));
        assert!(!is_local_subnet_address("fe80::1".parse().unwrap(), &[]));

        // Valid contiguous netmasks succeed while zero and non-contiguous netmasks are rejected.
        assert!(
            LocalSubnet::from_v4_netmask(
                Ipv4Addr::new(192, 168, 10, 5),
                Ipv4Addr::new(255, 255, 255, 0)
            )
            .is_some()
        );
        assert!(
            LocalSubnet::from_v4_netmask(
                Ipv4Addr::new(192, 168, 10, 5),
                Ipv4Addr::new(255, 255, 128, 0)
            )
            .is_some()
        );
        assert!(
            LocalSubnet::from_v6_netmask(
                Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 1),
                Ipv6Addr::new(0xffff, 0xffff, 0xffff, 0xffff, 0, 0, 0, 0)
            )
            .is_some()
        );
        for bad_v4_mask in [
            Ipv4Addr::new(0, 0, 0, 0),
            Ipv4Addr::new(0, 0, 0, 1),
            Ipv4Addr::new(255, 0, 255, 0),
            Ipv4Addr::new(255, 255, 1, 0),
        ] {
            assert!(
                LocalSubnet::from_v4_netmask(Ipv4Addr::new(192, 168, 10, 5), bad_v4_mask).is_none(),
                "expected non-contiguous/zero IPv4 mask rejection for {bad_v4_mask}"
            );
        }
        for bad_v6_mask in [
            Ipv6Addr::UNSPECIFIED,
            Ipv6Addr::new(0, 0, 0, 0, 0, 0, 0, 1),
            Ipv6Addr::new(0xffff, 0, 0xffff, 0, 0, 0, 0, 0),
        ] {
            assert!(
                LocalSubnet::from_v6_netmask(
                    Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 1),
                    bad_v6_mask
                )
                .is_none(),
                "expected non-contiguous/zero IPv6 mask rejection for {bad_v6_mask}"
            );
        }

        // Prefix-length to netmask conversion handles boundary prefixes and rejects 0 or overflow.
        assert_eq!(LocalSubnet::mask_from_v4_prefix(0), None);
        assert_eq!(LocalSubnet::mask_from_v4_prefix(33), None);
        assert_eq!(
            LocalSubnet::mask_from_v4_prefix(1),
            Some(Ipv4Addr::new(128, 0, 0, 0))
        );
        assert_eq!(
            LocalSubnet::mask_from_v4_prefix(24),
            Some(Ipv4Addr::new(255, 255, 255, 0))
        );
        assert_eq!(
            LocalSubnet::mask_from_v4_prefix(31),
            Some(Ipv4Addr::new(255, 255, 255, 254))
        );
        assert_eq!(
            LocalSubnet::mask_from_v4_prefix(32),
            Some(Ipv4Addr::new(255, 255, 255, 255))
        );
        assert_eq!(LocalSubnet::mask_from_v6_prefix(0), None);
        assert_eq!(LocalSubnet::mask_from_v6_prefix(129), None);
        assert_eq!(
            LocalSubnet::mask_from_v6_prefix(64),
            Some(Ipv6Addr::new(0xffff, 0xffff, 0xffff, 0xffff, 0, 0, 0, 0))
        );
        assert_eq!(
            LocalSubnet::mask_from_v6_prefix(128),
            Some(Ipv6Addr::from(u128::MAX))
        );
    }

    #[test]
    fn preferred_address_rejects_off_subnet_spoofed_addresses_and_keeps_deterministic_selection() {
        let subnets = vec![
            LocalSubnet::v4_cidr(Ipv4Addr::new(10, 20, 0, 1), 24),
            LocalSubnet::v6_cidr(Ipv6Addr::new(0xfd12, 0, 0, 0, 0, 0, 0, 1), 64),
        ];
        let mut service = ServiceInfo::new(
            AGENT_SERVICE_TYPE,
            "spoof:29900",
            "spoof.local.",
            (),
            29900,
            &[] as &[(&str, &str)],
        )
        .unwrap()
        .as_resolved_service();
        service.addresses = [
            IpAddr::V4(Ipv4Addr::new(1, 2, 3, 4)),
            IpAddr::V4(Ipv4Addr::new(10, 20, 0, 0)),
            IpAddr::V4(Ipv4Addr::new(10, 20, 0, 255)),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::new(224, 0, 0, 1)),
            IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            "fe80::1".parse().unwrap(),
        ]
        .into_iter()
        .map(mdns_sd::ScopedIp::from)
        .collect();
        assert_eq!(preferred_address(&service, &subnets), None);

        // Routable on-subnet IPv6 is selected deterministically over link-local and off-subnet IPs.
        let local_v6_high: IpAddr = "fd12::99".parse().unwrap();
        let local_v6_low: IpAddr = "fd12::11".parse().unwrap();
        service
            .addresses
            .insert(mdns_sd::ScopedIp::from(local_v6_high));
        service
            .addresses
            .insert(mdns_sd::ScopedIp::from(local_v6_low));
        assert_eq!(preferred_address(&service, &subnets), Some(local_v6_low));

        // On-subnet IPv4 takes precedence over on-subnet IPv6 and sorts deterministically.
        let local_v4_high: IpAddr = "10.20.0.88".parse().unwrap();
        let local_v4_low: IpAddr = "10.20.0.22".parse().unwrap();
        service
            .addresses
            .insert(mdns_sd::ScopedIp::from(local_v4_high));
        service
            .addresses
            .insert(mdns_sd::ScopedIp::from(local_v4_low));
        assert_eq!(preferred_address(&service, &subnets), Some(local_v4_low));
    }

    #[test]
    fn protocols_for_capabilities_covers_realtime_duplex() {
        let mut duplex = CoreCapabilities {
            input_modalities: vec![Modality::Text, Modality::Audio],
            output_modalities: vec![Modality::Text, Modality::Audio],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: Vec::new(),
            video_outputs: Vec::new(),
            audio_outputs: vec![flare_helios::model::AudioOutputVariant {
                graph_name: "decode".into(),
                graph_index: 0,
                buffer: "audio_out".into(),
                sample_rate: 24_000,
                channels: 1,
                max_samples_per_step: 1_920,
                streaming: true,
                diffusion: false,
                patch_tokens: 0,
                default_variant: true,
            }],
            speech: Some(flare_helios::model::SpeechCapabilities {
                languages: Vec::new(),
                default_language: String::new(),
                supports_instructions: false,
                default_max_tokens_per_input_token: 0,
                default_max_tokens_offset: 0,
                voice_cloning: false,
                audio_input_sample_rate: 0,
                audio_input_channels: 0,
                audio_input_max_samples: 0,
                supports_ref_text: false,
                dedicated: true,
            }),
            transcription: None,
            step_audio_input: Some(flare_helios::model::StepAudioCapabilities {
                sample_rate: 24_000,
                channels: 1,
                samples_per_step: 1_920,
            }),
            iteration_bounds: None,
            embedding_dim: None,
            score_dim: None,
        };
        assert_eq!(
            protocols_for_capabilities(&duplex).as_deref(),
            Some("realtime,audio-speech")
        );

        duplex.speech.as_mut().unwrap().dedicated = false;
        let hybrid_duplex = protocols_for_capabilities(&duplex).unwrap();
        assert!(hybrid_duplex.split(',').any(|p| p == "chat-completions"));
        assert!(hybrid_duplex.split(',').any(|p| p == "realtime"));
    }
}
