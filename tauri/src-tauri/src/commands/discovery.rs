use std::collections::HashMap;
use std::net::Ipv4Addr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mdns_sd::{ServiceDaemon, ServiceEvent, ServiceInfo};
use serde::{Deserialize, Serialize};
use tauri::Emitter;

use crate::error::AppError;

/// mDNS service type advertised by the Python `DiscoveryService`
/// (`src/distllm/dist/discovery.py` uses the same constant).
const SERVICE_TYPE: &str = "_distllm._tcp.local.";

/// How often the event task drains the mDNS channel.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Longest DNS label in bytes (RFC 1035).
#[allow(dead_code)] // used by the publisher chain below (not yet wired into lib.rs)
const DNS_LABEL_MAX: usize = 63;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredService {
    pub name: String,
    pub host: String,
    pub port: u16,
    pub properties: HashMap<String, String>,
    pub discovered_at: u64,
}

struct DiscoveryState {
    mdns: Option<ServiceDaemon>,
    receiver: Option<mdns_sd::Receiver<ServiceEvent>>,
    services: Vec<DiscoveredService>,
    /// Bumped on every start/stop. A background task only touches state while
    /// its captured generation is current, so a restart mid-tick cannot be
    /// clobbered by the task belonging to the previous session.
    generation: u64,
}

static DISCOVERY: once_cell::sync::Lazy<Arc<Mutex<DiscoveryState>>> =
    once_cell::sync::Lazy::new(|| {
        Arc::new(Mutex::new(DiscoveryState {
            mdns: None,
            receiver: None,
            services: vec![],
            generation: 0,
        }))
    });

/// Daemon that advertises this app's own service (see `publish_service`).
/// Held here instead of being `mem::forget`-ed so a re-publish can shut the
/// previous daemon down rather than leaking a thread and a socket per call.
#[allow(dead_code)] // `publish_service` is not yet registered as a tauri command
static PUBLISHER: once_cell::sync::Lazy<Arc<Mutex<Option<ServiceDaemon>>>> =
    once_cell::sync::Lazy::new(|| Arc::new(Mutex::new(None)));

/// Start mDNS discovery for Distributed LLM services on the LAN.
///
/// Starting while discovery is already running is a no-op (`Ok`), so the
/// frontend can call this idempotently.
#[tauri::command]
pub async fn start_discovery(app: tauri::AppHandle) -> Result<(), AppError> {
    let generation = {
        let mut state = DISCOVERY
            .lock()
            .map_err(|e| AppError::Internal(e.to_string()))?;

        if state.mdns.is_some() {
            return Ok(());
        }

        let mdns = ServiceDaemon::new().map_err(|e| AppError::Internal(e.to_string()))?;

        // A dropped handle does not stop the daemon thread (the run loop only
        // exits on an explicit shutdown command), so shut it down on the error
        // path instead of leaking a polling thread.
        let receiver = match mdns.browse(SERVICE_TYPE) {
            Ok(r) => r,
            Err(e) => {
                let _ = mdns.shutdown();
                return Err(AppError::Internal(e.to_string()));
            }
        };

        state.generation = state.generation.wrapping_add(1);
        state.mdns = Some(mdns);
        state.receiver = Some(receiver);
        state.services.clear();
        state.generation
    };

    // Spawn background task to process mDNS events.
    let app_handle = app.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(POLL_INTERVAL).await;

            let mut changed = false;
            {
                let mut state = match DISCOVERY.lock() {
                    Ok(s) => s,
                    Err(_) => break,
                };

                // Retire the task if the session it belongs to ended (stop, or
                // stop+start, both bump the generation).
                if !task_should_continue(generation, state.generation, state.receiver.is_some()) {
                    break;
                }
                let receiver = match state.receiver.as_ref().cloned() {
                    Some(r) => r,
                    None => break,
                };

                let now = now_millis();
                // `/browse` hands us a 10-slot channel and mdns-sd *drops*
                // events when it is full (ServiceDaemon::call_service_listener).
                // Draining only one event per tick loses ServiceResolved /
                // ServiceRemoved events in bursts (e.g. several peers booting
                // together), so drain the whole queue every tick.
                loop {
                    match receiver.try_recv() {
                        Ok(event) => {
                            if apply_event(&mut state.services, event, now) {
                                changed = true;
                            }
                        }
                        Err(_) => {
                            if receiver.is_disconnected() {
                                // The daemon went away (stopped or crashed).
                                // Reflect that in the status snapshot so
                                // `get_discovery_status` stops reporting an
                                // active session.
                                state.mdns = None;
                                state.receiver = None;
                                state.services.clear();
                                changed = true;
                            }
                            break;
                        }
                    }
                }
            }

            if changed {
                let _ = app_handle.emit("discovery-updated", ());
            }
        }
    });

    Ok(())
}

/// Stop mDNS discovery.
///
/// Stopping while discovery is not running is a no-op (`Ok`).
#[tauri::command]
pub async fn stop_discovery() -> Result<(), AppError> {
    let mut state = DISCOVERY
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?;

    // Retire the background task before tearing anything down; it checks this
    // generation before it touches state.
    state.generation = state.generation.wrapping_add(1);

    if let Some(mdns) = state.mdns.take() {
        let _ = mdns.shutdown();
    }
    state.receiver = None;
    state.services.clear();

    Ok(())
}

/// Get the list of discovered services.
#[tauri::command]
pub fn get_discovered_services() -> Result<Vec<DiscoveredService>, AppError> {
    let state = DISCOVERY
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?;
    Ok(state.services.clone())
}

/// Get discovery status.
#[tauri::command]
pub fn get_discovery_status() -> Result<serde_json::Value, AppError> {
    let state = DISCOVERY
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?;
    Ok(serde_json::json!({
        "active": state.mdns.is_some(),
        "service_count": state.services.len(),
    }))
}

/// Publish this coordinator as an mDNS service.
///
/// NOTE: not currently registered in `lib.rs`'s `invoke_handler`, so the
/// frontend cannot reach it. Wiring it is an IPC-contract change and is left
/// to the module that owns the command list.
#[allow(dead_code)]
pub fn publish_service(port: u16) -> Result<(), AppError> {
    let raw_hostname = hostname::get()
        .map(|h| h.to_string_lossy().to_string())
        .unwrap_or_default();

    let service_info = build_publish_service_info(port, &raw_hostname)?;

    let mdns = ServiceDaemon::new().map_err(|e| AppError::Internal(e.to_string()))?;
    if let Err(e) = mdns.register(service_info) {
        // See start_discovery: a dropped handle leaks the daemon thread.
        let _ = mdns.shutdown();
        return Err(AppError::Internal(e.to_string()));
    }

    // Replace any previously published daemon instead of leaking it.
    let mut slot = PUBLISHER
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?;
    if let Some(previous) = slot.take() {
        let _ = previous.shutdown();
    }
    *slot = Some(mdns);

    Ok(())
}

// ---------------------------------------------------------------------------
// Pure helpers (unit-tested below; no sockets, no shared state)
// ---------------------------------------------------------------------------

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Reduce an OS hostname to a single lowercase DNS label.
///
/// `hostname::get()` on a domain-joined machine can return
/// `"node1.corp.example.com"`; mDNS hostnames are single-label, so only the
/// first label is kept. Characters outside `[a-z0-9-]` are replaced with `-`
/// (the Rust `hostname` crate performs no validation, but DNS labels cannot
/// carry spaces, underscores or non-ASCII).
//
// `dead_code` cannot see through the call chain from the unregistered
// `publish_service`, so each helper is annotated explicitly.
#[allow(dead_code)]
fn mdns_label(raw: &str) -> String {
    let first = raw.trim().split('.').next().unwrap_or("");
    let mut label = String::with_capacity(first.len());
    for ch in first.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || lower == '-' {
            label.push(lower);
        } else {
            label.push('-');
        }
    }
    let trimmed: String = label
        .trim_matches('-')
        .chars()
        .take(DNS_LABEL_MAX)
        .collect();
    if trimmed.is_empty() {
        "distllm-host".to_string()
    } else {
        trimmed
    }
}

/// Hostname accepted by `ServiceDaemon::register()`, which requires the
/// `.local.` suffix (`check_hostname` in mdns-sd 0.11.5). Passing the raw OS
/// hostname made every publish fail with "Hostname must end with '.local.'".
#[allow(dead_code)]
fn mdns_hostname(raw: &str) -> String {
    format!("{}.local.", mdns_label(raw))
}

/// Service instance name, e.g. `distllm-desktop-abc`. Built with
/// `chars().take()` — slicing `&hostname[..16]` panics when byte 16 lands
/// inside a multi-byte UTF-8 character.
#[allow(dead_code)]
fn instance_name(raw: &str) -> String {
    let label = mdns_label(raw);
    let prefix = "distllm-";
    let mut name = String::with_capacity(prefix.len() + label.len());
    name.push_str(prefix);
    name.extend(label.chars().take(DNS_LABEL_MAX - prefix.len()));
    name.trim_end_matches('-').to_string()
}

/// Build (but do not register) the `ServiceInfo` for `publish_service`.
///
/// - `()` + `enable_addr_auto()`: `register()` then fills in every interface
///   address. With the old empty-string address the address set stayed empty,
///   `broadcast_service_on_intf` returned `false` for every interface and the
///   service was never announced at all.
/// - `version` comes from the crate metadata instead of a hardcoded string.
#[allow(dead_code)]
fn build_publish_service_info(port: u16, raw_hostname: &str) -> Result<ServiceInfo, AppError> {
    let hostname = mdns_hostname(raw_hostname);
    let instance = instance_name(raw_hostname);

    let mut props = HashMap::new();
    props.insert(
        "version".to_string(),
        env!("CARGO_PKG_VERSION").to_string(),
    );

    let info = ServiceInfo::new(SERVICE_TYPE, &instance, &hostname, (), port, props)
        .map_err(|e| AppError::Internal(e.to_string()))?;
    Ok(info.enable_addr_auto())
}

/// Convert a resolved mDNS service into the DTO the frontend consumes.
///
/// `get_addresses_v4()` is a `HashSet`, whose iteration order is randomized;
/// picking `.next()` made the reported host flip between reads on multi-homed
/// peers. Sort first so the lowest address wins deterministically.
fn to_discovered(info: &ServiceInfo, now_ms: u64) -> DiscoveredService {
    let mut properties = HashMap::new();
    for prop in info.get_properties().iter() {
        properties.insert(prop.key().to_string(), prop.val_str().to_string());
    }

    let mut addrs: Vec<&Ipv4Addr> = info.get_addresses_v4().into_iter().collect();
    addrs.sort_by_key(|a| a.octets());
    let host = addrs
        .first()
        .map(|a| a.to_string())
        .unwrap_or_else(|| info.get_hostname().to_string());

    DiscoveredService {
        name: info.get_fullname().to_string(),
        host,
        port: info.get_port(),
        properties,
        discovered_at: now_ms,
    }
}

/// Insert `svc` or update the matching entry in place. Returns `true` when the
/// list changed.
///
/// Two announcements are the same service when their full names match (DNS
/// names are case-insensitive) or when they share an endpoint (host:port), so
/// repeated resolves never duplicate a row.
fn insert_or_update_service(services: &mut Vec<DiscoveredService>, svc: DiscoveredService) -> bool {
    match services.iter_mut().find(|x| {
        x.name.eq_ignore_ascii_case(&svc.name) || (x.host == svc.host && x.port == svc.port)
    }) {
        Some(slot) => *slot = svc,
        None => services.push(svc),
    }
    true
}

/// Remove the service with `fullname` (case-insensitively). Returns `true`
/// when an entry was removed.
fn remove_service_by_fullname(services: &mut Vec<DiscoveredService>, fullname: &str) -> bool {
    let before = services.len();
    services.retain(|x| !x.name.eq_ignore_ascii_case(fullname));
    services.len() != before
}

/// Apply one mDNS event to the service list. Returns `true` when the list
/// changed. Events that carry no service details (SearchStarted, ServiceFound,
/// …) are ignored: mdns-sd resolves found instances automatically and delivers
/// the details through `ServiceResolved`.
fn apply_event(services: &mut Vec<DiscoveredService>, event: ServiceEvent, now_ms: u64) -> bool {
    match event {
        ServiceEvent::ServiceResolved(info) => {
            insert_or_update_service(services, to_discovered(&info, now_ms))
        }
        ServiceEvent::ServiceRemoved(_service_type, fullname) => {
            remove_service_by_fullname(services, &fullname)
        }
        _ => false,
    }
}

/// Whether a background task captured at `task_generation` may keep touching
/// state. A start/stop bumps `state_generation`, retiring older tasks; a
/// cleared receiver means the session is over.
fn task_should_continue(task_generation: u64, state_generation: u64, has_receiver: bool) -> bool {
    task_generation == state_generation && has_receiver
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_info(name: &str, host: &str, ip: &str, port: u16, version: &str) -> ServiceInfo {
        let mut props = HashMap::new();
        props.insert("version".to_string(), version.to_string());
        ServiceInfo::new(SERVICE_TYPE, name, host, ip, port, props).expect("sample ServiceInfo")
    }

    // ------------------------------------------------------------------
    // Hostname normalization (registration preconditions)
    // ------------------------------------------------------------------

    #[test]
    fn mdns_hostname_appends_local_suffix_and_lowercases() {
        assert_eq!(mdns_hostname("DESKTOP-ABC"), "desktop-abc.local.");
    }

    #[test]
    fn mdns_hostname_keeps_first_label_only() {
        assert_eq!(mdns_hostname("node1.corp.example.com"), "node1.local.");
        assert_eq!(mdns_hostname("  spaced.host "), "spaced.local.");
    }

    #[test]
    fn mdns_hostname_falls_back_when_empty() {
        assert_eq!(mdns_hostname(""), "distllm-host.local.");
        assert_eq!(mdns_hostname("---"), "distllm-host.local.");
        assert_eq!(mdns_hostname("..."), "distllm-host.local.");
    }

    #[test]
    fn mdns_hostname_sanitizes_invalid_characters() {
        assert_eq!(mdns_hostname("my_host"), "my-host.local.");
        assert_eq!(mdns_hostname("my host"), "my-host.local.");
    }

    #[test]
    fn mdns_hostname_unicode_stays_ascii_and_never_panics() {
        let host = mdns_hostname("电脑-01");
        assert!(host.ends_with(".local."));
        assert!(host.is_ascii());
    }

    #[test]
    fn mdns_hostname_caps_dns_label_length() {
        let long = "a".repeat(100);
        let host = mdns_hostname(&long);
        assert_eq!(host.len(), DNS_LABEL_MAX + ".local.".len());
    }

    // ------------------------------------------------------------------
    // Publish payload
    // ------------------------------------------------------------------

    #[test]
    fn published_service_info_satisfies_registration_preconditions() {
        let info = build_publish_service_info(8000, "DESKTOP-ABC").unwrap();

        assert_eq!(info.get_type(), SERVICE_TYPE);
        assert_eq!(info.get_fullname(), "distllm-desktop-abc._distllm._tcp.local.");
        // mdns-sd 0.11.5 `register()` rejects hostnames that do not end with
        // ".local." — passing the raw OS hostname made every publish fail.
        assert!(
            info.get_hostname().ends_with(".local."),
            "register() requires the .local. suffix, got {:?}",
            info.get_hostname()
        );
        assert_ne!(info.get_hostname(), ".local.");
        assert!(info.get_hostname().len() <= 255);
        assert_eq!(info.get_port(), 8000);
        assert_eq!(
            info.get_properties().get_property_val_str("version"),
            Some(env!("CARGO_PKG_VERSION"))
        );
        // With a static empty address set the daemon announces nothing;
        // addr_auto makes register() fill in the interface addresses.
        assert!(info.is_addr_auto());
    }

    #[test]
    fn published_service_info_handles_fqdn_and_empty_hostnames() {
        let fqdn = build_publish_service_info(50050, "node1.corp.example.com").unwrap();
        assert_eq!(fqdn.get_hostname(), "node1.local.");

        let empty = build_publish_service_info(1, "").unwrap();
        assert_eq!(empty.get_hostname(), "distllm-host.local.");
    }

    #[test]
    fn instance_name_prefixes_truncates_and_stays_bounded() {
        assert_eq!(instance_name("DESKTOP-ABC"), "distllm-desktop-abc");

        let long = format!("m{}", "b".repeat(80));
        let name = instance_name(&long);
        assert!(name.starts_with("distllm-"));
        assert!(name.len() <= DNS_LABEL_MAX);
    }

    #[test]
    fn instance_name_never_panics_on_multibyte_boundary() {
        // Regression: the old code did `&hostname[..hostname.len().min(16)]`,
        // which panics when byte 16 lands inside a multi-byte UTF-8 character
        // ("a" + "é" puts a character boundary-straddling byte at index 15-16).
        let raw = format!("a{}", "é".repeat(20));
        let name = instance_name(&raw);
        assert!(name.is_ascii());
        assert!(name.starts_with("distllm-"));
    }

    // ------------------------------------------------------------------
    // Resolved-service conversion
    // ------------------------------------------------------------------

    #[test]
    fn resolved_service_prefers_lowest_v4_address_deterministically() {
        let info = sample_info("alpha", "alpha.local.", "10.0.0.9,10.0.0.2,10.0.0.5", 8000, "1.0");
        // HashSet iteration order is randomized; the host must not flip.
        for _ in 0..3 {
            assert_eq!(to_discovered(&info, 7).host, "10.0.0.2");
        }
    }

    #[test]
    fn resolved_service_falls_back_to_hostname_without_addresses() {
        let info = sample_info("beta", "beta.local.", "", 8000, "1.0");
        assert_eq!(to_discovered(&info, 7).host, "beta.local.");
    }

    #[test]
    fn resolved_service_carries_identity_and_properties() {
        let info = sample_info("gamma", "gamma.local.", "192.168.1.7", 50051, "9.9");
        let svc = to_discovered(&info, 1234);

        assert_eq!(svc.name, "gamma._distllm._tcp.local.");
        assert_eq!(svc.host, "192.168.1.7");
        assert_eq!(svc.port, 50051);
        assert_eq!(svc.properties.get("version").map(String::as_str), Some("9.9"));
        assert_eq!(svc.discovered_at, 1234);
    }

    // ------------------------------------------------------------------
    // Deduplication and removal
    // ------------------------------------------------------------------

    #[test]
    fn duplicate_fullname_updates_in_place() {
        let mut services = Vec::new();
        let first = sample_info("alpha", "alpha.local.", "10.0.0.2", 8000, "1");
        let second = sample_info("alpha", "alpha.local.", "10.0.0.3", 8000, "2");

        assert!(insert_or_update_service(
            &mut services,
            to_discovered(&first, 1)
        ));
        assert!(insert_or_update_service(
            &mut services,
            to_discovered(&second, 2)
        ));

        assert_eq!(services.len(), 1, "repeat announcements must not duplicate");
        assert_eq!(services[0].host, "10.0.0.3");
        assert_eq!(services[0].discovered_at, 2);
    }

    #[test]
    fn duplicate_fullname_is_case_insensitive() {
        let mut services = Vec::new();
        let upper = sample_info("Alpha", "alpha.local.", "10.0.0.2", 8000, "1");
        let lower = sample_info("alpha", "alpha.local.", "10.0.0.2", 8000, "1");

        insert_or_update_service(&mut services, to_discovered(&upper, 1));
        insert_or_update_service(&mut services, to_discovered(&lower, 2));

        assert_eq!(services.len(), 1, "DNS names are case-insensitive");
    }

    #[test]
    fn same_endpoint_collapses_to_one_entry() {
        let mut services = Vec::new();
        let a = sample_info("alpha", "alpha.local.", "192.168.1.5", 8000, "1");
        let b = sample_info("beta", "beta.local.", "192.168.1.5", 8000, "1");

        insert_or_update_service(&mut services, to_discovered(&a, 1));
        insert_or_update_service(&mut services, to_discovered(&b, 2));

        assert_eq!(services.len(), 1, "one endpoint must render as one row");
        assert_eq!(services[0].name, "beta._distllm._tcp.local.");
    }

    #[test]
    fn distinct_services_are_all_kept() {
        let mut services = Vec::new();
        for (name, host, port) in [
            ("alpha", "10.0.0.1", 8000u16),
            ("beta", "10.0.0.2", 8000),
            ("gamma", "10.0.0.1", 8001),
        ] {
            let info = sample_info(name, &format!("{}.local.", name), host, port, "1");
            insert_or_update_service(&mut services, to_discovered(&info, 1));
        }
        assert_eq!(services.len(), 3);
    }

    #[test]
    fn removal_is_case_insensitive_and_targeted() {
        let mut services = Vec::new();
        // Distinct endpoints: same host:port would (correctly) collapse into
        // one entry via the endpoint-dedup rule, leaving nothing to remove.
        for (name, host) in [("alpha", "10.0.0.2"), ("beta", "10.0.0.3")] {
            let info = sample_info(name, &format!("{}.local.", name), host, 8000, "1");
            insert_or_update_service(&mut services, to_discovered(&info, 1));
        }

        assert!(remove_service_by_fullname(
            &mut services,
            "ALPHA._distllm._tcp.local."
        ));
        assert_eq!(services.len(), 1);
        assert_eq!(services[0].name, "beta._distllm._tcp.local.");

        assert!(
            !remove_service_by_fullname(&mut services, "missing._distllm._tcp.local."),
            "removing an unknown name is a no-op"
        );
    }

    #[test]
    fn apply_event_handles_resolved_removed_and_ignores_noise() {
        let mut services = Vec::new();

        assert!(!apply_event(
            &mut services,
            ServiceEvent::SearchStarted(SERVICE_TYPE.to_string()),
            1
        ));
        assert!(!apply_event(
            &mut services,
            ServiceEvent::ServiceFound(
                SERVICE_TYPE.to_string(),
                "alpha._distllm._tcp.local.".to_string()
            ),
            1
        ));
        assert!(services.is_empty());

        let info = sample_info("alpha", "alpha.local.", "10.0.0.2", 8000, "1");
        assert!(apply_event(
            &mut services,
            ServiceEvent::ServiceResolved(info),
            2
        ));
        assert_eq!(services.len(), 1);

        assert!(apply_event(
            &mut services,
            ServiceEvent::ServiceRemoved(
                SERVICE_TYPE.to_string(),
                "alpha._distllm._tcp.local.".to_string()
            ),
            3
        ));
        assert!(services.is_empty());
    }

    // ------------------------------------------------------------------
    // Task lifecycle
    // ------------------------------------------------------------------

    #[test]
    fn task_generation_pins_state_transitions() {
        assert!(task_should_continue(3, 3, true));
        assert!(
            !task_should_continue(3, 4, true),
            "stop/restart bumps the generation and retires the old task"
        );
        assert!(
            !task_should_continue(3, 3, false),
            "a cleared receiver ends the task"
        );
        assert!(!task_should_continue(3, 2, true));
    }
}
