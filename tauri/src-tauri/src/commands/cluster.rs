use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::api_client::{api_get_to, fetch_from_api};
use crate::error::AppError;
use crate::process::{ensure_distllm, validate_host, validate_model_name};
use crate::state::AppState;
use crate::tray::update_tray_icon;
use crate::types::{ClusterStatus, PeerInfo};

/// The host a locally created coordinator listens on.
const LOCAL_COORDINATOR_HOST: &str = "127.0.0.1";

/// Default REST API port, matching `distllm cluster start --api-port`.
const DEFAULT_API_PORT: u16 = 8000;

/// How long a freshly spawned coordinator may take to answer `/health`.
const CREATE_READY_TIMEOUT: Duration = Duration::from_secs(10);

/// How long a joined worker may take to appear in `/admin/v1/nodes`.
/// The Python CLI waits up to 60 s for the worker's model before it
/// registers, so this must comfortably exceed that.
const JOIN_READY_TIMEOUT: Duration = Duration::from_secs(120);

const POLL_INTERVAL: Duration = Duration::from_millis(500);

// ── Pure helpers ────────────────────────────────────────────────────────────

/// Render a host for use inside a URL authority.
///
/// IPv6 literals contain colons and MUST be wrapped in square brackets:
/// `format!("{}:{}", "::1", 8000)` yields `::1:8000`, which parses as a
/// malformed URL ("invalid port"). `validate_host` allows `::1`, so every
/// formatting site has to bracket.
fn bracket_host(host: &str) -> String {
    if host.contains(':') && !(host.starts_with('[') && host.ends_with(']')) {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}

/// `host:port` — used for display and for the `--coordinator` argument.
fn host_port(host: &str, port: u16) -> String {
    format!("{}:{}", bracket_host(host), port)
}

/// `http://host:port` with IPv6 literals bracketed.
fn coordinator_addr(host: &str, port: u16) -> String {
    format!("http://{}", host_port(host, port))
}

fn is_loopback(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]")
}

/// Read the coordinator API key with the same precedence the Python client
/// uses (`core/api_key_store.resolve_api_key`): `API_KEY`, then
/// `DISTLLM_API_KEY`, then the key file (`DISTLLM_KEY_FILE` override first,
/// default `.distllm/api_key` under the working directory).
///
/// The desktop used to mint a random UUID instead; the server never receives
/// that value, so every authenticated call was a 401 and `create_cluster`
/// reported `running: false` right after a successful start.
fn resolve_coordinator_key_from(
    env: impl Fn(&str) -> Option<String>,
    working_dir: &Path,
) -> Option<String> {
    for name in ["API_KEY", "DISTLLM_API_KEY"] {
        if let Some(value) = env(name) {
            let key = value.trim();
            if !key.is_empty() {
                return Some(key.to_string());
            }
        }
    }

    let key_file = env("DISTLLM_KEY_FILE")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let path = match key_file {
        Some(path) => std::path::PathBuf::from(path),
        None => working_dir.join(".distllm").join("api_key"),
    };
    let contents = std::fs::read_to_string(path).ok()?;
    let key = contents.trim();
    (!key.is_empty()).then(|| key.to_string())
}

fn resolve_coordinator_key() -> Option<String> {
    resolve_coordinator_key_from(|name| std::env::var(name).ok(), Path::new("."))
}

/// Which role this machine has: the coordinator wins when both children are
/// somehow alive (a local coordinator is the stronger claim).
fn role_for(coordinator_live: bool, worker_live: bool) -> Option<&'static str> {
    match (coordinator_live, worker_live) {
        (true, _) => Some("coordinator"),
        (false, true) => Some("worker"),
        (false, false) => None,
    }
}

/// Seconds since the managed process started; 0 when unknown. Saturating so
/// a clock moved backwards can never underflow.
fn uptime_secs(started: Option<Instant>, now: Instant) -> u64 {
    started
        .map(|t| now.saturating_duration_since(t).as_secs())
        .unwrap_or(0)
}

/// Parse the `nodes` array of an `/admin/v1/nodes` payload into `PeerInfo`s.
fn parse_nodes(payload: &serde_json::Value) -> Vec<PeerInfo> {
    payload
        .get("nodes")
        .and_then(|n| n.as_array())
        .map(|list| {
            list.iter()
                .map(|n| PeerInfo {
                    node_id: n
                        .get("node_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("?")
                        .into(),
                    host: n.get("host").and_then(|v| v.as_str()).unwrap_or("").into(),
                    port: n.get("port").and_then(|v| v.as_u64()).unwrap_or(0) as u16,
                    healthy: n.get("healthy").and_then(|v| v.as_bool()).unwrap_or(false),
                    gpu_name: n
                        .get("gpu_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .into(),
                    // `/admin/v1/nodes` exposes `gpu_memory_util_pct`, not
                    // `gpu_utilization` (same key mismatch the shared fetcher
                    // documents).
                    gpu_utilization: n
                        .get("gpu_memory_util_pct")
                        .or_else(|| n.get("gpu_utilization"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0),
                    layers: format!(
                        "{}-{}",
                        n.get("start_layer").and_then(|v| v.as_u64()).unwrap_or(0),
                        n.get("end_layer").and_then(|v| v.as_u64()).unwrap_or(0)
                    ),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Build a [`ClusterStatus`] from the API outcome plus the locally derived
/// role/node/uptime facts. `api_nodes == None` means the coordinator API did
/// not answer, which is exactly what `running` reports.
fn build_status(
    api_nodes: Option<Vec<PeerInfo>>,
    role: Option<&str>,
    node_id: Option<String>,
    host: &str,
    port: u16,
    uptime_secs: u64,
) -> ClusterStatus {
    ClusterStatus {
        running: api_nodes.is_some(),
        node_id,
        role: role.map(str::to_string),
        coordinator_addr: Some(coordinator_addr(host, port)),
        nodes: api_nodes.unwrap_or_default(),
        uptime_secs,
    }
}

/// Map a `/health` probe result to "is a coordinator there".
///
/// Only a transport failure (`ApiUnreachable`) may mean "no". An answered
/// 401 is an auth problem — the coordinator IS running — and parse failures
/// are real errors, so both must surface instead of collapsing into `false`.
fn map_health_probe(result: Result<serde_json::Value, AppError>) -> Result<bool, AppError> {
    match result {
        Ok(_) => Ok(true),
        Err(AppError::ApiUnreachable) => Ok(false),
        Err(AppError::ApiStatus(401, body)) => {
            let detail = body.trim();
            Err(AppError::AuthFailed(if detail.is_empty() {
                "the coordinator answered HTTP 401 for the API key sent".to_string()
            } else {
                format!("the coordinator answered HTTP 401: {detail}")
            }))
        }
        Err(other) => Err(other),
    }
}

/// Fetch and parse `/admin/v1/nodes` from the coordinator at `host:port`.
fn fetch_nodes(host: &str, port: u16, token: Option<&str>) -> Result<Vec<PeerInfo>, AppError> {
    let payload = api_get_to(&bracket_host(host), port, "/admin/v1/nodes", token)?;
    Ok(parse_nodes(&payload))
}

/// A message for the 401 case that tells the user which credential to fix.
fn auth_failure_detail(body: &str, host: &str, port: u16) -> String {
    let detail = body.trim();
    if detail.is_empty() {
        format!(
            "the coordinator at {} rejected the API key; set DISTLLM_API_KEY/API_KEY or place the coordinator's .distllm/api_key",
            host_port(host, port)
        )
    } else {
        format!(
            "the coordinator at {} rejected the request: {detail}",
            host_port(host, port)
        )
    }
}

// ── Child-process helpers ───────────────────────────────────────────────────

/// `try_wait` on a child slot: `Some(status)` iff the process has exited
/// (the slot is left untouched; the caller decides whether to clear it).
fn exited_status(slot: &Mutex<Option<Child>>) -> Result<Option<std::process::ExitStatus>, AppError> {
    let mut guard = slot.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let Some(child) = guard.as_mut() else {
        return Ok(None);
    };
    match child.try_wait() {
        Ok(Some(status)) => Ok(Some(status)),
        Ok(None) => Ok(None),
        Err(e) => Err(AppError::Internal(format!("failed to check child process: {e}"))),
    }
}

/// Is the child in this slot alive? Clears the slot when it has exited, so a
/// dead process can never keep answering "running".
fn live_child(slot: &Mutex<Option<Child>>) -> Result<bool, AppError> {
    let mut guard = slot.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let Some(child) = guard.as_mut() else {
        return Ok(false);
    };
    match child.try_wait() {
        Ok(Some(_)) => {
            *guard = None;
            Ok(false)
        }
        Ok(None) => Ok(true),
        Err(e) => Err(AppError::Internal(format!("failed to check child process: {e}"))),
    }
}

fn child_is_live(slot: &Mutex<Option<Child>>) -> bool {
    let Ok(mut guard) = slot.lock() else {
        return false;
    };
    match guard.as_mut() {
        Some(child) => matches!(child.try_wait(), Ok(None)),
        None => false,
    }
}

fn kill_child(slot: &Mutex<Option<Child>>) {
    if let Ok(mut guard) = slot.lock() {
        if let Some(child) = guard.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
        *guard = None;
    }
}

/// Reset everything that points at "the coordinator we are attached to".
fn clear_api_state(state: &AppState) {
    if let Ok(mut g) = state.cluster_id.lock() {
        *g = None;
    }
    if let Ok(mut g) = state.api_port.lock() {
        *g = None;
    }
    if let Ok(mut g) = state.auth_token.lock() {
        *g = None;
    }
    if let Ok(mut g) = state.coordinator_host.lock() {
        *g = None;
    }
    if let Ok(mut g) = state.worker_node_id.lock() {
        *g = None;
    }
    if let Ok(mut g) = state.process_started_at.lock() {
        *g = None;
    }
}

/// Tear down a failed coordinator start. A failed start must leave nothing
/// behind that would make a retry answer `ClusterAlreadyRunning`.
fn clear_coordinator_state(state: &AppState) {
    kill_child(&state.coordinator);
    if let Ok(mut g) = state.cluster_id.lock() {
        *g = None;
    }
    // A worker for a *different* cluster can still be running; keep its
    // recorded coordinates in that case.
    if !child_is_live(&state.worker) {
        clear_api_state(state);
    }
}

/// Tear down a failed worker join.
fn clear_worker_state(state: &AppState) {
    kill_child(&state.worker);
    if let Ok(mut g) = state.worker_node_id.lock() {
        *g = None;
    }
    if !child_is_live(&state.coordinator) {
        clear_api_state(state);
    }
}

// ── Commands ────────────────────────────────────────────────────────────────

/// Create a new cluster. Async because it spawns a process and polls for
/// readiness.
#[tauri::command]
pub async fn create_cluster(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    port: Option<u16>,
    model: Option<String>,
) -> Result<ClusterStatus, AppError> {
    let port = port.unwrap_or(DEFAULT_API_PORT);
    {
        // Scoped so the MutexGuard is released before the `.await` below.
        let mut coord = state
            .coordinator
            .lock()
            .map_err(|e| AppError::Internal(e.to_string()))?;

        if let Some(child) = coord.as_mut() {
            match child.try_wait() {
                // A previously spawned process that already exited must not
                // block a retry forever.
                Ok(Some(status)) => {
                    eprintln!("[cluster] Discarding exited coordinator process ({status})");
                    *coord = None;
                }
                Ok(None) => return Err(AppError::ClusterAlreadyRunning),
                Err(e) => {
                    return Err(AppError::Internal(format!(
                        "failed to check coordinator process: {e}"
                    )))
                }
            }
        }

        let python = ensure_distllm()?;

        let mut args = vec![
            "-m".into(),
            "distllm.cli.main".into(),
            "cluster".into(),
            "start".into(),
            // `port` is the REST API port everywhere else in this shell
            // (models, plugins, status all query `api_port`), so bind the
            // server's REST listener exactly there. The gRPC worker port
            // keeps the CLI's own default.
            "--api-port".into(),
            port.to_string(),
        ];
        if let Some(ref m) = model {
            validate_model_name(m)?;
            args.extend(["--model".into(), m.clone()]);
        }

        let child = Command::new(python)
            .args(&args)
            // Stdio::null(): a piped stdout/stderr with no reader blocks the
            // child as soon as the pipe buffer fills (the server is chatty).
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| AppError::SpawnFailed(format!("coordinator: {e}")))?;
        *coord = Some(child);
    }

    let cid = format!("cluster-{}", &uuid::Uuid::new_v4().to_string()[..8]);
    *state
        .cluster_id
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? = Some(cid);
    *state
        .api_port
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? = Some(port);
    *state
        .coordinator_host
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? =
        Some(LOCAL_COORDINATOR_HOST.to_string());
    // A tray-menu "leave" only clears the legacy fields; make sure a stale
    // worker-node id from an earlier cluster never leaks into this one.
    *state
        .worker_node_id
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? = None;
    let started = Instant::now();
    *state
        .process_started_at
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? = Some(started);

    // Async poll for readiness instead of blocking the main thread. The API
    // key the server minted into `.distllm/api_key` is as much a readiness
    // signal as `/health`: both must be available before status is claimed.
    let deadline = Instant::now() + CREATE_READY_TIMEOUT;
    let mut api_ready = false;
    let mut key: Option<String> = None;
    while Instant::now() < deadline {
        tokio::time::sleep(POLL_INTERVAL).await;

        // A process that already exited can never become ready.
        if let Some(status) = exited_status(&state.coordinator)? {
            clear_coordinator_state(&state);
            return Err(AppError::SpawnFailed(format!(
                "coordinator exited during startup ({status}); check that \
                 `distllm cluster start` works from a terminal"
            )));
        }

        if key.is_none() {
            key = resolve_coordinator_key();
        }
        if !api_ready {
            api_ready = api_get_to(LOCAL_COORDINATOR_HOST, port, "/health", None).is_ok();
        }
        if api_ready && key.is_some() {
            break;
        }
    }

    if !api_ready {
        clear_coordinator_state(&state);
        return Err(AppError::SpawnFailed(format!(
            "coordinator did not answer /health on port {port} within {}s",
            CREATE_READY_TIMEOUT.as_secs()
        )));
    }

    let Some(key) = key else {
        // Do not fall back to a fabricated token: report the missing
        // credential honestly instead of pretending the cluster is running.
        clear_coordinator_state(&state);
        return Err(AppError::AuthFailed(format!(
            "the coordinator on port {port} is up but no API key was found; \
             set DISTLLM_API_KEY/API_KEY or write the key to .distllm/api_key"
        )));
    };

    *state
        .auth_token
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? = Some(key.clone());

    // Verify the key against the authenticated admin endpoint and build the
    // status from that same answer. A 401 here is an auth error, not
    // "unreachable".
    match fetch_nodes(LOCAL_COORDINATOR_HOST, port, Some(&key)) {
        Ok(nodes) => {
            update_tray_icon(&app, true);
            Ok(build_status(
                Some(nodes),
                role_for(true, false),
                None,
                LOCAL_COORDINATOR_HOST,
                port,
                uptime_secs(Some(started), Instant::now()),
            ))
        }
        Err(AppError::ApiStatus(401, body)) => {
            clear_coordinator_state(&state);
            Err(AppError::AuthFailed(auth_failure_detail(
                &body,
                LOCAL_COORDINATOR_HOST,
                port,
            )))
        }
        Err(e) => {
            clear_coordinator_state(&state);
            Err(e)
        }
    }
}

/// Join an existing cluster. Async because it spawns a process and verifies
/// that the worker actually registered before claiming success.
#[tauri::command]
pub async fn join_cluster(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    host: String,
    port: u16,
) -> Result<ClusterStatus, AppError> {
    validate_host(&host)?;

    let node_id = format!("node_{}", &uuid::Uuid::new_v4().to_string()[..8]);
    let started = Instant::now();
    let coordinator_arg = host_port(&host, port);
    {
        let mut worker = state
            .worker
            .lock()
            .map_err(|e| AppError::Internal(e.to_string()))?;
        if let Some(child) = worker.as_mut() {
            match child.try_wait() {
                Ok(Some(status)) => {
                    eprintln!("[cluster] Discarding exited worker process ({status})");
                    *worker = None;
                }
                Ok(None) => return Err(AppError::AlreadyConnected),
                Err(e) => {
                    return Err(AppError::Internal(format!(
                        "failed to check worker process: {e}"
                    )))
                }
            }
        }

        let python = ensure_distllm()?;

        let child = Command::new(python)
            .args([
                "-m",
                "distllm.cli.main",
                "cluster",
                "join",
                // `--coordinator` carries an explicit host: `--discover`
                // would let an mDNS hit silently override it (and do nothing
                // at all when discovery finds nothing), both of which make
                // the join unverifiable.
                "--coordinator",
                &coordinator_arg,
                // Pin the node id so the join can be verified: without it the
                // CLI generates an id we could not look for.
                "--node-id",
                &node_id,
            ])
            // The Python CLI registers with the coordinator's REST API;
            // point it at the same port this command records as `api_port`.
            .env("DISTLLM_API_PORT", port.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| AppError::SpawnFailed(format!("worker: {e}")))?;
        *worker = Some(child);
    }

    *state
        .api_port
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? = Some(port);
    *state
        .coordinator_host
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? = Some(host.clone());
    *state
        .worker_node_id
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))? = Some(node_id.clone());
    {
        // Preserve a local coordinator's start time if one is already up.
        let mut start_guard = state
            .process_started_at
            .lock()
            .map_err(|e| AppError::Internal(e.to_string()))?;
        if start_guard.is_none() {
            *start_guard = Some(started);
        }
    }

    let token = resolve_coordinator_key();
    if let Some(ref t) = token {
        *state
            .auth_token
            .lock()
            .map_err(|e| AppError::Internal(e.to_string()))? = Some(t.clone());
    }

    // Spawning a process only proves a process exists. Verify the worker
    // actually registered: poll `/admin/v1/nodes` until its node id appears.
    let deadline = Instant::now() + JOIN_READY_TIMEOUT;
    let mut last_err: Option<AppError> = None;
    while Instant::now() < deadline {
        tokio::time::sleep(POLL_INTERVAL).await;

        if let Some(status) = exited_status(&state.worker)? {
            clear_worker_state(&state);
            return Err(AppError::SpawnFailed(format!(
                "worker exited before registering with the coordinator at {} ({status})",
                coordinator_addr(&host, port)
            )));
        }

        match fetch_nodes(&host, port, token.as_deref()) {
            Ok(nodes) => {
                if nodes.iter().any(|n| n.node_id == node_id) {
                    update_tray_icon(&app, true);
                    let coord_live = child_is_live(&state.coordinator);
                    let started_at = *state
                        .process_started_at
                        .lock()
                        .map_err(|e| AppError::Internal(e.to_string()))?;
                    return Ok(build_status(
                        Some(nodes),
                        role_for(coord_live, true),
                        Some(node_id),
                        &host,
                        port,
                        uptime_secs(started_at, Instant::now()),
                    ));
                }
            }
            Err(AppError::ApiStatus(401, body)) => {
                clear_worker_state(&state);
                return Err(AppError::AuthFailed(auth_failure_detail(&body, &host, port)));
            }
            Err(e) => last_err = Some(e),
        }
    }

    clear_worker_state(&state);
    Err(match last_err {
        // Transport trouble for the whole window: the coordinator was never
        // reachable, so this is a plain honest failure.
        Some(AppError::ApiUnreachable) | None => AppError::SpawnFailed(format!(
            "worker started but never appeared in the coordinator's node list at {} within {}s",
            coordinator_addr(&host, port),
            JOIN_READY_TIMEOUT.as_secs()
        )),
        // Any other answered-but-unusable result is preserved as-is.
        Some(other) => other,
    })
}

#[tauri::command]
pub fn leave_cluster(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<(), AppError> {
    kill_child(&state.coordinator);
    kill_child(&state.worker);
    clear_api_state(&state);

    update_tray_icon(&app, false);
    Ok(())
}

#[tauri::command]
pub fn get_cluster_status(state: tauri::State<'_, AppState>) -> Result<ClusterStatus, AppError> {
    // Liveness, not mere presence: an exited child left in the slot must not
    // report the cluster as running (the health monitor may not have fired
    // between the exit and this call).
    let coord_running = live_child(&state.coordinator)?;
    let worker_running = live_child(&state.worker)?;

    if !coord_running && !worker_running {
        return Ok(ClusterStatus {
            running: false,
            node_id: None,
            role: None,
            coordinator_addr: None,
            nodes: vec![],
            uptime_secs: 0,
        });
    }

    let port = *state
        .api_port
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?;
    let host = state
        .coordinator_host
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?
        .clone()
        .unwrap_or_else(|| LOCAL_COORDINATOR_HOST.to_string());
    let token = state
        .auth_token
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?
        .clone();
    let node_id = state
        .worker_node_id
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?
        .clone();
    let started = *state
        .process_started_at
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?;
    let role = role_for(coord_running, worker_running);
    let uptime = uptime_secs(started, Instant::now());

    let Some(port) = port else {
        return Ok(ClusterStatus {
            running: true,
            node_id,
            role: role.map(str::to_string),
            coordinator_addr: None,
            nodes: vec![],
            uptime_secs: uptime,
        });
    };

    // Query the coordinator the app is actually attached to. A joined
    // worker's coordinator is remote; hard-coding 127.0.0.1 made every
    // joined worker report running=false.
    let (api_ok, nodes) = if is_loopback(&host) {
        // Local coordinator: reuse the shared fetcher (it targets 127.0.0.1
        // and already parses the node list).
        let status = fetch_from_api(port, token.as_deref());
        (status.running, status.nodes)
    } else {
        match fetch_nodes(&host, port, token.as_deref()) {
            Ok(nodes) => (true, nodes),
            Err(_) => (false, vec![]),
        }
    };

    Ok(ClusterStatus {
        running: api_ok,
        node_id,
        role: role.map(str::to_string),
        coordinator_addr: Some(coordinator_addr(&host, port)),
        nodes,
        uptime_secs: uptime,
    })
}

/// Check if a coordinator is running on the given host:port.
#[tauri::command]
pub async fn check_coordinator(host: String, port: u16) -> Result<bool, AppError> {
    validate_host(&host)?;
    let token = resolve_coordinator_key();
    map_health_probe(api_get_to(
        &bracket_host(&host),
        port,
        "/health",
        token.as_deref(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    /// Create an isolated directory holding `.distllm/api_key`.
    fn temp_dir_with_key(tag: &str, contents: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "distllm-cluster-test-{}-{}",
            tag,
            std::process::id()
        ));
        std::fs::create_dir_all(dir.join(".distllm")).unwrap();
        std::fs::write(dir.join(".distllm").join("api_key"), contents).unwrap();
        dir
    }

    // ── Host / URL formatting (defect 6) ────────────────────────────────

    #[test]
    fn ipv4_and_hostnames_pass_through_unchanged() {
        assert_eq!(bracket_host("127.0.0.1"), "127.0.0.1");
        assert_eq!(bracket_host("gpu-box.local"), "gpu-box.local");
        assert_eq!(host_port("127.0.0.1", 8000), "127.0.0.1:8000");
        assert_eq!(
            coordinator_addr("127.0.0.1", 8000),
            "http://127.0.0.1:8000"
        );
        assert!(is_loopback("127.0.0.1"));
        assert!(is_loopback("localhost"));
    }

    #[test]
    fn ipv6_literals_are_bracketed() {
        // `validate_host` accepts "::1", so the formatter must not produce
        // the malformed "::1:8000".
        assert_eq!(bracket_host("::1"), "[::1]");
        assert_eq!(host_port("::1", 8000), "[::1]:8000");
        assert_eq!(coordinator_addr("::1", 8000), "http://[::1]:8000");
        assert_eq!(coordinator_addr("fe80::1", 50050), "http://[fe80::1]:50050");
        assert!(is_loopback("::1"));
    }

    #[test]
    fn already_bracketed_hosts_are_not_double_bracketed() {
        assert_eq!(bracket_host("[::1]"), "[::1]");
        assert_eq!(host_port("[::1]", 8000), "[::1]:8000");
    }

    // ── Key resolution (defect 1) ───────────────────────────────────────

    #[test]
    fn key_file_is_used_when_no_env_is_set() {
        let dir = temp_dir_with_key("file", "  file-key-abc  \n\n");
        let key = resolve_coordinator_key_from(no_env, &dir);
        assert_eq!(key.as_deref(), Some("file-key-abc"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn api_key_env_wins_over_file() {
        let dir = temp_dir_with_key("env-first", "file-key\n");
        let env = |name: &str| match name {
            "API_KEY" => Some(" env-key \n".to_string()),
            "DISTLLM_API_KEY" => Some("distllm-env-key".to_string()),
            _ => None,
        };
        let key = resolve_coordinator_key_from(env, &dir);
        assert_eq!(key.as_deref(), Some("env-key"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn distllm_api_key_used_when_api_key_absent() {
        let dir = temp_dir_with_key("env-second", "file-key\n");
        let env = |name: &str| match name {
            "DISTLLM_API_KEY" => Some("distllm-env-key".to_string()),
            _ => None,
        };
        let key = resolve_coordinator_key_from(env, &dir);
        assert_eq!(key.as_deref(), Some("distllm-env-key"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn distllm_key_file_env_overrides_the_default_path() {
        let dir = temp_dir_with_key("explicit-path", "ignored\n");
        let explicit = dir.join("custom-key");
        std::fs::write(&explicit, "custom\n").unwrap();
        let explicit_str = explicit.to_string_lossy().to_string();
        let env = move |name: &str| match name {
            "DISTLLM_KEY_FILE" => Some(explicit_str.clone()),
            _ => None,
        };
        let key = resolve_coordinator_key_from(env, Path::new("/nonexistent"));
        assert_eq!(key.as_deref(), Some("custom"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn blank_file_and_no_env_resolve_to_none() {
        let dir = temp_dir_with_key("blank", "   \n");
        // A blank API_KEY env var must not shadow the file either.
        let env = |name: &str| match name {
            "API_KEY" => Some("   ".to_string()),
            _ => None,
        };
        assert_eq!(resolve_coordinator_key_from(env, &dir), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    // ── Role + uptime derivation (defect 7) ─────────────────────────────

    #[test]
    fn role_derives_from_which_child_is_live() {
        assert_eq!(role_for(true, false), Some("coordinator"));
        assert_eq!(role_for(false, true), Some("worker"));
        // A local coordinator outranks a worker on the same machine.
        assert_eq!(role_for(true, true), Some("coordinator"));
        assert_eq!(role_for(false, false), None);
    }

    #[test]
    fn uptime_comes_from_the_start_instant() {
        let now = Instant::now();
        let started = now - Duration::from_secs(90);
        assert_eq!(uptime_secs(Some(started), now), 90);
        assert_eq!(uptime_secs(None, now), 0);
        // A clock that moved backwards clamps to zero instead of underflowing.
        assert_eq!(uptime_secs(Some(now + Duration::from_secs(5)), now), 0);
    }

    #[test]
    fn build_status_carries_role_node_and_uptime() {
        let peers = parse_nodes(&serde_json::json!({
            "nodes": [{"node_id": "node_ab12cd34", "host": "10.0.0.2", "port": 50051}]
        }));
        let status = build_status(
            Some(peers),
            Some("worker"),
            Some("node_ab12cd34".into()),
            "10.0.0.1",
            8000,
            42,
        );
        assert!(status.running);
        assert_eq!(status.role.as_deref(), Some("worker"));
        assert_eq!(status.node_id.as_deref(), Some("node_ab12cd34"));
        assert_eq!(status.coordinator_addr.as_deref(), Some("http://10.0.0.1:8000"));
        assert_eq!(status.uptime_secs, 42);
        assert_eq!(status.nodes.len(), 1);
    }

    #[test]
    fn build_status_without_api_answer_is_not_running() {
        let status = build_status(None, Some("coordinator"), None, "127.0.0.1", 8000, 7);
        assert!(!status.running);
        assert!(status.nodes.is_empty());
        assert_eq!(status.uptime_secs, 7, "uptime is a local fact, kept");
    }

    // ── Node parsing ────────────────────────────────────────────────────

    #[test]
    fn parse_nodes_reads_the_admin_payload() {
        let payload = serde_json::json!({
            "nodes": [
                {
                    "node_id": "node_a",
                    "host": "10.0.0.5",
                    "port": 50051,
                    "healthy": true,
                    "gpu_name": "RTX 4090",
                    "gpu_memory_util_pct": 42.5,
                    "start_layer": 0,
                    "end_layer": 15
                },
                {
                    "node_id": "node_b",
                    "gpu_utilization": 7.0
                }
            ]
        });
        let nodes = parse_nodes(&payload);
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].node_id, "node_a");
        assert_eq!(nodes[0].port, 50051);
        assert!(nodes[0].healthy);
        assert_eq!(nodes[0].gpu_utilization, 42.5);
        assert_eq!(nodes[0].layers, "0-15");
        // Fallback key and defaults for absent fields.
        assert_eq!(nodes[1].gpu_utilization, 7.0);
        assert_eq!(nodes[1].host, "");
        assert!(!nodes[1].healthy);
    }

    #[test]
    fn parse_nodes_tolerates_missing_or_malformed_payloads() {
        assert!(parse_nodes(&serde_json::json!({})).is_empty());
        assert!(parse_nodes(&serde_json::json!({"nodes": "nope"})).is_empty());
        assert!(parse_nodes(&serde_json::json!(null)).is_empty());
    }

    // ── check_coordinator error mapping (defect 8) ──────────────────────

    #[test]
    fn unreachable_probe_means_not_running() {
        let mapped = map_health_probe(Err(AppError::ApiUnreachable));
        assert!(matches!(mapped, Ok(false)), "got {mapped:?}");
    }

    #[test]
    fn answered_probe_means_running() {
        let mapped = map_health_probe(Ok(serde_json::json!({"status": "ok"})));
        assert!(matches!(mapped, Ok(true)), "got {mapped:?}");
    }

    #[test]
    fn auth_failure_surfaces_distinctly() {
        let mapped = map_health_probe(Err(AppError::ApiStatus(
            401,
            r#"{"detail":"invalid api key"}"#.into(),
        )));
        match mapped {
            Err(AppError::AuthFailed(msg)) => {
                assert!(msg.contains("invalid api key"), "got: {msg}");
                assert!(
                    !msg.contains("Could not reach"),
                    "a 401 is not unreachability: {msg}"
                );
            }
            other => panic!("expected AuthFailed, got {other:?}"),
        }
    }

    #[test]
    fn other_probe_errors_propagate_unchanged() {
        assert!(matches!(
            map_health_probe(Err(AppError::ApiStatus(500, "boom".into()))),
            Err(AppError::ApiStatus(500, _))
        ));
        assert!(matches!(
            map_health_probe(Err(AppError::ApiInvalidResponse)),
            Err(AppError::ApiInvalidResponse)
        ));
    }

    #[test]
    fn auth_failure_detail_names_the_address() {
        let msg = auth_failure_detail("", "::1", 8000);
        assert!(msg.contains("[::1]:8000"), "got: {msg}");
        assert!(msg.contains("DISTLLM_API_KEY"), "got: {msg}");
        let echoed = auth_failure_detail("bad key", "10.0.0.1", 8000);
        assert!(echoed.contains("bad key"), "got: {echoed}");
    }
}
