use std::collections::HashSet;
use std::process::Child;
use std::sync::Mutex;

pub struct AppState {
    pub coordinator: Mutex<Option<Child>>,
    pub worker: Mutex<Option<Child>>,
    pub cluster_id: Mutex<Option<String>>,
    pub api_port: Mutex<Option<u16>>,
    /// Host of the coordinator this app is attached to: `127.0.0.1` after
    /// `create_cluster`, the remote host after `join_cluster`. Recorded so
    /// status queries target the coordinator that actually exists — a joined
    /// worker's coordinator is remote, not on 127.0.0.1.
    pub coordinator_host: Mutex<Option<String>>,
    /// Node id of the joined worker. Generated before `cluster join` is
    /// spawned so the join can be verified against `/admin/v1/nodes`, and kept
    /// so later status calls can report which node this machine is.
    pub worker_node_id: Mutex<Option<String>>,
    /// When the managed coordinator/worker process was started; drives
    /// `ClusterStatus::uptime_secs`.
    pub process_started_at: Mutex<Option<std::time::Instant>>,
    pub auth_token: Mutex<Option<String>>,
    pub active_downloads: Mutex<HashSet<String>>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            coordinator: Mutex::new(None),
            worker: Mutex::new(None),
            cluster_id: Mutex::new(None),
            api_port: Mutex::new(None),
            coordinator_host: Mutex::new(None),
            worker_node_id: Mutex::new(None),
            process_started_at: Mutex::new(None),
            auth_token: Mutex::new(None),
            active_downloads: Mutex::new(HashSet::new()),
        }
    }
}

// Kill child processes on drop to prevent zombies
impl Drop for AppState {
    fn drop(&mut self) {
        for child_opt in [&mut self.coordinator, &mut self.worker] {
            if let Ok(mut guard) = child_opt.lock() {
                if let Some(ref mut c) = *guard {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
    }
}
