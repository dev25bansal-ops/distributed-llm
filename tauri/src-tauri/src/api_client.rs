use std::sync::OnceLock;
use std::time::Duration;

use crate::error::AppError;
use crate::types::{ClusterStatus, PeerInfo};

/// Shared HTTP agent with connection pooling — initialized once.
static AGENT: OnceLock<ureq::Agent> = OnceLock::new();

fn get_agent() -> &'static ureq::Agent {
    AGENT.get_or_init(|| {
        ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(3))
            .max_idle_connections(2)
            .max_idle_connections_per_host(2)
            .build()
    })
}

/// Classify a ureq failure into the right [`AppError`].
///
/// A non-2xx response means the coordinator *answered*. Flattening it into
/// `ApiUnreachable` told the user "Could not reach the coordinator. Is it
/// running?" for a 401 (bad key), a 409 (model not loaded) or a 503 (no
/// coordinator) — all while the coordinator was running fine (verified live:
/// `GET /v1/models` returns 401 for a missing/invalid key and 200 for the real
/// one). Keep the status and body so callers can surface the server's own
/// message; only transport failures stay `ApiUnreachable`.
fn classify_api_error(error: ureq::Error, url: &str) -> AppError {
    match error {
        ureq::Error::Status(code, response) => {
            let body = response.into_string().unwrap_or_default();
            eprintln!("[api] HTTP {} for {}: {}", code, url, body);
            AppError::ApiStatus(code, body)
        }
        other => {
            eprintln!("[api] Request failed for {}: {}", url, other);
            AppError::ApiUnreachable
        }
    }
}

/// Make a GET request to the coordinator API using pooled connections.
pub fn api_get(port: u16, path: &str, token: Option<&str>) -> Result<serde_json::Value, AppError> {
    api_get_to("127.0.0.1", port, path, token)
}

/// Make a POST request to the coordinator API using pooled connections.
pub fn api_post(
    port: u16,
    path: &str,
    token: Option<&str>,
    body: &serde_json::Value,
) -> Result<serde_json::Value, AppError> {
    let url = format!("http://127.0.0.1:{}{}", port, path);
    let mut req = get_agent().post(&url);
    if let Some(t) = token {
        req = req.set("Authorization", &format!("Bearer {}", t));
    }
    let resp = req.send_json(body.clone()).map_err(|e| {
        eprintln!("[api_post] Request failed for {}: {}", url, e);
        AppError::ApiUnreachable
    })?;
    let text = resp.into_string().map_err(|_| AppError::ApiInvalidResponse)?;
    serde_json::from_str(&text).map_err(|_| AppError::ApiInvalidResponse)
}

/// Make a POST request to a specific host:port with no body (for actions
/// like `/v1/plugins/{name}/enable`).
pub fn api_post_empty(port: u16, path: &str, token: Option<&str>) -> Result<serde_json::Value, AppError> {
    let url = format!("http://127.0.0.1:{}{}", port, path);
    let mut req = get_agent().post(&url);
    if let Some(t) = token {
        req = req.set("Authorization", &format!("Bearer {}", t));
    }
    let resp = req.call().map_err(|e| {
        eprintln!("[api_post] Request failed for {}: {}", url, e);
        AppError::ApiUnreachable
    })?;
    let text = resp.into_string().map_err(|_| AppError::ApiInvalidResponse)?;
    serde_json::from_str(&text).map_err(|_| AppError::ApiInvalidResponse)
}

/// Make a DELETE request to a specific host:port with no body (for actions
/// like `/v1/router/rules/{name}`).
pub fn api_delete(port: u16, path: &str, token: Option<&str>) -> Result<serde_json::Value, AppError> {
    let url = format!("http://127.0.0.1:{}{}", port, path);
    let mut req = get_agent().delete(&url);
    if let Some(t) = token {
        req = req.set("Authorization", &format!("Bearer {}", t));
    }
    let resp = req.call().map_err(|e| {
        eprintln!("[api_delete] Request failed for {}: {}", url, e);
        AppError::ApiUnreachable
    })?;
    let text = resp.into_string().map_err(|_| AppError::ApiInvalidResponse)?;
    serde_json::from_str(&text).map_err(|_| AppError::ApiInvalidResponse)
}

/// Make a GET request to a specific host using pooled connections.
pub fn api_get_to(
    host: &str,
    port: u16,
    path: &str,
    token: Option<&str>,
) -> Result<serde_json::Value, AppError> {
    let url = format!("http://{}:{}{}", host, port, path);
    let mut req = get_agent().get(&url);
    if let Some(t) = token {
        req = req.set("Authorization", &format!("Bearer {}", t));
    }
    let resp = req
        .call()
        .map_err(|e| classify_api_error(e, &url))?;
    let body = resp.into_string().map_err(|e| {
        eprintln!("[api_get] Read error for {}: {}", url, e);
        AppError::ApiInvalidResponse
    })?;
    serde_json::from_str(&body).map_err(|e| {
        eprintln!("[api_get] Parse error for {}: {}", url, e);
        AppError::ApiInvalidResponse
    })
}

/// POST a JSON body to a specific host with an explicit per-request timeout,
/// overriding the shared agent's 3-second default.
///
/// Model loads are synchronous on the server (`POST /api/models/load` blocks
/// until the coordinator finishes fetching/initialising the model, which takes
/// far longer than 3 s for a real checkpoint). A 3-second cap made every such
/// call fail with "Could not reach the coordinator" while the server was still
/// happily loading the model.
pub fn api_post_with_timeout(
    host: &str,
    port: u16,
    path: &str,
    token: Option<&str>,
    body: &serde_json::Value,
    timeout: Duration,
) -> Result<serde_json::Value, AppError> {
    let url = format!("http://{}:{}{}", host, port, path);
    let mut req = get_agent().post(&url).timeout(timeout);
    if let Some(t) = token {
        req = req.set("Authorization", &format!("Bearer {}", t));
    }
    let resp = req
        .send_json(body.clone())
        .map_err(|e| classify_api_error(e, &url))?;
    let text = resp.into_string().map_err(|_| AppError::ApiInvalidResponse)?;
    serde_json::from_str(&text).map_err(|_| AppError::ApiInvalidResponse)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The HTTP layer must not answer "unreachable" when the coordinator did
    /// answer. Before this, every non-2xx became AppError::ApiUnreachable.
    #[test]
    fn status_error_keeps_code_and_body() {
        let response =
            ureq::Response::new(401, "Unauthorized", r#"{"error":{"message":"bad key"}}"#)
                .expect("synthetic response");
        let err = classify_api_error(ureq::Error::Status(401, response), "http://127.0.0.1:8000/v1/models");
        match err {
            AppError::ApiStatus(code, body) => {
                assert_eq!(code, 401);
                assert!(body.contains("bad key"), "body was: {body}");
            }
            other => panic!("expected ApiStatus, got {other:?}"),
        }
    }

    /// A genuine transport failure (connection refused / timeout / DNS) is the
    /// only case that may claim the coordinator is unreachable.
    #[test]
    fn transport_error_maps_to_unreachable() {
        let transport: ureq::Error =
            std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "refused").into();
        let err = classify_api_error(transport, "http://127.0.0.1:8000/v1/models");
        assert!(matches!(err, AppError::ApiUnreachable), "got {err:?}");
    }

    #[test]
    fn status_error_message_is_not_the_unreachable_text() {
        let response = ureq::Response::new(503, "Service Unavailable", "{}").expect("synthetic");
        let err = classify_api_error(ureq::Error::Status(503, response), "http://x/");
        let text = err.to_string();
        assert!(text.contains("503"), "message must name the status: {text}");
        assert!(
            !text.contains("Could not reach"),
            "a 5xx that the server answered must not claim unreachability: {text}"
        );
    }
}

/// Fetch cluster status from the coordinator API.
pub fn fetch_from_api(port: u16, token: Option<&str>) -> ClusterStatus {
    let mut nodes = vec![];
    let api_ok = if let Ok(val) = api_get(port, "/admin/v1/nodes", token) {
        if let Some(list) = val.get("nodes").and_then(|n| n.as_array()) {
            for n in list {
                nodes.push(PeerInfo {
                    node_id: n
                        .get("node_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("?")
                        .into(),
                    host: n
                        .get("host")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .into(),
                    port: n.get("port").and_then(|v| v.as_u64()).unwrap_or(0) as u16,
                    healthy: n.get("healthy").and_then(|v| v.as_bool()).unwrap_or(false),
                    gpu_name: n
                        .get("gpu_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .into(),
                    // /admin/v1/nodes exposes `gpu_memory_util_pct`, not
                    // `gpu_utilization`. Reading the wrong key yielded Some(0.0)
                    // for every node, so live GPU load always rendered as 0%.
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
                });
            }
        }
        true
    } else {
        false
    };

    ClusterStatus {
        running: api_ok,
        node_id: None,
        role: if api_ok {
            Some("coordinator".into())
        } else {
            None
        },
        coordinator_addr: Some(format!("http://127.0.0.1:{}", port)),
        nodes,
        uptime_secs: 0,
    }
}
