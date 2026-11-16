use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::state::AppState;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebDashboardConfig {
    pub enabled: bool,
    pub port: u16,
    pub auth_required: bool,
    pub auth_token: String,
    pub cors_origins: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebDashboardStatus {
    pub running: bool,
    pub url: String,
    pub connections: u64,
}

/// The coordinator has no `/admin/v1/web-dashboard/*` routes — every path
/// under that prefix returns 404 on the live server — so the separate web
/// dashboard server cannot be started or configured from the desktop shell.
/// (The coordinator does serve its own dashboard page at `/dashboard` on its
/// API port; that is a different feature and is not what start/stop control.)
const NOT_IMPLEMENTED: &str =
    "The coordinator does not implement /admin/v1/web-dashboard, so the web dashboard \
     server cannot be started or configured. Use the coordinator's built-in /dashboard \
     page instead.";

fn unsupported_error() -> AppError {
    AppError::Internal(NOT_IMPLEMENTED.to_string())
}

/// Validate a dashboard config before it would be applied anywhere.
///
/// The IPC layer already rejects ports above 65535 (the field is a `u16`),
/// so only 0 — a listen port that means "pick any free port" and cannot be
/// advertised as a stable URL — is rejected here. An enabled-but-blank auth
/// token would silently disable the dashboard's authentication, so it is
/// refused, and CORS entries must be bare origins.
fn validate_web_dashboard_config(config: &WebDashboardConfig) -> Result<(), AppError> {
    if config.port == 0 {
        return Err(AppError::Internal(
            "Web dashboard port must be between 1 and 65535".into(),
        ));
    }
    if config.auth_required && config.auth_token.trim().is_empty() {
        return Err(AppError::Internal(
            "Web dashboard requires an auth token when authentication is enabled".into(),
        ));
    }
    for origin in &config.cors_origins {
        if !is_valid_cors_origin(origin) {
            return Err(AppError::InvalidUrl(origin.clone()));
        }
    }
    Ok(())
}

/// A CORS entry is either `*`, the literal `null`, or a bare
/// `http(s)://host[:port]` origin — no path, query, fragment or whitespace.
fn is_valid_cors_origin(origin: &str) -> bool {
    if origin == "*" || origin == "null" {
        return true;
    }
    let rest = match origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    {
        Some(r) => r,
        None => return false,
    };
    if rest.is_empty() || rest.chars().any(|c| c.is_whitespace()) {
        return false;
    }
    if rest.contains(['/', '?', '#']) {
        return false;
    }
    // Split host and optional port; bracketed IPv6 literals ([::1]:8080) are
    // the only form that may contain a colon inside the host.
    let (host, port) = if let Some(after) = rest.strip_prefix('[') {
        match after.split_once(']') {
            Some((h, tail)) if !h.is_empty() => {
                if tail.is_empty() {
                    (h, None)
                } else if let Some(p) = tail.strip_prefix(':') {
                    (h, Some(p))
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    } else if let Some((h, p)) = rest.rsplit_once(':') {
        if h.contains(':') {
            return false; // bare (unbracketed) IPv6 is not a valid origin
        }
        (h, Some(p))
    } else {
        (rest, None)
    };
    if host.is_empty() {
        return false;
    }
    if let Some(p) = port {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) || p.parse::<u16>().is_err() {
            return false;
        }
    }
    true
}

/// Get web dashboard configuration from coordinator.
#[tauri::command]
pub fn get_web_dashboard_config(
    state: tauri::State<'_, AppState>,
) -> Result<WebDashboardConfig, AppError> {
    let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let token = state.auth_token.lock().map_err(|e| AppError::Internal(e.to_string()))?;

    if let Some(p) = port {
        if let Ok(val) = crate::api_client::api_get(p, "/admin/v1/web-dashboard/config", token.as_deref()) {
            if let Some(cfg) = val.get("config") {
                return serde_json::from_value(cfg.clone()).map_err(|_| AppError::ApiInvalidResponse);
            }
        }
    }

    Ok(WebDashboardConfig {
        enabled: false,
        port: 8080,
        auth_required: true,
        auth_token: String::new(),
        cors_origins: vec!["*".into()],
    })
}

/// Update web dashboard configuration.
///
/// The previous implementation issued a GET to the (nonexistent)
/// `/admin/v1/web-dashboard/config` route, ignored the result and returned
/// `Ok(())` — a fake success that silently discarded the user's config. The
/// backend has no such route, so the parameter is now validated and the
/// command reports that the feature is unavailable instead of pretending to
/// save.
#[tauri::command]
pub async fn set_web_dashboard_config(
    _state: tauri::State<'_, AppState>,
    config: WebDashboardConfig,
) -> Result<(), AppError> {
    validate_web_dashboard_config(&config)?;
    Err(unsupported_error())
}

/// Get web dashboard runtime status.
#[tauri::command]
pub fn get_web_dashboard_status(
    state: tauri::State<'_, AppState>,
) -> Result<WebDashboardStatus, AppError> {
    let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let token = state.auth_token.lock().map_err(|e| AppError::Internal(e.to_string()))?;

    if let Some(p) = port {
        if let Ok(val) = crate::api_client::api_get(p, "/admin/v1/web-dashboard/status", token.as_deref()) {
            if let Some(st) = val.get("status") {
                return serde_json::from_value(st.clone()).map_err(|_| AppError::ApiInvalidResponse);
            }
        }
    }

    Ok(WebDashboardStatus {
        running: false,
        url: String::new(),
        connections: 0,
    })
}

/// Start the web dashboard server.
///
/// There is no `/admin/v1/web-dashboard/start` route; the old code sent a GET
/// to that missing path and reported `ApiUnreachable` ("Is the coordinator
/// running?"), blaming the coordinator for a feature that does not exist.
#[tauri::command]
pub async fn start_web_dashboard(
    _state: tauri::State<'_, AppState>,
) -> Result<WebDashboardStatus, AppError> {
    Err(unsupported_error())
}

/// Stop the web dashboard server.
///
/// Nothing ever starts this server, so its stopped state is already true and
/// stopping it is a successful no-op. Deliberately issues no request: the old
/// code GET the nonexistent `/admin/v1/web-dashboard/stop` route and ignored
/// the result.
#[tauri::command]
pub async fn stop_web_dashboard(
    _state: tauri::State<'_, AppState>,
) -> Result<(), AppError> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_config() -> WebDashboardConfig {
        WebDashboardConfig {
            enabled: true,
            port: 8080,
            auth_required: true,
            auth_token: "0123456789abcdef".into(),
            cors_origins: vec!["*".into()],
        }
    }

    #[test]
    fn config_round_trips_through_json() {
        let cfg = valid_config();
        let val = serde_json::to_value(&cfg).unwrap();
        let back: WebDashboardConfig = serde_json::from_value(val).unwrap();
        assert_eq!(back.port, 8080);
        assert_eq!(back.auth_token, "0123456789abcdef");
        assert!(back.auth_required);
    }

    #[test]
    fn serde_rejects_out_of_range_port() {
        // The IPC layer pins port to u16: 70000 must fail before validation.
        let bad = serde_json::json!({
            "enabled": true,
            "port": 70000,
            "auth_required": true,
            "auth_token": "t",
            "cors_origins": ["*"],
        });
        assert!(serde_json::from_value::<WebDashboardConfig>(bad).is_err());
    }

    #[test]
    fn serde_rejects_negative_port() {
        let bad = serde_json::json!({
            "enabled": true,
            "port": -1,
            "auth_required": false,
            "auth_token": "",
            "cors_origins": ["*"],
        });
        assert!(serde_json::from_value::<WebDashboardConfig>(bad).is_err());
    }

    #[test]
    fn valid_config_passes_validation() {
        assert!(validate_web_dashboard_config(&valid_config()).is_ok());
    }

    #[test]
    fn port_zero_is_rejected() {
        let mut cfg = valid_config();
        cfg.port = 0;
        let err = validate_web_dashboard_config(&cfg).unwrap_err();
        assert!(matches!(err, AppError::Internal(_)));
        assert!(err.to_string().contains("port"));
    }

    #[test]
    fn auth_required_with_blank_token_is_rejected() {
        // The page default is auth_required=true with an empty token; applying
        // that would serve the dashboard with no authentication.
        let mut cfg = valid_config();
        cfg.auth_token = "   ".into();
        let err = validate_web_dashboard_config(&cfg).unwrap_err();
        assert!(matches!(err, AppError::Internal(_)));
        assert!(err.to_string().contains("auth token"));
    }

    #[test]
    fn blank_token_is_allowed_when_auth_not_required() {
        let mut cfg = valid_config();
        cfg.auth_required = false;
        cfg.auth_token = String::new();
        assert!(validate_web_dashboard_config(&cfg).is_ok());
    }

    #[test]
    fn malformed_cors_origins_are_rejected() {
        for bad in [
            "http://localhost:8080/path",
            "http://localhost?x=1",
            "http://localhost#frag",
            "ftp://localhost",
            "localhost:8080",
            "http://",
            "",
            "http://exa mple.com",
        ] {
            let mut cfg = valid_config();
            cfg.cors_origins = vec![bad.into()];
            let err = validate_web_dashboard_config(&cfg).unwrap_err();
            assert!(
                matches!(err, AppError::InvalidUrl(_)),
                "origin {bad:?} should be rejected as an invalid URL"
            );
        }
    }

    #[test]
    fn valid_cors_origins_are_accepted() {
        for good in [
            "*",
            "null",
            "http://localhost:8080",
            "https://example.com",
            "http://[::1]:8080",
            "http://127.0.0.1",
        ] {
            let mut cfg = valid_config();
            cfg.cors_origins = vec![good.into()];
            assert!(
                validate_web_dashboard_config(&cfg).is_ok(),
                "origin {good:?} should be accepted"
            );
        }
    }

    #[test]
    fn one_bad_origin_rejects_the_whole_list() {
        let mut cfg = valid_config();
        cfg.cors_origins = vec!["https://a.example".into(), "b.example".into()];
        assert!(validate_web_dashboard_config(&cfg).is_err());
    }

    #[test]
    fn unsupported_error_names_the_missing_endpoint() {
        let err = unsupported_error();
        assert!(matches!(err, AppError::Internal(_)));
        assert!(err.to_string().contains("/admin/v1/web-dashboard"));
        assert!(err.to_string().contains("/dashboard"));
    }
}
