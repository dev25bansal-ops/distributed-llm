use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::state::AppState;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginConfig {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub enabled: bool,
    pub endpoint: String,
    pub api_key: String,
    pub extra: std::collections::HashMap<String, String>,
    pub created_at: u64,
}

/// Map one backend `/v1/plugins` entry ({name, version, description, state,
/// hooks}) to the frontend's PluginConfig shape.
///
/// The coordinator reports every installed plugin with state "active" (see
/// `list_plugins` in `src/distllm/api/routes/plugins.py`), so `state` is
/// purely cosmetic there; `enabled` is still read from it for forward
/// compatibility. The entry is skipped entirely if it has no name — such an
/// entry carries nothing the UI could render and would otherwise surface as
/// an "unknown" plugin with an empty id.
fn map_plugin_entry(v: &serde_json::Value) -> Option<PluginConfig> {
    let name = v.get("name").and_then(|x| x.as_str())?;
    if name.is_empty() {
        return None;
    }
    Some(PluginConfig {
        id: name.to_string(),
        name: name.to_string(),
        kind: "backend".to_string(),
        enabled: v
            .get("state")
            .and_then(|x| x.as_str())
            .map(|s| s == "active")
            .unwrap_or(false),
        endpoint: v
            .get("description")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        api_key: String::new(),
        extra: std::collections::HashMap::new(),
        created_at: 0,
    })
}

/// Does the payload carry any plugin whose name and state match?
fn plugin_is_active(payload: &serde_json::Value, plugin_id: &str) -> bool {
    payload
        .get("plugins")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter().any(|x| {
                x.get("name").and_then(|n| n.as_str()) == Some(plugin_id)
                    && x.get("state").and_then(|s| s.as_str()) == Some("active")
            })
        })
        .unwrap_or(false)
}

/// Build the backend enable/disable path for a plugin id.
///
/// Plugin ids cross an HTTP path segment in `save_plugin`, so anything that
/// could break the URL or be misinterpreted as a different path is rejected
/// up front instead of producing a request to a different route.
fn validate_plugin_id(id: &str) -> Result<(), AppError> {
    if id.is_empty() {
        return Err(AppError::Internal("Invalid plugin id: (empty)".into()));
    }
    if id == "." || id == ".." || id.contains(['/', '\\', '?', '#']) {
        return Err(AppError::Internal(format!("Invalid plugin id: {id}")));
    }
    Ok(())
}

fn plugin_action_path(id: &str, enabled: bool) -> String {
    let action = if enabled { "enable" } else { "disable" };
    format!("/v1/plugins/{}/{}", id, action)
}

/// Get all plugins from the coordinator's real `/v1/plugins` endpoint.
///
/// The previous implementation hit `/admin/v1/plugins`, which does not exist
/// in the backend, so this always returned an empty list. The real endpoint
/// reports installed plugins as {name, version, description, state, hooks};
/// enable/disable are separate POST actions keyed by name.
#[tauri::command]
pub fn get_plugins(state: tauri::State<'_, AppState>) -> Result<Vec<PluginConfig>, AppError> {
    let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let token = state.auth_token.lock().map_err(|e| AppError::Internal(e.to_string()))?;

    if let Some(p) = port {
        if let Ok(val) = crate::api_client::api_get(p, "/v1/plugins", token.as_deref()) {
            if let Some(arr) = val.get("plugins").and_then(|v| v.as_array()) {
                let plugins: Vec<PluginConfig> = arr.iter().filter_map(map_plugin_entry).collect();
                return Ok(plugins);
            }
        }
    }

    Ok(vec![])
}

/// Save (create or update) a plugin. The coordinator's plugin API can only
/// enable or disable existing plugins by name; it cannot create or edit them.
#[tauri::command]
pub async fn save_plugin(
    state: tauri::State<'_, AppState>,
    plugin: PluginConfig,
) -> Result<(), AppError> {
    let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let token = state.auth_token.lock().map_err(|e| AppError::Internal(e.to_string()))?;

    if let Some(p) = port {
        validate_plugin_id(&plugin.id)?;
        let path = plugin_action_path(&plugin.id, plugin.enabled);
        let val = crate::api_client::api_post_empty(p, &path, token.as_deref())
            .map_err(|_| AppError::ApiUnreachable)?;
        // The backend answers 200 even when it refuses the toggle: unknown or
        // non-builtin plugins come back {"success": false, "message": ...}.
        // Returning Ok(()) without reading `success` was a false success.
        action_result(&val)
    } else {
        Err(AppError::ApiUnreachable)
    }
}

/// Interpret the coordinator's PluginActionResponse. Only an explicit
/// `"success": true` counts as success; a refusal surfaces its message.
fn action_result(val: &serde_json::Value) -> Result<(), AppError> {
    if val.get("success").and_then(|s| s.as_bool()) == Some(true) {
        return Ok(());
    }
    let message = val
        .get("message")
        .and_then(|m| m.as_str())
        .unwrap_or("The coordinator refused the plugin action");
    Err(AppError::Internal(message.to_string()))
}

/// Delete a plugin. Not supported by the coordinator — there is no delete
/// endpoint; plugins are built in and can only be enabled or disabled.
#[tauri::command]
pub async fn delete_plugin(
    _state: tauri::State<'_, AppState>,
    _plugin_id: String,
) -> Result<(), AppError> {
    Err(AppError::Internal(
        "Deleting plugins is not supported by the coordinator; disable it instead.".into(),
    ))
}

/// Test a plugin. The coordinator exposes no per-plugin health check, so
/// this reports the plugin as absent rather than pretending it passed.
#[tauri::command]
pub async fn test_plugin(
    state: tauri::State<'_, AppState>,
    plugin_id: String,
) -> Result<bool, AppError> {
    let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let token = state.auth_token.lock().map_err(|e| AppError::Internal(e.to_string()))?;

    if let Some(p) = port {
        if let Ok(val) = crate::api_client::api_get(p, "/v1/plugins", token.as_deref()) {
            return Ok(plugin_is_active(&val, &plugin_id));
        }
    }

    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, state: &str) -> serde_json::Value {
        serde_json::json!({
            "name": name,
            "version": "1.0.0",
            "description": "desc",
            "state": state,
            "hooks": ["on_request"],
        })
    }

    #[test]
    fn maps_real_backend_shape() {
        let payload = serde_json::json!({
            "plugins": [
                entry("rate-limit", "active"),
                entry("audit-log", "active"),
                entry("metrics", "unknown"),
            ],
            "total": 3,
        });
        let plugins: Vec<PluginConfig> = payload["plugins"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(map_plugin_entry)
            .collect();
        assert_eq!(plugins.len(), 3);
        assert_eq!(plugins[0].name, "rate-limit");
        assert_eq!(plugins[0].id, "rate-limit");
        assert!(plugins[0].enabled);
        assert_eq!(plugins[0].kind, "backend");
        // state "unknown" / missing must not be treated as active
        assert!(!plugins[2].enabled);
        assert!(plugins[2].extra.is_empty());
    }

    #[test]
    fn maps_missing_state_to_disabled() {
        let v = serde_json::json!({ "name": "x" });
        let p = map_plugin_entry(&v).unwrap();
        assert!(!p.enabled);
    }

    #[test]
    fn skips_entries_without_a_name() {
        let payload = serde_json::json!({
            "plugins": [
                entry("ok", "active"),
                serde_json::json!({ "version": "2.0.0" }),
                serde_json::json!({ "name": "" }),
            ]
        });
        let plugins: Vec<PluginConfig> = payload["plugins"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(map_plugin_entry)
            .collect();
        assert_eq!(plugins.len(), 1);
        assert_eq!(plugins[0].name, "ok");
    }

    #[test]
    fn plugin_is_active_matches_name_and_state() {
        let payload = serde_json::json!({
            "plugins": [
                entry("rate-limit", "active"),
                entry("audit-log", "inactive"),
                entry("unknown-x", "active"),
            ]
        });
        assert!(plugin_is_active(&payload, "rate-limit"));
        // same name, wrong state
        assert!(!plugin_is_active(&payload, "audit-log"));
        // state prefix must not match: "active" vs "inactivated"
        assert!(!plugin_is_active(&payload, "unknown-"));
        assert!(!plugin_is_active(&payload, "metrics"));
    }

    #[test]
    fn plugin_is_active_handles_missing_array() {
        assert!(!plugin_is_active(&serde_json::json!({}), "rate-limit"));
        assert!(!plugin_is_active(&serde_json::json!({"plugins": 42}), "rate-limit"));
    }

    #[test]
    fn action_paths_are_correct() {
        assert_eq!(plugin_action_path("rate-limit", true), "/v1/plugins/rate-limit/enable");
        assert_eq!(plugin_action_path("audit-log", false), "/v1/plugins/audit-log/disable");
    }

    #[test]
    fn plugin_id_path_escaping_is_rejected() {
        for bad in ["", ".", "..", "a/b", "a\\b", "a?b", "a#b", "../etc/passwd"] {
            let err = validate_plugin_id(bad).unwrap_err();
            assert!(
                matches!(err, AppError::Internal(_)),
                "id {bad:?} should be rejected"
            );
            assert!(err.to_string().contains("plugin id"));
        }
    }

    #[test]
    fn normal_plugin_ids_pass() {
        for good in ["rate-limit", "my-plugin_2", "audit.log", "a b"] {
            assert!(validate_plugin_id(good).is_ok(), "id {good:?} should pass");
        }
    }

    #[test]
    fn empty_id_is_rejected() {
        // An empty plugin id can never address a backend plugin and used to
        // POST to "/v1/plugins//enable" (a different route entirely).
        assert!(validate_plugin_id("").is_err());
    }

    #[test]
    fn action_success_true_is_ok() {
        // Shape returned by enable/disable for built-ins, e.g.
        // {"success": true, "message": "Plugin 'audit-log' disabled. ..."}
        let val = serde_json::json!({
            "success": true,
            "message": "Plugin 'rate-limit' can be enabled"
        });
        assert!(action_result(&val).is_ok());
    }

    #[test]
    fn action_refusal_is_an_error_not_a_false_success() {
        // The backend returns HTTP 200 for refusals; the old code returned
        // Ok(()) for these because it never inspected the body.
        let val = serde_json::json!({
            "success": false,
            "message": "Plugin 'metrics' cannot be enabled via API. Use environment variables."
        });
        let err = action_result(&val).unwrap_err();
        assert!(err.to_string().contains("cannot be enabled via API"));
    }

    #[test]
    fn action_missing_success_field_is_an_error() {
        let err = action_result(&serde_json::json!({})).unwrap_err();
        assert!(matches!(err, AppError::Internal(_)));
    }
}
