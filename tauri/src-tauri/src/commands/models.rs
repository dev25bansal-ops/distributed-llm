use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Serialize;
use tauri::{AppHandle, Emitter};

use crate::api_client::{api_get, api_post_with_timeout};
use crate::error::AppError;
use crate::process::validate_model_name;
use crate::state::AppState;
use crate::types::ModelInfo;

/// How long to wait for `POST /api/models/load`.
///
/// Loading is synchronous on the server: the coordinator downloads the
/// checkpoint (if needed) and initialises it before responding, which takes
/// minutes for anything real. The shared 3-second agent timeout turned every
/// successful load into a false "Could not reach the coordinator" error.
const MODEL_LOAD_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// The bearer token to send to the local coordinator.
///
/// `AppState::auth_token` cannot be trusted for this: `create_cluster` mints a
/// fresh random UUID into it, but the server never receives that value — it
/// validates against its own key store (`API_KEY` / `DISTLLM_API_KEY` env vars
/// or the persisted `.distllm/api_key` file, see `core/api_key_store.py`).
/// Sending the minted UUID authenticates nothing: verified live, `/v1/models`
/// answers 401 for a random UUID and 200 for the file's key.
///
/// So resolve the credential exactly the way the Python client does
/// (`resolve_api_key` precedence): `API_KEY`, then `DISTLLM_API_KEY`, then the
/// key file (honouring `DISTLLM_KEY_FILE`). Fall back to the state token only
/// when none of those exist, which keeps any future deployment that really
/// does configure the server with the state token working.
fn resolve_api_token(state: &AppState) -> Option<String> {
    resolve_api_token_from(state, |name| std::env::var(name).ok(), Path::new("."))
}

/// Testable core of [`resolve_api_token`]: env lookup and working directory are
/// injected so the precedence is pinned without touching process globals.
fn resolve_api_token_from(
    state: &AppState,
    env: impl Fn(&str) -> Option<String>,
    working_dir: &Path,
) -> Option<String> {
    for name in ["API_KEY", "DISTLLM_API_KEY"] {
        if let Some(value) = env(name) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }

    let key_file = env("DISTLLM_KEY_FILE")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let path: PathBuf = match key_file {
        Some(p) => PathBuf::from(p),
        None => working_dir.join(".distllm").join("api_key"),
    };
    if let Ok(contents) = std::fs::read_to_string(&path) {
        let trimmed = contents.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    state.auth_token.lock().ok().and_then(|t| t.clone())
}

/// Resolution of the model id from an OpenAI-style `data[]` entry.
/// Both `id` fields and bare string entries are accepted: `/v1/models` serves
/// objects, but the parser is also used against the registry payload which is
/// assembled by several code paths. Anything else is skipped rather than
/// producing an entry with a garbage id.
fn model_id_from_entry(entry: &serde_json::Value) -> Option<String> {
    match entry {
        serde_json::Value::String(s) if !s.is_empty() => Some(s.clone()),
        serde_json::Value::Object(_) => entry
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        _ => None,
    }
}

/// Extract model ids from a `/v1/models` payload.
///
/// Malformed shapes are tolerated at every level: a non-object envelope, a
/// missing/non-array `data`, and entries that lack a usable `id` all degrade
/// to "fewer models", never to an error or a panic.
fn parse_model_ids(payload: &serde_json::Value) -> Vec<String> {
    payload
        .get("data")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(model_id_from_entry)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

/// Human display name for a model id: the last `/`-separated segment.
fn display_name(id: &str) -> String {
    match id.rsplit('/').next() {
        Some(last) if !last.is_empty() => last.to_string(),
        // An id that is empty or ends in '/' has no better name than itself.
        _ => id.to_string(),
    }
}

/// Map parsed ids to the IPC `ModelInfo` shape.
///
/// `/v1/models` reports the models this coordinator currently serves, so
/// `downloaded` is true for every entry; size/quantization/GPU requirements
/// are not part of that payload and stay empty rather than being invented.
fn build_model_infos(ids: Vec<String>) -> Vec<ModelInfo> {
    ids.into_iter()
        .map(|id| ModelInfo {
            name: display_name(&id),
            id,
            size: String::new(),
            downloaded: true,
            quantization: vec![],
            gpu_required: String::new(),
        })
        .collect()
}

#[derive(Clone, Serialize)]
pub struct DownloadProgress {
    pub model_id: String,
    pub status: String,
    pub detail: String,
}

/// Guard to remove model from active_downloads on scope exit.
struct DownloadGuard<'a> {
    state: &'a AppState,
    model_id: String,
}

impl Drop for DownloadGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut downloads) = self.state.active_downloads.lock() {
            downloads.remove(&self.model_id);
        }
    }
}

/// Pull the human-readable message out of a coordinator error body.
///
/// The server's error envelope is `{"error": {"message": ..., "type": ...}}`
/// (OpenAI-compatible, see `api/errors.py`), but some routes return a flat
/// `{"error": "..."}` or FastAPI's `{"detail": "..."}`. Surfacing the raw JSON
/// blob to the user is useless, so unwrap each known shape to its message.
fn error_body_message(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(msg) = val.get("error") {
            if let Some(s) = msg.as_str() {
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
            if let Some(s) = msg.get("message").and_then(|v| v.as_str()) {
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
        }
        if let Some(s) = val.get("detail").and_then(|v| v.as_str()) {
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
        if let Some(s) = val.get("message").and_then(|v| v.as_str()) {
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
        // Valid JSON, but none of the shapes we know: fall through to raw text
        // below so the user still sees *something* informative.
    }
    Some(trimmed.to_string())
}

/// Turn a successful-HTTP coordinator body into an error message.
///
/// The load route reports some failures as a 200 with an `error` member; the
/// check lives here so it is unit-testable.
fn rejection_message(val: &serde_json::Value) -> Option<String> {
    let err = val.get("error")?;
    match err {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) if s.is_empty() => None,
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(_) => Some(
            err.get("message")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| err.to_string()),
        ),
        other => Some(other.to_string()),
    }
}

/// Explain a failed load request, preferring the server's message over the
/// transport classification.
fn download_error_detail(err: AppError) -> String {
    match &err {
        // The coordinator answered with a non-2xx; its body carries the reason
        // (401 invalid key, 409 not loadable, 503 no coordinator...). Fall back
        // to the status wrapper when the body has no message we can extract.
        AppError::ApiStatus(code, body) => match error_body_message(body) {
            Some(msg) => msg,
            None => format!("coordinator returned HTTP {code} with no detail"),
        },
        other => other.to_string(),
    }
}

/// List models from the coordinator's OpenAI-compatible `/v1/models` endpoint.
///
/// The old implementation shelled out to `distllm models list --json`. That
/// command does not exist — the CLI group is `model` (singular) and its `list`
/// takes no `--json` flag — so it returned exit code 2 and the command failed
/// unconditionally. The coordinator API is the real source of truth.
#[tauri::command]
pub fn list_models(state: tauri::State<'_, AppState>) -> Result<Vec<ModelInfo>, AppError> {
    let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;

    let Some(p) = port else {
        return Ok(vec![]);
    };

    // Resolve AFTER the port check so an unconfigured app costs no env/file IO.
    let token = resolve_api_token(&state);
    let val = api_get(p, "/v1/models", token.as_deref())?;
    Ok(build_model_infos(parse_model_ids(&val)))
}

/// Request that the coordinator load (download + initialise) a model.
///
/// The old implementation invoked `distllm models download --model <id>`,
/// which does not exist and exited with a "No such command 'models'" error.
/// Model acquisition lives on `POST /api/models/load`, which requires the
/// `model-admin` role and streams nothing, so there is no per-token progress
/// to emit; we report started/completed/failed around the request instead.
#[tauri::command]
pub async fn download_model(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
    model_id: String,
) -> Result<String, AppError> {
    validate_model_name(&model_id)?;

    {
        let mut downloads = state
            .active_downloads
            .lock()
            .map_err(|e| AppError::Internal(e.to_string()))?;
        if downloads.contains(&model_id) {
            return Err(AppError::DownloadInProgress(model_id));
        }
        downloads.insert(model_id.clone());
    }

    let _guard = DownloadGuard {
        state: state.inner(),
        model_id: model_id.clone(),
    };

    let port = (*state
        .api_port
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?)
    .ok_or(AppError::NotConnected)?;
    let token = resolve_api_token(&state);

    let _ = app.emit(
        "download-progress",
        DownloadProgress {
            model_id: model_id.clone(),
            status: "started".into(),
            detail: "Requesting model load from coordinator...".into(),
        },
    );

    let body = serde_json::json!({ "model": model_id });

    // The load is a blocking ureq call on the async command's worker thread.
    // It used to run against the shared 3-second agent and was mislabeled
    // "unreachable" on timeout; api_post_with_timeout widens the deadline and
    // keeps non-2xx answers (401/409/503) distinct from transport failures.
    let result = api_post_with_timeout(
        "127.0.0.1",
        port,
        "/api/models/load",
        token.as_deref(),
        &body,
        MODEL_LOAD_TIMEOUT,
    );

    match result {
        Ok(val) if rejection_message(&val).is_none() => {
            let _ = app.emit(
                "download-progress",
                DownloadProgress {
                    model_id: model_id.clone(),
                    status: "completed".into(),
                    detail: format!("Model {} load requested successfully", model_id),
                },
            );
            Ok(format!("Model {} load requested", model_id))
        }
        Ok(val) => {
            let detail = rejection_message(&val)
                .unwrap_or_else(|| "coordinator rejected the load request".to_string());
            let _ = app.emit(
                "download-progress",
                DownloadProgress {
                    model_id: model_id.clone(),
                    status: "failed".into(),
                    detail: detail.clone(),
                },
            );
            Err(AppError::DownloadFailed(detail))
        }
        Err(e) => {
            let detail = download_error_detail(e);
            let _ = app.emit(
                "download-progress",
                DownloadProgress {
                    model_id: model_id.clone(),
                    status: "failed".into(),
                    detail: detail.clone(),
                },
            );
            Err(AppError::DownloadFailed(detail))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shape captured live from the running coordinator (`GET /v1/models`
    /// with the real key): `{"object":"list","data":[{"id":...}]}`.
    const LIVE_SAMPLE: &str = r#"{
        "object": "list",
        "data": [
            {
                "id": "HuggingFaceTB/SmolLM-135M",
                "object": "model",
                "created": 1794828658,
                "owned_by": "distributed-llm",
                "root": null,
                "archived": false
            }
        ]
    }"#;

    #[test]
    fn live_sample_parses_to_one_model() {
        let val: serde_json::Value = serde_json::from_str(LIVE_SAMPLE).unwrap();
        let infos = build_model_infos(parse_model_ids(&val));
        assert_eq!(infos.len(), 1);
        assert_eq!(infos[0].id, "HuggingFaceTB/SmolLM-135M");
        assert_eq!(infos[0].name, "SmolLM-135M");
        assert!(infos[0].downloaded);
        // Fields absent from the payload must stay empty, not be fabricated.
        assert!(infos[0].size.is_empty());
        assert!(infos[0].quantization.is_empty());
        assert!(infos[0].gpu_required.is_empty());
    }

    #[test]
    fn multi_model_payload_preserves_order() {
        let val = serde_json::json!({
            "object": "list",
            "data": [{"id": "meta-llama/Llama-3.1-8B"}, {"id": "Qwen/Qwen2.5-7B-Instruct"}]
        });
        let ids = parse_model_ids(&val);
        assert_eq!(ids, vec!["meta-llama/Llama-3.1-8B", "Qwen/Qwen2.5-7B-Instruct"]);
    }

    #[test]
    fn empty_catalogue_is_empty_not_an_error() {
        // A coordinator with no model loaded serves exactly this (health.py
        // returns ModelList(data=[])).
        let val = serde_json::json!({"object": "list", "data": []});
        assert!(parse_model_ids(&val).is_empty());
    }

    #[test]
    fn malformed_payloads_degrade_to_empty() {
        // Non-JSON never reaches the parser: today's api_get rejects it at the
        // JSON layer. Pin that boundary, then pin every malformed JSON shape.
        assert!(serde_json::from_str::<serde_json::Value>("not json at all").is_err());

        let cases = [
            r#"{}"#,
            r#"{"data": null}"#,
            r#"{"data": "nope"}"#,
            r#"{"data": 42}"#,
            r#"{"data": {}}"#,
            r#"[]"#,
            r#"null"#,
        ];
        for raw in cases {
            let val: serde_json::Value = serde_json::from_str(raw).unwrap();
            assert!(
                parse_model_ids(&val).is_empty(),
                "payload {raw} should yield no models"
            );
        }
    }

    #[test]
    fn entries_without_usable_id_are_skipped() {
        let val = serde_json::json!({
            "data": [
                {"object": "model"},          // no id
                {"id": 7},                    // wrong type
                {"id": ""},                   // empty
                {"id": null},                 // null
                "plain-string-id",            // bare string entry
                {"id": "good/model"}
            ]
        });
        let ids = parse_model_ids(&val);
        assert_eq!(ids, vec!["plain-string-id", "good/model"]);
    }

    #[test]
    fn display_name_handles_trailing_slash_and_empty() {
        assert_eq!(display_name("org/model"), "model");
        assert_eq!(display_name("model"), "model");
        assert_eq!(display_name("org/"), "org/");
        assert_eq!(display_name(""), "");
    }

    #[test]
    fn error_envelope_message_is_extracted() {
        // api/errors.py: {"error": {"message": ..., "type": ...}}
        let raw = r#"{"error":{"message":"Unauthorized: invalid API key","type":"auth_error","param":null,"code":"authentication_error"}}"#;
        assert_eq!(
            error_body_message(raw).as_deref(),
            Some("Unauthorized: invalid API key")
        );
    }

    #[test]
    fn flat_error_and_detail_shapes_are_extracted() {
        // model_registry.py load route: {"error": "model 'x' was not loaded"}
        assert_eq!(
            error_body_message(r#"{"error":"model 'x' was not loaded"}"#).as_deref(),
            Some("model 'x' was not loaded")
        );
        // FastAPI HTTPException: {"detail": "..."}
        assert_eq!(
            error_body_message(r#"{"detail":"Model 'x' not found"}"#).as_deref(),
            Some("Model 'x' not found")
        );
    }

    #[test]
    fn blank_and_non_json_bodies_are_handled() {
        assert_eq!(error_body_message(""), None);
        assert_eq!(error_body_message("   "), None);
        assert_eq!(error_body_message("502 Bad Gateway").as_deref(), Some("502 Bad Gateway"));
    }

    #[test]
    fn download_error_detail_prefers_server_message() {
        let err = AppError::ApiStatus(
            401,
            r#"{"error":{"message":"Unauthorized: invalid API key","type":"auth_error"}}"#.into(),
        );
        assert_eq!(download_error_detail(err), "Unauthorized: invalid API key");
    }

    #[test]
    fn download_error_detail_falls_back_to_status() {
        let err = AppError::ApiStatus(503, String::new());
        let detail = download_error_detail(err);
        assert!(detail.contains("503"), "must mention the status: {detail}");
    }

    #[test]
    fn transport_failure_keeps_unreachable_wording() {
        let detail = download_error_detail(AppError::ApiUnreachable);
        assert!(detail.contains("Could not reach the coordinator"), "got: {detail}");
    }

    #[test]
    fn success_body_is_not_a_rejection() {
        // model_registry.py success: {"status": "ok", "model": ..., "result": ...}
        let ok = serde_json::json!({"status": "ok", "model": "org/m", "result": true});
        assert_eq!(rejection_message(&ok), None);
        // error:null is also success
        let ok_null = serde_json::json!({"status": "ok", "error": null});
        assert_eq!(rejection_message(&ok_null), None);
    }

    #[test]
    fn error_body_is_a_rejection() {
        let val = serde_json::json!({"error": "model 'x' was not loaded"});
        assert_eq!(
            rejection_message(&val).as_deref(),
            Some("model 'x' was not loaded")
        );
        let nested = serde_json::json!({"error": {"message": "boom"}});
        assert_eq!(rejection_message(&nested).as_deref(), Some("boom"));
    }

    #[test]
    fn download_model_rejects_invalid_ids_before_touching_state() {
        // validate_model_name is the input gate download_model applies first.
        for bad in ["", "-rf", "org/model;rm -rf /", "a b", "org/model\n"] {
            assert!(
                validate_model_name(bad).is_err(),
                "{bad:?} must be rejected"
            );
        }
        for good in ["HuggingFaceTB/SmolLM-135M", "meta-llama/Llama-3.1-8B", "a_b.c-d"] {
            assert!(
                validate_model_name(good).is_ok(),
                "{good:?} must be accepted"
            );
        }
    }

    #[test]
    fn load_request_body_uses_the_server_field_name() {
        // LoadModelRequest (model_registry.py) reads `model`, not `model_id`.
        let model_id = "org/model";
        let body = serde_json::json!({ "model": model_id });
        assert_eq!(body["model"], model_id);
        assert!(body.get("model_id").is_none());
    }

    #[test]
    fn load_timeout_exceeds_the_shared_agent_default() {
        // The shared ureq agent times out at 3 s; a synchronous model load
        // cannot finish that fast, so the load path must use its own budget.
        assert!(MODEL_LOAD_TIMEOUT >= Duration::from_secs(300));
    }

    // ── Token resolution ────────────────────────────────────────────────
    //
    // Pins the `resolve_api_key` precedence from core/api_key_store.py, the
    // contract every Python client follows. The desktop used to send its own
    // freshly-minted UUID, which the server rejects with 401.

    fn state_with_token(token: Option<&str>) -> AppState {
        let state = AppState::new();
        *state.auth_token.lock().unwrap() = token.map(str::to_string);
        state
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    /// Create an isolated directory holding `.distllm/api_key`.
    fn temp_dir_with_key(tag: &str, contents: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "distllm-models-test-{}-{}",
            tag,
            std::process::id()
        ));
        std::fs::create_dir_all(dir.join(".distllm")).unwrap();
        std::fs::write(dir.join(".distllm").join("api_key"), contents).unwrap();
        dir
    }

    #[test]
    fn api_key_env_wins_over_file_and_state() {
        let dir = temp_dir_with_key("precedence", "file-key\n");
        let state = state_with_token(Some("minted-uuid"));
        let env = |name: &str| match name {
            "API_KEY" => Some(" env-key \n".to_string()),
            "DISTLLM_API_KEY" => Some("distllm-env-key".to_string()),
            _ => None,
        };
        let token = resolve_api_token_from(&state, env, &dir);
        assert_eq!(token.as_deref(), Some("env-key"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn distllm_api_key_env_used_when_api_key_absent() {
        let dir = temp_dir_with_key("secondary", "file-key\n");
        let state = state_with_token(Some("minted-uuid"));
        let env = |name: &str| match name {
            "DISTLLM_API_KEY" => Some("distllm-env-key".to_string()),
            _ => None,
        };
        let token = resolve_api_token_from(&state, env, &dir);
        assert_eq!(token.as_deref(), Some("distllm-env-key"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn key_file_is_used_when_no_env_is_set() {
        // This is the desktop's normal path: the coordinator minted the key
        // into .distllm/api_key; that is the credential that authenticates.
        let dir = temp_dir_with_key("file-only", "  file-key-abc  \n\n");
        let state = state_with_token(Some("minted-uuid"));
        let token = resolve_api_token_from(&state, no_env, &dir);
        assert_eq!(token.as_deref(), Some("file-key-abc"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn distllm_key_file_env_overrides_the_default_path() {
        let dir = temp_dir_with_key("explicit-path", "explicit-file-key\n");
        let explicit = dir.join("custom-key");
        std::fs::write(&explicit, "custom\n").unwrap();
        let state = state_with_token(None);
        let explicit_str = explicit.to_string_lossy().to_string();
        let env = move |name: &str| match name {
            "DISTLLM_KEY_FILE" => Some(explicit_str.clone()),
            _ => None,
        };
        let token = resolve_api_token_from(&state, env, Path::new("/nonexistent"));
        assert_eq!(token.as_deref(), Some("custom"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn blank_env_and_blank_file_fall_through_to_state() {
        let dir = temp_dir_with_key("blank", "   \n");
        let state = state_with_token(Some("minted-uuid"));
        let env = |name: &str| match name {
            "API_KEY" => Some("   ".to_string()),
            _ => None,
        };
        let token = resolve_api_token_from(&state, env, &dir);
        assert_eq!(token.as_deref(), Some("minted-uuid"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_everything_resolves_to_none() {
        let dir = std::env::temp_dir().join(format!(
            "distllm-models-test-empty-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let state = state_with_token(None);
        assert_eq!(resolve_api_token_from(&state, no_env, &dir), None);
        let _ = std::fs::remove_dir_all(dir);
    }
}
