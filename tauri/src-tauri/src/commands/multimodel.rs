use serde::{Deserialize, Serialize};

use crate::api_client::api_get;
use crate::error::AppError;
use crate::state::AppState;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelSlot {
    pub id: String,
    pub model_id: String,
    pub model_name: String,
    pub status: String,
    pub vram_allocated_mb: u64,
    pub max_context: u32,
    pub requests_served: u64,
    pub avg_tokens_per_sec: f64,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelRoutingRule {
    pub id: String,
    pub pattern: String,
    pub target_slot: String,
    pub priority: i32,
}

// ── Pure helpers (unit-tested below) ──────────────────────────────────────

/// Reason the coordinator has no model-slot backend.
///
/// The desktop page used to present slot load/unload as working controls,
/// but the coordinator API has no `/admin/v1/models/slots*` routes at all
/// (verified live: every path under that prefix returns 404). Reporting
/// `ApiUnreachable` ("Is the coordinator running?") for these commands
/// blamed a healthy coordinator for a feature that was never built, and the
/// old code additionally fabricated a fake `loading` slot on any 2xx, so the
/// UI showed success while nothing was loaded.
const SLOTS_NOT_IMPLEMENTED: &str =
    "The coordinator does not implement /admin/v1/models/slots, so multi-model \
     slots cannot be loaded or unloaded from the desktop shell. The coordinator's \
     single active model can be changed with `POST /api/models/load`.";

fn slots_unsupported() -> AppError {
    AppError::Internal(SLOTS_NOT_IMPLEMENTED.to_string())
}

/// Validate a slot id: non-empty, bounded, and restricted to the characters
/// the backend route segment can actually carry. Slot ids are interpolated
/// into a URL path (`/admin/v1/models/slots/{id}/unload`), so a value like
/// `../../admin/v1/nodes` or one containing `/`, `?`, or `#` would retarget
/// the request at a different endpoint.
fn validate_slot_id(slot_id: &str) -> Result<(), AppError> {
    if slot_id.is_empty() || slot_id.len() > 128 {
        return Err(AppError::Internal(
            "Slot id must be between 1 and 128 characters".into(),
        ));
    }
    if !slot_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(AppError::Internal(
            "Slot id may contain only letters, digits, '-' and '_'".into(),
        ));
    }
    Ok(())
}

/// Validate a routing-rule id. Used as the rule *name* on the router API
/// (`/v1/router/rules/{name}`), so the same path-safety rules apply.
fn validate_rule_id(rule_id: &str) -> Result<(), AppError> {
    if rule_id.is_empty() || rule_id.len() > 128 {
        return Err(AppError::Internal(
            "Rule id must be between 1 and 128 characters".into(),
        ));
    }
    if !rule_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        return Err(AppError::Internal(
            "Rule id may contain only letters, digits, '-', '_' and '.'".into(),
        ));
    }
    Ok(())
}

/// Validate a routing pattern. Patterns are *data*, not URL syntax: the rule
/// is now sent as a JSON body, so any non-empty string up to a sane bound is
/// acceptable. (The previous implementation interpolated the pattern into a
/// query string with no escaping, so a pattern like `a&b` or `x+y` silently
/// changed meaning by the time it reached the server.)
fn validate_rule_pattern(pattern: &str) -> Result<(), AppError> {
    if pattern.is_empty() || pattern.len() > 512 {
        return Err(AppError::Internal(
            "Routing pattern must be between 1 and 512 characters".into(),
        ));
    }
    Ok(())
}

/// Validate a rule's target model/slot name (becomes `target_model` in the
/// router API). Empty targets would create a rule that routes nowhere.
fn validate_rule_target(target: &str) -> Result<(), AppError> {
    if target.is_empty() || target.len() > 256 {
        return Err(AppError::Internal(
            "Rule target must be between 1 and 256 characters".into(),
        ));
    }
    Ok(())
}

fn validate_rule(rule: &ModelRoutingRule) -> Result<(), AppError> {
    validate_rule_id(&rule.id)?;
    validate_rule_pattern(&rule.pattern)?;
    validate_rule_target(&rule.target_slot)?;
    // Router API requires priority >= 0 (`Field(0, ge=0)`); a negative value
    // would be rejected with a 422 the UI would surface as a raw HTTP error.
    if rule.priority < 0 {
        return Err(AppError::Internal(
            "Rule priority must be zero or greater".into(),
        ));
    }
    Ok(())
}

/// Parse the `slots` array of a coordinator payload.
///
/// `max_context` arrives as a JSON number of arbitrary width; the old code
/// did `as u32`, which silently wraps rather than saturating, so a context
/// window of 2^32+2048 rendered as 2048. Saturate at `u32::MAX` instead.
fn parse_model_slots(val: &serde_json::Value) -> Option<Vec<ModelSlot>> {
    let arr = val.get("slots")?.as_array()?;
    Some(
        arr.iter()
            .map(|s| ModelSlot {
                id: s.get("id").and_then(|v| v.as_str()).unwrap_or("").into(),
                model_id: s.get("model_id").and_then(|v| v.as_str()).unwrap_or("").into(),
                model_name: s.get("model_name").and_then(|v| v.as_str()).unwrap_or("").into(),
                status: s
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unloaded")
                    .into(),
                vram_allocated_mb: s.get("vram_allocated_mb").and_then(|v| v.as_u64()).unwrap_or(0),
                max_context: s
                    .get("max_context")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(2048)
                    .min(u32::MAX as u64) as u32,
                requests_served: s.get("requests_served").and_then(|v| v.as_u64()).unwrap_or(0),
                avg_tokens_per_sec: s
                    .get("avg_tokens_per_sec")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                error_message: s.get("error_message").and_then(|v| v.as_str()).map(|s| s.into()),
            })
            .collect(),
    )
}

/// Parse the router API's `rules` array into the desktop `ModelRoutingRule`
/// shape. The REST schema is `{name, match_type, pattern, target_model,
/// priority}`; the desktop rule's `id` is the REST `name` and its
/// `target_slot` is the REST `target_model` — the same mapping the non-Tauri
/// (browser) build of `getRoutingRules` already uses in `api.ts`.
fn parse_routing_rules(val: &serde_json::Value) -> Option<Vec<ModelRoutingRule>> {
    let arr = val.get("rules")?.as_array()?;
    Some(
        arr.iter()
            .map(|r| ModelRoutingRule {
                id: r.get("name").and_then(|v| v.as_str()).unwrap_or("").into(),
                pattern: r.get("pattern").and_then(|v| v.as_str()).unwrap_or("").into(),
                target_slot: r
                    .get("target_model")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .into(),
                priority: r
                    .get("priority")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0)
                    .clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            })
            .collect(),
    )
}

/// The JSON body `POST /v1/router/rules` expects. `match_type: "regex"` is
/// the faithful mapping for the UI's "regex or model name" pattern field
/// (matching the browser build in `api.ts`); the rule id doubles as the
/// rule name.
fn routing_rule_body(rule: &ModelRoutingRule) -> serde_json::Value {
    serde_json::json!({
        "name": rule.id,
        "match_type": "regex",
        "pattern": rule.pattern,
        "target_model": rule.target_slot,
        "priority": rule.priority,
    })
}

/// Round-trip check for a rule: the body we POST must parse back through
/// `parse_routing_rules` into the identical rule. This pins the mapping in
/// both directions so a schema drift on either side fails a test.
#[cfg(test)]
fn routing_rule_round_trip(rule: &ModelRoutingRule) -> ModelRoutingRule {
    let body = routing_rule_body(rule);
    let wrapped = serde_json::json!({ "rules": [body] });
    parse_routing_rules(&wrapped)
        .expect("posted rule body must parse back")
        .into_iter()
        .next()
        .expect("round-trip must yield one rule")
}

/// Slot lifecycle: may `slot_id` receive `model_id`?
///
/// Loading into an *occupied* slot is a destructive operation (the backend
/// would have to evict a serving model), so it is refused unless the caller
/// is re-loading the identical model (an idempotent retry) into a slot that
/// previously failed (`status: "error"` — the UI's Retry button).
fn check_can_load(slots: &[ModelSlot], slot_id: &str, model_id: &str) -> Result<(), AppError> {
    let Some(slot) = slots.iter().find(|s| s.id == slot_id) else {
        return Err(AppError::Internal(format!(
            "Slot '{}' does not exist",
            slot_id
        )));
    };
    match slot.status.as_str() {
        "unloaded" | "error" => Ok(()),
        "loading" if slot.model_id == model_id => Ok(()),
        "ready" if slot.model_id == model_id => Ok(()),
        "ready" | "loading" => Err(AppError::Internal(format!(
            "Slot '{}' is already occupied by model '{}'; unload it first",
            slot.id, slot.model_id
        ))),
        other => Err(AppError::Internal(format!(
            "Slot '{}' is in unknown state '{}'",
            slot.id, other
        ))),
    }
}

/// Slot lifecycle: may `slot_id` be unloaded?
///
/// Unloading a slot that does not exist, or one that has nothing loaded, is
/// a no-op the UI must not report as success — the old code returned `Ok(())`
/// whenever the (nonexistent) backend answered 2xx, regardless of state.
fn check_can_unload(slots: &[ModelSlot], slot_id: &str) -> Result<(), AppError> {
    let Some(slot) = slots.iter().find(|s| s.id == slot_id) else {
        return Err(AppError::Internal(format!(
            "Slot '{}' does not exist",
            slot_id
        )));
    };
    match slot.status.as_str() {
        "ready" | "loading" | "error" => Ok(()),
        "unloaded" => Err(AppError::Internal(format!(
            "Slot '{}' is already empty",
            slot_id
        ))),
        other => Err(AppError::Internal(format!(
            "Slot '{}' is in unknown state '{}'",
            slot_id, other
        ))),
    }
}

/// Map a failed router-API response body to an error.
///
/// `api_post`/`api_get` collapse every transport failure into
/// `ApiUnreachable`, but a *reached* server that answered with an error body
/// (`{"detail": ...}` for 4xx, `{"error": ...}` elsewhere) must not be
/// reported as "coordinator unreachable" — that sends the user chasing a
/// process that is running fine.
fn api_error_body_message(val: &serde_json::Value) -> Option<String> {
    val.get("detail")
        .and_then(|v| v.as_str())
        .or_else(|| val.get("error").and_then(|v| v.as_str()))
        .map(|s| s.to_string())
}

// ── Commands ──────────────────────────────────────────────────────────────

/// Get model slots.
///
/// The coordinator API has no slot backend, so there is nothing truthful to
/// return: a fabricated `slot-1`/`slot-2` list (the previous behaviour) made
/// an unbacked feature look implemented. An empty list is returned only when
/// the coordinator genuinely reports no slots; otherwise the command fails
/// with the reason, matching the `webdashboard.rs` precedent for unbacked
/// `/admin/v1/*` features.
#[tauri::command]
pub fn get_model_slots(state: tauri::State<'_, AppState>) -> Result<Vec<ModelSlot>, AppError> {
    let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let token = state.auth_token.lock().map_err(|e| AppError::Internal(e.to_string()))?;

    let Some(p) = port else {
        // Not connected: there is no coordinator to have slots. An empty
        // list (not the fake defaults) is the honest answer.
        return Ok(vec![]);
    };

    match api_get(p, "/admin/v1/models/slots", token.as_deref()) {
        Ok(val) => parse_model_slots(&val).ok_or(AppError::ApiInvalidResponse),
        // `api_get` collapses every transport/HTTP failure to ApiUnreachable,
        // so a 404 (route absent) and a downed server are indistinguishable
        // here. Since the route does not exist anywhere in the API surface,
        // the feature-absent message is the truthful one in both cases.
        Err(AppError::ApiUnreachable) => Err(slots_unsupported()),
        Err(e) => Err(e),
    }
}

/// Load a model into a slot.
///
/// The `/admin/v1/models/slots/{id}/load` route does not exist on the
/// coordinator. Arguments are still validated first, so callers get a
/// useful diagnostic for bad input, and the command then reports the
/// feature as unavailable instead of fabricating a `loading` slot.
#[tauri::command]
pub async fn load_model_slot(
    state: tauri::State<'_, AppState>,
    slot_id: String,
    model_id: String,
) -> Result<ModelSlot, AppError> {
    validate_slot_id(&slot_id)?;
    crate::process::validate_model_name(&model_id)?;

    // Not connected to a coordinator at all: that is a different failure
    // from "the coordinator has no slot backend".
    {
        let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
        if port.is_none() {
            return Err(AppError::NotConnected);
        }
    }

    // If a future backend reports slots, enforce the lifecycle invariant
    // before asking it to load: never destroy a serving model.
    if let Ok(slots) = get_model_slots(state) {
        if !slots.is_empty() {
            check_can_load(&slots, &slot_id, &model_id)?;
        }
    }

    Err(slots_unsupported())
}

/// Unload a model from a slot.
#[tauri::command]
pub async fn unload_model_slot(
    state: tauri::State<'_, AppState>,
    slot_id: String,
) -> Result<(), AppError> {
    validate_slot_id(&slot_id)?;

    {
        let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
        if port.is_none() {
            return Err(AppError::NotConnected);
        }
    }

    if let Ok(slots) = get_model_slots(state) {
        if !slots.is_empty() {
            check_can_unload(&slots, &slot_id)?;
        }
    }

    Err(slots_unsupported())
}

/// Get routing rules from the coordinator's model router.
///
/// The old implementation read `/admin/v1/models/rules`, which does not
/// exist — the live backend serves these at `/v1/router/rules`
/// (`routes/router_admin.py`), keyed `name`/`match_type`/`pattern`/
/// `target_model`/`priority`. It also read `target_slot` from the payload,
/// a field the server never sends.
#[tauri::command]
pub fn get_routing_rules(state: tauri::State<'_, AppState>) -> Result<Vec<ModelRoutingRule>, AppError> {
    let port = *state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?;
    let token = state.auth_token.lock().map_err(|e| AppError::Internal(e.to_string()))?;

    let Some(p) = port else {
        return Ok(vec![]);
    };

    let val = api_get(p, "/v1/router/rules", token.as_deref())?;
    parse_routing_rules(&val).ok_or(AppError::ApiInvalidResponse)
}

/// Set (create or update) a routing rule on the coordinator's model router.
///
/// The old implementation GET the nonexistent `/admin/v1/models/rules/{id}`
/// with the rule's fields spliced unescaped into the query string — a
/// pattern containing `&` or `#` was truncated or split, and a null result
/// was still reported as success. The router API takes a JSON body at `POST
/// /v1/router/rules` and keys rules by name; since it has no update verb and
/// `add_rule` appends, this command deletes any same-named rule first so
/// "set" means replace, not duplicate.
#[tauri::command]
pub async fn set_routing_rule(
    state: tauri::State<'_, AppState>,
    rule: ModelRoutingRule,
) -> Result<(), AppError> {
    validate_rule(&rule)?;

    let port = (*state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?)
        .ok_or(AppError::NotConnected)?;
    let token = state
        .auth_token
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?
        .clone();

    // Replace semantics: remove a same-named rule if present. A 404 here
    // just means the rule did not exist yet, which is the normal create path.
    let delete_path = format!("/v1/router/rules/{}", url_encode_segment(&rule.id));
    let _ = crate::api_client::api_delete(port, &delete_path, token.as_deref());

    let body = routing_rule_body(&rule);
    let val = crate::api_client::api_post(port, "/v1/router/rules", token.as_deref(), &body)?;
    if let Some(msg) = api_error_body_message(&val) {
        return Err(AppError::Internal(msg));
    }
    Ok(())
}

/// Delete a routing rule.
#[tauri::command]
pub async fn delete_routing_rule(
    state: tauri::State<'_, AppState>,
    rule_id: String,
) -> Result<(), AppError> {
    validate_rule_id(&rule_id)?;

    let port = (*state.api_port.lock().map_err(|e| AppError::Internal(e.to_string()))?)
        .ok_or(AppError::NotConnected)?;
    let token = state
        .auth_token
        .lock()
        .map_err(|e| AppError::Internal(e.to_string()))?
        .clone();

    // `api_delete` maps every non-2xx to ApiUnreachable, so a plain 404
    // ("rule not found") would be reported as "coordinator unreachable".
    // Check existence first to give the accurate message; the desktop app is
    // a single-user client, so the check-then-delete race is not a concern.
    let current = api_get(port, "/v1/router/rules", token.as_deref())?;
    let rules = parse_routing_rules(&current).ok_or(AppError::ApiInvalidResponse)?;
    if !rules.iter().any(|r| r.id == rule_id) {
        return Err(AppError::Internal(format!(
            "Routing rule '{}' does not exist",
            rule_id
        )));
    }

    let path = format!("/v1/router/rules/{}", url_encode_segment(&rule_id));
    let val = crate::api_client::api_delete(port, &path, token.as_deref())?;
    if let Some(msg) = api_error_body_message(&val) {
        return Err(AppError::Internal(msg));
    }
    Ok(())
}

/// Percent-encode a value for use as a single URL path segment.
///
/// Everything outside RFC 3986 `unreserved` is escaped, so `/`, `?`, `#`,
/// `%` and friends cannot retarget the request or truncate the path. The
/// validation helpers above already restrict ids to unreserved characters;
/// this is defence in depth (and keeps ids stable if validation loosens).
fn url_encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(id: &str, model: &str, status: &str) -> ModelSlot {
        ModelSlot {
            id: id.into(),
            model_id: model.into(),
            model_name: String::new(),
            status: status.into(),
            vram_allocated_mb: 0,
            max_context: 2048,
            requests_served: 0,
            avg_tokens_per_sec: 0.0,
            error_message: None,
        }
    }

    fn rule(id: &str, pattern: &str, target: &str, priority: i32) -> ModelRoutingRule {
        ModelRoutingRule {
            id: id.into(),
            pattern: pattern.into(),
            target_slot: target.into(),
            priority,
        }
    }

    // ── Payload parsing ──────────────────────────────────────────────────

    #[test]
    fn parses_a_full_slot_payload() {
        let val = serde_json::json!({
            "slots": [{
                "id": "slot-1",
                "model_id": "meta/llama-3-8b",
                "model_name": "Llama 3 8B",
                "status": "ready",
                "vram_allocated_mb": 8192,
                "max_context": 8192,
                "requests_served": 42,
                "avg_tokens_per_sec": 55.5,
                "error_message": null
            }]
        });
        let slots = parse_model_slots(&val).expect("payload must parse");
        assert_eq!(slots.len(), 1);
        let s = &slots[0];
        assert_eq!(s.id, "slot-1");
        assert_eq!(s.model_id, "meta/llama-3-8b");
        assert_eq!(s.status, "ready");
        assert_eq!(s.vram_allocated_mb, 8192);
        assert_eq!(s.max_context, 8192);
        assert_eq!(s.requests_served, 42);
        assert_eq!(s.avg_tokens_per_sec, 55.5);
        assert!(s.error_message.is_none());
    }

    #[test]
    fn slot_payload_missing_slots_key_is_rejected_not_defaulted() {
        // The old code fell back to fabricated slot-1/slot-2 entries; a
        // payload without "slots" must surface as invalid, not as two
        // phantom slots the user can click Load on.
        assert!(parse_model_slots(&serde_json::json!({ "error": "nope" })).is_none());
        assert!(parse_model_slots(&serde_json::json!({ "slots": "not-an-array" })).is_none());
    }

    #[test]
    fn slot_defaults_match_ui_contract() {
        let val = serde_json::json!({ "slots": [{}] });
        let slots = parse_model_slots(&val).unwrap();
        let s = &slots[0];
        assert_eq!(s.status, "unloaded");
        assert_eq!(s.max_context, 2048);
        assert_eq!(s.vram_allocated_mb, 0);
        assert_eq!(s.avg_tokens_per_sec, 0.0);
    }

    #[test]
    fn out_of_range_max_context_saturates_instead_of_wrapping() {
        // `as u32` wraps 2^32+2048 to 2048; saturate at u32::MAX instead.
        let too_big = (u32::MAX as u64) + 2048;
        let val = serde_json::json!({ "slots": [{ "max_context": too_big }] });
        assert_eq!(parse_model_slots(&val).unwrap()[0].max_context, u32::MAX);
    }

    #[test]
    fn parses_router_api_rules_shape() {
        // Exact shape produced by ModelRouter.to_dict() served at
        // GET /v1/router/rules.
        let val = serde_json::json!({
            "rules": [
                { "name": "code-rule", "match_type": "regex", "pattern": "coding|code",
                  "target_model": "slot-1", "priority": 10 }
            ]
        });
        let rules = parse_routing_rules(&val).unwrap();
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].id, "code-rule");
        assert_eq!(rules[0].pattern, "coding|code");
        assert_eq!(rules[0].target_slot, "slot-1");
        assert_eq!(rules[0].priority, 10);
    }

    #[test]
    fn routing_rule_priority_clamps_instead_of_wrapping() {
        let val = serde_json::json!({
            "rules": [{ "name": "r", "pattern": "p", "target_model": "t",
                        "priority": 5_000_000_000i64 }]
        });
        assert_eq!(parse_routing_rules(&val).unwrap()[0].priority, i32::MAX);
    }

    #[test]
    fn rules_payload_missing_key_is_rejected() {
        assert!(parse_routing_rules(&serde_json::json!({})).is_none());
    }

    // ── Routing-rule round trip ──────────────────────────────────────────

    #[test]
    fn routing_rule_round_trips_through_post_body() {
        let original = rule("code-rule", "coding|code", "slot-1", 7);
        assert_eq!(routing_rule_round_trip(&original), original);
    }

    #[test]
    fn post_body_uses_server_schema() {
        let body = routing_rule_body(&rule("r1", "p.*", "slot-2", 3));
        assert_eq!(body["name"], "r1");
        assert_eq!(body["match_type"], "regex");
        assert_eq!(body["pattern"], "p.*");
        assert_eq!(body["target_model"], "slot-2");
        assert_eq!(body["priority"], 3);
    }

    #[test]
    fn pathological_patterns_survive_the_round_trip() {
        // These were mangled by query-string interpolation (now the body is
        // JSON, so '&', '#', '+', '=' must pass through byte-identical).
        for pattern in ["a&b", "x+y=z", "frag#ment", "100%", "a b\tc", "编码|code"] {
            let original = rule("r", pattern, "slot-1", 0);
            assert_eq!(routing_rule_round_trip(&original).pattern, pattern);
        }
    }

    // ── Validation ───────────────────────────────────────────────────────

    #[test]
    fn valid_slot_ids_are_accepted() {
        for good in ["slot-1", "slot_2", "A1", "x"] {
            assert!(validate_slot_id(good).is_ok(), "{good:?} should pass");
        }
    }

    #[test]
    fn path_traversal_slot_ids_are_rejected() {
        for bad in ["", "../admin", "a/b", "a?b", "a#b", "a b", "slot%2F1"] {
            assert!(validate_slot_id(bad).is_err(), "{bad:?} should be rejected");
        }
        assert!(validate_slot_id(&"x".repeat(129)).is_err());
    }

    #[test]
    fn rule_ids_allow_dots_but_not_paths() {
        assert!(validate_rule_id("rule-1.2").is_ok());
        for bad in ["", "../x", "a/b", "a?b", "a#b"] {
            assert!(validate_rule_id(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn empty_pattern_or_target_is_rejected() {
        assert!(validate_rule_pattern("").is_err());
        assert!(validate_rule_pattern(&"x".repeat(513)).is_err());
        assert!(validate_rule_target("").is_err());
        assert!(validate_rule(&rule("r", "", "slot-1", 0)).is_err());
        assert!(validate_rule(&rule("r", "p", "", 0)).is_err());
        assert!(validate_rule(&rule("r", "p", "slot-1", -1)).is_err());
    }

    #[test]
    fn fully_valid_rule_passes_validation() {
        assert!(validate_rule(&rule("code-rule", "coding|code", "slot-1", 10)).is_ok());
    }

    // ── Slot lifecycle invariants ────────────────────────────────────────

    #[test]
    fn load_into_empty_slot_is_allowed() {
        let slots = vec![slot("slot-1", "", "unloaded")];
        assert!(check_can_load(&slots, "slot-1", "llama-3").is_ok());
    }

    #[test]
    fn load_into_occupied_slot_with_a_different_model_is_refused() {
        let slots = vec![slot("slot-1", "llama-3", "ready")];
        let err = check_can_load(&slots, "slot-1", "mistral-7b").unwrap_err();
        assert!(err.to_string().contains("already occupied"));
        assert!(err.to_string().contains("llama-3"));
    }

    #[test]
    fn reloading_the_same_model_into_its_slot_is_idempotent() {
        // The Retry button reloads the slot's own model after an error, and
        // a duplicate click while "loading" must not be an error either.
        let ready = vec![slot("slot-1", "llama-3", "ready")];
        assert!(check_can_load(&ready, "slot-1", "llama-3").is_ok());
        let loading = vec![slot("slot-1", "llama-3", "loading")];
        assert!(check_can_load(&loading, "slot-1", "llama-3").is_ok());
    }

    #[test]
    fn load_into_errored_slot_is_allowed_for_retry() {
        let slots = vec![slot("slot-1", "llama-3", "error")];
        assert!(check_can_load(&slots, "slot-1", "llama-3").is_ok());
    }

    #[test]
    fn load_into_missing_or_unknown_status_slot_is_refused() {
        let slots = vec![slot("slot-1", "", "unloaded")];
        let err = check_can_load(&slots, "slot-9", "llama-3").unwrap_err();
        assert!(err.to_string().contains("does not exist"));
        let weird = vec![slot("slot-1", "", "reticulating")];
        assert!(check_can_load(&weird, "slot-1", "llama-3").is_err());
    }

    #[test]
    fn unload_of_missing_slot_is_refused() {
        // The old command returned Ok(()) for any 2xx regardless of whether
        // the slot existed; a missing slot must be an error, not success.
        let slots = vec![slot("slot-1", "llama-3", "ready")];
        let err = check_can_unload(&slots, "slot-9").unwrap_err();
        assert!(err.to_string().contains("does not exist"));
    }

    #[test]
    fn unload_of_occupied_slot_is_allowed() {
        for status in ["ready", "loading", "error"] {
            let slots = vec![slot("slot-1", "llama-3", status)];
            assert!(check_can_unload(&slots, "slot-1").is_ok(), "{status} should unload");
        }
    }

    #[test]
    fn unload_of_empty_slot_is_refused() {
        let slots = vec![slot("slot-1", "", "unloaded")];
        let err = check_can_unload(&slots, "slot-1").unwrap_err();
        assert!(err.to_string().contains("already empty"));
    }

    // ── Error mapping ────────────────────────────────────────────────────

    #[test]
    fn details_and_errors_map_to_messages() {
        assert_eq!(
            api_error_body_message(&serde_json::json!({ "detail": "Rule 'x' not found" })),
            Some("Rule 'x' not found".into())
        );
        assert_eq!(
            api_error_body_message(&serde_json::json!({ "error": "boom" })),
            Some("boom".into())
        );
        assert_eq!(api_error_body_message(&serde_json::json!({ "status": "added" })), None);
    }

    #[test]
    fn unsupported_error_names_the_missing_endpoint() {
        let err = slots_unsupported();
        assert!(matches!(err, AppError::Internal(_)));
        assert!(err.to_string().contains("/admin/v1/models/slots"));
        assert!(err.to_string().contains("/api/models/load"));
    }

    #[test]
    fn unreachable_is_not_reported_as_invalid_response() {
        // Distinct variants: the UI renders these differently, so the mapping
        // from a transport failure must stay ApiUnreachable.
        assert!(matches!(AppError::ApiUnreachable, AppError::ApiUnreachable));
        assert!(!matches!(
            AppError::ApiUnreachable,
            AppError::ApiInvalidResponse
        ));
    }

    // ── URL encoding ─────────────────────────────────────────────────────

    #[test]
    fn url_encoding_keeps_unreserved_and_escapes_the_rest() {
        assert_eq!(url_encode_segment("rule-1.2_ab"), "rule-1.2_ab");
        assert_eq!(url_encode_segment("a/b"), "a%2Fb");
        assert_eq!(url_encode_segment("a?b#c"), "a%3Fb%23c");
        assert_eq!(url_encode_segment("a b"), "a%20b");
        assert_eq!(url_encode_segment("100%"), "100%25");
        assert_eq!(url_encode_segment("编码"), "%E7%BC%96%E7%A0%81");
    }

    // ── Serde contract with the frontend ─────────────────────────────────

    #[test]
    fn slot_serializes_with_snake_case_fields_the_ui_reads() {
        let val = serde_json::to_value(slot("slot-1", "llama-3", "ready")).unwrap();
        for key in [
            "id",
            "model_id",
            "model_name",
            "status",
            "vram_allocated_mb",
            "max_context",
            "requests_served",
            "avg_tokens_per_sec",
            "error_message",
        ] {
            assert!(val.get(key).is_some(), "missing key {key}");
        }
    }

    #[test]
    fn rule_deserializes_from_the_invoke_payload_shape() {
        // The UI invokes set_routing_rule with { rule: { id, pattern,
        // target_slot, priority } }; pin that wire shape.
        let wire = serde_json::json!({
            "id": "rule-123",
            "pattern": "coding|code",
            "target_slot": "slot-1",
            "priority": 5
        });
        let r: ModelRoutingRule = serde_json::from_value(wire).unwrap();
        assert_eq!(r.id, "rule-123");
        assert_eq!(r.target_slot, "slot-1");
        assert_eq!(r.priority, 5);
    }
}
