use std::env;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::AppError;

const DEFAULT_OLLAMA_HOST: &str = "127.0.0.1";
const DEFAULT_OLLAMA_PORT: u16 = 11434;
const DEFAULT_OLLAMA_SCHEME: &str = "http";
const DEFAULT_HTTPS_PORT: u16 = 443;

fn default_scheme() -> String {
    DEFAULT_OLLAMA_SCHEME.into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaConfig {
    /// "http" or "https". Defaults to "http" so the field is additive for the
    /// IPC contract: a payload that omits it (the Svelte form only echoes
    /// host/port/enabled when the env var was unset) still decodes.
    #[serde(default = "default_scheme")]
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaModel {
    pub name: String,
    pub size: u64,
    pub digest: String,
    pub modified_at: String,
}

/// A parsed `host[:port]` with an explicit scheme.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedHost {
    pub scheme: String,
    pub host: String,
    pub port: u16,
}

/// Split an optional `scheme://` prefix off `raw`, case-insensitively.
/// Returns `(rest, scheme)`.
fn strip_scheme(raw: &str) -> (&str, &str) {
    for (scheme, prefix) in [("https", "https://"), ("http", "http://")] {
        if let Some(head) = raw.get(..prefix.len()) {
            if head.eq_ignore_ascii_case(prefix) {
                return (&raw[prefix.len()..], scheme);
            }
        }
    }
    (raw, DEFAULT_OLLAMA_SCHEME)
}

fn parse_port(raw: &str) -> Result<u16, AppError> {
    let port: u16 = raw.parse().map_err(|_| {
        AppError::InvalidHost(format!(
            "invalid port {raw:?} in OLLAMA_HOST (expected 1-65535)"
        ))
    })?;
    if port == 0 {
        return Err(AppError::InvalidHost(
            "port 0 is not a valid Ollama port (expected 1-65535)".into(),
        ));
    }
    Ok(port)
}

/// Split `rest` into `(host, Option<port>)`, handling bracketed and bare IPv6.
fn split_host_port(rest: &str) -> Result<(String, Option<u16>), AppError> {
    // Bracketed IPv6: [::1] or [::1]:11434
    if let Some(inner) = rest.strip_prefix('[') {
        let close = inner
            .find(']')
            .ok_or_else(|| AppError::InvalidHost("unterminated '[' in OLLAMA_HOST".into()))?;
        let host = &inner[..close];
        let after = &inner[close + 1..];
        if after.is_empty() {
            return Ok((host.to_string(), None));
        }
        let port_str = after.strip_prefix(':').ok_or_else(|| {
            AppError::InvalidHost(format!("unexpected {after:?} after ']' in OLLAMA_HOST"))
        })?;
        return Ok((host.to_string(), Some(parse_port(port_str)?)));
    }

    match rest.matches(':').count() {
        0 => Ok((rest.to_string(), None)),
        // More than one colon without brackets: a bare IPv6 literal. Splitting
        // on the last colon here is what corrupted values like `::1` — the old
        // code produced host ":" and port 1.
        n if n > 1 => Ok((rest.to_string(), None)),
        _ => {
            let (host, port_str) = rest.split_once(':').expect("exactly one colon");
            if host.is_empty() {
                return Err(AppError::InvalidHost(
                    "missing host before ':' in OLLAMA_HOST".into(),
                ));
            }
            Ok((host.to_string(), Some(parse_port(port_str)?)))
        }
    }
}

/// Validate a host as typed into the UI or read from the environment.
/// Rejects anything that would corrupt the URL built from it (paths, query
/// strings, embedded schemes, whitespace) instead of silently producing an
/// unreachable `http://` URL.
pub fn validate_ollama_host(host: &str) -> Result<(), AppError> {
    if host.is_empty() {
        return Err(AppError::InvalidHost("host must not be empty".into()));
    }
    if host.len() > 253 {
        return Err(AppError::InvalidHost(
            "host must be at most 253 characters".into(),
        ));
    }
    if host.contains("://") {
        return Err(AppError::InvalidHost(
            "host must not contain a scheme; use OLLAMA_HOST or the scheme setting".into(),
        ));
    }
    if host.starts_with(':') {
        // "::1", "::" and "::ffff:127.0.0.1" are IPv6 literals, not a bare
        // port; only reject a leading ':' when it is not a valid IPv6 address.
        if host.parse::<std::net::Ipv6Addr>().is_err() {
            return Err(AppError::InvalidHost("host must not start with ':'".into()));
        }
    }
    // A bracketed form — "[::1]" — is how IPv6 is written in URLs and how many
    // users type it; accept it only when the brackets wrap a real IPv6 literal.
    if host.starts_with('[') || host.ends_with(']') {
        let inner = host
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .ok_or_else(|| AppError::InvalidHost("unbalanced brackets in host".into()))?;
        if inner.parse::<std::net::Ipv6Addr>().is_err() {
            return Err(AppError::InvalidHost(format!(
                "{host:?} is not a valid bracketed IPv6 literal"
            )));
        }
        return Ok(());
    }
    if !host
        .chars()
        .all(|c| c.is_alphanumeric() || ".-:_".contains(c))
    {
        return Err(AppError::InvalidHost(format!(
            "{host:?} contains invalid characters (allowed: alphanumeric, ., -, :, _)"
        )));
    }
    Ok(())
}

/// Return `host` in a form that is safe inside a URL authority: IPv6 literals
/// are wrapped in brackets, IPv4/hostnames pass through. A host that contains
/// a colon but is not a valid IPv6 literal is a `host:port` pasted into the
/// host field and is rejected rather than emitted as `http://[host:port]:port`.
fn host_for_url(host: &str) -> Result<String, AppError> {
    let bare = host.trim().trim_start_matches('[').trim_end_matches(']');
    if bare.contains(':') {
        if bare.parse::<std::net::Ipv6Addr>().is_ok() {
            return Ok(format!("[{bare}]"));
        }
        return Err(AppError::InvalidHost(format!(
            "{host:?} looks like host:port; put the port in the port field"
        )));
    }
    Ok(bare.to_string())
}

/// Parse the OLLAMA_HOST environment value: `host`, `host:port`,
/// `http://host:port` or `https://host:port` (IPv6 in brackets optional).
pub fn parse_ollama_host(raw: &str) -> Result<ParsedHost, AppError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AppError::InvalidHost("OLLAMA_HOST is empty".into()));
    }

    let (rest, scheme) = strip_scheme(trimmed);
    let rest = rest.trim_end_matches('/');
    if rest.is_empty() {
        return Err(AppError::InvalidHost(
            "OLLAMA_HOST has a scheme but no host".into(),
        ));
    }
    if rest.contains("://") {
        return Err(AppError::InvalidHost(format!(
            "OLLAMA_HOST {raw:?} contains an embedded scheme; expected host[:port]"
        )));
    }
    if rest.contains('/') || rest.contains('?') || rest.contains('#') {
        return Err(AppError::InvalidHost(format!(
            "OLLAMA_HOST {raw:?} must be a bare host[:port], not a URL with a path"
        )));
    }

    let (host, port) = split_host_port(rest)?;
    validate_ollama_host(&host)?;

    let default_port = if scheme == "https" {
        DEFAULT_HTTPS_PORT
    } else {
        DEFAULT_OLLAMA_PORT
    };

    Ok(ParsedHost {
        scheme: scheme.to_string(),
        host,
        port: port.unwrap_or(default_port),
    })
}

/// Build the full URL for `path` (which must start with '/') from a config.
pub fn endpoint_url(config: &OllamaConfig, path: &str) -> Result<String, AppError> {
    let scheme: &str = match config.scheme.as_str() {
        "" => DEFAULT_OLLAMA_SCHEME,
        "http" => "http",
        "https" => "https",
        other => {
            return Err(AppError::InvalidUrl(format!(
                "unsupported Ollama scheme {other:?} (expected http or https)"
            )))
        }
    };
    let host = config.host.trim();
    validate_ollama_host(host)?;
    if config.port == 0 {
        return Err(AppError::InvalidHost(
            "port 0 is not a valid Ollama port (expected 1-65535)".into(),
        ));
    }
    if !path.starts_with('/') {
        return Err(AppError::Internal(format!(
            "endpoint path {path:?} must start with '/'"
        )));
    }
    Ok(format!(
        "{}://{}:{}{}",
        scheme,
        host_for_url(host)?,
        config.port,
        path
    ))
}

/// Validate a model reference as accepted by Ollama: `name`, `name:tag`,
/// `namespace/name:tag` or `name@sha256:...`. The exact string is validated —
/// no trimming — because that same string is what gets sent to Ollama, and
/// silently sending a different name than the user typed is a pull surprise.
pub fn validate_ollama_model_name(name: &str) -> Result<(), AppError> {
    let trimmed = name;
    if trimmed.trim().is_empty() {
        return Err(AppError::InvalidModelName(
            "model name must not be empty".into(),
        ));
    }
    if trimmed.len() > 255 {
        return Err(AppError::InvalidModelName(
            "model name must be at most 255 characters".into(),
        ));
    }
    if trimmed.starts_with('-') {
        return Err(AppError::InvalidModelName(
            "model name must not start with '-'".into(),
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_alphanumeric() || "/-_.:@".contains(c))
    {
        return Err(AppError::InvalidModelName(format!(
            "{trimmed:?} contains invalid characters (allowed: alphanumeric, /, -, _, ., :, @)"
        )));
    }
    Ok(())
}

/// Body for `POST /api/pull`. `stream` **must** be false: Ollama streams pull
/// progress as NDJSON by default, which a single-value JSON read cannot parse.
pub fn build_pull_body(model_name: &str) -> serde_json::Value {
    serde_json::json!({
        "name": model_name,
        "stream": false,
    })
}

/// Body for `POST /api/chat`.
pub fn build_chat_body(
    model: &str,
    messages: &[serde_json::Value],
    stream: bool,
) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": stream,
    })
}

/// Parse an `/api/tags` response. A missing or non-array `models` key is an
/// error, not an empty list: reporting "connected, 0 models" for a response we
/// could not understand is a lie the UI cannot recover from. Individual
/// entries with a missing/empty `name` are skipped; missing optional fields
/// default instead of dropping the whole entry.
pub fn parse_tags_response(body: &serde_json::Value) -> Result<Vec<OllamaModel>, AppError> {
    let models = body.get("models").ok_or_else(|| {
        AppError::OllamaInvalidResponse("missing 'models' array in /api/tags response".into())
    })?;
    let models = models.as_array().ok_or_else(|| {
        AppError::OllamaInvalidResponse("'models' is not an array in /api/tags response".into())
    })?;

    Ok(models
        .iter()
        .filter_map(|m| {
            let name = m.get("name")?.as_str()?;
            if name.is_empty() {
                return None;
            }
            Some(OllamaModel {
                name: name.to_string(),
                size: m
                    .get("size")
                    .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.max(0.0) as u64)))
                    .unwrap_or(0),
                digest: m
                    .get("digest")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                modified_at: m
                    .get("modified_at")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
            })
        })
        .collect())
}

/// Parse a `/api/chat` response. With `stream == false` Ollama returns a single
/// JSON object. With `stream == true` it returns newline-delimited JSON (one
/// object per token batch); the Tauri IPC channel can only carry the final
/// value, so the last complete chunk — which has the same shape as the
/// non-streaming response — is returned.
pub fn parse_chat_response(text: &str, stream: bool) -> Result<serde_json::Value, AppError> {
    if !stream {
        return serde_json::from_str(text).map_err(|e| {
            AppError::OllamaInvalidResponse(format!("chat response is not valid JSON: {e}"))
        });
    }

    let mut last: Option<serde_json::Value> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line).map_err(|e| {
            AppError::OllamaInvalidResponse(format!("malformed NDJSON line from streaming chat: {e}"))
        })?;
        last = Some(value);
    }
    last.ok_or_else(|| {
        AppError::OllamaInvalidResponse("streaming chat returned an empty body".into())
    })
}

/// Map a read failure on a response body: a timeout means the server accepted
/// the connection but did not finish, which is an availability problem rather
/// than malformed data.
fn map_read_error(context: &str, e: std::io::Error) -> AppError {
    if e.kind() == std::io::ErrorKind::TimedOut {
        AppError::OllamaUnreachable(format!(
            "{context} timed out (server accepted the connection but did not finish responding)"
        ))
    } else {
        AppError::OllamaInvalidResponse(format!("{context}: {e}"))
    }
}

/// Map a ureq failure to an Ollama-specific error. The old code mapped every
/// failure to `AppError::ApiUnreachable`, whose message tells the user the
/// *coordinator* is down — the wrong subsystem — and discarded the detail.
fn map_ureq_error(config: &OllamaConfig, err: ureq::Error) -> AppError {
    match err {
        ureq::Error::Status(code, resp) => {
            let mut detail: String = resp
                .into_string()
                .unwrap_or_default()
                .trim()
                .chars()
                .take(300)
                .collect();
            if detail.is_empty() {
                detail = "no error body".into();
            }
            AppError::OllamaInvalidResponse(format!(
                "{}:{} returned HTTP {}: {}",
                config.host, config.port, code, detail
            ))
        }
        ureq::Error::Transport(t) => AppError::OllamaUnreachable(format!(
            "{}:{}: {}",
            config.host, config.port, t
        )),
    }
}

/// Build an agent whose *connect* timeout equals the operation budget.
///
/// ureq's `.timeout()` is an overall deadline, but the default
/// `timeout_connect` is 30s and takes precedence for TCP connects
/// (ureq 2.12.1: agent.rs default `timeout_connect: Some(30s)`; stream.rs
/// `connect_deadline` prefers it over the overall deadline). Without an
/// explicit `timeout_connect`, `check_ollama`'s 3s budget could still stall
/// ~30s against a host that silently drops packets.
fn agent(connect: Duration, overall: Option<Duration>, read: Option<Duration>) -> ureq::Agent {
    let mut builder = ureq::AgentBuilder::new().timeout_connect(connect);
    if let Some(overall) = overall {
        builder = builder.timeout(overall);
    }
    if let Some(read) = read {
        builder = builder.timeout_read(read);
    }
    builder.build()
}

/// Run a blocking ureq exchange off the async runtime's worker threads. A
/// multi-minute pull (or a chat generation) must not pin a tokio worker, which
/// would stall every other concurrently invoked Tauri command.
async fn run_blocking<T, F>(f: F) -> Result<T, AppError>
where
    F: FnOnce() -> Result<T, AppError> + Send + 'static,
    T: Send + 'static,
{
    match tauri::async_runtime::spawn_blocking(f).await {
        Ok(result) => result,
        Err(e) => Err(AppError::Internal(format!(
            "Ollama request task failed: {e}"
        ))),
    }
}

/// Build the config from the value of `OLLAMA_HOST` without touching the
/// process environment (keeps the logic pure and testable).
pub fn config_from_env_value(value: Option<&str>) -> Result<OllamaConfig, AppError> {
    match value {
        None => Ok(OllamaConfig {
            scheme: DEFAULT_OLLAMA_SCHEME.into(),
            host: DEFAULT_OLLAMA_HOST.into(),
            port: DEFAULT_OLLAMA_PORT,
            enabled: false,
        }),
        Some(raw) => {
            let parsed = parse_ollama_host(raw)?;
            Ok(OllamaConfig {
                scheme: parsed.scheme,
                host: parsed.host,
                port: parsed.port,
                enabled: true,
            })
        }
    }
}

/// Get the Ollama configuration, defaulting to OLLAMA_HOST env var.
#[tauri::command]
pub fn get_ollama_config() -> Result<OllamaConfig, AppError> {
    config_from_env_value(env::var("OLLAMA_HOST").ok().as_deref())
}

/// Check if an Ollama server is reachable.
#[tauri::command]
pub async fn check_ollama(config: OllamaConfig) -> Result<bool, AppError> {
    let url = endpoint_url(&config, "/api/tags")?;

    run_blocking(move || {
        let result = agent(Duration::from_secs(3), Some(Duration::from_secs(3)), None)
            .get(&url)
            .call();

        match result {
            Ok(_) => Ok(true),
            Err(e) => {
                // The command contract is a boolean ("down" renders as
                // "Cannot reach Ollama"), but keep the detail in the log so a
                // support report can distinguish refused from timed out.
                eprintln!("[check_ollama] {} unreachable: {}", url, e);
                Ok(false)
            }
        }
    })
    .await
}

/// List models from an Ollama server.
#[tauri::command]
pub async fn list_ollama_models(config: OllamaConfig) -> Result<Vec<OllamaModel>, AppError> {
    let url = endpoint_url(&config, "/api/tags")?;

    run_blocking(move || {
        let resp = agent(Duration::from_secs(5), Some(Duration::from_secs(5)), None)
            .get(&url)
            .call()
            .map_err(|e| map_ureq_error(&config, e))?;

        let body: serde_json::Value = resp
            .into_json()
            .map_err(|e| map_read_error("reading /api/tags response", e))?;

        parse_tags_response(&body)
    })
    .await
}

/// Generate a chat completion via Ollama's native `/api/chat` endpoint.
/// Messages are forwarded in Ollama's format (`role`/`content` objects).
#[tauri::command]
pub async fn ollama_chat(
    config: OllamaConfig,
    model: String,
    messages: Vec<serde_json::Value>,
    stream: bool,
) -> Result<serde_json::Value, AppError> {
    validate_ollama_model_name(&model)?;
    let url = endpoint_url(&config, "/api/chat")?;
    let body = build_chat_body(&model, &messages, stream);

    run_blocking(move || {
        // No overall deadline: generation time scales with response length and
        // hardware, so only a stalled read (120s without a byte) is a failure.
        let resp = agent(Duration::from_secs(10), None, Some(Duration::from_secs(120)))
            .post(&url)
            .set("Content-Type", "application/json")
            .send_json(body)
            .map_err(|e| map_ureq_error(&config, e))?;

        let text = resp
            .into_string()
            .map_err(|e| map_read_error("reading /api/chat response", e))?;

        parse_chat_response(&text, stream)
    })
    .await
}

/// Pull a model from the Ollama registry.
#[tauri::command]
pub async fn pull_ollama_model(
    config: OllamaConfig,
    model_name: String,
) -> Result<String, AppError> {
    validate_ollama_model_name(&model_name)?;
    let url = endpoint_url(&config, "/api/pull")?;
    let body = build_pull_body(&model_name);

    run_blocking(move || {
        // A pull is a multi-GB download: an overall deadline (the old 300s)
        // aborts legitimate transfers mid-download. Only stall on reads.
        let resp = agent(Duration::from_secs(10), None, Some(Duration::from_secs(120)))
            .post(&url)
            .set("Content-Type", "application/json")
            .send_json(body)
            .map_err(|e| map_ureq_error(&config, e))?;

        let result: serde_json::Value = resp
            .into_json()
            .map_err(|e| map_read_error("reading /api/pull response", e))?;

        Ok(result.to_string())
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg(scheme: &str, host: &str, port: u16) -> OllamaConfig {
        OllamaConfig {
            scheme: scheme.into(),
            host: host.into(),
            port,
            enabled: true,
        }
    }

    // ── OLLAMA_HOST parsing ──────────────────────────────────────────

    #[test]
    fn parses_plain_host_and_port() {
        let p = parse_ollama_host("127.0.0.1:11434").unwrap();
        assert_eq!(p.scheme, "http");
        assert_eq!(p.host, "127.0.0.1");
        assert_eq!(p.port, 11434);
    }

    #[test]
    fn parses_http_scheme_prefix() {
        let p = parse_ollama_host("http://gpu-box:8080").unwrap();
        assert_eq!(p.scheme, "http");
        assert_eq!(p.host, "gpu-box");
        assert_eq!(p.port, 8080);
    }

    #[test]
    fn https_without_port_defaults_to_443() {
        let p = parse_ollama_host("https://ollama.example.com").unwrap();
        assert_eq!(p.scheme, "https");
        assert_eq!(p.host, "ollama.example.com");
        assert_eq!(p.port, 443);
    }

    #[test]
    fn uppercase_scheme_is_accepted() {
        let p = parse_ollama_host("HTTPS://ollama.example.com:8443").unwrap();
        assert_eq!(p.scheme, "https");
        assert_eq!(p.port, 8443);
    }

    #[test]
    fn host_whitespace_and_trailing_slash_are_trimmed() {
        let p = parse_ollama_host("  http://127.0.0.1:11434/  ").unwrap();
        assert_eq!(p.host, "127.0.0.1");
        assert_eq!(p.port, 11434);
    }

    #[test]
    fn host_without_port_defaults_to_11434() {
        let p = parse_ollama_host("localhost").unwrap();
        assert_eq!(p.port, 11434);
    }

    #[test]
    fn bracketed_ipv6_with_port() {
        let p = parse_ollama_host("[::1]:11434").unwrap();
        assert_eq!(p.host, "::1");
        assert_eq!(p.port, 11434);
    }

    #[test]
    fn bare_ipv6_literal_keeps_host_intact() {
        // Regression: the old `rfind(':')` split turned "::1" into host ":"
        // and port 1.
        let p = parse_ollama_host("::1").unwrap();
        assert_eq!(p.host, "::1");
        assert_eq!(p.port, 11434);
    }

    #[test]
    fn invalid_ports_are_rejected_not_silently_defaulted() {
        // Regression: the old parser did `port_str.parse().unwrap_or(11434)`,
        // silently pointing the UI at the wrong port.
        for bad in ["host:99999", "host:abc", "host:0", "host:"] {
            assert!(
                matches!(parse_ollama_host(bad), Err(AppError::InvalidHost(_))),
                "OLLAMA_HOST {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn empty_and_scheme_only_values_are_rejected() {
        for bad in ["", "   ", "http://", "https://"] {
            assert!(
                matches!(parse_ollama_host(bad), Err(AppError::InvalidHost(_))),
                "OLLAMA_HOST {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn url_with_path_is_rejected() {
        for bad in ["http://host:11434/api", "host/foo", "host?x=1", "host#frag"] {
            assert!(
                matches!(parse_ollama_host(bad), Err(AppError::InvalidHost(_))),
                "OLLAMA_HOST {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn embedded_scheme_is_rejected() {
        assert!(matches!(
            parse_ollama_host("http://http://host:1234"),
            Err(AppError::InvalidHost(_))
        ));
    }

    // ── config_from_env_value ────────────────────────────────────────

    #[test]
    fn absent_env_gives_disabled_loopback_default() {
        let c = config_from_env_value(None).unwrap();
        assert_eq!(c.scheme, "http");
        assert_eq!(c.host, "127.0.0.1");
        assert_eq!(c.port, 11434);
        assert!(!c.enabled);
    }

    #[test]
    fn valid_env_enables_and_preserves_scheme() {
        let c = config_from_env_value(Some("https://ollama.example.com")).unwrap();
        assert!(c.enabled);
        assert_eq!(c.scheme, "https");
        assert_eq!(c.host, "ollama.example.com");
        assert_eq!(c.port, 443);
    }

    #[test]
    fn malformed_env_is_an_honest_error() {
        assert!(matches!(
            config_from_env_value(Some("host:not-a-port")),
            Err(AppError::InvalidHost(_))
        ));
    }

    // ── URL construction ─────────────────────────────────────────────

    #[test]
    fn builds_http_endpoint_url() {
        let url = endpoint_url(&cfg("http", "127.0.0.1", 11434), "/api/tags").unwrap();
        assert_eq!(url, "http://127.0.0.1:11434/api/tags");
    }

    #[test]
    fn builds_https_endpoint_url() {
        let url = endpoint_url(&cfg("https", "ollama.example.com", 443), "/api/chat").unwrap();
        assert_eq!(url, "https://ollama.example.com:443/api/chat");
    }

    #[test]
    fn ipv6_hosts_are_bracketed_in_urls() {
        assert_eq!(
            endpoint_url(&cfg("http", "::1", 11434), "/api/tags").unwrap(),
            "http://[::1]:11434/api/tags"
        );
        // Brackets already present (round-tripped through the UI) normalize too.
        assert_eq!(
            endpoint_url(&cfg("http", "[::1]", 11434), "/api/tags").unwrap(),
            "http://[::1]:11434/api/tags"
        );
    }

    #[test]
    fn ui_host_with_scheme_is_rejected() {
        // Typing "http://127.0.0.1" into the host field used to produce
        // "http://http://127.0.0.1:11434/..." and a silent "unreachable".
        assert!(matches!(
            endpoint_url(&cfg("http", "http://127.0.0.1", 11434), "/api/tags"),
            Err(AppError::InvalidHost(_))
        ));
    }

    #[test]
    fn ui_host_with_path_space_or_embedded_port_is_rejected() {
        for bad in ["127.0.0.1/api", "127.0.0.1 x", "", ":11434", "127.0.0.1:11434"] {
            assert!(
                matches!(
                    endpoint_url(&cfg("http", bad, 11434), "/api/tags"),
                    Err(AppError::InvalidHost(_))
                ),
                "host {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn unsupported_scheme_is_rejected() {
        assert!(matches!(
            endpoint_url(&cfg("ftp", "host", 21), "/api/tags"),
            Err(AppError::InvalidUrl(_))
        ));
    }

    #[test]
    fn empty_scheme_defaults_to_http() {
        assert_eq!(
            endpoint_url(&cfg("", "127.0.0.1", 11434), "/api/tags").unwrap(),
            "http://127.0.0.1:11434/api/tags"
        );
    }

    #[test]
    fn port_zero_is_rejected() {
        assert!(matches!(
            endpoint_url(&cfg("http", "127.0.0.1", 0), "/api/tags"),
            Err(AppError::InvalidHost(_))
        ));
    }

    // ── IPC serde contract ───────────────────────────────────────────

    #[test]
    fn config_decodes_when_frontend_omits_scheme() {
        // The Svelte form sends { host, port, enabled } back through invoke().
        let c: OllamaConfig =
            serde_json::from_value(json!({"host": "h", "port": 1, "enabled": true})).unwrap();
        assert_eq!(c.scheme, "http");
    }

    #[test]
    fn config_round_trips_scheme() {
        let c = cfg("https", "h", 443);
        let val = serde_json::to_value(&c).unwrap();
        assert_eq!(val["scheme"], "https");
        let back: OllamaConfig = serde_json::from_value(val).unwrap();
        assert_eq!(back.scheme, "https");
    }

    #[test]
    fn errors_reach_the_frontend_as_plain_message_strings() {
        // The Svelte error banners render `String(e)` from the rejected invoke
        // promise. A derived-enum serde shape made tuple variants arrive as
        // {"Variant": "..."} and render as "[object Object]"; the Display-based
        // Serialize impl on AppError must keep every error a plain string.
        let val = serde_json::to_value(AppError::OllamaUnreachable("127.0.0.1:1: refused".into()))
            .unwrap();
        assert_eq!(val, json!("Ollama server unreachable: 127.0.0.1:1: refused"));

        let val =
            serde_json::to_value(AppError::InvalidModelName("bad name".into())).unwrap();
        assert_eq!(val, json!("Invalid model name: bad name"));
    }

    // ── model listing ────────────────────────────────────────────────

    #[test]
    fn parses_tags_response_models() {
        let body = json!({
            "models": [
                {
                    "name": "llama3:8b",
                    "size": 4_661_225_472u64,
                    "digest": "sha256:abc",
                    "modified_at": "2024-05-01T12:00:00Z"
                }
            ]
        });
        let models = parse_tags_response(&body).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "llama3:8b");
        assert_eq!(models[0].size, 4_661_225_472);
        assert_eq!(models[0].digest, "sha256:abc");
    }

    #[test]
    fn missing_models_key_is_an_error_not_an_empty_list() {
        // Regression: `unwrap_or_default()` reported "connected, 0 models"
        // for any response it did not understand.
        assert!(matches!(
            parse_tags_response(&json!({"error": "something else"})),
            Err(AppError::OllamaInvalidResponse(_))
        ));
        assert!(matches!(
            parse_tags_response(&json!({"models": null})),
            Err(AppError::OllamaInvalidResponse(_))
        ));
    }

    #[test]
    fn empty_models_array_is_valid() {
        assert_eq!(parse_tags_response(&json!({"models": []})).unwrap().len(), 0);
    }

    #[test]
    fn entries_without_name_are_skipped_but_optionals_default() {
        let body = json!({
            "models": [
                {"size": 5},
                {"name": "mistral", "size": 3.0e9}
            ]
        });
        let models = parse_tags_response(&body).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "mistral");
        assert_eq!(models[0].size, 3_000_000_000);
        assert_eq!(models[0].digest, "");
        assert_eq!(models[0].modified_at, "");
    }

    // ── chat response parsing ────────────────────────────────────────

    #[test]
    fn non_streaming_chat_parses_single_json_document() {
        let text = r#"{"model":"llama3","message":{"role":"assistant","content":"hi"},"done":true}"#;
        let v = parse_chat_response(text, false).unwrap();
        assert_eq!(v["message"]["content"], "hi");
    }

    #[test]
    fn streaming_chat_returns_last_ndjson_chunk() {
        // Regression: `into_json()` on a streaming response fails with
        // "trailing characters" because Ollama emits one JSON object per line.
        let text = "\
{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"h\"},\"done\":false}\n\
{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"i\"},\"done\":false}\n\
{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"hi\"},\"done\":true}\n";
        let v = parse_chat_response(text, true).unwrap();
        assert_eq!(v["message"]["content"], "hi");
        assert_eq!(v["done"], true);
    }

    #[test]
    fn streaming_chat_tolerates_blank_lines() {
        let text = "\n{\"done\":true}\n\n";
        assert_eq!(parse_chat_response(text, true).unwrap()["done"], true);
    }

    #[test]
    fn malformed_chat_json_is_an_honest_error() {
        assert!(matches!(
            parse_chat_response("not json", false),
            Err(AppError::OllamaInvalidResponse(_))
        ));
        assert!(matches!(
            parse_chat_response("", true),
            Err(AppError::OllamaInvalidResponse(_))
        ));
        assert!(matches!(
            parse_chat_response("{\"a\":1}\nbroken line\n", true),
            Err(AppError::OllamaInvalidResponse(_))
        ));
    }

    // ── request bodies ───────────────────────────────────────────────

    #[test]
    fn pull_body_requests_non_streaming_response() {
        // Regression: without `stream: false`, Ollama answers /api/pull with
        // NDJSON progress lines and the single-value JSON read always failed.
        let body = build_pull_body("llama3:8b");
        assert_eq!(body["name"], "llama3:8b");
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn chat_body_forwards_model_messages_and_stream_flag() {
        let messages = vec![json!({"role": "user", "content": "hi"})];
        let body = build_chat_body("llama3", &messages, false);
        assert_eq!(body["model"], "llama3");
        assert_eq!(body["messages"], json!(messages));
        assert_eq!(body["stream"], false);
    }

    // ── model name validation ────────────────────────────────────────

    #[test]
    fn accepts_ollama_model_references() {
        for good in [
            "llama3",
            "llama3:8b",
            "library/llama3:70b",
            "llama3@sha256:0123abcd",
            "qwen2.5-coder_7b",
        ] {
            assert!(
                validate_ollama_model_name(good).is_ok(),
                "model {good:?} should be accepted"
            );
        }
    }

    #[test]
    fn rejects_malformed_model_names() {
        for bad in ["", "   ", "-rm", "llama 3", "llama3;rm", "llama3\n"] {
            assert!(
                matches!(
                    validate_ollama_model_name(bad),
                    Err(AppError::InvalidModelName(_))
                ),
                "model {bad:?} should be rejected"
            );
        }
    }
}
