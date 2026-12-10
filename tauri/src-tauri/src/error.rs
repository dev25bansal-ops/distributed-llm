/// Structured error type for all Tauri commands.
/// Implements Serialize so Tauri can send it to the frontend as JSON.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("Python not found. Install Python 3.8+ or activate your virtual environment.")]
    PythonNotFound,

    #[error("distllm package not installed. Run: pip install distributed-llm")]
    PackageNotFound,

    #[error("Cluster is already running")]
    ClusterAlreadyRunning,

    #[error("Already connected to a cluster")]
    AlreadyConnected,

    #[error("Not connected to any cluster")]
    NotConnected,

    #[error("Failed to start process: {0}")]
    SpawnFailed(String),

    #[error("Download already in progress for {0}")]
    DownloadInProgress(String),

    #[error("Download failed: {0}")]
    DownloadFailed(String),

    #[error("Could not reach the coordinator. Is it running?")]
    ApiUnreachable,

    /// The coordinator answered, but rejected our credential (HTTP 401).
    /// Kept distinct from `ApiUnreachable` so the user is told to fix the key
    /// (`DISTLLM_API_KEY` / `.distllm/api_key`) instead of being told the
    /// server is down when it is running fine.
    #[error("Coordinator authentication failed: {0}")]
    AuthFailed(String),

    #[error("Coordinator returned invalid data")]
    ApiInvalidResponse,

    /// The coordinator answered, but with a non-2xx status. Carries the raw
    /// response body so the caller can surface the server's own message
    /// (`{"error": {...}}` / `{"error": "..."}` / `{"detail": "..."}`)
    /// instead of claiming the coordinator is unreachable.
    #[error("Coordinator returned HTTP {0}: {1}")]
    ApiStatus(u16, String),

    #[error("Invalid model name: {0}")]
    InvalidModelName(String),

    #[error("Invalid host: {0}")]
    InvalidHost(String),

    #[error("Invalid URL: {0}")]
    InvalidUrl(String),

    #[error("Ollama server unreachable: {0}")]
    OllamaUnreachable(String),

    #[error("Ollama returned an unusable response: {0}")]
    OllamaInvalidResponse(String),

    #[error("GPU metrics unavailable: {0}")]
    GpuError(String),

    #[error("CLI error: {0}")]
    CliError(String),

    #[error("Internal error: {0}")]
    Internal(String),
}

// Tauri serializes command errors with serde. Deriving Serialize on an enum
// sends tuple variants as {"Variant": "detail"} and unit variants as bare
// "Variant"; the Svelte UI renders errors with `String(e)`, so every tuple
// variant (InvalidModelName, InvalidHost, ...) showed up as "[object Object]".
// Serializing the Display message keeps the wire format a plain string — the
// error text the user actually needs to see.
impl serde::Serialize for AppError {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

// Tauri requires command errors to implement Into<String>
impl From<AppError> for String {
    fn from(err: AppError) -> Self {
        err.to_string()
    }
}

// Backward compatibility: allow converting old ApiError-style strings
impl From<String> for AppError {
    fn from(msg: String) -> Self {
        AppError::Internal(msg)
    }
}
