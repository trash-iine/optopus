//! Error types for the optopus library.

/// The unified error type for optopus.
///
/// Represents errors that can occur during heuristic execution or instance loading.
#[derive(Debug, thiserror::Error)]
pub enum OptError {
    /// A user-facing configuration error (e.g., invalid benchmark settings).
    #[error("Config error: {0}")]
    Config(String),

    /// An I/O error (e.g., file not found or read failure).
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// A TOML deserialization error.
    ///
    /// The underlying `toml::de::Error` carries line / column context, so
    /// most callers can simply `?`-propagate without wrapping. When a file
    /// path is meaningful, wrap with [`OptError::Config`] (or build a richer
    /// variant) at the call site.
    #[error("TOML parse error: {0}")]
    TomlDe(#[from] toml::de::Error),

    /// A TOML serialization error.
    #[error("TOML serialize error: {0}")]
    TomlSer(#[from] toml::ser::Error),

    /// A file loading/parsing error with structured context.
    /// `line == 0` means the error is not specific to a line (e.g., file-level validation).
    #[error("{}", display_file_load(.path, .line, .detail))]
    FileLoad {
        /// The file, as the caller named it.
        path: String,
        /// The 1-based line the error is on, or 0 when it is about the file
        /// as a whole.
        line: usize,
        /// What was wrong, naming the value that was expected.
        detail: String,
    },

    /// An invalid search state (e.g., empty neighborhood).
    #[error("Invalid state: {0}")]
    InvalidState(String),
}

fn display_file_load(path: &str, line: &usize, detail: &str) -> String {
    if *line == 0 {
        format!("{path}: {detail}")
    } else {
        format!("{path}: line {line}: {detail}")
    }
}
