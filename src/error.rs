//! Crate-wide error type.

use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// A field was requested that has not been registered.
    UnknownField(String),
    /// A field was registered twice with incompatible layouts.
    FieldConflict(String),
    /// Invalid field / kernel identifier (must be a valid WGSL identifier fragment).
    InvalidName(String),
    /// Mesh or data inconsistency.
    Mesh(String),
    /// Input file problem; the message starts with `file:line:`.
    Input(String),
    /// An element block references a kernel that no plugin provides.
    UnknownKernel(String),
    /// A constitutive law is not written for the kinematics' strain measure.
    Kinematics(String),
    /// GPU adapter / device / shader / buffer problem.
    Gpu(String),
    /// The buffers do not fit into the memory of the GPU.
    GpuMemory(String),
    /// Linear solver failed to converge.
    Solver(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnknownField(n) => write!(f, "unknown field '{n}'"),
            Error::FieldConflict(m) => write!(f, "field conflict: {m}"),
            Error::InvalidName(n) => write!(f, "invalid identifier '{n}'"),
            Error::Mesh(m) => write!(f, "mesh error: {m}"),
            Error::Input(m) => write!(f, "input error: {m}"),
            Error::UnknownKernel(n) => write!(f, "no plugin provides element kernel '{n}'"),
            Error::Kinematics(m) => write!(f, "kinematics error: {m}"),
            Error::Gpu(m) => write!(f, "GPU error: {m}"),
            Error::GpuMemory(m) => write!(f, "out of GPU memory: {m}"),
            Error::Solver(m) => write!(f, "solver error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Identifiers end up inside generated WGSL, so they must be `[A-Za-z_][A-Za-z0-9_]*`
/// and must not start with `__` (reserved in WGSL).
pub(crate) fn validate_ident(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let ok_first = matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_');
    let ok_rest = name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if ok_first && ok_rest && !name.starts_with("__") {
        Ok(())
    } else {
        Err(Error::InvalidName(name.to_string()))
    }
}
