//! All unsupported requests use this numbered rejection path.
use tonic::Status;

pub(crate) fn unsupported(id: &'static str, what: impl std::fmt::Display) -> Status {
    crate::errors::unsupported_status(id, what.to_string())
}
