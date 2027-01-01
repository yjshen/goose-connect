//! All unsupported requests use this numbered rejection path.
use tonic::{Status, metadata::MetadataValue};

const PHASE: &str = "goose-phase";

pub(crate) fn unsupported(id: &'static str, what: impl std::fmt::Display) -> Status {
    let mut status = crate::errors::unsupported_status(id, what.to_string());
    status.metadata_mut().insert(PHASE, MetadataValue::from_static("plan"));
    status
}

// Record the observed stage independently of the refusal ID.
pub(crate) fn runtime(mut status: Status) -> Status {
    if status.metadata().contains_key(PHASE) {
        status.metadata_mut().insert(PHASE, MetadataValue::from_static("runtime"));
    }
    status
}

pub(crate) fn is_unsupported(status: &Status) -> bool {
    status.metadata().contains_key(PHASE)
}
