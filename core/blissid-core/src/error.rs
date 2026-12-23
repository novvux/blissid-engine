// SPDX-License-Identifier: GPL-3.0-or-later
//! Error types returned by the public API.

use thiserror::Error;

/// Errors raised by parsing, exporting or optional audio analysis.
#[derive(Debug, Error)]
pub enum CoreError {
    /// A portable recommendation document was not valid JSON.
    #[error("invalid portable recommendations JSON: {0}")]
    PortableJson(#[from] serde_json::Error),
    /// A portable document declared a version this crate does not understand.
    #[error("unsupported portable recommendations version {version} (expected {expected})")]
    PortableVersion {
        /// Version found in the document.
        version: i32,
        /// Version implemented by this crate.
        expected: i32,
    },
    /// A request referenced data that is structurally invalid.
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    /// Audio decoding or feature extraction failed (only with the `analysis` feature).
    #[error("audio analysis failed: {0}")]
    Analysis(String),
}

/// Convenience alias for fallible core operations.
pub type CoreResult<T> = Result<T, CoreError>;
