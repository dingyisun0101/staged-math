//! Configuration errors are reported before any simulation uses the streams.
use std::fmt;

/// Checked failures during stream assignment, replay and sampling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RandomError {
    /// No case and replicate were declared.
    EmptyExperiment,
    /// A name was empty, contained a control character or had surrounding whitespace.
    InvalidName,
    /// A case and replicate appeared more than once.
    DuplicateStream,
    /// The requested sharing policy conflicts with the case declaration.
    InconsistentPairing,
    /// Different logical stream identities resolved to a common numeric ID or seed.
    StreamCollision,
    /// A purpose name or number was registered more than once.
    PurposeCollision,
    /// The experiment does not declare this case and replicate.
    UnknownStream,
    /// A paired case cannot expose a generator with unrestricted sampling.
    PairedSamplerRequired,
    /// The declared purpose, width, parameter or normal transform differs.
    IncompatibleSampler,
    /// The requested execution backend cannot reproduce the paired transform.
    IncompatiblePlacement,
    /// No purpose with the requested name was registered.
    UnknownPurpose,
    /// The requested mapping version, generator or seed encoding is unsupported.
    UnsupportedVersion,
    /// A record is incomplete, inconsistent or noncanonical.
    InvalidRecord,
    /// A bounded draw would wrap its rejection counter.
    DrawExhausted,
}

impl fmt::Display for RandomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RandomError {}
