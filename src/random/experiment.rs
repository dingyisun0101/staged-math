//! Stream assignments are resolved before dispatch and immutable during runs.
use super::{IndexedRng, RandomError, domain};
use std::collections::{BTreeMap, BTreeSet};

/// Reserved purpose used only to derive v1 per-replicate seeds.
const DERIVATION: &str = "staged_math.experiment.stream.v1";

/// One case and replicate. All replicates of a case must use the same policy.
#[derive(Clone, Copy, Debug)]
pub struct Stream<'a> {
    case: &'a str,
    replicate: u64,
    group: Option<&'a str>,
}

impl<'a> Stream<'a> {
    /// Separate stream for this case and replicate.
    pub const fn independent(case: &'a str, replicate: u64) -> Self {
        Self {
            case,
            replicate,
            group: None,
        }
    }

    /// Share corresponding indexed draws across all cases with this group
    /// and replicate. Different replicates still receive different seeds.
    pub const fn paired(case: &'a str, replicate: u64, group: &'a str) -> Self {
        Self {
            case,
            replicate,
            group: Some(group),
        }
    }
}

/// A purpose for an indexed step, including any reserved application domains.
#[derive(Clone, Copy, Debug)]
pub struct Purpose<'a> {
    name: &'a str,
    id: u64,
}

impl<'a> Purpose<'a> {
    /// Compute the stable domain number from a fully qualified name.
    pub const fn named(name: &'a str) -> Self {
        Self::fixed(name, domain(name))
    }

    /// Register an existing numeric purpose, e.g. a historical physics domain.
    pub const fn fixed(name: &'a str, id: u64) -> Self {
        Self { name, id }
    }
}

/// One case's sharing rule and the resolved seeds of its declared replicates.
pub(super) struct Case {
    pub group: Option<String>,
    pub seeds: BTreeMap<u64, u64>,
}

/// Immutable experiment-wide mapping of logical stream identities to seeds.
/// Indexing and name validation happen at setup, outside the sampling loop.
/// Save [Self::record] with the model, precision and sampling configuration.
pub struct ExperimentRng {
    pub(super) root: u64,
    pub(super) cases: BTreeMap<String, Case>,
    pub(super) purposes: BTreeMap<String, u64>,
}

/// Names are exact, unnormalized UTF-8. Control characters include the record
/// field and line delimiters, so accepted names can be recorded verbatim.
fn check_name(name: &str) -> Result<(), RandomError> {
    if name.is_empty() || name.trim() != name || name.chars().any(char::is_control) {
        Err(RandomError::InvalidName)
    } else {
        Ok(())
    }
}

impl ExperimentRng {
    /// Resolve all stream assignments and check name, domain and seed
    /// collisions before publishing any of them. Include the application's
    /// reserved purposes alongside its active purposes.
    pub fn splitmix64_v1<'a>(
        root: u64,
        streams: impl IntoIterator<Item = Stream<'a>>,
        purposes: impl IntoIterator<Item = Purpose<'a>>,
    ) -> Result<Self, RandomError> {
        let mut names = BTreeMap::new();
        let mut numbers = BTreeSet::from([domain(DERIVATION)]);
        for Purpose { name, id } in purposes {
            check_name(name)?;
            if name == DERIVATION
                || !numbers.insert(id)
                || names.insert(name.to_owned(), id).is_some()
            {
                return Err(RandomError::PurposeCollision);
            }
        }

        let prefix = IndexedRng::splitmix64_v1(root).at(0, domain(DERIVATION));
        let mut identities = BTreeMap::new();
        let mut owners = BTreeMap::new();
        let mut cases = BTreeMap::new();
        for Stream {
            case,
            replicate,
            group,
        } in streams
        {
            check_name(case)?;
            let (tag, label) = match group {
                None => (0, case),
                Some(name) => {
                    check_name(name)?;
                    (1, name)
                }
            };
            let entry = cases.entry(case.to_owned()).or_insert_with(|| Case {
                group: group.map(str::to_owned),
                seeds: BTreeMap::new(),
            });
            if entry.group.as_deref() != group {
                return Err(RandomError::InconsistentPairing);
            }
            // Reject even a name collision between disjoint replicate sets.
            let id = domain(label);
            if identities
                .insert((tag, id), label)
                .is_some_and(|old| old != label)
            {
                return Err(RandomError::StreamCollision);
            }
            let seed = prefix.event(tag, id).word(replicate);
            if entry.seeds.insert(replicate, seed).is_some() {
                return Err(RandomError::DuplicateStream);
            }
            let owner = (tag, id, replicate);
            if owners.insert(seed, owner).is_some_and(|old| old != owner) {
                return Err(RandomError::StreamCollision);
            }
        }
        if cases.is_empty() {
            return Err(RandomError::EmptyExperiment);
        }
        Ok(Self {
            root,
            cases,
            purposes: names,
        })
    }

    /// Root seed supplied for this experiment.
    pub fn root_seed(&self) -> u64 {
        self.root
    }

    /// Resolve the case and replicate before numerical execution. An omitted
    /// stream never receives an automatically generated replacement seed.
    pub fn stream(&self, case: &str, replicate: u64) -> Result<IndexedRng, RandomError> {
        self.cases
            .get(case)
            .and_then(|c| c.seeds.get(&replicate))
            .copied()
            .map(IndexedRng::splitmix64_v1)
            .ok_or(RandomError::UnknownStream)
    }

    /// Look up a declared numeric purpose once, before the step loop.
    pub fn purpose(&self, name: &str) -> Result<u64, RandomError> {
        self.purposes
            .get(name)
            .copied()
            .ok_or(RandomError::UnknownPurpose)
    }
}
