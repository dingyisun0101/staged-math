//! Selection of ranked pair occurrences under per-vertex degree bounds.

use crate::{Pair, PairMode, blossom::Blossom};
use std::{error, fmt};

/// The order of the input expresses preference, most preferred first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatchingRule {
    /// Accept each occurrence that fits at its turn.
    Priority,
    /// Maximize the number accepted, preferring inclusion at the first
    /// differing rank among solutions of equal size.
    MaximumCardinality,
}

/// Remaining capacity at one vertex. Directed pairs use both the incident
/// limit and the relevant role limit. Unordered pairs use only incident limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DegreeLimits {
    /// Maximum number of incident occurrences.
    pub incident: u64,
    /// Maximum number of directed occurrences starting here.
    pub outgoing: u64,
    /// Maximum number of directed occurrences ending here.
    pub incoming: u64,
}

impl DegreeLimits {
    /// Bound the total degree with no additional role limits.
    pub const fn incident(incident: u64) -> Self {
        Self {
            incident,
            outgoing: u64::MAX,
            incoming: u64::MAX,
        }
    }
}

impl Default for DegreeLimits {
    fn default() -> Self {
        Self::incident(u64::MAX)
    }
}

/// Invalid indices or insufficient space for selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatchingError {
    /// Lowest endpoint outside the supplied vertex set.
    MissingEndpoint(usize),
    /// The requested objective or table sizes exceed a bounded workspace.
    WorkspaceExceeded,
    /// The workspace size cannot be represented or allocated.
    AllocationFailed,
}

impl fmt::Display for MatchingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEndpoint(i) => write!(f, "missing degree limits for vertex {i}"),
            Self::WorkspaceExceeded => f.write_str("matching workspace bound exceeded"),
            Self::AllocationFailed => f.write_str("cannot allocate matching workspace"),
        }
    }
}
impl error::Error for MatchingError {}

pub(super) fn resize<T: Clone>(v: &mut Vec<T>, len: usize, value: T) -> Result<(), MatchingError> {
    v.try_reserve(len.saturating_sub(v.len()))
        .map_err(|_| MatchingError::AllocationFailed)?;
    v.resize(len, value);
    Ok(())
}

// Count and reserve from one table description. A size query touches only
// empty vectors and never constructs the graph or a representative input.
pub(super) struct Tables {
    reserve: bool,
    bytes: usize,
}

impl Tables {
    pub(super) fn table<T>(
        &mut self,
        values: &mut Vec<T>,
        len: usize,
    ) -> Result<(), MatchingError> {
        use MatchingError::AllocationFailed;
        let size = std::alloc::Layout::array::<T>(len)
            .map_err(|_| AllocationFailed)?
            .size();
        self.bytes = self.bytes.checked_add(size).ok_or(AllocationFailed)?;
        if self.reserve {
            values
                .try_reserve_exact(len)
                .map_err(|_| AllocationFailed)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    rule: MatchingRule,
    vertices: usize,
    pairs: usize,
}

/// Reusable native matching workspace. Priority selection needs only
/// the output mask and a copy of the degree bounds.
#[derive(Default)]
pub struct PairMatcher {
    bounds: Option<Bounds>,
    remaining: Vec<DegreeLimits>,
    selected: Vec<bool>,
    trial: Vec<bool>,
    graph: Blossom,
}

impl PairMatcher {
    /// Worst-case logical bytes for [Self::bounded]. The exact solver needs
    /// space for the two sides and at most two incident slots per occurrence.
    pub fn storage_bytes(
        rule: MatchingRule,
        vertices: usize,
        pairs: usize,
    ) -> Result<usize, MatchingError> {
        Self::default().layout(rule, vertices, pairs, false)
    }

    /// Reserve scratch up front. The maximum-cardinality layout also supports
    /// priority. Larger inputs or a stronger rule fail before any buffer grows.
    /// Use [Self::default] when on-demand growth is appropriate.
    pub fn bounded(
        rule: MatchingRule,
        vertices: usize,
        pairs: usize,
    ) -> Result<Self, MatchingError> {
        let mut work = Self::default();
        work.layout(rule, vertices, pairs, true)?;
        work.bounds = Some(Bounds {
            rule,
            vertices,
            pairs,
        });
        Ok(work)
    }

    fn layout(
        &mut self,
        rule: MatchingRule,
        vertices: usize,
        pairs: usize,
        reserve: bool,
    ) -> Result<usize, MatchingError> {
        let mut tables = Tables { reserve, bytes: 0 };
        tables.table(&mut self.remaining, vertices)?;
        tables.table(&mut self.selected, pairs)?;
        if rule == MatchingRule::MaximumCardinality {
            tables.table(&mut self.trial, pairs)?;
            self.graph.layout(&mut tables, vertices, pairs)?;
        }
        Ok(tables.bytes)
    }

    /// Return one flag per ranked occurrence, including repeated pairs.
    /// Capacity and ranking are borrowed unchanged. Every call starts afresh.
    ///
    /// ```
    /// use staged_math::{DegreeLimits, MatchingRule, PairMatcher, PairMode};
    /// let edge = |a,b| PairMode::Unordered.pair(a,b).unwrap();
    /// let ranked = [edge(1,2), edge(0,1), edge(2,3)];
    /// let limits = [DegreeLimits::incident(1); 4];
    /// let mut matcher = PairMatcher::default();
    /// assert_eq!(matcher.select(MatchingRule::Priority, &limits, &ranked)?,
    ///            &[true, false, false]);
    /// assert_eq!(matcher.select(MatchingRule::MaximumCardinality, &limits, &ranked)?,
    ///            &[false, true, true]);
    /// # Ok::<(), staged_math::MatchingError>(())
    /// ```
    pub fn select(
        &mut self,
        rule: MatchingRule,
        limits: &[DegreeLimits],
        ranked: &[Pair],
    ) -> Result<&[bool], MatchingError> {
        if let Some(b) = self.bounds
            && (limits.len() > b.vertices
                || ranked.len() > b.pairs
                || (b.rule == MatchingRule::Priority && rule != b.rule))
        {
            return Err(MatchingError::WorkspaceExceeded);
        }
        if let Some(i) = ranked
            .iter()
            .flat_map(|p| p.endpoints())
            .filter(|&i| i >= limits.len())
            .min()
        {
            return Err(MatchingError::MissingEndpoint(i));
        }
        resize(&mut self.remaining, limits.len(), DegreeLimits::default())?;
        self.remaining.copy_from_slice(limits);
        resize(&mut self.selected, ranked.len(), false)?;
        let mut conflict = false;
        for (&pair, chosen) in ranked.iter().zip(&mut self.selected) {
            *chosen = take(&mut self.remaining, pair);
            conflict |= !*chosen && fits(limits, pair);
        }
        // An improvement consumes at least two free sites in total. Both
        // can be on the same vertex after rerouting existing choices.
        if rule == MatchingRule::MaximumCardinality && conflict && self.has_two_sites() {
            self.remaining.copy_from_slice(limits);
            self.maximize(ranked)?;
        }
        Ok(&self.selected)
    }

    fn has_two_sites(&self) -> bool {
        let mut free = self
            .remaining
            .iter()
            .map(|v| v.incident)
            .filter(|&n| n != 0);
        free.next().is_some_and(|n| n >= 2 || free.next().is_some())
    }

    // Maintain a witness for the largest completion of the fixed prefix.
    // Greedy already wins every tie if it attains that cardinality.
    fn maximize(&mut self, ranked: &[Pair]) -> Result<(), MatchingError> {
        let greedy = self.selected.iter().filter(|&&v| v).count();
        resize(&mut self.trial, ranked.len(), false)?;
        let mut need = self
            .graph
            .solve(&self.remaining, ranked, usize::MAX, &mut self.trial)?;
        if need == greedy {
            return Ok(());
        }
        std::mem::swap(&mut self.selected, &mut self.trial);
        for (i, &pair) in ranked.iter().enumerate() {
            if need == 0 {
                break;
            }
            if !take(&mut self.remaining, pair) {
                continue;
            }
            if !self.selected[i] {
                // Keep this occurrence iff a suffix can still reach the optimum.
                let suffix = i + 1;
                let found = self.graph.solve(
                    &self.remaining,
                    &ranked[suffix..],
                    need - 1,
                    &mut self.trial[suffix..],
                )?;
                if found < need - 1 {
                    restore(&mut self.remaining, pair);
                    continue;
                }
                self.selected[i] = true;
                self.selected[suffix..].copy_from_slice(&self.trial[suffix..]);
            }
            need -= 1;
        }
        debug_assert_eq!(need, 0);
        Ok(())
    }
}

fn fits(limits: &[DegreeLimits], pair: Pair) -> bool {
    let [a, b] = pair.endpoints();
    limits[a].incident != 0
        && limits[b].incident != 0
        && (pair.mode() == PairMode::Unordered
            || (limits[a].outgoing != 0 && limits[b].incoming != 0))
}

fn take(limits: &mut [DegreeLimits], pair: Pair) -> bool {
    if !fits(limits, pair) {
        return false;
    }
    let [a, b] = pair.endpoints();
    limits[a].incident -= 1;
    limits[b].incident -= 1;
    if pair.mode() == PairMode::Directed {
        limits[a].outgoing -= 1;
        limits[b].incoming -= 1;
    }
    true
}

fn restore(limits: &mut [DegreeLimits], pair: Pair) {
    let [a, b] = pair.endpoints();
    limits[a].incident += 1;
    limits[b].incident += 1;
    if pair.mode() == PairMode::Directed {
        limits[a].outgoing += 1;
        limits[b].incoming += 1;
    }
}
