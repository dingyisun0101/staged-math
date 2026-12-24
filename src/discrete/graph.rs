//! Stable undirected adjacency for synchronous boolean fields.
use num_traits::Float;
use std::collections::HashSet;

/// Apply either the original weighted sum or a normalization by total degree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reduction {
    /// Sum contributions from selected neighbors.
    Sum,
    /// Divide by the number of incident edges, including inactive neighbors.
    DegreeMean,
}

/// A malformed graph, incompatible field or unrepresentable reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GraphError(pub &'static str);
impl core::fmt::Display for GraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for GraphError {}

/// A simple, weighted graph. Each row retains the caller's edge addition order.
#[derive(Clone, Debug)]
pub struct NeighborGraph<F> {
    offsets: Vec<usize>,
    entries: Vec<(usize, F)>,
}
impl<F: Float> NeighborGraph<F> {
    /// Build once from zero-based, unordered pairs. Reject loops, duplicate
    /// pairs, invalid endpoints and nonfinite weights. Isolates are allowed.
    pub fn new(nodes: usize, edges: &[(usize, usize, F)]) -> Result<Self, GraphError> {
        if nodes == 0 || nodes >= isize::MAX as usize / size_of::<usize>() {
            return Err(GraphError("invalid node count"));
        }
        let mut offsets = vec![0usize; nodes + 1];
        let mut seen = HashSet::with_capacity(edges.len());
        for &(a, b, w) in edges {
            if a >= nodes
                || b >= nodes
                || a == b
                || !w.is_finite()
                || !seen.insert((a.min(b), a.max(b)))
            {
                return Err(GraphError("invalid or duplicate edge"));
            }
            offsets[a + 1] += 1;
            offsets[b + 1] += 1;
        }
        drop(seen);
        for i in 0..nodes {
            offsets[i + 1] += offsets[i];
        }
        let mut next = offsets[..nodes].to_vec();
        let mut entries = vec![(0, F::zero()); offsets[nodes]];
        for &(a, b, w) in edges {
            entries[next[a]] = (b, w);
            entries[next[b]] = (a, w);
            next[a] += 1;
            next[b] += 1;
        }
        Ok(Self { offsets, entries })
    }
    /// Number of vertices, including isolates.
    pub fn nodes(&self) -> usize {
        self.offsets.len() - 1
    }
    /// Write every vertex's reduction into caller-owned scratch. Isolates
    /// yield zero. Discard scratch after an arithmetic error.
    pub fn reduce(
        &self,
        active: &[bool],
        mode: Reduction,
        out: &mut [F],
    ) -> Result<(), GraphError> {
        if active.len() != self.nodes() || out.len() != self.nodes() {
            return Err(GraphError("node field length mismatch"));
        }
        for (v, y) in out.iter_mut().enumerate() {
            let row = &self.entries[self.offsets[v]..self.offsets[v + 1]];
            let mut sum = F::zero();
            for &(j, w) in row {
                if active[j] {
                    sum = sum + w;
                }
            }
            if mode == Reduction::DegreeMean && !row.is_empty() {
                sum = sum / F::from(row.len()).ok_or(GraphError("degree out of range"))?;
            }
            if !sum.is_finite() {
                return Err(GraphError("nonfinite neighborhood sum"));
            }
            *y = sum;
        }
        Ok(())
    }
}
