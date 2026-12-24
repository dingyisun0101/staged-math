//! Exact cardinality oracle for ranked matching. Reduce each occurrence to
//! two mutually paired sides. Augmenting paths start and end at free slots,
//! so a side is always paired, either internally or to a slot at its endpoint.
//! Each augmentation replaces one internal pair by two occupied slots in net.

use crate::{DegreeLimits, MatchingError, Pair, PairMode, matching::resize};
use MatchingError::AllocationFailed;

const NONE: usize = usize::MAX;

#[derive(Clone, Copy, Default)]
struct Bucket {
    degree: usize,
    start: usize,
    end: usize,
    head: usize,
}

#[derive(Clone, Copy, Default)]
struct Side {
    start: usize,
    end: usize,
    next: usize,
}

#[derive(Clone, Copy, Default)]
struct Node {
    mate: usize,
    parent: usize,
    base: usize,
    outer: bool,
    seen: bool,
    marked: bool,
}

/// Store ranges and incidence lists instead of expanding every side-slot arc.
#[derive(Default)]
pub(super) struct Blossom {
    buckets: Vec<Bucket>,
    sides: Vec<Side>,
    slot_heads: Vec<usize>,
    nodes: Vec<Node>,
    queue: Vec<usize>,
    touched: Vec<usize>,
}

// A bound wider than usize can never constrain a representable degree.
fn clipped(limit: u64, degree: usize) -> usize {
    usize::try_from(limit).map_or(degree, |n| n.min(degree))
}

impl Blossom {
    // Every side contributes at most one incident slot. A search queues
    // each outer vertex once and records each touched vertex once.
    pub(super) fn layout(
        &mut self,
        tables: &mut crate::matching::Tables,
        vertices: usize,
        pairs: usize,
    ) -> Result<(), MatchingError> {
        let sides = pairs.checked_mul(2).ok_or(AllocationFailed)?;
        let nodes = sides.checked_mul(2).ok_or(AllocationFailed)?;
        tables.table(&mut self.buckets, vertices)?;
        tables.table(&mut self.sides, sides)?;
        tables.table(&mut self.slot_heads, sides)?;
        tables.table(&mut self.nodes, nodes)?;
        tables.table(&mut self.queue, nodes)?;
        tables.table(&mut self.touched, nodes)
    }

    /// Stop at the requested size if reachable. Otherwise return a maximum.
    pub(super) fn solve(
        &mut self,
        limits: &[DegreeLimits],
        pairs: &[Pair],
        goal: usize,
        chosen: &mut [bool],
    ) -> Result<usize, MatchingError> {
        if goal == 0 {
            chosen.fill(false);
            return Ok(0);
        }
        self.build(limits, pairs)?;
        let mut count = 0;
        for root in self.sides.len()..self.nodes.len() {
            if self.nodes[root].mate == NONE && self.augment(root) {
                count += 1;
                if count == goal {
                    break;
                }
            }
        }
        for (i, result) in chosen.iter_mut().enumerate() {
            *result = self.nodes[2 * i].mate != 2 * i + 1;
        }
        Ok(count)
    }

    fn build(&mut self, limits: &[DegreeLimits], pairs: &[Pair]) -> Result<(), MatchingError> {
        let sides = pairs.len().checked_mul(2).ok_or(AllocationFailed)?;
        resize(&mut self.sides, sides, Side::default())?;
        self.buckets.clear();
        resize(&mut self.buckets, limits.len(), Bucket::default())?;
        for pair in pairs {
            for v in pair.endpoints() {
                self.buckets[v].degree += 1;
            }
        }
        let mut n = sides;
        for (b, limit) in self.buckets.iter_mut().zip(limits) {
            b.start = n;
            n = n
                .checked_add(clipped(limit.incident, b.degree))
                .ok_or(AllocationFailed)?;
            b.end = n;
            b.head = NONE;
        }

        // Source sides can use a prefix and target sides a suffix. Any
        // feasible x sources and y targets fit in the first x and last y
        // slots, leaving the middle free for unordered sides.
        for (i, pair) in pairs.iter().enumerate().rev() {
            for (role, v) in pair.endpoints().into_iter().enumerate() {
                let b = &mut self.buckets[v];
                let index = 2 * i + role;
                let mut side = Side {
                    start: b.start,
                    end: b.end,
                    next: b.head,
                };
                if pair.mode() == PairMode::Directed {
                    let width = b.end - b.start;
                    if role == 0 {
                        side.end = b.start + clipped(limits[v].outgoing, width);
                    } else {
                        side.start = b.end - clipped(limits[v].incoming, width);
                    }
                }
                self.sides[index] = side;
                b.head = index;
            }
        }
        resize(&mut self.slot_heads, n - sides, NONE)?;
        for b in &self.buckets {
            self.slot_heads[b.start - sides..b.end - sides].fill(b.head);
        }
        resize(&mut self.nodes, n, Node::default())?;
        for (i, node) in self.nodes.iter_mut().enumerate() {
            node.mate = if i < sides { i ^ 1 } else { NONE };
            node.parent = NONE;
            node.outer = false;
            node.base = i;
        }
        self.queue.clear();
        self.touched.clear();
        self.touched.try_reserve(n).map_err(|_| AllocationFailed)?;
        self.queue.try_reserve(n).map_err(|_| AllocationFailed)
    }

    // Reset only the explored tree. Sparse, unrelated components should not
    // require a full graph scan for every free slot.
    fn augment(&mut self, root: usize) -> bool {
        self.queue.clear();
        self.touched.push(root);
        self.enqueue(root);
        let found = self.search();
        for i in self.touched.drain(..) {
            self.nodes[i].parent = NONE;
            self.nodes[i].outer = false;
            self.nodes[i].base = i;
        }
        found
    }

    // Edmonds' alternating tree. Only outer vertices enter the queue.
    fn search(&mut self) -> bool {
        let mut cursor = 0;
        while cursor < self.queue.len() {
            let v = self.queue[cursor];
            cursor += 1;
            if v < self.sides.len() {
                let side = self.sides[v];
                if self.visit(v, v ^ 1) {
                    return true;
                }
                for slot in side.start..side.end {
                    if self.visit(v, slot) {
                        return true;
                    }
                }
            } else {
                let mut u = self.slot_heads[v - self.sides.len()];
                while u != NONE {
                    let side = self.sides[u];
                    if (side.start..side.end).contains(&v) && self.visit(v, u) {
                        return true;
                    }
                    u = side.next;
                }
            }
        }
        false
    }

    fn enqueue(&mut self, v: usize) {
        if !self.nodes[v].outer {
            self.nodes[v].outer = true;
            self.queue.push(v);
        }
    }

    // An edge between two outer vertices closes an odd cycle. Contract
    // it before continuing the search. An exposed endpoint ends the search.
    fn visit(&mut self, v: usize, u: usize) -> bool {
        if self.nodes[v].base == self.nodes[u].base || self.nodes[v].mate == u {
            return false;
        }
        let mate = self.nodes[u].mate;
        if self.nodes[u].outer {
            self.contract(v, u);
        } else if self.nodes[u].parent == NONE {
            self.touched.push(u);
            self.nodes[u].parent = v;
            if mate == NONE {
                let mut end = u;
                while end != NONE {
                    let parent = self.nodes[end].parent;
                    let previous = self.nodes[parent].mate;
                    self.nodes[parent].mate = end;
                    self.nodes[end].mate = parent;
                    end = previous;
                }
                return true;
            }
            self.touched.push(mate);
            self.enqueue(mate);
        }
        false
    }

    // Find the first common base on the alternating paths to the root.
    fn contract(&mut self, v: usize, u: usize) {
        for &i in &self.touched {
            let node = &mut self.nodes[i];
            node.seen = false;
            node.marked = false;
        }
        let mut a = self.nodes[v].base;
        loop {
            self.nodes[a].seen = true;
            let mate = self.nodes[a].mate;
            if mate == NONE {
                break;
            }
            a = self.nodes[self.nodes[mate].parent].base;
        }
        let mut base = self.nodes[u].base;
        while !self.nodes[base].seen {
            let mate = self.nodes[base].mate;
            base = self.nodes[self.nodes[mate].parent].base;
        }
        self.mark_path(v, base, u);
        self.mark_path(u, base, v);
        for j in 0..self.touched.len() {
            let i = self.touched[j];
            if self.nodes[self.nodes[i].base].marked {
                self.nodes[i].base = base;
                self.enqueue(i);
            }
        }
    }

    // Redirect parents along the odd cycle so a later augmentation can
    // traverse its original edges without a separate expansion pass.
    fn mark_path(&mut self, mut v: usize, base: usize, mut child: usize) {
        while self.nodes[v].base != base {
            let mate = self.nodes[v].mate;
            let a = self.nodes[v].base;
            let b = self.nodes[mate].base;
            self.nodes[a].marked = true;
            self.nodes[b].marked = true;
            self.nodes[v].parent = child;
            child = mate;
            v = self.nodes[mate].parent;
        }
    }
}
