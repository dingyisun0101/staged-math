//! Adapted from staged-math bee204c. Copyright (c) 2026 dingyisun0101, MIT.
//! Exact nonnegative integer order statistics; no hidden RNG or floating conversions.
/// A rejected index update or random draw.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum WeightError {
    /// Empty field, invalid balance or ordinal.
    Invalid,
    /// An exact sum or sample bound does not fit.
    Overflow,
    /// The event exhausted its draw counter.
    Draw,
}
impl core::fmt::Display for WeightError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "weighted index: {self:?}")
    }
}
impl std::error::Error for WeightError {}
type Result<T> = std::result::Result<T, WeightError>;
use num_traits::PrimInt;

/// Mutable Fenwick index in one fixed integer representation, including signed widths.
/// Native item identifiers are storage ordinals; weights and orders retain their own type.
/// Draw a native integer order with an explicit sampler, then call `select`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightedIndex<C: PrimInt = usize> {
    weights: Vec<C>,
    tree: FenwickTree<C>,
}
impl<C: PrimInt> WeightedIndex<C> {
    /// Select using a single indexed event. The optional excluded item keeps
    /// its stored weight. A zero remaining mass consumes no random word.
    pub fn sample(
        &self,
        event: crate::random::RandomEvent,
        exclude: Option<usize>,
    ) -> Result<Option<usize>> {
        let mut mass = self.total();
        if let Some(i) = exclude {
            self.check(i)?;
            mass = mass - self.weights[i];
        }
        let bound = mass.to_u64().ok_or_else(overflow)?;
        let Some(rank) = event.uniform_index(bound).map_err(|_| WeightError::Draw)? else {
            return Ok(None);
        };
        let order = num_traits::cast(rank).ok_or_else(overflow)?;
        Ok(match exclude {
            Some(i) => self.select_excluding(order, i),
            None => self.select(order),
        })
    }
    /// Builds in linear time; negative weights and overflowing totals fail before publication.
    pub fn new(weights: &[C]) -> Result<Self> {
        if weights.is_empty() {
            return Err(WeightError::Invalid);
        }
        let mut result = Self {
            weights: vec![C::zero(); weights.len()],
            tree: FenwickTree {
                tree: vec![C::zero(); weights.len().checked_add(1).ok_or_else(overflow)?],
                total: C::zero(),
            },
        };
        result.rebuild(weights)?;
        Ok(result)
    }
    /// Restore a derived index from the authoritative counts in linear time.
    /// Validate before mutation and reuse both buffers across steps and retries.
    pub fn rebuild(&mut self, weights: &[C]) -> Result<()> {
        if weights.len() != self.len() {
            return Err(WeightError::Invalid);
        }
        let mut total = C::zero();
        for &weight in weights {
            if weight < C::zero() {
                return Err(WeightError::Invalid);
            }
            total = total.checked_add(&weight).ok_or_else(overflow)?;
        }
        self.weights.copy_from_slice(weights);
        let tree = &mut self.tree.tree;
        tree.fill(C::zero());
        for (i, &value) in weights.iter().enumerate() {
            let slot = i + 1;
            tree[slot] = tree[slot] + value;
            let parent = next(slot, tree.len());
            if parent < tree.len() {
                tree[parent] = tree[parent] + tree[slot];
            }
        }
        self.tree.total = total;
        Ok(())
    }
    /// Number of native item ordinals, including zero-weight entries.
    pub fn len(&self) -> usize {
        self.weights.len()
    }
    /// Always false for a valid constructed index.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
    /// Exact sum in the fixed weight representation.
    pub fn total(&self) -> C {
        self.tree.total()
    }
    /// Borrows current weights in native item order.
    pub fn weights(&self) -> &[C] {
        &self.weights
    }
    /// Reads one weight by an explicit native item ordinal.
    pub fn weight(&self, ordinal: usize) -> Option<C> {
        self.weights.get(ordinal).copied()
    }
    /// Replaces a weight transactionally; no representation change or allocation occurs.
    pub fn set_weight(&mut self, ordinal: usize, weight: C) -> Result<()> {
        self.check(ordinal)?;
        if weight < C::zero() {
            return Err(WeightError::Invalid);
        }
        let previous = self.weights[ordinal];
        self.tree.replace(ordinal, previous, weight)?;
        self.weights[ordinal] = weight;
        Ok(())
    }
    /// Transfers exact weight between native items, preserving total and all state on failure.
    /// Shared ancestors receive no transient debit or credit, even at the type's maximum.
    pub fn transfer_weight(&mut self, from: usize, to: usize, amount: C) -> Result<()> {
        self.check(from)?;
        self.check(to)?;
        if amount < C::zero() || amount > self.weights[from] {
            return Err(WeightError::Invalid);
        }
        if from == to || amount == C::zero() {
            return Ok(());
        }
        let credit = self.weights[to].checked_add(&amount).ok_or_else(overflow)?;
        self.weights[from] = self.weights[from] - amount;
        self.weights[to] = credit;
        self.tree.transfer(from, to, amount);
        Ok(())
    }
    /// Selects a zero-based weighted order; invalid/negative orders and zero totals yield None.
    pub fn select(&self, order: C) -> Option<usize> {
        self.tree.select(order)
    }
    /// Selects after excluding an item's full weight, without mutating or rebuilding the tree.
    pub fn select_excluding(&self, order: C, excluded: usize) -> Option<usize> {
        let weight = self.weight(excluded)?;
        if order < C::zero() || order >= self.total() - weight {
            return None;
        }
        let prefix = self.tree.prefix(excluded);
        self.select(if order >= prefix {
            order + weight
        } else {
            order
        })
    }
    fn check(&self, ordinal: usize) -> Result<()> {
        if ordinal >= self.len() {
            Err(WeightError::Invalid)
        } else {
            Ok(())
        }
    }
}
fn overflow() -> WeightError {
    WeightError::Overflow
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FenwickTree<T: PrimInt> {
    tree: Vec<T>,
    total: T,
}
impl<T: PrimInt> FenwickTree<T> {
    fn total(&self) -> T {
        self.total
    }
    /// Validated nonnegative weights bound every affected partial sum by the new total.
    fn replace(&mut self, ordinal: usize, previous: T, value: T) -> Result<()> {
        if value > previous {
            let amount = value - previous;
            let total = self.total.checked_add(&amount).ok_or_else(overflow)?;
            let mut slot = ordinal + 1;
            while slot < self.tree.len() {
                self.tree[slot] = self.tree[slot] + amount;
                slot = next(slot, self.tree.len());
            }
            self.total = total;
        } else {
            let amount = previous - value;
            let mut slot = ordinal + 1;
            while slot < self.tree.len() {
                self.tree[slot] = self.tree[slot] - amount;
                slot = next(slot, self.tree.len());
            }
            self.total = self.total - amount;
        }
        Ok(())
    }
    /// Caller validates balances first. Shared ancestors never receive a transient credit.
    fn transfer(&mut self, from: usize, to: usize, amount: T) {
        let (mut debit, mut credit) = (from + 1, to + 1);
        while debit != credit && (debit < self.tree.len() || credit < self.tree.len()) {
            if debit < credit {
                self.tree[debit] = self.tree[debit] - amount;
                debit = next(debit, self.tree.len());
            } else {
                self.tree[credit] = self.tree[credit] + amount;
                credit = next(credit, self.tree.len());
            }
        }
    }
    fn prefix(&self, mut end: usize) -> T {
        let mut sum = T::zero();
        while end > 0 {
            sum = sum + self.tree[end];
            end -= low_bit(end);
        }
        sum
    }
    fn select(&self, order: T) -> Option<usize> {
        if order < T::zero() || order >= self.total {
            return None;
        }
        let length = self.tree.len() - 1;
        let mut ordinal = 0_usize;
        let mut accumulated = T::zero();
        let mut step = 1_usize << (usize::BITS - 1 - length.leading_zeros());
        while step > 0 {
            let candidate = ordinal.checked_add(step)?;
            if candidate < self.tree.len() && accumulated + self.tree[candidate] <= order {
                ordinal = candidate;
                accumulated = accumulated + self.tree[candidate];
            }
            step >>= 1;
        }
        Some(ordinal)
    }
}
fn low_bit(value: usize) -> usize {
    value.isolate_lowest_one()
}
fn next(value: usize, length: usize) -> usize {
    value.checked_add(low_bit(value)).unwrap_or(length)
}
