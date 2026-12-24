//! IndexedSplitMix64 v1, adapted from staged-math bee204c,
//! src/algorithm/random/{identity,range}.rs. Copyright (c) 2026 dingyisun0101,
//! MIT. Keep the coordinate order and floating-point operations stable.
use super::RandomError;

/// CUDA C++ source for indexed simulation providers. Pass the resolved
/// stream seed to `staged_random_v1::at(seed, step, purpose)`. Compile
/// without fast math or contraction. Check the status of every index draw.
#[cfg(feature = "cuda")]
pub const INDEXED_CUDA: &str = include_str!("indexed.cu");

/// PiP-compatible FNV-1a identifier over the exact UTF-8 name. Register each
/// named or reserved purpose in the experiment to check for collisions.
pub const fn domain(name: &str) -> u64 {
    let bytes = name.as_bytes();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut i = 0;
    while i < bytes.len() {
        hash = (hash ^ bytes[i] as u64).wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

/// Wrapping arithmetic here defines the generator, never the draw counter.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Extend a prepared prefix with exactly one coordinate.
#[inline]
fn mix(prefix: u64, value: u64) -> u64 {
    splitmix64(prefix ^ coordinate(value))
}

#[inline]
pub(super) fn coordinate(value: u64) -> u64 {
    splitmix64(value.wrapping_add(0x9e37_79b9_7f4a_7c15))
}

/// One resolved stream. No hidden entropy, worker identity or mutable cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexedRng(u64);

impl IndexedRng {
    /// Use a historical or standalone seed verbatim with IndexedSplitMix64 v1.
    pub const fn splitmix64_v1(seed: u64) -> Self {
        Self(seed)
    }

    /// Resolved seed for direct replay.
    pub const fn seed(self) -> u64 {
        self.0
    }

    /// Prepare a logical step and purpose once for a whole field or batch.
    #[inline]
    pub fn at(self, step: u64, purpose: u64) -> RandomStep {
        let initial = splitmix64(self.0 ^ 0x6a09_e667_f3bc_c909);
        RandomStep(mix(mix(initial, step), purpose))
    }
}

/// Step and purpose prefix shared by all partitions of the same field.
#[derive(Clone, Copy, Debug)]
pub struct RandomStep(u64);

impl RandomStep {
    /// Select one event using the global item and logical component.
    #[inline]
    pub fn event(self, item: u64, component: u64) -> RandomEvent {
        self.prepared_event(coordinate(item), component)
    }

    #[inline]
    pub(super) fn prepared_event(self, key: u64, component: u64) -> RandomEvent {
        RandomEvent(mix(splitmix64(self.0 ^ key), component))
    }
}

/// A single sampling event. Use separate purposes or components for separate
/// samplers. Reusing an event deliberately reuses its indexed words.
#[derive(Clone, Copy, Debug)]
pub struct RandomEvent(u64);

impl RandomEvent {
    /// Return the exact indexed word, including at the maximum draw index.
    #[inline]
    pub fn word(self, draw: u64) -> u64 {
        mix(self.0, draw)
    }

    /// Uniform in [0, 1) from the highest 24 bits, exactly representable in f32.
    #[inline]
    pub fn unit_f32(self, draw: u64) -> f32 {
        ((self.word(draw) >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Uniform in [0, 1) from the highest 53 bits, exactly representable in f64.
    #[inline]
    pub fn unit_f64(self, draw: u64) -> f64 {
        ((self.word(draw) >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// PiP v1 single-precision Box-Muller transform of draws zero and one.
    #[inline]
    pub fn standard_normal_f32(self) -> f32 {
        let u = ((self.word(0) >> 41) as f32 + 0.5) / 8_388_608.0;
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * self.unit_f32(1)).cos()
    }

    /// PiP v1 double-precision Box-Muller transform of draws zero and one.
    #[inline]
    pub fn standard_normal_f64(self) -> f64 {
        let u = ((self.word(0) >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0;
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.unit_f64(1)).cos()
    }

    /// Uniform index in `0..upper`, or `None` for an empty range. Rejections
    /// use successive draw coordinates of this event alone, starting at zero.
    pub fn uniform_index(self, upper: u64) -> Result<Option<u64>, RandomError> {
        below(upper, 0, |draw| self.word(draw))
    }
}

/// Lemire multiply/reject on 64-bit words (ACM TOMS 45, 2019).
/// Keep the first draw explicit for testing exhaustion without a long loop.
fn below(upper: u64, mut draw: u64, word: impl Fn(u64) -> u64) -> Result<Option<u64>, RandomError> {
    if upper == 0 {
        return Ok(None);
    }
    let threshold = upper.wrapping_neg() % upper;
    loop {
        let product = u128::from(word(draw)) * u128::from(upper);
        if (product & u128::from(u64::MAX)) >= u128::from(threshold) {
            return Ok(Some((product >> 64) as u64));
        }
        draw = draw.checked_add(1).ok_or(RandomError::DrawExhausted)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rejection_cannot_wrap_into_an_earlier_draw() {
        assert_eq!(below(3, u64::MAX, |_| 0), Err(RandomError::DrawExhausted));
        assert_eq!(below(3, u64::MAX, |_| u64::MAX), Ok(Some(2)));
        assert_eq!(
            below(3, u64::MAX - 1, |i| if i == u64::MAX { 1 } else { 0 }),
            Ok(Some(0))
        );
    }
}
