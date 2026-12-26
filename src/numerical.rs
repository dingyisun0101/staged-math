//! Ordered integration and reduction primitives.

/// Classical fourth-order Runge–Kutta with a prescribed time increment.
#[derive(Clone, Copy, Debug)]
pub struct RungeKutta4;

impl RungeKutta4 {
    /// Combine stage derivatives in declared arithmetic order without changing the input.
    ///
    /// ```
    /// use staged_math::RungeKutta4;
    /// assert_eq!(RungeKutta4.advance(1.0, 0.5, [2.0; 4]), 2.0);
    /// ```
    #[inline]
    pub fn advance<R: num_traits::Float>(self, initial: R, dt: R, [k1, k2, k3, k4]: [R; 4]) -> R {
        let two = R::one() + R::one();
        let six = two + two + two;
        initial + (dt / six) * (k1 + two * k2 + two * k3 + k4)
    }
}

/// Sum generated terms in a reproducible tree with no heap workspace.
/// Each level reduces 256 consecutive children, zero-padding its final group.
/// The addition strides within each group are 128, 64, ..., 1.
pub fn sum_tree(n: usize, term: impl Fn(usize) -> f64) -> f64 {
    // A node covers 256 children of 'stride' terms each. Recursion is bounded by
    // the number of bytes in usize. A partial subtree still uses the same grouping.
    fn node(start: usize, n: usize, stride: usize, term: &impl Fn(usize) -> f64) -> f64 {
        let mut sums = [0.0; 256];
        for (i, slot) in sums.iter_mut().take(n.div_ceil(stride)).enumerate() {
            let offset = i * stride;
            *slot = if stride == 1 {
                term(start + offset)
            } else {
                node(start + offset, (n - offset).min(stride), stride / 256, term)
            };
        }
        for width in [128, 64, 32, 16, 8, 4, 2, 1] {
            for i in 0..width {
                sums[i] += sums[i + width];
            }
        }
        sums[0]
    }
    let mut stride = 1;
    while n.div_ceil(stride) > 256 {
        stride *= 256;
    }
    node(0, n, stride, &term)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_groups_and_rounding_order() {
        for n in [0, 1, 255, 256, 257, 65536, 65537] {
            assert_eq!(sum_tree(n, |_| 1.0), f64::from(u32::try_from(n).unwrap()));
        }
        // Index 128 cancels the first term before the final pair adds index 1.
        assert_eq!(
            sum_tree(129, |i| match i {
                0 => 1e20,
                1 => 1.0,
                128 => -1e20,
                _ => 0.0,
            }),
            1.0
        );
    }
}
