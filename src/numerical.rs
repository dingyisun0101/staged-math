//! Fixed-order binary64 algorithms. Callers supply the equations and the input data.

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
    pub fn advance(self, initial: f64, dt: f64, [k1, k2, k3, k4]: [f64; 4]) -> f64 {
        initial + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    }

    /// Evaluate one site of x'' = f(x_left, x, x_right). The two outer sites
    /// supply the neighbors needed to reconstruct the intermediate stages.
    /// At a physical endpoint, duplicate the endpoint in every intermediate field.
    #[cfg(feature = "tensor")]
    #[inline(always)]
    fn site(
        self,
        x: [f64; 5],
        v: [f64; 5],
        dt: f64,
        edge: [bool; 2],
        f: &impl Fn([f64; 3]) -> f64,
    ) -> (f64, f64) {
        let half = 0.5 * dt;
        let second = std::array::from_fn::<_, 5, _>(|i| x[i] + half * v[i]);
        let mut third = [0.0; 3];
        let mut fourth = [0.0; 3];
        let mut dv = [0.0; 4];
        let mut dx = [v[2]; 4];
        for j in 0..3 {
            // At a missing neighbor use the center's own three-point window.
            let i = if (j == 0 && edge[0]) || (j == 2 && edge[1]) {
                1
            } else {
                j
            };
            let k1 = f([x[i], x[i + 1], x[i + 2]]);
            let k2 = f([second[i], second[i + 1], second[i + 2]]);
            let v2 = v[i + 1] + half * k1;
            let v3 = v[i + 1] + half * k2;
            third[j] = x[i + 1] + half * v2;
            fourth[j] = x[i + 1] + dt * v3;
            if j == 1 {
                dv[0] = k1;
                dv[1] = k2;
                dx[1] = v2;
                dx[2] = v3;
            }
        }
        dv[2] = f(third);
        dv[3] = f(fourth);
        dx[3] = v[2] + dt * dv[2];
        (self.advance(x[2], dt, dx), self.advance(v[2], dt, dv))
    }

    /// Advance both fields from immutable input windows into separate output buffers.
    /// A constant extension at each end defines the missing neighbor at every stage.
    #[cfg(feature = "tensor")]
    #[inline(always)]
    pub(crate) fn apply(
        self,
        (x, v): (&[f64], &[f64]),
        start: usize,
        (nx, nv): (&mut [f64], &mut [f64]),
        dt: f64,
        f: impl Fn([f64; 3]) -> f64,
    ) -> crate::Result<()> {
        let n = x.len();
        // Only the outermost tiles touch a boundary. All other windows are contiguous.
        let lo = 2usize.saturating_sub(start).min(nx.len());
        let hi = n
            .saturating_sub(2)
            .saturating_sub(start)
            .min(nx.len())
            .max(lo);
        let mut finite = true;
        for j in (0..lo).chain(hi..nx.len()) {
            let i = start + j;
            let window = |field: &[f64]| {
                std::array::from_fn(|j| field[(i + j).saturating_sub(2).min(n - 1)])
            };
            (nx[j], nv[j]) = self.site(window(x), window(v), dt, [i == 0, i == n - 1], &f);
            finite &= nx[j].is_finite() & nv[j].is_finite();
        }
        if hi > lo {
            let from = start + lo - 2;
            let length = hi - lo;
            let x = &x[from..from + length + 4];
            let v = &v[from..from + length + 4];
            let nx = &mut nx[lo..hi];
            let nv = &mut nv[lo..hi];
            for j in 0..length {
                let (a, b) = self.site(
                    x[j..j + 5].try_into().unwrap(),
                    v[j..j + 5].try_into().unwrap(),
                    dt,
                    [false, false],
                    &f,
                );
                nx[j] = a;
                nv[j] = b;
                finite &= a.is_finite() & b.is_finite();
            }
        }
        if !finite {
            return Err(crate::Error::Kernel("non-finite RK4 output"));
        }
        Ok(())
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
