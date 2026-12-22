//! Deterministic finite-range pair search in a three-dimensional periodic cube.
use crate::{Error, ErrorKind, Result};
use std::collections::BTreeMap;

/// A unique unordered pair with indices i < j.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    /// First point.
    pub i: usize,
    /// Second point.
    pub j: usize,
    /// Nearest-image displacement r_i - r_j.
    pub displacement: [f64; 3],
    /// Squared Euclidean separation.
    pub squared: f64,
}

/// Build occupied cells and visit unique pairs strictly closer than cutoff.
/// Coordinates can be unwrapped. A nonpositive or ambiguous search radius fails.
pub fn pairs(
    points: &[[f64; 3]],
    side: f64,
    cutoff: f64,
    mut visit: impl FnMut(Pair) -> Result<()>,
) -> Result<()> {
    if !side.is_finite()
        || !cutoff.is_finite()
        || cutoff <= 0.
        || cutoff >= side / 2.
        || !(cutoff * cutoff).is_normal()
        || points.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(Error::new(ErrorKind::Domain, "invalid periodic geometry"));
    }
    let n = (side / cutoff).floor().min(i32::MAX as f64) as i64;
    let width = side / n as f64;
    let mut cells = BTreeMap::<[i64; 3], Vec<usize>>::new();
    let wrapped: Vec<_> = points
        .iter()
        .map(|p| p.map(|x| x.rem_euclid(side)))
        .collect();
    for (i, p) in wrapped.iter().enumerate() {
        let cell = p.map(|x| ((x / width) as i64).min(n - 1));
        cells.entry(cell).or_default().push(i);
    }
    let offsets = if n == 2 { 0..=1 } else { -1..=1 };
    for (&[a, b, c], members) in &cells {
        for dx in offsets.clone() {
            for dy in offsets.clone() {
                for dz in offsets.clone() {
                    let key = [a + dx, b + dy, c + dz].map(|k| k.rem_euclid(n));
                    if let Some(others) = cells.get(&key) {
                        for &i in members {
                            for &j in others {
                                if i >= j {
                                    continue;
                                }
                                let displacement = std::array::from_fn(|k| {
                                    let d = wrapped[i][k] - wrapped[j][k];
                                    d - side * (d / side).round()
                                });
                                let squared = displacement.iter().map(|x| x * x).sum();
                                if squared < cutoff * cutoff {
                                    visit(Pair {
                                        i,
                                        j,
                                        displacement,
                                        squared,
                                    })?
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_images_with_two_or_many_cells() -> Result<()> {
        let mut points = vec![[0.1; 3], [9.9; 3], [-0.1, 0.12, 0.1], [5.; 3]];
        points.extend((1..60).map(|i| [13, 17, 29].map(|p| ((p * i) % 71) as f64 / 7.1)));
        for r in [1.2, 3., 4.7] {
            let mut got = vec![];
            pairs(&points, 10., r, |pair| {
                got.push((pair.i, pair.j));
                Ok(())
            })?;
            got.sort_unstable();
            let mut want = vec![];
            for (i, a) in points.iter().enumerate() {
                for (j, b) in points.iter().enumerate().skip(i + 1) {
                    let d2: f64 = (0..3)
                        .map(|k| {
                            [-10., 0., 10.]
                                .map(|s| (a[k] - b[k] + s).powi(2))
                                .into_iter()
                                .fold(f64::INFINITY, f64::min)
                        })
                        .sum();
                    if d2 < r * r {
                        want.push((i, j))
                    }
                }
            }
            assert_eq!(got, want);
        }
        assert!(pairs(&points, 10., 5., |_| Ok(())).is_err());
        Ok(())
    }
}
