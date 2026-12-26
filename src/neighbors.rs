//! Geometric relations over one ordered set of points. Candidate search is
//! independent of direction, force laws and persistent connection lifetimes.

use crate::{Coordinate, CoordinateSpace, GeometryError};
use std::{error, fmt};

/// Whether exchanging the endpoints represents a different relationship.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PairMode {
    /// Visit each distinct pair once, lower logical index first.
    Unordered,
    /// Visit both orientations, lower source index first within each pair.
    Directed,
}

/// A logical endpoint key. Multiple connection lifetimes may share this key.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Pair {
    mode: PairMode,
    endpoints: [usize; 2],
}

impl PairMode {
    /// Construct a key for two distinct logical indices. Only unordered keys
    /// canonicalize the argument order. Self-pairs have no key.
    pub fn pair(self, first: usize, second: usize) -> Option<Pair> {
        if first == second {
            return None;
        }
        let endpoints = if self == Self::Unordered && first > second {
            [second, first]
        } else {
            [first, second]
        };
        Some(Pair {
            mode: self,
            endpoints,
        })
    }
}

impl Pair {
    /// Two logical indices in canonical order or in source-to-target order.
    pub fn endpoints(self) -> [usize; 2] {
        self.endpoints
    }

    /// Directionality is part of key equality.
    pub fn mode(self) -> PairMode {
        self.mode
    }
}

/// One geometric match. An interaction law can filter each orientation separately.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neighbor<const D: usize, R = f64> {
    /// Logical endpoints in the input point set.
    pub pair: Pair,
    /// Vector from the first endpoint to the second under the selected geometry.
    pub displacement: [R; D],
    /// Euclidean length of the displacement.
    pub distance: R,
}

/// Invalid search inputs or insufficient workspace.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NeighborError {
    /// Search requires a finite nonnegative radius.
    InvalidRadius,
    /// Coordinates must be finite, even if there are no possible partners.
    InvalidPosition,
    /// The index was prepared for a different number of points.
    WrongPointCount,
    /// The requested index storage cannot be allocated.
    AllocationFailed,
}

impl fmt::Display for NeighborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidRadius => "expected a finite nonnegative search radius",
            Self::InvalidPosition => "non-finite point coordinate",
            Self::WrongPointCount => "point count differs from neighbor workspace",
            Self::AllocationFailed => "cannot allocate neighbor workspace",
        })
    }
}
impl error::Error for NeighborError {}

/// Validated view of points in logical order. A new view borrows the current
/// values after motion. The view itself stores no pair list.
pub struct Neighborhood<'a, const D: usize, R = f64> {
    space: CoordinateSpace<D, R>,
    points: &'a [[R; D]],
    radius: R,
}

impl<const D: usize, R: Coordinate> CoordinateSpace<D, R> {
    /// Find neighbors at distance less than or equal to the radius. Two
    /// distinct points can coincide. Each periodic pair uses its nearest image.
    ///
    /// ```
    /// use staged_math::{CartesianSpace, PairMode, PairWorkspace};
    /// let cell = CartesianSpace::periodic([10.0])?;
    /// let points = [[0.5], [9.5], [4.0]];
    /// let view = cell.neighbors(&points, 1.0)?;
    /// assert_eq!(view.pairs(PairMode::Unordered).count(), 1);
    /// let mut work = PairWorkspace::new(points.len())?;
    /// let links: Vec<_> = view.indexed_pairs(PairMode::Directed, &mut work)?
    ///     .map(|hit| (hit.pair.endpoints(), hit.displacement)).collect();
    /// assert_eq!(links, [([0, 1], [-1.0]), ([1, 0], [1.0])]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn neighbors<'a>(
        &self,
        points: &'a [[R; D]],
        radius: R,
    ) -> Result<Neighborhood<'a, D, R>, NeighborError> {
        if !radius.is_finite() || radius < R::zero() {
            return Err(NeighborError::InvalidRadius);
        }
        if !points.iter().flatten().all(|x| x.is_finite()) {
            return Err(NeighborError::InvalidPosition);
        }
        Ok(Neighborhood {
            space: *self,
            points,
            radius,
        })
    }
}

impl<const D: usize, R: Coordinate> Neighborhood<'_, D, R> {
    /// Direct traversal with constant scratch. Ordered by increasing logical
    /// index pair (i,j) with i < j, then by orientation.
    pub fn pairs(&self, mode: PairMode) -> impl Iterator<Item = Neighbor<D, R>> + '_ {
        let n = self.points.len();
        self.matches(
            mode,
            (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j))),
        )
    }

    /// All unordered contacts incident on one logical point, in increasing
    /// partner order. Displacements retain canonical endpoint order even
    /// when the requested point is second. Independent rows share no scratch.
    /// An out-of-range index returns None. A valid isolated point gives an empty row.
    pub fn incident(&self, point: usize) -> Option<impl Iterator<Item = Neighbor<D, R>> + '_> {
        self.points.get(point)?;
        let before = (0..point).map(move |j| (j, point));
        let after = (point + 1..self.points.len()).map(move |j| (point, j));
        Some(before.chain(after).filter_map(move |(i, j)| {
            let displacement = self.displacement(i, j)?;
            // A component alone can reject the pair before the ordered norm.
            if displacement.iter().any(|x| x.abs() > self.radius) {
                return None;
            }
            let distance = R::length(displacement);
            (distance <= self.radius).then_some(Neighbor {
                pair: Pair {
                    mode: PairMode::Unordered,
                    endpoints: [i, j],
                },
                displacement,
                distance,
            })
        }))
    }

    #[inline]
    fn displacement(&self, i: usize, j: usize) -> Option<[R; D]> {
        match self.space.displacement(self.points[i], self.points[j]) {
            Ok(d) => Some(d),
            // Every allowed radius is finite. An overflowing open-space
            // difference is necessarily outside the search.
            Err(GeometryError::Overflow) => None,
            Err(_) => unreachable!("coordinates and space already validated"),
        }
    }

    /// Rebuild a first-axis index in reusable storage. The returned stream
    /// has exactly the same order as `pairs`, including across periodic faces.
    pub fn indexed_pairs<'a>(
        &'a self,
        mode: PairMode,
        work: &'a mut PairBuffer<R>,
    ) -> Result<impl Iterator<Item = Neighbor<D, R>> + 'a, NeighborError> {
        if work.order.len() != self.points.len() {
            return Err(NeighborError::WrongPointCount);
        }
        for (i, entry) in work.order.iter_mut().enumerate() {
            *entry = (self.space.first_coordinate(self.points[i][0]), i);
        }
        work.order
            .sort_unstable_by(|a, b| a.0.order(b.0).then(a.1.cmp(&b.1)));
        let (mut i, mut next) = (0, 0);
        work.row.clear();
        let candidates = std::iter::from_fn(move || {
            loop {
                if let Some(&j) = work.row.get(next) {
                    next += 1;
                    return Some((i - 1, j));
                }
                let point = self.points.get(i)?;
                let x = self.space.first_coordinate(point[0]);
                work.fill_row(i, x, self.radius, self.space.first_period());
                i += 1;
                next = 0;
            }
        });
        Ok(self.matches(mode, candidates))
    }

    /// Both traversals supply unique, ascending logical pairs. Evaluate the
    /// full metric once, then expose either one key or the two directed keys.
    fn matches<'a>(
        &'a self,
        mode: PairMode,
        candidates: impl Iterator<Item = (usize, usize)> + 'a,
    ) -> impl Iterator<Item = Neighbor<D, R>> + 'a {
        candidates
            .filter_map(move |(i, j)| {
                let d = self.displacement(i, j)?;
                let distance = R::length(d);
                if distance > self.radius {
                    return None;
                }
                Some((i, j, d, distance))
            })
            .flat_map(move |(i, j, d, distance)| {
                let forward = Neighbor {
                    pair: Pair {
                        mode,
                        endpoints: [i, j],
                    },
                    displacement: d,
                    distance,
                };
                let reverse = (mode == PairMode::Directed).then(|| Neighbor {
                    pair: Pair {
                        mode,
                        endpoints: [j, i],
                    },
                    displacement: d.map(|x| if x == R::zero() { R::zero() } else { -x }),
                    distance,
                });
                std::iter::once(forward).chain(reverse)
            })
    }
}

/// Scratch for one native indexed traversal at a fixed point count. Holds
/// one sorted projection and at most one row of candidate indices. Neither
/// rebuilding the projection nor walking the pairs grows these allocations.
pub struct PairBuffer<R> {
    order: Vec<(R, usize)>,
    row: Vec<usize>,
}

impl<R: Coordinate> PairBuffer<R> {
    /// Logical bytes reserved by [Self::new] for a fixed point count.
    pub fn storage_bytes(points: usize) -> Result<usize, NeighborError> {
        use std::alloc::Layout;
        let order =
            Layout::array::<(R, usize)>(points).map_err(|_| NeighborError::AllocationFailed)?;
        let row = Layout::array::<usize>(points.saturating_sub(1))
            .map_err(|_| NeighborError::AllocationFailed)?;
        order
            .size()
            .checked_add(row.size())
            .ok_or(NeighborError::AllocationFailed)
    }

    /// Allocate both buffers once. The workspace can be reused after motion,
    /// including with another radius or geometry at the same point count.
    pub fn new(points: usize) -> Result<Self, NeighborError> {
        let mut order = Vec::new();
        order
            .try_reserve_exact(points)
            .map_err(|_| NeighborError::AllocationFailed)?;
        order.resize(points, (R::zero(), 0));
        let mut row = Vec::new();
        row.try_reserve_exact(points.saturating_sub(1))
            .map_err(|_| NeighborError::AllocationFailed)?;
        Ok(Self { order, row })
    }

    /// Find a contiguous direct interval and at most two disjoint wrapped
    /// tails. Limit the tails to the points outside the direct interval so
    /// large radii cannot duplicate a match. Restore logical order per row.
    fn fill_row(&mut self, i: usize, x: R, radius: R, period: Option<R>) {
        let begin = self.order.partition_point(|&(y, _)| x - y > radius);
        let end = self.order.partition_point(|&(y, _)| y - x <= radius);
        self.row.clear();
        let later = |&(_, j): &(R, usize)| (j > i).then_some(j);
        self.row
            .extend(self.order[begin..end].iter().filter_map(later));
        if let Some(p) = period {
            let across =
                |&&(y, _): &&(R, usize)| crate::geometry::nearest(x, y, p).0.abs() <= radius;
            self.row.extend(
                self.order[..begin]
                    .iter()
                    .take_while(across)
                    .filter_map(later),
            );
            self.row.extend(
                self.order[end..]
                    .iter()
                    .rev()
                    .take_while(across)
                    .filter_map(later),
            );
        }
        self.row.sort_unstable();
    }
}

/// Spatial scratch for binary64 positions.
pub type PairWorkspace = PairBuffer<f64>;
