//! Direction, stable output order and exact membership on the native pair paths.
use staged_math::{
    CartesianSpace, NeighborError,
    PairMode::{Directed, Unordered},
    PairWorkspace,
};

#[test]
fn direction_is_part_of_the_key_and_self_pairs_are_excluded() {
    let unordered = Unordered.pair(7, 3).unwrap();
    assert_eq!(unordered.endpoints(), [3, 7]);
    assert_eq!(unordered.mode(), Unordered);
    assert_eq!(Unordered.pair(3, 7), Some(unordered));
    assert_ne!(Directed.pair(3, 7), Some(unordered));
    assert_ne!(Directed.pair(7, 3), Directed.pair(3, 7));
    assert_eq!(Directed.pair(7, 3).unwrap().endpoints(), [7, 3]);
    for mode in [Directed, Unordered] {
        assert_eq!(mode.pair(3, 3), None);
    }
}

/// Integer reference with odd periods, so the minimum signed residue is unique.
/// Compare squared lengths in integers before examining any floating result.
fn reference(points: &[[i32; 2]], radius: i32, periodic: bool) -> Vec<([usize; 2], [f64; 2])> {
    let mut hits = Vec::new();
    for (i, from) in points.iter().enumerate() {
        for (j, to) in points.iter().enumerate().skip(i + 1) {
            let mut d = [to[0] - from[0], to[1] - from[1]];
            if periodic {
                for (x, p) in d.iter_mut().zip([29, 17]) {
                    *x = (*x + p / 2).rem_euclid(p) - p / 2;
                }
            }
            if d[0] * d[0] + d[1] * d[1] <= radius * radius {
                hits.push(([i, j], d.map(f64::from)));
            }
        }
    }
    hits
}

#[test]
fn both_searches_match_integer_pairs_and_orientations_after_motion() {
    let mut work = PairWorkspace::new(41).unwrap();
    for step in 0..6 {
        let points: Vec<_> = (0..41)
            .map(|i| {
                [
                    (13 * i + step * (i - 11)) % 97 - 34,
                    (7 * i * i - step * i) % 51 - 18,
                ]
            })
            .collect();
        let positions: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
        for (space, periodic) in [
            (CartesianSpace::open().unwrap(), false),
            (CartesianSpace::periodic([29.0, 17.0]).unwrap(), true),
        ] {
            for radius in [0, 1, 5, 14, 15, 100] {
                let expected = reference(&points, radius, periodic);
                let view = space.neighbors(&positions, f64::from(radius)).unwrap();
                for mode in [Unordered, Directed] {
                    let direct: Vec<_> = view.pairs(mode).collect();
                    let indexed: Vec<_> = view.indexed_pairs(mode, &mut work).unwrap().collect();
                    assert_eq!(indexed, direct);
                    let mut hits = indexed.into_iter();
                    for &([a, b], delta) in &expected {
                        let first = hits.next().unwrap();
                        assert_eq!(first.pair, mode.pair(a, b).unwrap());
                        assert_eq!(first.displacement, delta);
                        // The small integer products and sum are exact in binary64.
                        assert_eq!(
                            first.distance,
                            (delta[0] * delta[0] + delta[1] * delta[1]).sqrt()
                        );
                        if mode == Directed {
                            let second = hits.next().unwrap();
                            assert_eq!(second.pair, Directed.pair(b, a).unwrap());
                            assert_eq!(second.displacement, delta.map(|x| -x));
                            assert_eq!(second.distance.to_bits(), first.distance.to_bits());
                        }
                    }
                    assert!(hits.next().is_none());
                }
            }
        }
    }
}

#[test]
fn duplicates_cutoff_ties_and_wrapped_gaps_do_not_duplicate_keys() {
    let cell = CartesianSpace::periodic([2.0]).unwrap();
    let pts = [[0.0], [2.0], [0.0], [1.0], [-1.0_f64.next_down()]];
    let mut work = PairWorkspace::new(pts.len()).unwrap();
    for (r, count) in [
        (0.0, 3),
        (1.0 - 1.0_f64.next_down(), 4),
        (1.0, 10),
        (2.0, 10),
    ] {
        let view = cell.neighbors(&pts, r).unwrap();
        // Abandon an earlier traversal before reusing the same scratch.
        assert!(
            view.indexed_pairs(Directed, &mut work)
                .unwrap()
                .next()
                .is_some()
        );
        let hits = view
            .indexed_pairs(Unordered, &mut work)
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(hits.len(), count);
        assert!(hits.windows(2).all(|w| w[0].pair < w[1].pair));
        assert_eq!(
            view.indexed_pairs(Directed, &mut work).unwrap().count(),
            2 * count
        );
    }
}

#[test]
fn reject_invalid_data_but_allow_empty_sets_and_distant_finite_points() {
    let space = CartesianSpace::<1>::open().unwrap();
    for radius in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            space.neighbors(&[], radius),
            Err(NeighborError::InvalidRadius)
        ));
    }
    assert!(matches!(
        space.neighbors(&[[f64::NAN]], 1.0),
        Err(NeighborError::InvalidPosition)
    ));
    assert!(matches!(
        PairWorkspace::new(usize::MAX),
        Err(NeighborError::AllocationFailed)
    ));
    let mut work = PairWorkspace::new(0).unwrap();
    let empty = space.neighbors(&[], 0.0).unwrap();
    assert_eq!(empty.indexed_pairs(Directed, &mut work).unwrap().count(), 0);
    let far = space
        .neighbors(&[[-f64::MAX], [f64::MAX]], f64::MAX)
        .unwrap();
    assert!(matches!(
        far.indexed_pairs(Directed, &mut work),
        Err(NeighborError::WrongPointCount)
    ));
    assert_eq!(far.pairs(Directed).count(), 0);
    let mut work = PairWorkspace::new(2).unwrap();
    assert_eq!(far.indexed_pairs(Directed, &mut work).unwrap().count(), 0);
}

#[test]
fn index_pruning_agrees_at_adjacent_representable_radii() {
    // These positions span both sides of the centered cut, translated
    // coordinates, subnormals and gaps that round to half a period.
    let points = [
        [0.0, 0.0],
        [f64::from_bits(1), 0.0],
        [-0.0, 0.0],
        [1.0_f64.next_down(), 0.0],
        [-1.0, 0.0],
        [1.0_f64.next_up(), 0.0],
        [-f64::EPSILON / 8.0, 0.0],
        [2.1, 3.0],
        [-2.4, 1.0],
        [12.25, -8.5],
    ];
    let mut work = PairWorkspace::new(points.len()).unwrap();
    for period in [2.0, 2.1, 1.0_f64.next_up(), 5.0 * f64::from_bits(1)] {
        let space = CartesianSpace::periodic([period, 3.0]).unwrap();
        for hit in space.neighbors(&points, f64::MAX).unwrap().pairs(Unordered) {
            let d = hit.distance;
            for r in [d.next_down().max(0.0), d, d.next_up()] {
                let view = space.neighbors(&points, r).unwrap();
                assert!(
                    view.pairs(Directed)
                        .eq(view.indexed_pairs(Directed, &mut work).unwrap()),
                    "period {period}, radius {r}"
                );
            }
        }
    }
}

#[test]
fn index_budget_covers_the_projection_and_one_row() {
    use staged_math::{NeighborError, PairWorkspace};
    assert_eq!(PairWorkspace::storage_bytes(0), Ok(0));
    assert_eq!(
        PairWorkspace::storage_bytes(1),
        Ok(size_of::<(f64, usize)>())
    );
    assert_eq!(
        PairWorkspace::storage_bytes(7),
        Ok(7 * size_of::<(f64, usize)>() + 6 * size_of::<usize>())
    );
    assert_eq!(
        PairWorkspace::storage_bytes(usize::MAX),
        Err(NeighborError::AllocationFailed)
    );
}

#[test]
fn incident_rows_reproduce_canonical_bits_in_partner_order() {
    let points = [
        [-0.0, 1.],
        [5., -4.],
        [-5., 6.],
        [15., -4.],
        [0., 1.],
        [f64::MAX, 2.0],
        [-f64::MAX, -1.0],
    ];
    for space in [
        CartesianSpace::open().unwrap(),
        CartesianSpace::periodic([10., 10.]).unwrap(),
    ] {
        for radius in [0., 1., 5., 8., f64::MAX] {
            let view = space.neighbors(&points, radius).unwrap();
            assert!(view.incident(points.len()).is_none());
            for i in 0..points.len() {
                let expected: Vec<_> = view
                    .pairs(Unordered)
                    .filter(|h| h.pair.endpoints().contains(&i))
                    .collect();
                let row: Vec<_> = view.incident(i).unwrap().collect();
                assert_eq!(row, expected);
                for (a, b) in row.iter().zip(expected) {
                    assert_eq!(
                        a.displacement.map(f64::to_bits),
                        b.displacement.map(f64::to_bits)
                    );
                    assert_eq!(a.distance.to_bits(), b.distance.to_bits());
                }
            }
        }
    }
}
