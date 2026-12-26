//! Consumer invariants for native numerical operations.
#[cfg(feature = "discrete")]
mod discrete {
    use staged_math::{discrete::*, random::IndexedRng};

    #[test]
    fn exact_histogram_handles_independent_widths_and_rollback() {
        let mut labels = [1u8, 1, 0, 2];
        let mut counts: Vec<u16> = label_counts(&labels, 3).unwrap();
        assert_eq!(counts, [1, 2, 1]);
        replace_label(&mut labels[0], 0, &mut counts).unwrap();
        validate_label_counts(&labels, &counts).unwrap();
        assert!(replace_label(&mut labels[0], 5, &mut counts).is_err());
        assert_eq!((labels, counts), ([0, 1, 0, 2], vec![2, 1, 1]));
        assert_eq!(
            label_counts::<_, u8>(&[0; 256], 1),
            Err(LabelError::CountOverflow)
        );
        assert!(validate_label_counts(&[1, 0], &[2, 0]).is_err());
    }

    #[test]
    fn order_statistics_match_linear_scan_after_transfers() {
        let mut tree = WeightedIndex::new(&[4u8, 0, 2, 7, 1]).unwrap();
        for i in 0..40 {
            let expanded: Vec<_> = tree
                .weights()
                .iter()
                .enumerate()
                .flat_map(|(j, &w)| std::iter::repeat_n(j, usize::from(w)))
                .collect();
            for exclude in (0..tree.len()).map(Some).chain([None]) {
                let choices: Vec<_> = expanded
                    .iter()
                    .copied()
                    .filter(|&i| Some(i) != exclude)
                    .collect();
                for (order, &item) in choices.iter().enumerate() {
                    let selected = match exclude {
                        Some(x) => tree.select_excluding(order as u8, x),
                        None => tree.select(order as u8),
                    };
                    assert_eq!(selected, Some(item));
                }
                let event = IndexedRng::splitmix64_v1(7).at(i, 9).event(11, 2);
                let expected = event
                    .uniform_index(choices.len() as u64)
                    .unwrap()
                    .map(|r| choices[r as usize]);
                assert_eq!(tree.sample(event, exclude).unwrap(), expected);
            }
            let from = tree.select(i as u8 % tree.total()).unwrap();
            tree.transfer_weight(from, (from + 1) % tree.len(), 1)
                .unwrap();
            assert_eq!(tree.total(), 14);
        }
        tree.rebuild(&[2, 2, 1, 1, 6]).unwrap();
        assert_eq!(tree.select(6), Some(4));
        let original = tree.clone();
        assert!(tree.rebuild(&[255, 1, 1, 1, 6]).is_err());
        assert!(tree.transfer_weight(0, 1, 20).is_err());
        assert!(tree.set_weight(1, 255).is_err());
        assert_eq!(tree, original);
        assert!(WeightedIndex::new(&[255u8, 1]).is_err());
        assert!(WeightedIndex::new(&[-1i32, 1]).is_err());
    }

    #[test]
    fn open_spatial_candidates_cover_brute_force_without_duplicates() {
        let mut index = SpatialIndex::new(&[-2.0f32, -2.0], &[2., 2.], 0.5).unwrap();
        let pts = [
            [-2., -2.],
            [-1.5, -2.],
            [0., 0.],
            [0.01, 0.01],
            [2., 2.],
            [1.75, 2.],
        ];
        index.rebuild(pts.as_flattened(), pts.len()).unwrap();
        let pairs = index.collect_candidate_pairs();
        let mut seen = std::collections::HashSet::new();
        for &(a, b) in &pairs {
            assert!(a < b && seen.insert((a, b)));
        }
        for (a, x) in pts.iter().enumerate() {
            for (b, y) in pts.iter().enumerate().skip(a + 1) {
                if (x[0] - y[0]).hypot(x[1] - y[1]) <= 0.5 {
                    assert!(seen.contains(&(a, b)))
                }
            }
        }
        assert!(index.rebuild(&[f32::NAN, 0.], 1).is_err());
        assert_eq!(pairs, index.collect_candidate_pairs());
    }

    #[test]
    fn weighted_rows_preserve_order_and_isolates() {
        let graph = NeighborGraph::new(5, &[(0, 3, 1e12f32), (2, 0, -1e12), (0, 1, 3.)]).unwrap();
        let mut out = [0.; 5];
        graph
            .reduce(&[true; 5], Reduction::DegreeMean, &mut out)
            .unwrap();
        assert_eq!(out, [1., 3., -1e12, 1e12, 0.]);
        graph
            .reduce(
                &[false, true, false, false, true],
                Reduction::DegreeMean,
                &mut out,
            )
            .unwrap();
        assert_eq!(out, [1., 0., 0., 0., 0.]);
        assert!(NeighborGraph::new(2, &[(0, 1, 1.), (1, 0, 1.)]).is_err());
        assert!(graph.reduce(&[true], Reduction::Sum, &mut out).is_err());
    }
}

#[cfg(feature = "fourier")]
#[test]
fn complex_phase_and_real_ring_spectra() {
    use staged_math::compute::{Precision, Specialization};
    use staged_math::fourier::*;
    let wide = support::wide(support::manifest());
    let Specialization::Single(single) = Precision::Single.prepare(|m| m.specialize()) else {
        unreachable!()
    };
    for n in [5, 8, 17] {
        let mut complex = FourierPlan::resolve(wide, n, Normalization::Inverse).unwrap();
        let orig: Vec<_> = (0..n)
            .map(|i| Complex::from_polar(1., std::f64::consts::TAU * i as f64 / n as f64))
            .collect();
        let mut x = orig.clone();
        complex.forward(&mut x).unwrap();
        for (i, z) in x.iter().enumerate() {
            assert!((z.re - if i == 1 { n as f64 } else { 0. }).abs() < 1e-12 && z.im.abs() < 1e-12)
        }
        complex.inverse(&mut x).unwrap();
        for (a, b) in x.iter().zip(&orig) {
            assert!((a - b).norm() < 1e-12)
        }
        assert!(complex.forward(&mut x[1..]).is_err());
        let mut real = RealFourierPlan::resolve(single, n, Normalization::Unnormalized).unwrap();
        let mut data = vec![0.; n];
        data[0] = 1.;
        data[1] = 1.;
        let mut spectrum = real.spectrum();
        real.forward(&mut data, &mut spectrum).unwrap();
        for z in &mut spectrum {
            *z = Complex::new(z.norm_sqr(), 0.);
        }
        real.inverse(&mut spectrum, &mut data).unwrap();
        for (i, v) in data.iter().enumerate() {
            let pairs = if i == 0 {
                2.
            } else if i == 1 || i == n - 1 {
                1.
            } else {
                0.
            };
            assert!((v / n as f32 - pairs).abs() < 1e-5);
        }
    }
    assert!(FourierPlan::resolve(wide, 0, Normalization::Inverse).is_err());
}

#[cfg(feature = "linear-algebra")]
#[test]
fn real_modes_match_their_residuals() {
    use staged_math::linear::symmetric_eigenpairs;
    let modes = symmetric_eigenpairs(&[2.0_f64, -1., -1., 2.], 2).unwrap();
    for ((lambda, v), expected) in modes.iter().zip([1., 3.]) {
        assert!((lambda - expected).abs() < 1e-12);
        assert!((v[0].hypot(v[1]) - 1.).abs() < 1e-12);
        for i in 0..2 {
            assert!((2. * v[i] - v[1 - i] - lambda * v[i]).abs() < 1e-12)
        }
    }
    assert!(symmetric_eigenpairs(&[1., 2., 3., 4.], 2).is_err());
    assert!(symmetric_eigenpairs(&[f64::NAN], 1).is_err());
}

#[cfg(all(feature = "fourier", feature = "deferred"))]
#[test]
fn staged_transforms_share_fields_without_host_roundtrips() -> staged_math::Result<()> {
    use staged_math::{compute::*, fourier::*};
    let mut field = staged_math::spectral::signal(support::wide(support::manifest()), [7])?;
    let f = transform(&mut field, Direction::Forward, Normalization::Inverse)?;
    let b = transform(&mut field, Direction::Inverse, Normalization::Inverse)?;
    let plan = support::manifest()
        .program()
        .transition(f)
        .transition(b)
        .prepare(&ExecutionContext::declare())?;
    let initial: Vec<_> = (0..7).map(|i| Complex::new(i as f64, -0.5)).collect();
    let mut inputs = Inputs::new();
    inputs.bind(&field, initial.as_slice())?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    for (a, b) in run.observe(&field)?.iter().zip(initial) {
        assert!((*a - b).norm() < 1e-12)
    }
    Ok(())
}

#[cfg(all(feature = "deferred", feature = "fourier"))]
mod support;
