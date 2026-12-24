//! Standalone spatial checks. Integer image enumeration is independent of
//! the floating-point reduction used by the native operation.
use staged_math::{CartesianSpace, GeometryError::*};

#[test]
fn an_open_pair_and_a_periodic_pair_can_have_different_neighborhoods() {
    let open = CartesianSpace::<3>::open().unwrap();
    let cell = CartesianSpace::periodic([10.0, 12.0, 15.0]).unwrap();
    let (a, b) = ([9.0, 1.0, 0.0], [2.0, 9.0, 15.0]);
    assert_eq!(open.displacement(a, b), Ok([-7.0, 8.0, 15.0]));
    assert_eq!(cell.displacement(a, b), Ok([3.0, -4.0, 0.0]));
    assert_eq!(cell.distance(a, b), Ok(5.0));
    assert!(open.distance(a, b).unwrap() > 5.0);
    assert_eq!(cell.displacement(b, a), Ok([-3.0, 4.0, 0.0]));
    // Translate each endpoint by a different whole number of box lengths.
    assert_eq!(
        cell.displacement([-21.0, 25.0, 15.0], [22.0, -15.0, -30.0]),
        cell.displacement(a, b)
    );
}

#[test]
fn nearest_image_matches_integer_enumeration_including_ties() {
    for period in 1_i32..=13 {
        let cell = CartesianSpace::periodic([f64::from(period)]).unwrap();
        // Enumerate the representatives in the centered cell using integer offsets.
        let center = |x: i32| (x + (period - 1) / 2).rem_euclid(period) - (period - 1) / 2;
        for from in -31..=31 {
            for to in -31..=31 {
                let direct = center(to) - center(from);
                let expected = [direct, direct - period, direct + period]
                    .into_iter()
                    .min_by_key(|x| x.abs())
                    .unwrap();
                let [dx] = cell
                    .displacement([f64::from(from)], [f64::from(to)])
                    .unwrap();
                assert_eq!(
                    dx.to_bits(),
                    f64::from(expected).to_bits(),
                    "{period} {from} {to}"
                );
            }
        }
    }
}

#[test]
fn rounding_at_the_seam_does_not_erase_a_gap_or_reverse_a_near_tie() {
    let cell = CartesianSpace::periodic([2.0]).unwrap();
    let small = f64::EPSILON / 8.0;
    // Both ordinary subtractions round to +1. The closer images differ.
    assert_eq!(cell.displacement([small], [1.0]), Ok([1.0]));
    assert_eq!(cell.displacement([-small], [1.0]), Ok([-1.0]));
    assert_eq!(cell.displacement([1.0], [-small]), Ok([1.0]));
    assert_eq!(cell.displacement([-small], [0.0]), Ok([small]));
    let x = 1.0_f64.next_down();
    assert_eq!(cell.displacement([-x], [1.0]), Ok([x - 1.0]));
    assert_eq!(cell.displacement([1.0], [-x]), Ok([1.0 - x]));
}

#[test]
fn extreme_magnitudes_do_not_require_squaring_or_a_finite_unwrapped_difference() {
    let open = CartesianSpace::<2>::open().unwrap();
    let huge = f64::MAX;
    assert_eq!(open.distance([0.0; 2], [huge, 0.0]), Ok(huge));
    assert_eq!(open.distance([0.0; 2], [huge; 2]), Err(Overflow));
    assert_eq!(open.displacement([-huge; 2], [huge; 2]), Err(Overflow));
    let tiny = f64::from_bits(1);
    assert_eq!(open.distance([0.0; 2], [tiny, 0.0]), Ok(tiny));
    let cell = CartesianSpace::periodic([8.0, 3.0 * tiny]).unwrap();
    assert_eq!(
        cell.displacement([-huge, 0.0], [huge, 2.0 * tiny]),
        Ok([0.0, -tiny])
    );
}

#[test]
fn reject_empty_space_bad_periods_and_nonfinite_coordinates() {
    assert_eq!(CartesianSpace::<0>::open(), Err(EmptySpace));
    assert_eq!(CartesianSpace::periodic([]), Err(EmptySpace));
    for bad in [0.0, -0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(CartesianSpace::periodic([2.0, bad]), Err(InvalidPeriod));
    }
    for space in [
        CartesianSpace::open().unwrap(),
        CartesianSpace::periodic([4.0]).unwrap(),
    ] {
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(space.displacement([bad], [0.0]), Err(InvalidPosition));
            assert_eq!(space.distance([0.0], [bad]), Err(InvalidPosition));
        }
    }
}
