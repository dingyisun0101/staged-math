//! The scalar law works without compute or a registered experiment.
use staged_math::law::Law;

#[test]
fn unsigned_decisions_preserve_low_bits_above_binary64_precision() {
    let word = Law::<u64>::input();
    let threshold = (1_u64 << 55) + 3;
    let odd = word.bit::<0>().select(-2., 2.);
    let rule = word
        .less_than(threshold)
        .select(odd, word.bit::<63>().select(0.5, 1.))
        .finish()
        .unwrap();
    for (x, y) in [
        (threshold - 2, -2.),
        (threshold - 1, 2.),
        (threshold, 1.),
        (u64::MAX, 0.5),
    ] {
        assert_eq!(rule.evaluate(x), Some(y));
    }
}
#[test]
fn validate_every_constant_and_only_evaluate_the_selected_branch() {
    let x = Law::<f64>::input();
    assert!(x.less_than(0.).select(1., f64::NAN).finish().is_none());
    assert!(x.less_than(f64::INFINITY).select(1., 2.).finish().is_none());
    let inverse = Law::constant(1.).scalar_division(x);
    let rule = x
        .less_than(0.)
        .select(inverse, x.scalar_addition(0.5))
        .finish()
        .unwrap();
    assert_eq!(rule.evaluate(-2.), Some(-0.5));
    assert_eq!(rule.evaluate(-0.), Some(0.5));
    assert_eq!(rule.evaluate(2.), Some(2.5));
    assert_eq!(rule.evaluate(f64::NAN), None);
    assert_eq!(inverse.finish().unwrap().evaluate(0.), None);
}
#[test]
fn overflow_cannot_be_hidden_by_a_later_predicate() {
    let x = Law::<f64>::input();
    let rule = x
        .scalar_multiplication(2.)
        .less_than(1.)
        .select(-0., 1.)
        .finish()
        .unwrap();
    assert_eq!(rule.evaluate(f64::MAX), None);
    assert_eq!(rule.evaluate(0.).unwrap().to_bits(), (-0.0_f64).to_bits());
}
