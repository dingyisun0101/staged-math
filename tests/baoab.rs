//! Analytic splitting checks and a one-step host event fixture.
use staged_math::{Baoab, BaoabError};

#[test]
fn final_kick_uses_both_new_endpoints() {
    // Two sites, unit coupling, no tether. The first kick gives [3, -2].
    // The first drift gives [2.5, 2]. The bath gives [2, -1.5].
    // The second drift reverses the sign of the bond extension.
    let (mut q, mut v) = ([f64::NAN; 2], [f64::NAN; 2]);
    Baoab
        .prepare(1.0)
        .unwrap()
        .advance(
            (&[1.0, 3.0], &[2.0, -1.0]),
            (&mut q, &mut v),
            |[l, x, r]| (l - x) + (r - x),
            |i, u| Some(0.5 * u + if i == 0 { 0.5 } else { -0.5 }),
        )
        .unwrap();
    assert_eq!(q, [3.5, 1.25]);
    assert_eq!(v, [0.875, -0.375]);
}

#[test]
fn invalid_intervals_shapes_and_stages_are_rejected() {
    for dt in [
        0.0,
        -1.0,
        f64::INFINITY,
        f64::NAN,
        f64::from_bits(1),
        f64::from_bits(3),
    ] {
        assert_eq!(Baoab.prepare(dt).unwrap_err(), BaoabError::Interval);
    }
    let step = Baoab.prepare(1.0).unwrap();
    let old = (&[0.0][..], &[1.0][..]);
    let (mut q, mut v) = ([0.0], [0.0]);
    assert_eq!(
        step.advance(old, (&mut [], &mut v), |_| 0.0, |_, x| Some(x)),
        Err(BaoabError::Shape)
    );
    assert_eq!(
        step.advance((&[], &[]), (&mut [], &mut []), |_| 0.0, |_, x| Some(x)),
        Err(BaoabError::Shape)
    );
    assert_eq!(
        step.advance(old, (&mut q, &mut v), |_| 0.0, |_, _| None),
        Err(BaoabError::Bath)
    );
    assert_eq!(
        step.advance(old, (&mut q, &mut v), |_| 0.0, |_, _| Some(f64::NAN)),
        Err(BaoabError::NonFinite)
    );
    assert_eq!(
        step.advance(
            old,
            (&mut q, &mut v),
            |[_, x, _]| if x == 0.0 { 0.0 } else { f64::INFINITY },
            |_, x| Some(x)
        ),
        Err(BaoabError::NonFinite)
    );
}

#[cfg(feature = "tensor")]
#[test]
fn one_draw_per_site_and_atomic_failure() -> Result<(), Box<dyn std::error::Error>> {
    use staged_math::{
        Axis,
        compute::{Error, ExecutionContext, Inputs},
        random::{ExperimentRng, NormalTransform, Purpose, Stream},
    };
    let normal = Purpose::named("math.test").standard_normal_f64(NormalTransform::Host);
    let e = ExperimentRng::splitmix64_v1(42, [Stream::independent("x", 1)], [normal.purpose()])?;
    let mut events = normal.events(support::manifest())?;
    let axis = Axis::with_length(3)?;
    let mut q = support::slots().vector(&axis)?;
    let mut v = support::slots().vector(&axis)?;
    let mut wrong = support::slots().vector(&Axis::with_length(3)?)?;
    let p = support::slots().scalar()?;
    let method = Baoab.prepare(1.0)?;
    let bath = |u, z| Some(u + z);
    assert!(
        method
            .transition((&mut q, &mut wrong), &p, &mut events, |_, _| 0.0, bath)
            .is_err()
    );
    let mut uniform = Purpose::named("other")
        .unit_f64(0)
        .events(support::manifest())?;
    assert!(
        method
            .transition((&mut q, &mut v), &p, &mut uniform, |_, _| 0.0, bath)
            .is_err()
    );
    let evolution = method.transition(
        (&mut q, &mut v),
        &p,
        &mut events,
        |[_, x, _], mode| {
            if mode < 0.0 && x != 0.0 {
                f64::NAN
            } else {
                0.0
            }
        },
        bath,
    )?;
    let plan = support::manifest()
        .program()
        .transition(evolution)
        .prepare(&ExecutionContext::declare())?;
    let start = |mode, first| -> staged_math::Result<_> {
        let mut data = Inputs::new();
        p.bind(&mut data, mode)?;
        q.bind(&mut data, [0.0; 3])?;
        v.bind(&mut data, [0.0; 3])?;
        events.bind(&mut data, &e, "x", 1, first)?;
        plan.instantiate(data)
    };
    let t = (1_u64 << 54) + 3;
    let mut run = start(1.0, t)?;
    run.execute()?;
    let draws = e.bind("x", 1, normal)?.host()?.at(t);
    let expected = [0, 1, 2].map(|i| draws.sample(i, 0));
    assert_eq!(run.observe(v.field())?, expected);
    assert_eq!(run.observe(q.field())?, expected.map(|x| 0.5 * x));
    assert_eq!(run.observe(events.next_event())?, [t + 1]);
    for (mode, first, error) in [
        (-1.0, t, Error::Kernel("non-finite BAOAB stage")),
        (1.0, u64::MAX, Error::StepOverflow),
    ] {
        let mut bad = start(mode, first)?;
        for _ in 0..2 {
            assert!(matches!(bad.execute(),Err(Error::Execution{cause,..}) if *cause == error));
            assert_eq!(bad.completed_steps(), 0);
            assert_eq!(bad.observe(events.next_event())?, [first]);
            assert_eq!(bad.observe(q.field())?, [0.0; 3]);
            assert_eq!(bad.observe(v.field())?, [0.0; 3]);
        }
    }
    Ok(())
}

mod support;
