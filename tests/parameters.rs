//! Check the configuration boundary at both real widths.
#![cfg(feature = "deferred")]
use staged_math::{
    compute::{ExecutionContext, Executor, Precision, specialize},
    parameters,
};
parameters! {
    #[derive(Debug)]
    /// Mixed model inputs.
    pub struct Settings {
        /// Signed input.
        pub scale: Real,
        step: Real,
        count: usize,
        label: String,
        enabled: bool,
    }
}

#[test]
fn one_resolution_preserves_labels_and_checks_every_real() {
    for precision in [Precision::Single, Precision::Double] {
        let ctx = ExecutionContext::declare().with_precision(precision);
        let mut input = Settings {
            scale: -0.,
            step: 0.1,
            count: usize::MAX,
            label: "Euler".into(),
            enabled: true,
        };
        specialize!(ctx.manifest(), |fields, Real| {
            let p = input.resolve(fields).unwrap();
            assert!(p.scale.is_sign_negative());
            assert_eq!(p.step, 0.1 as Real);
            assert_eq!(
                (p.count, p.label.as_str(), p.enabled),
                (usize::MAX, "Euler", true)
            );
            for bad in [f64::NAN, f64::INFINITY] {
                input.step = bad;
                assert_eq!(input.resolve(fields).unwrap_err().name, "step");
            }
            for wide in [f64::MAX, f64::MIN_POSITIVE] {
                input.step = wide;
                assert_eq!(
                    input.resolve(fields).is_err(),
                    precision == Precision::Single
                );
            }
        });
    }
}
