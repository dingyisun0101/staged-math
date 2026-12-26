#![cfg(feature = "deferred")]
#![allow(dead_code)]
use staged_math::{Slots, compute::*};
pub fn manifest() -> Manifest {
    Precision::Double.prepare(|m| m)
}
pub fn wide(m: Manifest) -> Binding<f64> {
    let Specialization::Double(r) = m.specialize() else {
        panic!("expected double")
    };
    r
}
pub fn narrow(m: Manifest) -> Slots<f32> {
    let Specialization::Single(r) = m.specialize() else {
        panic!("expected single")
    };
    Slots::from(r)
}
pub fn slots() -> Slots<f64> {
    wide(manifest()).into()
}
