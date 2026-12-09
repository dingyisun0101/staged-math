use staged_math::prelude::*;
fn main() -> Result<()> { assert_eq!(2_i8.addition(3_i8)?, 5); assert!(127_i8.addition(1_i8).is_err()); Ok(()) }
