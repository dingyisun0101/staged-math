#![cfg(feature = "cpu")]
//! Observation cadence does not become an effect or repeat initialization.
use staged_math::kernel::{KernelInputs, KernelOutputs, KernelUpdate, PreparedKernel};
use staged_math::prelude::*;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn measurement_only_initializers_run_once_per_instance_and_rebuild_after_restore() -> Result<()> {
    let context = ExecutionContext::cpu_with_resources(CpuResources::bounded(1)?, None)?;
    let calls = Arc::new(AtomicUsize::new(0));
    let initialized = calls.clone();
    let mut factor = Scalar::declare()?.with_representation::<f32>()?;
    factor.with_initializer(generated_native(move |_| {
        initialized.fetch_add(1, Ordering::SeqCst);
        Ok(3_f32)
    }))?;
    let mut value = Scalar::declare()?;
    value.with_initializer(real!(2))?;
    let increment = (&mut value)
        .scalar_addition(real!(1))
        .write_result_to(ThisObject)?;
    let prepared = State::declare()
        .include(&value)
        .with_transition(UpdatePlan::ordered((increment,)))
        .prepare(&context)?;
    let expression = (&value)
        .scalar_multiplication(&factor)
        .write_result_to(NewObject)?;
    let measurement = prepared.prepare_observation(&expression)?;
    let mut first = prepared.instantiate()?;
    let second = prepared.instantiate()?;
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(first.observe(&measurement)?.native_value::<f32>()?, 6.0);
    first.execute()?;
    assert_eq!(first.observe(&measurement)?.native_value::<f32>()?, 9.0);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(second.observe(&measurement)?.native_value::<f32>()?, 6.0);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let checkpoint = first.checkpoint("measurement constants v1")?;
    let restored = prepared.instantiate_from_checkpoint(&checkpoint, "measurement constants v1")?;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(restored.observe(&measurement)?.native_value::<f32>()?, 9.0);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    drop((first, second, restored));
    assert_eq!(context.resident_bytes(), 0);
    Ok(())
}

#[test]
fn failed_static_initialization_releases_partial_shared_branches() -> Result<()> {
    let context = ExecutionContext::cpu_with_resources(CpuResources::bounded(1)?, None)?;
    let first_calls = Arc::new(AtomicUsize::new(0));
    let second_calls = Arc::new(AtomicUsize::new(0));
    let counter = first_calls.clone();
    let mut first = Scalar::declare()?.with_representation::<f32>()?;
    first.with_initializer(generated_native(move |_| {
        counter.fetch_add(1, Ordering::SeqCst);
        Ok(3_f32)
    }))?;
    let counter = second_calls.clone();
    let mut second = Scalar::declare()?.with_representation::<f32>()?;
    second.with_initializer(generated_native(move |_| {
        if counter.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(Error::new(
                ErrorKind::Domain,
                "measurement fixture initialization failure",
            ));
        }
        Ok(5_f32)
    }))?;
    let sum = (&first)
        .scalar_addition(&second)
        .write_result_to(NewObject)?;
    let square = (&first)
        .scalar_multiplication(&first)
        .write_result_to(NewObject)?;
    let factor = (&sum).scalar_addition(&square).write_result_to(NewObject)?;
    let mut value = Scalar::declare()?;
    value.with_initializer(real!(2))?;
    let prepared = State::declare().include(&value).prepare(&context)?;
    let expression = (&value)
        .scalar_multiplication(&factor)
        .write_result_to(NewObject)?;
    let measurement = prepared.prepare_observation(&expression)?;
    let run = prepared.instantiate()?;
    let before = context.resident_bytes();
    let error = run.observe(&measurement).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Domain);
    assert!(
        error
            .to_string()
            .contains("measurement fixture initialization failure")
    );
    assert_eq!(context.resident_bytes(), before);
    assert_eq!(run.observe(&value)?.native_value::<f32>()?, 2.0);
    assert_eq!(run.observe(&measurement)?.native_value::<f32>()?, 34.0);
    assert_eq!(run.observe(&measurement)?.native_value::<f32>()?, 34.0);
    assert_eq!(first_calls.load(Ordering::SeqCst), 2);
    assert_eq!(second_calls.load(Ordering::SeqCst), 2);
    drop(run);
    assert_eq!(context.resident_bytes(), 0);
    Ok(())
}

#[test]
fn bounded_native_observations_initialize_caches_only_on_demand() -> Result<()> {
    let context = ExecutionContext::cpu_with_resources(CpuResources::bounded(2)?, None)?;
    let factories = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let initializations = Arc::new(AtomicUsize::new(0));
    let initialization_count = initializations.clone();
    let mut value = Scalar::declare()?.with_representation::<f32>()?;
    value.with_initializer(generated_native(move |_| {
        initialization_count.fetch_add(1, Ordering::SeqCst);
        Ok(2_f32)
    }))?;
    let increment = (&mut value)
        .scalar_addition(real!(1))
        .write_result_to(ThisObject)?;
    let prepared = State::declare()
        .include(&value)
        .with_transition(UpdatePlan::ordered((increment,)))
        .prepare(&context)?;
    let mut result = Scalar::declare()?;
    result.with_initializer(real!(0))?;
    let mut kernel = KernelUpdate::declare("sampled read-only reduction")?;
    let input = kernel.read(&value);
    let mut factor = Scalar::declare()?;
    factor.with_initializer(real!(2))?;
    let factor = kernel.read(&factor);
    let output = kernel.write_result_to(&mut result);
    kernel.require_same_representation(&input, &output)?;
    kernel.require_same_representation(&input, &factor)?;
    let factory_count = factories.clone();
    let call_count = calls.clone();
    let update = kernel.with_implementation(move |_| {
        let (input, factor, output, factory_count, call_count) = (
            input.clone(),
            factor.clone(),
            output.clone(),
            factory_count.clone(),
            call_count.clone(),
        );
        Ok(PreparedKernel::new(move |_| {
            factory_count.fetch_add(1, Ordering::SeqCst);
            let (input, factor, output, call_count) = (
                input.clone(),
                factor.clone(),
                output.clone(),
                call_count.clone(),
            );
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    call_count.fetch_add(1, Ordering::SeqCst);
                    let value = inputs.read::<f32>(&input)?.get(0)?;
                    let factor = inputs.read::<f32>(&factor)?.get(0)?;
                    outputs.write(&output, |values: &mut [f32]| {
                        values[0] = value * factor;
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let measurement =
        prepared.prepare_observation(ObservationDefinition::declare(update, &result)?)?;
    assert_eq!(initializations.load(Ordering::SeqCst), 0);
    let mut first = prepared.instantiate()?;
    let second = prepared.instantiate()?;
    for _ in 0..3 {
        first.execute()?;
    }
    assert_eq!(factories.load(Ordering::SeqCst), 0);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(first.observe(&measurement)?.native_value::<f32>()?, 10.0);
    assert_eq!(first.observe(&measurement)?.native_value::<f32>()?, 10.0);
    assert_eq!(factories.load(Ordering::SeqCst), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(second.observe(&measurement)?.native_value::<f32>()?, 4.0);
    assert_eq!(factories.load(Ordering::SeqCst), 2);
    assert_eq!(first.completed_steps(), 3);
    assert_eq!(first.observe(&value)?.native_value::<f32>()?, 5.0);
    assert_eq!(initializations.load(Ordering::SeqCst), 2);
    Ok(())
}

#[test]
fn prepared_expression_reads_current_state_without_committing_or_advancing() {
    let context = ExecutionContext::cpu().unwrap();
    let mut value = Scalar::declare().unwrap();
    value.with_initializer(real!(2)).unwrap();
    let update = (&mut value)
        .scalar_addition(real!(1))
        .write_result_to(ThisObject)
        .unwrap();
    let definition = State::declare()
        .include(&value)
        .with_transition(UpdatePlan::ordered((update,)));
    let prepared = definition.prepare(&context).unwrap();
    let mut result = Scalar::declare().unwrap();
    result.with_initializer(real!(0)).unwrap();
    let reduction = (&value)
        .scalar_multiplication(real!(2))
        .write_result_to(&mut result)
        .unwrap();
    let measurement = prepared
        .prepare_observation(ObservationDefinition::declare(reduction, &result).unwrap())
        .unwrap();
    assert_eq!(context.resident_bytes(), 0);
    let mut first = prepared.instantiate().unwrap();
    let independent = prepared.instantiate().unwrap();
    assert_eq!(
        first
            .observe(&measurement)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.0
    );
    first.execute().unwrap();
    first.execute().unwrap();
    assert_eq!(
        first
            .observe(&measurement)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        8.0
    );
    assert_eq!(first.completed_steps(), 2);
    assert_eq!(
        first
            .observe(&value)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.0
    );
    assert_eq!(
        independent
            .observe(&measurement)
            .unwrap()
            .native_value::<f32>()
            .unwrap(),
        4.0
    );
    let other = definition.prepare(&context).unwrap().instantiate().unwrap();
    assert_eq!(
        other.observe(&measurement).unwrap_err().kind(),
        ErrorKind::Execution
    );
}

#[test]
fn dense_native_handoff_moves_the_observed_allocation_and_never_casts() {
    let context = ExecutionContext::cpu().unwrap();
    let mut vector = Vector::declare(Axis::with_length(3).unwrap()).unwrap();
    vector.with_initializer(vec![1.0_f32, -0.0, 3.0]).unwrap();
    let state = vector.prepare(&context).unwrap().instantiate().unwrap();
    let snapshot = state.observe().unwrap();
    let pointer = snapshot.native_values::<f32>().unwrap().as_ptr();
    let owned = snapshot.into_native_values::<f32>().unwrap();
    assert_eq!(owned.as_ptr(), pointer);
    assert_eq!(owned[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(
        state
            .observe()
            .unwrap()
            .into_native_values::<f64>()
            .unwrap_err()
            .kind(),
        ErrorKind::Representation
    );
}
