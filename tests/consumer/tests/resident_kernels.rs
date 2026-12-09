//! Independent library-author contracts; no access to mathematical compiler internals.
#![cfg(feature = "cpu")]
use staged_math::{
    kernel::{KernelInputs, KernelOutputs, KernelUpdate, PreparedKernel},
    prelude::*,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn coupled_kernel_binds_once_and_restores_independent_caches() -> Result<()> {
    let mut position = Scalar::declare()?.with_representation::<f64>()?;
    let mut velocity = Scalar::declare()?;
    let acceleration = Scalar::declare()?;
    let time_step = Scalar::declare()?;
    let factories = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let mut kernel = KernelUpdate::declare("explicit Euler particle step")?;
    let position_input = kernel.read(&position);
    let velocity_input = kernel.read(&velocity);
    let acceleration_input = kernel.read(&acceleration);
    let time_step_input = kernel.read(&time_step);
    let next_position = kernel.write_result_to(&mut position);
    let next_velocity = kernel.write_result_to(&mut velocity);
    for other in [
        &velocity_input,
        &acceleration_input,
        &time_step_input,
        &next_position,
        &next_velocity,
    ] {
        kernel.require_same_representation(&position_input, other)?;
    }
    let factory_count = factories.clone();
    let call_count = calls.clone();
    let update = kernel.with_implementation(move |binding| {
        assert!(
            binding
                .argument(&velocity_input)?
                .has_representation::<f64>()
        );
        let (
            position_input,
            velocity_input,
            acceleration_input,
            time_step_input,
            next_position,
            next_velocity,
        ) = (
            position_input.clone(),
            velocity_input.clone(),
            acceleration_input.clone(),
            time_step_input.clone(),
            next_position.clone(),
            next_velocity.clone(),
        );
        let factory_count = factory_count.clone();
        let call_count = call_count.clone();
        Ok(PreparedKernel::new(move |_initial| {
            factory_count.fetch_add(1, Ordering::SeqCst);
            let (
                position_input,
                velocity_input,
                acceleration_input,
                time_step_input,
                next_position,
                next_velocity,
            ) = (
                position_input.clone(),
                velocity_input.clone(),
                acceleration_input.clone(),
                time_step_input.clone(),
                next_position.clone(),
                next_velocity.clone(),
            );
            let call_count = call_count.clone();
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    call_count.fetch_add(1, Ordering::SeqCst);
                    let position = inputs.read::<f64>(&position_input)?;
                    let velocity = inputs.read::<f64>(&velocity_input)?;
                    let acceleration = inputs.read::<f64>(&acceleration_input)?;
                    let time_step = inputs.read::<f64>(&time_step_input)?.get(0)?;
                    outputs.write(&next_position, |output: &mut [f64]| {
                        output[0] = position.get(0)? + velocity.get(0)? * time_step;
                        Ok(())
                    })?;
                    outputs.write(&next_velocity, |output: &mut [f64]| {
                        output[0] = velocity.get(0)? + acceleration.get(0)? * time_step;
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let program = UpdatePlan::ordered((update,));
    let sources = Initializers::new()
        .with_initializer(&position, real!(2))?
        .with_initializer(&velocity, real!(3))?
        .with_initializer(&acceleration, real!(-2))?
        .with_initializer(&time_step, real!(0.25))?;
    let context = ExecutionContext::cpu()?;
    let prepared = program.prepare_from(sources, &context)?;
    assert_eq!(factories.load(Ordering::SeqCst), 0);
    assert_eq!(
        prepared.binding_report().outputs.len(),
        4,
        "public identities remain deduplicated and exclude private cache frontiers"
    );
    assert_eq!(prepared.representation_of(&velocity)?, "f64");
    let mut first = prepared.instantiate()?;
    let second = prepared.instantiate()?;
    assert_eq!(factories.load(Ordering::SeqCst), 2);
    first.execute()?;
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(first.observe(&position)?.native_value::<f64>()?, 2.75);
    assert_eq!(first.observe(&velocity)?.native_value::<f64>()?, 2.5);
    assert_eq!(second.observe(&position)?.native_value::<f64>()?, 2.0);
    let checkpoint = first.checkpoint("particle-euler:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&checkpoint, "particle-euler:v1")?;
    assert_eq!(factories.load(Ordering::SeqCst), 3);
    first.execute()?;
    restored.execute()?;
    assert_eq!(restored.completed_steps(), 2);
    assert_eq!(first.observe(&position)?.native_value::<f64>()?, 3.375);
    assert_eq!(restored.observe(&position)?.native_value::<f64>()?, 3.375);
    Ok(())
}

#[test]
fn native_kernel_registry_covers_every_representation() -> Result<()> {
    let context = ExecutionContext::cpu()?;
    macro_rules! check {
        ($native:ty,$value:expr) => {{
            let mut object = Scalar::declare()?.with_representation::<$native>()?;
            object.with_initializer($value)?;
            let mut kernel = KernelUpdate::declare("native identity")?;
            let source = kernel.read(&object);
            let destination = kernel.write_result_to(&mut object);
            let update = kernel.with_implementation(move |_binding| {
                let source = source.clone();
                let destination = destination.clone();
                Ok(PreparedKernel::new(move |_| {
                    let source = source.clone();
                    let destination = destination.clone();
                    Ok(
                        move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                            let values = inputs.read::<$native>(&source)?;
                            assert!(values.contiguous_values().is_some());
                            outputs.write(&destination, |output: &mut [$native]| {
                                output[0] = values.get(0)?;
                                Ok(())
                            })
                        },
                    )
                }))
            })?;
            let mut state = UpdatePlan::ordered((update,));
            state.materialize(&context)?;
            state.execute()?;
            assert_eq!(object.observe()?.native_value::<$native>()?, $value);
        }};
    }
    check!(i8, -3_i8);
    check!(i16, -3_i16);
    check!(i32, -3_i32);
    check!(i64, -3_i64);
    check!(i128, i128::MIN);
    check!(isize, -3_isize);
    check!(u8, 3_u8);
    check!(u16, 3_u16);
    check!(u32, 3_u32);
    check!(u64, 3_u64);
    check!(u128, u128::MAX);
    check!(usize, 3_usize);
    check!(f32, -0.0_f32);
    check!(f64, -0.0_f64);
    check!(bool, true);
    check!(ComplexValue<f32>, ComplexValue::new(2_f32, -3_f32));
    check!(ComplexValue<f64>, ComplexValue::new(2_f64, -3_f64));
    Ok(())
}

#[test]
fn strict_real_predicate_can_write_boolean_without_a_cast() -> Result<()> {
    let axis = Axis::with_integer_indices(-1..=1)?;
    let mut influence = Vector::declare(axis.clone())?;
    influence.with_initializer(real!([0.25, 0.5, 0.75]))?;
    let threshold = Scalar::declare()?;
    let mut excited = Vector::declare(axis)?.with_representation::<bool>()?;
    excited.with_initializer(zeros())?;
    let mut kernel = KernelUpdate::declare("strict activation threshold")?;
    let influence_input = kernel.read(&influence);
    let threshold_input = kernel.read(&threshold);
    let excited_output = kernel.write_result_to(&mut excited);
    kernel.require_same_representation(&influence_input, &threshold_input)?;
    let update = kernel.with_implementation(move |binding| {
        assert!(
            binding
                .argument(&influence_input)?
                .has_representation::<f32>()
        );
        let influence_input = influence_input.clone();
        let threshold_input = threshold_input.clone();
        let excited_output = excited_output.clone();
        Ok(PreparedKernel::new(move |_| {
            let influence_input = influence_input.clone();
            let threshold_input = threshold_input.clone();
            let excited_output = excited_output.clone();
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    let influence = inputs.read::<f32>(&influence_input)?;
                    let threshold = inputs.read::<f32>(&threshold_input)?.get(0)?;
                    outputs.write(&excited_output, |values: &mut [bool]| {
                        for (value, influence) in values.iter_mut().zip(influence.iter()) {
                            *value = influence > threshold;
                        }
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let mut prepared = UpdatePlan::simultaneous((update,))
        .prepare_from(
            Initializers::new().with_initializer(&threshold, real!(0.5))?,
            &ExecutionContext::cpu()?,
        )?
        .instantiate()?;
    prepared.execute()?;
    assert_eq!(
        prepared.observe(&excited)?.native_values::<bool>()?,
        &[false, false, true]
    );
    Ok(())
}

#[test]
fn dynamic_read_expressions_are_recomputed_after_ordered_writes() -> Result<()> {
    let mut count = Scalar::declare()?.with_representation::<i8>()?;
    count.with_initializer(integer!(1))?;
    let twice = (&count)
        .scalar_multiplication(integer!(2))
        .write_result_to(NewObject)?;
    let mut result = Scalar::declare()?;
    result.with_initializer(integer!(0))?;
    let increment = (&mut count)
        .scalar_addition(integer!(1))
        .write_result_to(ThisObject)?;
    let mut kernel = KernelUpdate::declare("read current derived value")?;
    let source = kernel.read(&twice);
    let destination = kernel.write_result_to(&mut result);
    kernel.require_same_representation(&source, &destination)?;
    let update = kernel.with_implementation(move |binding| {
        assert!(binding.argument(&source)?.has_representation::<i8>());
        let source = source.clone();
        let destination = destination.clone();
        Ok(PreparedKernel::new(move |_| {
            let source = source.clone();
            let destination = destination.clone();
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    let value = inputs.read::<i8>(&source)?.get(0)?;
                    outputs.write(&destination, |output: &mut [i8]| {
                        output[0] = value;
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let mut plan = UpdatePlan::ordered((increment, update));
    plan.materialize(&ExecutionContext::cpu()?)?;
    plan.execute()?;
    assert_eq!(result.observe()?.native_value::<i8>()?, 4);
    plan.execute()?;
    assert_eq!(result.observe()?.native_value::<i8>()?, 6);
    Ok(())
}

#[test]
fn foreign_ports_and_overlapping_coupled_destinations_are_rejected() -> Result<()> {
    let mut value = Scalar::declare()?;
    value.with_initializer(integer!(1))?;
    let mut alias = value.clone();
    let mut first = KernelUpdate::declare("first")?;
    let foreign = first.read(&value);
    let mut second = KernelUpdate::declare("second")?;
    let destination = second.write_result_to(&mut value);
    assert!(
        second
            .require_same_representation(&foreign, &destination)
            .is_err()
    );
    let _duplicate = second.write_result_to(&mut alias);
    let update = second.with_implementation(|_| {
        Ok(PreparedKernel::new(|_| {
            Ok(|_: &KernelInputs<'_>, _: &mut KernelOutputs<'_>| Ok(()))
        }))
    })?;
    assert!(
        UpdatePlan::ordered((update,))
            .prepare(&ExecutionContext::cpu()?)
            .is_err()
    );
    Ok(())
}

#[test]
fn missing_outputs_and_invalid_native_results_poison_the_run() -> Result<()> {
    for invalid in [false, true] {
        let mut object = Scalar::declare()?;
        object.with_initializer(real!(1))?;
        let mut kernel = KernelUpdate::declare("invalid result check")?;
        let destination = kernel.write_result_to(&mut object);
        let update = kernel.with_implementation(move |_| {
            let destination = destination.clone();
            Ok(PreparedKernel::new(move |_| {
                let destination = destination.clone();
                Ok(
                    move |_: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                        if invalid {
                            outputs.write(&destination, |values: &mut [f32]| {
                                values[0] = f32::INFINITY;
                                Ok(())
                            })?;
                        }
                        Ok(())
                    },
                )
            }))
        })?;
        let mut run = UpdatePlan::ordered((update,))
            .prepare(&ExecutionContext::cpu()?)?
            .instantiate()?;
        let error = run
            .execute()
            .expect_err("invalid numerical result must fail");
        assert!(error.to_string().contains("invalid result check"));
        assert!(run.is_failed());
        assert_eq!(run.completed_steps(), 0);
        assert!(run.observe(&object).is_err());
    }
    Ok(())
}

#[cfg(feature = "algorithms")]
#[test]
fn ordered_categorical_events_keep_compact_labels_and_wider_exact_counts() -> Result<()> {
    use staged_math::algorithm::{categorical::replace_label, sampling::NativeWeightedIndex};
    let site_axis = Axis::with_integer_indices(1..=300)?;
    let category_axis = Axis::with_integer_indices(1..=2)?;
    let mut labels = Vector::declare(site_axis)?.with_representation::<u8>()?;
    let mut initial_labels = vec![0_u8; 300];
    initial_labels[1] = 1;
    initial_labels[2] = 1;
    labels.with_initializer(initial_labels)?;
    let mut counts = Vector::declare(category_axis)?
        .with_representation::<u16>()?
        .with_integer_bounds(IntegerBounds::inclusive(0_u16..=300)?)?;
    counts.with_initializer(vec![298_u16, 2])?;
    let mut kernel = KernelUpdate::declare("ordered categorical replacement batch")?;
    let label_input = kernel.read(&labels);
    let count_input = kernel.read(&counts);
    let label_output = kernel.write_result_to(&mut labels);
    let count_output = kernel.write_result_to(&mut counts);
    let update = kernel.with_implementation(move |binding| {
        assert!(binding.argument(&label_input)?.has_representation::<u8>());
        assert!(binding.argument(&count_input)?.has_representation::<u16>());
        let (label_input, count_input, label_output, count_output) = (
            label_input.clone(),
            count_input.clone(),
            label_output.clone(),
            count_output.clone(),
        );
        Ok(PreparedKernel::new(move |initial| {
            let initial_counts = initial.read::<u16>(&count_input)?;
            let initial_counts = initial_counts.contiguous_values().expect("dense fixture");
            let mut index = initial
                .context()
                .allocate_host(256, || {
                    Ok(NativeWeightedIndex::new(initial_counts).expect("valid conserved fixture"))
                })
                .map_err(execution_error)?;
            let (label_input, count_input, label_output, count_output) = (
                label_input.clone(),
                count_input.clone(),
                label_output.clone(),
                count_output.clone(),
            );
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    let labels = inputs.read::<u8>(&label_input)?;
                    let counts = inputs.read::<u16>(&count_input)?;
                    let mut new_counts = [counts.get(0)?, counts.get(1)?];
                    let cache = inputs
                        .context()
                        .host_mut(&mut index)
                        .map_err(execution_error)?;
                    if cache.weights() != new_counts {
                        *cache = NativeWeightedIndex::new(&new_counts)?;
                    }
                    outputs.write(&label_output, |new_labels: &mut [u8]| {
                        for (destination, value) in new_labels.iter_mut().zip(labels.iter()) {
                            *destination = value;
                        }
                        // The second event reads the first event's newly changed source.
                        for (source, target) in [(0, 1), (1, 2)] {
                            let previous = new_labels[target];
                            let replacement = new_labels[source];
                            if replace_label(&mut new_labels[target], replacement, &mut new_counts)
                                .map_err(|error| Error::new(ErrorKind::Domain, error.to_string()))?
                                .is_some()
                            {
                                cache.transfer_weight(
                                    previous as usize,
                                    replacement as usize,
                                    1_u16,
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                    assert_eq!(cache.total(), 300_u16);
                    assert_eq!(cache.weights(), new_counts);
                    outputs.write(&count_output, |values: &mut [u16]| {
                        values.copy_from_slice(&new_counts);
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let context = ExecutionContext::cpu()?;
    let prepared = UpdatePlan::ordered((update,)).prepare(&context)?;
    let mut run = prepared.instantiate()?;
    run.execute()?;
    assert!(
        run.observe(&labels)?
            .native_values::<u8>()?
            .iter()
            .all(|&value| value == 0)
    );
    assert_eq!(run.observe(&counts)?.native_values::<u16>()?, &[300_u16, 0]);
    let saved = run.checkpoint("ordered-events:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&saved, "ordered-events:v1")?;
    restored.execute()?;
    assert_eq!(
        restored.observe(&counts)?.native_values::<u16>()?,
        &[300_u16, 0]
    );
    Ok(())
}

/// Converts a checked execution failure without hiding its underlying diagnostic.
#[cfg(any(feature = "algorithms", feature = "structures"))]
fn execution_error(error: impl std::fmt::Display) -> Error {
    Error::new(ErrorKind::Execution, error.to_string())
}

#[cfg(feature = "structures")]
#[test]
fn moving_positions_rebuild_an_admitted_run_local_spatial_cache() -> Result<()> {
    use staged_math::structure::NativeSpatialIndex;
    let mut positions = Matrix::declare(
        Axis::with_integer_indices(1..=3)?,
        Axis::with_labels(["x", "y"])?,
    )?;
    positions.with_initializer(real!([[0.1, 0.1], [0.2, 0.1], [0.9, 0.9]]))?;
    let mut nearby_pairs = Scalar::declare()?.with_representation::<u8>()?;
    nearby_pairs.with_initializer(integer!(0))?;
    let mut kernel = KernelUpdate::declare("moving-particle neighborhood cache")?;
    let position_input = kernel.read(&positions);
    let position_output = kernel.write_result_to(&mut positions);
    let pair_output = kernel.write_result_to(&mut nearby_pairs);
    let update = kernel.with_implementation(move |_| {
        let (position_input, position_output, pair_output) = (
            position_input.clone(),
            position_output.clone(),
            pair_output.clone(),
        );
        Ok(PreparedKernel::new(move |initial| {
            // A conservative fixed upper bound covers this three-point cache's
            // metadata, occupied cells, hash capacity and native records.
            let mut cells = initial
                .context()
                .allocate_host(64 * 1024, || {
                    Ok(NativeSpatialIndex::new(&[0_f32; 2], &[2_f32; 2], 0.25_f32)
                        .expect("valid geometry fixture"))
                })
                .map_err(execution_error)?;
            let (position_input, position_output, pair_output) = (
                position_input.clone(),
                position_output.clone(),
                pair_output.clone(),
            );
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    let positions = inputs.read::<f32>(&position_input)?;
                    let positions = positions.contiguous_values().expect("dense fixture");
                    let cells = inputs
                        .context()
                        .host_mut(&mut cells)
                        .map_err(execution_error)?;
                    cells.rebuild(positions, 3).map_err(execution_error)?;
                    let mut count = 0_u8;
                    cells.for_each_candidate_pair(|left, right| {
                        let dx = positions[2 * left] - positions[2 * right];
                        let dy = positions[2 * left + 1] - positions[2 * right + 1];
                        if dx * dx + dy * dy <= 0.25_f32 * 0.25 {
                            count += 1;
                        }
                    });
                    outputs.write(&pair_output, |values: &mut [u8]| {
                        values[0] = count;
                        Ok(())
                    })?;
                    outputs.write(&position_output, |values: &mut [f32]| {
                        values.copy_from_slice(positions);
                        values[2] += 0.5;
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let prepared = UpdatePlan::ordered((update,)).prepare(&ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    run.execute()?;
    assert_eq!(run.observe(&nearby_pairs)?.native_value::<u8>()?, 1);
    let saved = run.checkpoint("moving-particles:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&saved, "moving-particles:v1")?;
    run.execute()?;
    restored.execute()?;
    assert_eq!(run.observe(&nearby_pairs)?.native_value::<u8>()?, 0);
    assert_eq!(restored.observe(&nearby_pairs)?.native_value::<u8>()?, 0);
    assert_eq!(
        run.observe(&positions)?.native_values::<f32>()?,
        restored.observe(&positions)?.native_values::<f32>()?
    );
    Ok(())
}

#[test]
fn custom_reads_obey_ordered_and_simultaneous_effect_boundaries() -> Result<()> {
    for simultaneous in [false, true] {
        let mut source = Scalar::declare()?;
        source.with_initializer(real!(1))?;
        let mut destination = Scalar::declare()?;
        destination.with_initializer(real!(0))?;
        let increment = (&mut source)
            .scalar_addition(real!(1))
            .write_result_to(ThisObject)?;
        let mut kernel = KernelUpdate::declare("read a preceding mathematical update")?;
        let source_port = kernel.read(&source);
        let destination_port = kernel.write_result_to(&mut destination);
        let update = kernel.with_implementation(move |_| {
            let source_port = source_port.clone();
            let destination_port = destination_port.clone();
            Ok(PreparedKernel::new(move |_| {
                let source_port = source_port.clone();
                let destination_port = destination_port.clone();
                Ok(
                    move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                        let value = inputs.read::<f32>(&source_port)?.get(0)?;
                        outputs.write(&destination_port, |values: &mut [f32]| {
                            values[0] = value;
                            Ok(())
                        })
                    },
                )
            }))
        })?;
        let program = if simultaneous {
            UpdatePlan::simultaneous((increment, update))
        } else {
            UpdatePlan::ordered((increment, update))
        };
        let mut run = program.prepare(&ExecutionContext::cpu()?)?.instantiate()?;
        run.execute()?;
        assert_eq!(
            run.observe(&destination)?.native_value::<f32>()?,
            if simultaneous { 1. } else { 2. }
        );
    }
    Ok(())
}

#[test]
fn kernel_checks_permanent_alias_bounds_before_coupled_publication() -> Result<()> {
    let mut values = Tensor::declare([Axis::with_length(2)?.with_name("site")?])?
        .with_representation::<u8>()?
        .with_integer_bounds(IntegerBounds::inclusive(0_u8..=10)?)?;
    values.with_initializer(vec![0_u8; 2])?;
    let constrained = values
        .view(Selection::new().select_range("site", 1..=1)?)?
        .with_integer_bounds(IntegerBounds::inclusive(0_u8..=1)?)?;
    let mut kernel = KernelUpdate::declare("permanent alias constraint")?;
    let destination = kernel.write_result_to(&mut values);
    let update = kernel.with_implementation(move |_| {
        let destination = destination.clone();
        Ok(PreparedKernel::new(move |_| {
            let destination = destination.clone();
            Ok(
                move |_: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    outputs.write(&destination, |values: &mut [u8]| {
                        values.copy_from_slice(&[2, 0]);
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let program = State::declare()
        .include(&values)
        .include(&constrained)
        .with_transition(UpdatePlan::ordered((update,)));
    let mut run = program.prepare(&ExecutionContext::cpu()?)?.instantiate()?;
    assert!(run.execute().is_err());
    assert_eq!(run.completed_steps(), 0);
    Ok(())
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_and_reversed_reads_keep_labels_and_disjoint_selected_writes() -> Result<()> {
    for storage in [Storage::Dense, Storage::Sparse] {
        let mut values = Tensor::declare([Axis::with_integer_indices(-2..=2)?.with_name("site")?])?
            .with_representation::<i16>()?
            .with_storage(storage)?;
        values.with_initializer(vec![1_i16, 0, 3, 0, 5])?;
        let reversed = values.view(Selection::new().select_progression("site", 2, -2, 3)?)?;
        let mut selected = values.view(Selection::new().select_progression("site", -2, 2, 3)?)?;
        let mut kernel = KernelUpdate::declare("reverse selected native values")?;
        let source = kernel.read(&reversed);
        let destination = kernel.write_result_to(&mut selected);
        let update = kernel.with_implementation(move |binding| {
            assert_eq!(
                binding.argument(&source)?.axes()[0].index_set(),
                &IndexSet::ArithmeticProgression {
                    first: 2,
                    step: -2,
                    length: 3
                }
            );
            let source = source.clone();
            let destination = destination.clone();
            Ok(PreparedKernel::new(move |_| {
                let source = source.clone();
                let destination = destination.clone();
                Ok(
                    move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                        let values = inputs.read::<i16>(&source)?;
                        assert!(values.contiguous_values().is_none());
                        outputs.write(&destination, |output: &mut [i16]| {
                            for (destination, value) in output.iter_mut().zip(values.iter()) {
                                *destination = value;
                            }
                            Ok(())
                        })
                    },
                )
            }))
        })?;
        let mut plan = UpdatePlan::ordered((update,)).retain(&values);
        plan.materialize(&ExecutionContext::cpu()?)?;
        plan.execute()?;
        assert_eq!(values.observe()?.native_values::<i16>()?, &[5, 0, 3, 0, 1]);
        assert_eq!(values.observe()?.storage(), storage);
    }
    Ok(())
}

#[test]
fn lowering_and_factory_failures_report_their_own_operation() -> Result<()> {
    for fail_in_factory in [false, true] {
        let mut object = Scalar::declare()?;
        object.with_initializer(real!(1))?;
        let mut kernel = KernelUpdate::declare("failing physics law")?;
        let _destination = kernel.write_result_to(&mut object);
        let update = kernel.with_implementation(move |_| {
            if !fail_in_factory {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "unsupported law representation",
                ));
            }
            Ok(PreparedKernel::new(
                |_| -> Result<fn(&KernelInputs<'_>, &mut KernelOutputs<'_>) -> Result<()>> {
                    Err(Error::new(
                        ErrorKind::Domain,
                        "invalid physical initialization",
                    ))
                },
            ))
        })?;
        let prepared = UpdatePlan::ordered((update,)).prepare(&ExecutionContext::cpu()?);
        let error = if fail_in_factory {
            prepared?.instantiate().err().expect("factory must fail")
        } else {
            prepared.err().expect("lowering must fail")
        };
        assert!(error.to_string().contains("failing physics law"));
    }
    Ok(())
}

#[test]
fn in_place_launch_rejects_a_read_already_owned_by_another_live_run() -> Result<()> {
    let context = ExecutionContext::cpu()?;
    let mut source = Scalar::declare()?;
    source.with_initializer(real!(1))?;
    source.materialize(&context)?;
    let mut destination = Scalar::declare()?;
    destination.with_initializer(real!(0))?;
    let factories = Arc::new(AtomicUsize::new(0));
    let factory_count = factories.clone();
    let mut kernel = KernelUpdate::declare("cross-run read exclusion")?;
    let _source = kernel.read(&source);
    let output = kernel.write_result_to(&mut destination);
    let update = kernel.with_implementation(move |_| {
        let factory_count = factory_count.clone();
        let output = output.clone();
        Ok(PreparedKernel::new(move |_| {
            factory_count.fetch_add(1, Ordering::SeqCst);
            let output = output.clone();
            Ok(
                move |_: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    outputs.write(&output, |values: &mut [f32]| {
                        values[0] = 1.;
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let mut program = UpdatePlan::ordered((update,));
    assert!(program.materialize(&context).is_err());
    assert_eq!(factories.load(Ordering::SeqCst), 0);
    assert_eq!(source.observe()?.native_value::<f32>()?, 1.);
    // Failed publication releases the destination's lifecycle reservation.
    destination.materialize(&context)?;
    Ok(())
}

#[test]
fn compact_destinations_validate_their_structural_invariants() -> Result<()> {
    let cases = [
        (Storage::Dense, [1_i16, 2, 3, 4], true),
        (Storage::Diagonal, [1, 0, 0, 2], true),
        (Storage::UpperTriangular, [1, 2, 0, 3], true),
        (Storage::StrictUpperTriangular, [0, 2, 0, 0], true),
        (Storage::LowerTriangular, [1, 0, 2, 3], true),
        (Storage::StrictLowerTriangular, [0, 0, 2, 0], true),
        (Storage::Symmetric, [1, 2, 2, 3], true),
        (Storage::Antisymmetric, [0, 2, -2, 0], true),
        (Storage::Symmetric, [1, 2, 3, 4], false),
        (Storage::Diagonal, [1, 2, 0, 3], false),
    ];
    let context = ExecutionContext::cpu()?;
    for (storage, expected, valid) in cases {
        let mut matrix = Matrix::declare(Axis::with_length(2)?, Axis::with_length(2)?)?
            .with_representation::<i16>()?
            .with_storage(storage)?;
        matrix.with_initializer(zeros())?;
        let mut kernel = KernelUpdate::declare("compact physical operator")?;
        let destination = kernel.write_result_to(&mut matrix);
        let update = kernel.with_implementation(move |_| {
            let destination = destination.clone();
            Ok(PreparedKernel::new(move |_| {
                let destination = destination.clone();
                Ok(
                    move |_: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                        outputs.write(&destination, |values: &mut [i16]| {
                            values.copy_from_slice(&expected);
                            Ok(())
                        })
                    },
                )
            }))
        })?;
        let mut run = UpdatePlan::ordered((update,))
            .prepare(&context)?
            .instantiate()?;
        if valid {
            run.execute()?;
            assert_eq!(run.observe(&matrix)?.native_values::<i16>()?, &expected);
            assert_eq!(run.observe(&matrix)?.as_tensor().storage(), storage);
        } else {
            assert!(run.execute().is_err());
            assert_eq!(run.completed_steps(), 0);
        }
    }
    Ok(())
}

#[test]
fn kernel_write_abi_and_duplicate_results_cannot_bypass_validation() -> Result<()> {
    for duplicate in [false, true] {
        let mut object = Scalar::declare()?;
        object.with_initializer(real!(1))?;
        let mut kernel = KernelUpdate::declare("native ABI and write-once checks")?;
        let destination = kernel.write_result_to(&mut object);
        let update = kernel.with_implementation(move |_| {
            let destination = destination.clone();
            Ok(PreparedKernel::new(move |_| {
                let destination = destination.clone();
                Ok(
                    move |_: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                        if duplicate {
                            outputs.write(&destination, |values: &mut [f32]| {
                                values[0] = 2.;
                                Ok(())
                            })?;
                        }
                        outputs.write(&destination, |values: &mut [f64]| {
                            values[0] = 3.;
                            Ok(())
                        })
                    },
                )
            }))
        })?;
        let mut run = UpdatePlan::ordered((update,))
            .prepare(&ExecutionContext::cpu()?)?
            .instantiate()?;
        assert!(run.execute().is_err());
        assert!(run.is_failed());
    }
    Ok(())
}

#[test]
fn coupled_result_admission_precedes_filling_and_releases_failed_work() -> Result<()> {
    let context = ExecutionContext::builder()
        .cpu_resources(CpuResources::process()?.with_memory_limit(12))
        .build()?;
    let mut first = Scalar::declare()?;
    first.with_initializer(real!(1))?;
    let mut second = Scalar::declare()?;
    second.with_initializer(real!(2))?;
    let mut kernel = KernelUpdate::declare("coupled result admission")?;
    let first_input = kernel.read(&first);
    let first_output = kernel.write_result_to(&mut first);
    let second_output = kernel.write_result_to(&mut second);
    let rejected_fill = Arc::new(AtomicUsize::new(0));
    let fill_count = rejected_fill.clone();
    let update = kernel.with_implementation(move |_| {
        let first_input = first_input.clone();
        let first_output = first_output.clone();
        let second_output = second_output.clone();
        let fill_count = fill_count.clone();
        Ok(PreparedKernel::new(move |_| {
            let first_input = first_input.clone();
            let first_output = first_output.clone();
            let second_output = second_output.clone();
            let fill_count = fill_count.clone();
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    outputs.write(&first_output, |values: &mut [f32]| {
                        values[0] = 99.;
                        Ok(())
                    })?;
                    assert_eq!(inputs.read::<f32>(&first_input)?.get(0)?, 1.);
                    outputs.write(&second_output, |values: &mut [f32]| {
                        fill_count.fetch_add(1, Ordering::SeqCst);
                        values[0] = 100.;
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let prepared = UpdatePlan::ordered((update,)).prepare(&context)?;
    let mut run = prepared.instantiate()?;
    assert_eq!(context.resident_bytes(), 8);
    assert!(run.execute().is_err());
    assert_eq!(run.completed_steps(), 0);
    assert_eq!(rejected_fill.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 8);
    drop(run);
    assert_eq!(context.resident_bytes(), 0);
    Ok(())
}

#[test]
fn publication_preserves_aliases_independent_observations_and_selected_owners() -> Result<()> {
    for storage in [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ] {
        for selected in [false, true] {
            let mut owner = Tensor::declare([Axis::with_length(3)?.with_name("site")?])?
                .with_representation::<f32>()?
                .with_storage(storage)?;
            owner.with_initializer(vec![1_f32, 2., 3.])?;
            let reverse = owner.view(Selection::new().select_progression("site", 3, -1, 3)?)?;
            let mut destination = if selected {
                owner.view(Selection::new().select_range("site", 1..=2)?)?
            } else {
                owner.clone()
            };
            let mut kernel = KernelUpdate::declare("reverse increment with stable aliases")?;
            let source = kernel.read(&reverse);
            let destination = kernel.write_result_to(&mut destination);
            let update = kernel.with_implementation(move |_| {
                let source = source.clone();
                let destination = destination.clone();
                Ok(PreparedKernel::new(move |_| {
                    let source = source.clone();
                    let destination = destination.clone();
                    Ok(
                        move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                            let input = inputs.read::<f32>(&source)?;
                            outputs.write(&destination, |out: &mut [f32]| {
                                for (entry, value) in out.iter_mut().enumerate() {
                                    *value = input.get(entry)? + 1.;
                                }
                                Ok(())
                            })
                        },
                    )
                }))
            })?;
            let prepared = UpdatePlan::ordered((update,))
                .retain(&owner)
                .prepare(&ExecutionContext::cpu()?)?;
            let mut run = prepared.instantiate()?;
            let previous_observation = run.observe(&owner)?;
            run.execute()?;
            let checkpoint = run.checkpoint("publication-aliases:v1")?;
            let mut restored =
                prepared.instantiate_from_checkpoint(&checkpoint, "publication-aliases:v1")?;
            for _ in 0..2 {
                run.execute()?;
                restored.execute()?;
            }
            assert_eq!(previous_observation.native_values::<f32>()?, &[1., 2., 3.]);
            let expected = if selected {
                &[4., 5., 3.]
            } else {
                &[6., 5., 4.]
            };
            assert_eq!(run.observe(&owner)?.native_values::<f32>()?, expected);
            assert_eq!(restored.observe(&owner)?.native_values::<f32>()?, expected);
        }
    }
    Ok(())
}

#[test]
fn integer_kernel_reports_the_middle_lifetime_violation() -> Result<()> {
    let mut values = Tensor::declare([Axis::with_labels(["left", "middle", "right"])?])?
        .with_representation::<u16>()?
        .with_integer_bounds(IntegerBounds::inclusive(0_u16..=10)?)?;
    values.with_initializer(vec![1_u16; 3])?;
    let mut kernel = KernelUpdate::declare("bounded integer field")?;
    let destination = kernel.write_result_to(&mut values);
    let update = kernel.with_implementation(move |_| {
        let destination = destination.clone();
        Ok(PreparedKernel::new(move |_| {
            let destination = destination.clone();
            Ok(
                move |_: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    outputs.write(&destination, |values: &mut [u16]| {
                        values.copy_from_slice(&[1, 20, 1]);
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let mut run = UpdatePlan::ordered((update,))
        .prepare(&ExecutionContext::cpu()?)?
        .instantiate()?;
    let error = run
        .execute()
        .expect_err("valid endpoints cannot hide an invalid middle entry");
    assert!(error.to_string().contains("middle"), "{error}");
    assert_eq!(run.completed_steps(), 0);
    assert!(run.is_failed());
    Ok(())
}
