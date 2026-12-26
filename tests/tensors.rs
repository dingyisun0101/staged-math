//! Semantic axes, distinct roles and scoped arithmetic through the public API.
#![cfg(feature = "tensor")]

use staged_math::{
    compute::{ExecutionContext, Inputs, Required},
    *,
};

#[test]
fn rank_is_structural_and_views_share_one_binding() -> Result<()> {
    let a = Axis::with_length(2)?;
    let b = Axis::with_length(3)?;
    let c = Axis::with_length(1)?;
    let tensors: [Tensor<Real>; 2] = [
        support::slots().tensor([&a, &b])?,
        support::slots().tensor([&a, &b, &c])?,
    ];
    let x = &tensors[0];
    let y = &tensors[1];
    assert_eq!((x.rank(), y.rank()), (2, 3));
    assert!(y.as_matrix().is_err());
    assert!(x.as_vector().is_err());
    let view = x.as_matrix()?;
    assert!(std::ptr::eq(x.field(), view.field()));
    let double = (&view).result_in(NewObject).tensor_addition(x).finish()?;
    let plan = support::manifest()
        .program()
        .retain(&double)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(plan.input_count(), 1);
    let mut data = Inputs::new();
    assert!(matches!(
        data.bind_shaped(view.field(), [2, 3, 1], [1.0; 6]),
        Err(Error::ShapeMismatch)
    ));
    assert!(matches!(
        x.bind(&mut data, [1.0; 5]),
        Err(Error::LengthMismatch)
    ));
    assert!(x.bind(&mut data, [f64::NAN; 6]).is_err());
    x.bind(&mut data, [1., 2., 3., 4., 5., 6.])?;
    assert!(matches!(
        data.bind_shaped(view.field(), [2, 3], [0.; 6]),
        Err(Error::DuplicateBinding)
    ));
    let run = plan.instantiate(data)?;
    assert_eq!(run.observe(&double)?, [2., 4., 6., 8., 10., 12.]);
    Ok(())
}

#[test]
fn alignment_is_explicit_bijective_and_strided() -> Result<()> {
    let batch = Axis::with_length(2)?;
    let source = Axis::with_length(3)?;
    let target = Axis::with_length(3)?;
    let component = Axis::with_length(2)?;
    let x = staged_math::integers(support::manifest(), staged_math::I64)
        .tensor([&batch, &source, &component])?;
    let y = staged_math::integers(support::manifest(), staged_math::I64).tensor([
        &batch.clone(),
        &target,
        &component,
    ])?;
    let start = || (&x).result_in(NewObject);
    assert!(start().tensor_addition(&y).finish().is_err());
    for order in [vec![0, 1], vec![0, 0, 1], vec![0, 2, 3]] {
        assert!(start().align_axis(1, &target, order).finish().is_err());
    }
    assert!(start().align_axis(3, &target, [0, 1, 2]).finish().is_err());
    assert!(start().align_axis(1, &component, [0, 1]).finish().is_err());
    let expression = start()
        .align_axis(1, &target, [2, 0, 1])
        .tensor_addition(&y);
    assert_eq!(expression.axes(), y.axes());
    let z = expression.finish()?;
    let plan = support::manifest()
        .program()
        .retain(&z)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(
        plan.retained_operations(&z),
        Some(["align_axis", "tensor_addition"].as_slice())
    );
    let mut data = Inputs::new();
    x.bind(&mut data, (0..12).collect::<Vec<i64>>())?;
    y.bind(&mut data, (1..=12).map(|x| 100 * x).collect::<Vec<i64>>())?;
    let run = plan.instantiate(data)?;
    assert_eq!(
        run.observe(&z)?,
        [
            104, 205, 300, 401, 502, 603, 710, 811, 906, 1007, 1108, 1209
        ]
    );
    Ok(())
}

#[test]
fn typed_operations_and_conversions_are_visible() -> Result<()> {
    let a = Axis::with_length(2)?;
    let single = compute::Precision::Single.prepare(|m| m);
    let x = staged_math::integers(single, staged_math::I64).tensor([&a])?;
    let y = support::narrow(single).tensor([&a])?;
    let offset = support::narrow(single).scalar()?;
    let z = (&x)
        .result_in(NewObject)
        .into_domain::<Real>()
        .into_representation::<f32>()
        .tensor_subtraction(&y)
        .tensor_multiplication(&y)
        .tensor_division(&y)
        .scalar_addition(&offset)
        .scalar_division(&real!(2))
        .finish()?;
    let plan = single
        .program()
        .retain(&z)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(
        plan.retained_operations(&z),
        Some(
            [
                "into_domain",
                "into_representation",
                "tensor_subtraction",
                "tensor_multiplication",
                "tensor_division",
                "scalar_addition",
                "scalar_division"
            ]
            .as_slice()
        )
    );
    for n in [42, 16_777_217] {
        let mut data = Inputs::new();
        x.bind(&mut data, [8, n])?;
        y.bind(&mut data, [2., 4.])?;
        offset.bind(&mut data, 0.5)?;
        let run = plan.instantiate(data)?;
        if n == 42 {
            assert_eq!(run.observe(&z)?, [3.25_f32, 19.25]);
        } else {
            assert!(matches!(
                run.observe(&z),
                Err(Error::Kernel("inexact representation conversion"))
            ));
        }
        assert_eq!(run.observe(x.field())?, [8, n]);
    }
    Ok(())
}

#[test]
fn matrix_product_checks_inner_identity_and_order() -> Result<()> {
    let row = Axis::with_length(2)?;
    let inner = Axis::with_length(3)?;
    let col = Axis::with_length(2)?;
    let x = staged_math::integers(support::manifest(), staged_math::I64).tensor([&row, &inner])?;
    let y = staged_math::integers(support::manifest(), staged_math::I64).matrix(&inner, &col)?;
    let wrong = staged_math::integers(support::manifest(), staged_math::I64)
        .matrix(&Axis::with_length(3)?, &col)?;
    let left = x.as_matrix()?;
    assert!(
        left.result_in(NewObject)
            .matrix_multiplication(&wrong)
            .finish()
            .is_err()
    );
    let product = left.result_in(NewObject).matrix_multiplication(&y);
    assert_eq!(product.axes(), [row, col]);
    let z = product.finish()?;
    let plan = support::manifest()
        .program()
        .retain(&z)
        .prepare(&ExecutionContext::declare())?;
    let mut data = Inputs::new();
    x.bind(&mut data, [1, 2, 3, 4, 5, 6])?;
    y.bind(&mut data, [7, 8, 9, 10, 11, 12])?;
    assert_eq!(plan.instantiate(data)?.observe(&z)?, [58, 64, 139, 154]);
    Ok(())
}

#[test]
fn scoped_writes_share_the_source_and_restore_the_initial_result() -> Result<()> {
    let a = Axis::with_length(3)?;
    let mut x = staged_math::integers(support::manifest(), staged_math::I64).tensor([&a])?;
    let mut y = staged_math::integers(support::manifest(), staged_math::I64).vector(&a)?;
    let initial = x
        .as_vector()?
        .result_in(NewObject)
        .tensor_addition(&y)
        .at_initialization()
        .finish()?;
    let step = support::manifest().ordered((&mut x, &mut y), |(mut x, mut y)| {
        (&mut x)
            .result_in(ThisObject)
            .tensor_addition(&y)
            .scalar_multiplication(&integer!(2))
            .finish()?;
        (&mut y)
            .result_in(ThisObject)
            .tensor_subtraction(&x)
            .finish()
    })?;
    let plan = support::manifest()
        .program()
        .retain(&initial)
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(
        plan.instructions()[0].operations(),
        ["tensor_addition", "scalar_multiplication"]
    );
    let make = |value| {
        let mut data = Inputs::new();
        x.bind(&mut data, [1, 2, value])?;
        y.bind(&mut data, [4, 5, 6])?;
        plan.instantiate(data)
    };
    let mut run = make(3)?;
    run.execute()?;
    assert_eq!(run.observe(x.field())?, [10, 14, 18]);
    assert_eq!(run.observe(y.field())?, [-6, -9, -12]);
    assert_eq!(run.observe(&initial)?, [5, 7, 9]);
    let mut other = make(5)?;
    assert_eq!(other.observe(&initial)?, [5, 7, 11]);
    other.restore(&run.checkpoint()?)?;
    assert_eq!(other.observe(&initial)?, [5, 7, 9]);
    assert_eq!(other.observe(x.field())?, [10, 14, 18]);

    let mut failed = make(i64::MAX - 6)?;
    assert_eq!(
        failed.execute(),
        Err(Error::Execution {
            operation: "scalar_multiplication",
            completed_steps: 0,
            cause: Box::new(Error::Kernel("scalar_multiplication"))
        })
    );
    assert_eq!(failed.observe(x.field())?, [1, 2, i64::MAX - 6]);
    assert_eq!(failed.observe(y.field())?, [4, 5, 6]);
    Ok(())
}

#[test]
fn real_tensor_requires_explicit_narrowing_permission() -> Result<()> {
    let axis = Axis::with_length(4)?;
    let default = support::slots().tensor([&axis])?;
    assert_eq!(default.representation(), F64.key());
    assert_eq!(
        support::narrow(compute::Precision::Single.prepare(|m| m))
            .tensor([&axis])?
            .representation(),
        F32.key()
    );
    assert_eq!(
        support::slots().vector(&axis)?.tensor().representation(),
        F64.key()
    );
    assert_eq!(
        support::slots()
            .matrix(&axis, &axis)?
            .tensor()
            .representation(),
        F64.key()
    );
    Ok(())
}

#[test]
fn custom_kernel_retains_scoped_identity_and_placement() -> Result<()> {
    use staged_math::compute::{Cpu, Gpu, Workspace};
    let rows = Axis::with_length(2)?;
    let cols = Axis::with_length(2)?;
    let mut x = support::slots().tensor([&rows, &cols])?;
    let y = support::slots().tensor([&rows.clone(), &cols.clone()])?;
    x.check_alignment(&y)?;
    for axes in [[&cols, &rows], [&rows, &Axis::with_length(2)?]] {
        assert!(x.check_alignment(&support::slots().tensor(axes)?).is_err());
    }
    let original = x.field().reader();
    let step = support::manifest().ordered(&mut x, |mut x| {
        x.select_device(Required(Cpu));
        let mut scoped = x.into_compute();
        assert!(scoped.read().reader().same_field(&original));
        scoped.update_with_workspace(
            "checked addition",
            y.field(),
            Workspace::new(0, || Ok(())),
            |old, values, out, ()| {
                for ((dst, a), b) in out.iter_mut().zip(old).zip(values) {
                    *dst = a + b;
                    if !dst.is_finite() {
                        return Err(Error::Kernel("non-finite sum"));
                    }
                }
                Ok(())
            },
        )
    })?;
    let program = support::manifest().program().transition(step);
    assert!(matches!(
        program.prepare(&ExecutionContext::declare().select_device(Required(Gpu))),
        Err(Error::ConflictingRequirements { .. })
    ));
    let plan = program.prepare(&ExecutionContext::declare())?;
    let mut inputs = Inputs::new();
    x.bind(&mut inputs, [1., 2., 3., 0.])?;
    y.bind(&mut inputs, [1., 1., 1., f64::MAX])?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    assert!(run.execute().is_err());
    assert_eq!(run.observe(x.field())?, [2., 3., 4., f64::MAX]);
    Ok(())
}

mod support;
