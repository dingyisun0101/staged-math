#![cfg(all(feature = "cpu", feature = "structures"))]
//! Reused graph effects keep immutable numerical dependencies independent per run.
use staged_math::{
    MathematicalOperations, ThisObject,
    execution::{ExecutionContext, UpdatePlan},
    initialization,
    structure::NeighborGraph,
    tensor::{Axis, Tensor},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn independent_graph_runs_and_checkpoint_continuation_preserve_canonical_weights() {
    let context = ExecutionContext::cpu().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let nodes = Axis::with_length(3).unwrap();
    let mut graph = NeighborGraph::declare(nodes.clone(), [[1, 2], [2, 3]])
        .unwrap()
        .with_representation::<f32>()
        .unwrap();
    graph
        .with_initializer(initialization::generated_native(move |_| {
            count.fetch_add(1, Ordering::SeqCst);
            Ok(0.5_f32)
        }))
        .unwrap();
    let mut selected = Tensor::declare([nodes.clone()]).unwrap();
    selected.with_initializer(vec![true, false, true]).unwrap();
    let mut sums = Tensor::declare([nodes]).unwrap();
    sums.with_initializer(initialization::zeros()).unwrap();
    let sum = (&graph)
        .selected_neighborhood_summation(&selected)
        .write_result_to(&mut sums)
        .unwrap();
    let negate = (&mut selected)
        .logical_negation()
        .write_result_to(ThisObject)
        .unwrap();
    let program = UpdatePlan::ordered((sum, negate));
    let prepared = program.prepare(&context).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let mut original = prepared.instantiate().unwrap();
    let independent = prepared.instantiate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    original.execute().unwrap();
    assert_eq!(
        original
            .observe(&sums)
            .unwrap()
            .native_values::<f32>()
            .unwrap(),
        &[0., 1., 0.]
    );
    assert_eq!(
        independent
            .observe(&selected)
            .unwrap()
            .native_values::<bool>()
            .unwrap(),
        &[true, false, true]
    );
    let saved = original.checkpoint("graph-toggle:v1").unwrap();
    let mut restored = prepared
        .instantiate_from_checkpoint(&saved, "graph-toggle:v1")
        .unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        4,
        "restore must use saved weights, without replaying a source"
    );
    for _ in 0..9 {
        original.execute().unwrap();
        restored.execute().unwrap();
        assert_eq!(
            original
                .observe(&sums)
                .unwrap()
                .native_values::<f32>()
                .unwrap(),
            restored
                .observe(&sums)
                .unwrap()
                .native_values::<f32>()
                .unwrap()
        );
        assert_eq!(
            original
                .observe(&selected)
                .unwrap()
                .native_values::<bool>()
                .unwrap(),
            restored
                .observe(&selected)
                .unwrap()
                .native_values::<bool>()
                .unwrap()
        );
    }
}

#[test]
fn scoped_graph_rows_preserve_native_edge_folds_and_isolates() {
    macro_rules! check {
        ($native:ty) => {{
            const NODES: usize = 4099;
            let mut edges: Vec<_> = (0..NODES - 2).map(|node| [node, node + 1]).collect();
            edges.extend((0..NODES - 4).step_by(5).map(|node| [node, node + 3]));
            for homogeneous in [false, true] {
                let weights: Vec<$native> = (0..edges.len())
                    .map(|entry| {
                        if homogeneous {
                            0.3 as $native
                        } else {
                            [
                                1.0e8 as $native,
                                -1.0e8 as $native,
                                0.3 as $native,
                                0.1 as $native,
                                1.0 as $native,
                            ][entry % 5]
                        }
                    })
                    .collect();
                let reference = staged_math::structure::NativeNeighborGraph::new(
                    NODES,
                    edges.iter().copied().zip(weights.iter().copied()),
                )
                .unwrap();
                let nodes = Axis::with_length(NODES).unwrap();
                let mut graph = NeighborGraph::declare(
                    nodes.clone(),
                    edges.iter().map(|[left, right]| {
                        [
                            u64::try_from(left + 1).unwrap(),
                            u64::try_from(right + 1).unwrap(),
                        ]
                    }),
                )
                .unwrap()
                .with_representation::<$native>()
                .unwrap();
                graph.with_initializer(weights).unwrap();
                let mut source: Vec<_> = (0..NODES)
                    .map(|node| node % 3 == 0 || node % 7 == 2)
                    .collect();
                let mut selected = Tensor::declare([nodes.clone()]).unwrap();
                selected.with_initializer(source.clone()).unwrap();
                let mut output = Tensor::declare([nodes]).unwrap();
                output.with_initializer(initialization::zeros()).unwrap();
                let reduction = (&graph)
                    .degree_normalized_selected_neighborhood_summation(&selected)
                    .write_result_to(&mut output)
                    .unwrap();
                let negate = (&mut selected)
                    .logical_negation()
                    .write_result_to(ThisObject)
                    .unwrap();
                let prepared = UpdatePlan::ordered((reduction, negate))
                    .prepare(&ExecutionContext::cpu().unwrap())
                    .unwrap();
                let mut run = prepared.instantiate().unwrap();
                for _ in 0..3 {
                    let mut expected = vec![0.0 as $native; NODES];
                    reference
                        .mean_selected_into(&source, &mut expected, |value| *value)
                        .unwrap();
                    run.execute().unwrap();
                    let observed = run.observe(&output).unwrap();
                    let actual = observed.native_values::<$native>().unwrap();
                    assert_eq!(
                        actual
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(actual[NODES - 1], 0.0);
                    source.iter_mut().for_each(|value| *value = !*value);
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
}
