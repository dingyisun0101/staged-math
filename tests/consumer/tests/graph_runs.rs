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
