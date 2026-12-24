//! Independent subset enumeration checks both objectives and all tie breaks.

use staged_math::{
    DegreeLimits, MatchingError,
    MatchingRule::{MaximumCardinality, Priority},
    Pair, PairMatcher,
    PairMode::{Directed, Unordered},
};

// Earlier occurrences have the most significant bits. The largest feasible
// mask is the greedy answer. Ordering by (population, mask) gives the exact one.
fn compare(matcher: &mut PairMatcher, limits: &[DegreeLimits], pairs: &[Pair]) {
    let mut incident = vec![0_u32; limits.len()];
    let mut outgoing = incident.clone();
    let mut incoming = incident.clone();
    for (i, edge) in pairs.iter().rev().enumerate() {
        let [a, b] = edge.endpoints();
        incident[a] |= 1 << i;
        incident[b] |= 1 << i;
        if edge.mode() == Directed {
            outgoing[a] |= 1 << i;
            incoming[b] |= 1 << i;
        }
    }
    let mut first = 0;
    let mut best = (0, 0);
    for bits in 0_u32..1 << pairs.len() {
        let count = |mask: u32| u64::from((bits & mask).count_ones());
        if limits.iter().enumerate().all(|(v, limit)| {
            count(incident[v]) <= limit.incident
                && count(outgoing[v]) <= limit.outgoing
                && count(incoming[v]) <= limit.incoming
        }) {
            first = bits;
            best = best.max((bits.count_ones(), bits));
        }
    }
    for (rule, expected) in [(Priority, first), (MaximumCardinality, best.1)] {
        let actual = matcher.select(rule, limits, pairs).unwrap();
        assert_eq!(actual.len(), pairs.len());
        let mask = actual
            .iter()
            .fold(0_u32, |bits, &yes| (bits << 1) | u32::from(yes));
        assert_eq!(mask, expected, "{rule:?} {limits:?} {pairs:?}");
    }
}

#[test]
fn every_subgraph_on_five_vertices_including_odd_cycles() {
    let mut matcher = PairMatcher::bounded(MaximumCardinality, 5, 10).unwrap();
    let edges = [
        (1, 2),
        (3, 4),
        (0, 1),
        (2, 3),
        (4, 0),
        (1, 3),
        (2, 4),
        (0, 2),
        (4, 1),
        (3, 0),
    ];
    for mask in 0..1024 {
        let mut ranked: Vec<_> = edges
            .iter()
            .enumerate()
            .filter_map(|(i, &(a, b))| {
                if mask & (1 << i) != 0 {
                    Unordered.pair(a, b)
                } else {
                    None
                }
            })
            .collect();
        for bounds in [[1; 5], [2; 5], [1, 2, 3, 2, 1], [0, 1, 2, 1, 2]] {
            let limits = bounds.map(DegreeLimits::incident);
            compare(&mut matcher, &limits, &ranked);
            ranked.reverse();
            compare(&mut matcher, &limits, &ranked);
        }
    }
}

#[test]
fn all_ternary_combined_bounds_on_the_complete_directed_triangle() {
    let mut matcher = PairMatcher::default();
    let pairs =
        [(1, 2), (2, 1), (0, 1), (2, 0), (1, 0), (0, 2)].map(|(a, b)| Directed.pair(a, b).unwrap());
    for mut code in 0..3_u64.pow(9) {
        let limits = std::array::from_fn::<_, 3, _>(|_| {
            let bound = DegreeLimits {
                incident: code % 3,
                outgoing: code / 3 % 3,
                incoming: code / 9 % 3,
            };
            code /= 27;
            bound
        });
        compare(&mut matcher, &limits, &pairs);
    }
}

#[test]
fn overlapping_role_limits_with_repeated_and_unordered_occurrences() {
    let mut matcher = PairMatcher::default();
    let mut ranked = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (2, 1),
        (0, 1),
        (1, 3),
        (2, 0),
        (0, 2),
        (3, 1),
        (1, 0),
    ]
    .map(|(a, b)| Directed.pair(a, b).unwrap());
    ranked[2] = Unordered.pair(2, 3).unwrap();
    ranked[7] = Unordered.pair(2, 0).unwrap();
    for _ in 0..ranked.len() {
        for n in 0..81 {
            let limits = std::array::from_fn::<_, 4, _>(|i| DegreeLimits {
                incident: 1 + (n + u64::try_from(i).unwrap()) % 4,
                outgoing: (n / 3 + u64::try_from(i).unwrap()) % 3,
                incoming: (n / 9 + u64::try_from(i).unwrap()) % 3,
            });
            compare(&mut matcher, &limits, &ranked);
        }
        ranked.rotate_left(1);
    }
}

#[test]
fn invalid_indices_never_hide_behind_full_endpoints_or_poison_reuse() {
    let mut matcher = PairMatcher::default();
    let ab = Directed.pair(0, 1).unwrap();
    let invalid = [
        ab,
        Unordered.pair(1, usize::MAX).unwrap(),
        Directed.pair(3, 0).unwrap(),
    ];
    for rule in [Priority, MaximumCardinality] {
        assert_eq!(
            matcher.select(rule, &[DegreeLimits::incident(0); 2], &invalid),
            Err(MatchingError::MissingEndpoint(3))
        );
        assert_eq!(matcher.select(rule, &[], &[]), Ok([].as_slice()));
        assert_eq!(
            matcher.select(rule, &[DegreeLimits::default(); 2], &[ab; 4]),
            Ok([true; 4].as_slice())
        );
    }
    compare(
        &mut matcher,
        &[DegreeLimits::default(), DegreeLimits::incident(2)],
        &[ab; 4],
    );
}

#[test]
fn a_long_alternating_path_requires_replacing_many_early_choices() {
    let mut matcher = PairMatcher::default();
    let pairs: Vec<_> = (1..127)
        .step_by(2)
        .chain((0..127).step_by(2))
        .map(|i| Unordered.pair(i, i + 1).unwrap())
        .collect();
    let limits = [DegreeLimits::incident(1); 128];
    let chosen = matcher.select(MaximumCardinality, &limits, &pairs).unwrap();
    assert_eq!(&chosen[..63], &[false; 63]);
    assert_eq!(&chosen[63..], &[true; 64]);
}

#[test]
fn two_free_sites_at_one_vertex_can_support_an_augmentation() {
    let ranked = [(0, 1), (0, 2), (1, 2)].map(|(a, b)| Unordered.pair(a, b).unwrap());
    let limits = [1, 1, 2].map(DegreeLimits::incident);
    let mut matcher = PairMatcher::default();
    assert_eq!(
        matcher
            .select(MaximumCardinality, &limits, &ranked)
            .unwrap(),
        &[false, true, true]
    );
}

#[test]
fn bounded_matching_rejects_growth_and_recovers_at_the_exact_limits() {
    let ranked = [(1, 2), (0, 1), (2, 3)].map(|(a, b)| Unordered.pair(a, b).unwrap());
    let limits = [DegreeLimits::incident(1); 4];
    let priority = PairMatcher::storage_bytes(Priority, 4, 3).unwrap();
    assert_eq!(priority, size_of_val(&limits) + 3 * size_of::<bool>());
    assert!(PairMatcher::storage_bytes(MaximumCardinality, 4, 3).unwrap() > priority);
    assert_eq!(PairMatcher::storage_bytes(MaximumCardinality, 0, 0), Ok(0));
    for (n, m) in [(usize::MAX, 1), (2, usize::MAX)] {
        assert_eq!(
            PairMatcher::storage_bytes(MaximumCardinality, n, m),
            Err(MatchingError::AllocationFailed)
        );
    }
    let mut small = PairMatcher::bounded(Priority, 4, 3).unwrap();
    assert_eq!(
        small.select(MaximumCardinality, &limits, &ranked),
        Err(MatchingError::WorkspaceExceeded)
    );
    assert_eq!(
        small.select(Priority, &limits, &ranked).unwrap(),
        [true, false, false]
    );
    let mut both = PairMatcher::bounded(MaximumCardinality, 4, 3).unwrap();
    for _ in 0..2 {
        assert_eq!(
            both.select(Priority, &[DegreeLimits::default(); 5], &ranked),
            Err(MatchingError::WorkspaceExceeded)
        );
        assert_eq!(
            both.select(MaximumCardinality, &limits, &[ranked[0]; 4]),
            Err(MatchingError::WorkspaceExceeded)
        );
        compare(&mut both, &limits, &ranked);
        compare(&mut both, &limits, &[]);
    }
}
