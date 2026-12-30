//! Searching an exactly reduced instance, through the public API only.
//!
//! A `ProblemReduction` is a pure map; running a heuristic on its target and
//! folding the result back is the *crossing*, and the crossing is two
//! `SearchState` methods. Composing the two is a handful of lines a caller
//! writes, so there is no wrapper type to test — these tests are the
//! composition, and they are what `docs/problems/max_cut_kernel.md` documents.
//!
//! They live here rather than beside `SearchState` because they need a real
//! heuristic, and `src/search_state/` deliberately does not depend on
//! `crate::heuristic` — that layering is the point of the module.

use optopus::prelude::*;
use optopus::problem::{GraphColoringKernel, MaxCutKernel, VertexCoverKernel};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

/// Average degree ~2.5: low enough that the reduction rules cascade.
fn sparse_instance(seed: u64, n: usize) -> MaxCut {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut edges = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if rng.random_bool(2.5 / n as f64) {
                edges.push((i, j, 1.0));
            }
        }
    }
    edges.push((n - 1, n - 2, 1.0));
    MaxCut::from_edges(edges)
}

fn tabu_search() -> TabuSearch<MaxCutFlipNeighbor> {
    TabuSearch::new(StopCondition::iterations(2_000), (2, 8))
}

/// Solves `mc` through its kernel: repeatedly open a sub-state on the kernel,
/// run `inner` there, and fold the result back, until `outer` says stop.
///
/// This is the whole recipe. Two details are the caller's responsibility and
/// both are here:
///
/// - The reduction is built **once**. `MaxCutKernel::new` runs the rules to
///   a fixpoint, which is not something to repeat every cycle.
/// - An inner heuristic that halts at a local optimum returns without
///   consuming an iteration, so a cycle that changed nothing has to be charged
///   one — otherwise this loop never meets an iteration budget.
fn solve_through_kernel<'a>(
    mc: &'a MaxCut,
    outer: &StopCondition,
    inner: &mut dyn Heuristic<MaxCut>,
    seed: u64,
) -> SearchState<'a, MaxCut> {
    let kernel = MaxCutKernel::new(mc);
    let mut state = SearchState::new_with_seed(mc, seed);
    while !outer.is_done(&state) {
        let before = state.iteration;
        let mut sub = state.open_reduction(&kernel);
        inner.run(&mut sub).unwrap();
        state.close_reduction(&kernel, &sub);
        if state.iteration == before {
            state.progress_iteration();
        }
    }
    state
}

/// Exact trajectory pin for the reducing path.
///
/// The other tests here state properties — the objective stays exact, the
/// reduction is worth something, an unreducible instance is untouched — and a
/// refactor can satisfy all of them while walking a different search. This
/// asserts the trajectory itself: the answer, when it was found, and the total
/// charged once the kernel sub-run is merged.
///
/// The answer is inherited from the heuristic wrapper this recipe replaced and
/// is deliberately not re-baselined; the two counts are `119` lower than that
/// wrapper's, which is exactly the phantom moves `close_reduction` used to
/// charge for walking to the lifted solution one flip at a time. Nothing else
/// moved when that walk became an assignment — same 10 cycles, same 300-bit
/// solution, same `344.0`, because the walk never touched the RNG.
///
/// If this fails, the question is not "what is the new value" but "which RNG
/// draw or iteration count moved" — the seed derivation in `open_reduction`,
/// the warm-start projection, or the counter merge.
#[test]
fn the_reducing_path_trajectory_is_pinned() {
    let mc = sparse_instance(11, 300);
    assert!(!MaxCutKernel::new(&mc).is_trivial());

    let state = solve_through_kernel(
        &mc,
        &StopCondition::iterations(20_000),
        &mut tabu_search(),
        3,
    );

    assert_eq!(
        (
            state.best_solution.objective,
            state.best_iteration,
            state.iteration,
        ),
        (344.0, 2000, 20000)
    );
}

/// Solving through the kernel must leave an exactly evaluated solution of the
/// *original* instance — the lifting is only useful if the caches survive it.
#[test]
fn crossing_back_keeps_the_original_objective_exact() {
    for seed in 0..5u64 {
        let mc = sparse_instance(seed, 200);
        let state = solve_through_kernel(
            &mc,
            &StopCondition::iterations(20_000),
            &mut tabu_search(),
            3,
        );
        let best = &state.best_solution;
        assert_eq!(
            best.objective,
            mc.calculate_cut_size(&best.x),
            "objective diverged from the assignment (seed {seed})"
        );
    }
}

/// `is_trivial` is why leaving the reduction in a pipeline is free: on an
/// instance the rules cannot touch, skipping the crossing leaves the search
/// bit-identical to running the heuristic alone. A caller that crossed anyway
/// would solve a copy of the same instance through an extra index mapping.
#[test]
fn an_unreducible_instance_is_left_alone() {
    // 4-regular circulant: no vertex has degree below 3.
    let n = 40usize;
    let edges: Vec<_> = (0..n)
        .flat_map(|i| [(i, (i + 1) % n, 1.0), (i, (i + 2) % n, 1.0)])
        .collect();
    let mc = MaxCut::from_edges(edges);
    assert!(MaxCutKernel::new(&mc).is_trivial());

    let crossed = solve_through_kernel(
        &mc,
        &StopCondition::iterations(3_000),
        &mut LocalSearch::<MaxCutFlipNeighbor>::new(StopCondition::iterations(3_000)),
        5,
    );

    let mut bare = SearchState::new_with_seed(&mc, 5);
    LocalSearch::<MaxCutFlipNeighbor>::new(StopCondition::iterations(3_000))
        .run(&mut bare)
        .unwrap();

    assert_eq!(crossed.best_solution.x, bare.best_solution.x);
    assert_eq!(
        crossed.best_solution.objective,
        bare.best_solution.objective
    );
}

/// The same recipe on vertex cover, whose reduction keeps the cover size up to
/// a constant but not the penalized objective.
#[test]
fn a_vertex_cover_search_crosses_its_kernel() {
    let mut rng = SmallRng::seed_from_u64(8);
    let n = 400;
    let vc = VertexCover::new(Graph::erdos_renyi(n, 5.0 / n as f64, &mut rng));
    let kernel = VertexCoverKernel::new(&vc);
    assert!(!kernel.is_trivial() && !kernel.kernel().graph.is_empty());

    let mut state = SearchState::new_with_seed(&vc, 3);
    let mut sub = state.open_reduction(&kernel);
    TabuSearch::<VertexCoverFlipNeighbor>::new(StopCondition::iterations(5_000), (2, 8))
        .run(&mut sub)
        .unwrap();
    state.close_reduction(&kernel, &sub);

    let best = &state.best_solution;
    assert_eq!(best.uncovered_edges, 0);
    assert_eq!(
        best.cover_size,
        sub.best_solution.cover_size + kernel.offset()
    );
    let rebuilt = vc.solution_from_assignment(&best.x).unwrap();
    assert_eq!(best.objective, rebuilt.objective);
    assert_eq!(best.gain, rebuilt.gain);
}

/// The same recipe on graph coloring, whose reduction keeps the colors used
/// down to a lower bound.
#[test]
fn a_graph_coloring_search_crosses_its_kernel() {
    let mut rng = SmallRng::seed_from_u64(8);
    let n = 300;
    let gc = GraphColoring::new(Graph::erdos_renyi(n, 5.0 / n as f64, &mut rng));
    let kernel = GraphColoringKernel::new(&gc);
    assert!(!kernel.is_trivial() && !kernel.kernel().graph().is_empty());

    let mut state = SearchState::new_with_seed(&gc, 3);
    let mut sub = state.open_reduction(&kernel);
    TabuSearch::<IntChangeNeighbor<2>>::new(StopCondition::iterations(2_000), (2, 8))
        .run(&mut sub)
        .unwrap();
    state.close_reduction(&kernel, &sub);

    let best = &state.best_solution;
    assert_eq!((best.conflicts, sub.best_solution.conflicts), (0, 0));
    assert_eq!(
        best.colors_used,
        sub.best_solution.colors_used.max(kernel.lower_bound())
    );
    let rebuilt = gc.solution_from_colors(best.colors.clone()).unwrap();
    assert_eq!(best.objective, rebuilt.objective);
}
