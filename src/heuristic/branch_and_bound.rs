use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::{Heuristic, StopCondition};
use crate::building_blocks::representation::{IntVar, IntVars};
use crate::error::OptError;
use crate::search_state::{Evaluable, Evaluate, SearchState};
use crate::trait_defs::{BranchSpace, Relaxation};

/// Branch-and-bound over integer variables, with any heuristic finding the
/// solutions and a [`Relaxation`] bounding what is left.
///
/// A node is the problem with some ranges narrowed. Each iteration takes the
/// open node whose bound is best, and drops it when that bound cannot beat
/// the best solution found so far. Otherwise the inner heuristic searches the
/// node, starting from the best solution moved into its ranges, and the node
/// splits one variable's range in two at that solution's value. A node whose
/// variables all hold a single value is evaluated directly.
///
/// The inner heuristic only decides how soon good solutions turn up. Whatever
/// it is, a run that empties the open nodes has proven its best solution
/// optimal, as far as the relaxation is a bound, and
/// [`is_proven_optimal`](Self::is_proven_optimal) says so. A run stopped
/// earlier reports the best bound still open through
/// [`dual_bound`](Self::dual_bound).
///
/// Each node counts as one iteration, on top of the inner heuristic's own,
/// and the inner stop condition is a budget per node. Improvements are
/// recorded when a node's search returns, not while it runs.
///
/// # Example
///
/// ```
/// use optopus::prelude::*;
///
/// // 0-1 knapsack, capacity 10, the overweight penalized
/// let (value, weight) = ([6.0, 5.0, 4.0, 3.0], [5.0, 4.0, 3.0, 2.0]);
/// let vars: IntVars = (0..4).map(|_| IntVar::binary()).collect();
/// let prob = IntegerProblem::maximize(vars, |x: &[i64]| {
///     let v: f64 = x.iter().zip(&value).map(|(&xi, v)| xi as f64 * v).sum();
///     let w: f64 = x.iter().zip(&weight).map(|(&xi, w)| xi as f64 * w).sum();
///     v - 10.0 * (w - 10.0).max(0.0)
/// });
///
/// // Every item taken where its range allows it and the capacity ignored,
/// // which no assignment in the ranges beats.
/// let relaxation = |_: &_, vars: &IntVars| {
///     Evaluable::Maximize(vars.iter().zip(&value).map(|(r, v)| r.upper() as f64 * v).sum())
/// };
///
/// let mut bnb = BranchAndBound::new(
///     StopCondition::new(None, None, None),
///     Box::new(LocalSearch::<IntChangeNeighbor>::new(StopCondition::iterations(100))),
///     relaxation,
/// );
/// let mut state = SearchState::new_with_seed(&prob, 1);
/// bnb.run(&mut state).unwrap();
/// assert_eq!(state.best_solution.evaluate().minimized(), -13.0);
/// assert!(bnb.is_proven_optimal(&state.best_solution));
/// ```
///
/// # References
///
/// - Land, A. H. and Doig, A. G. "An automatic method of solving discrete
///   programming problems". *Econometrica* 28(3), 497-520, 1960.
pub struct BranchAndBound<P, R> {
    /// The overall budget. A run stopped by it before every node is taken has
    /// not proven its best solution optimal.
    pub stop_condition: StopCondition,
    /// The heuristic searching each node.
    pub heuristic: Box<dyn Heuristic<P>>,
    /// The bound a node is pruned by.
    pub relaxation: R,
    /// The nodes not yet taken. A run starts from the whole problem with no
    /// bound, so it is searched before anything is bounded and the first
    /// bounds are computed against a searched incumbent.
    open: BinaryHeap<Node>,
    /// The best solution's objective when the last node was done with. Every
    /// node dropped so far was dropped against it or a worse one, since the
    /// best solution only improves. `None` until a run takes a node.
    incumbent: Option<Evaluable<f64>>,
}

/// An open node, the ranges narrowed from the whole problem's and the bound
/// they were given, lower being better.
struct Node {
    bound: f64,
    /// The narrowed ranges in the order they were narrowed, a later entry
    /// for a variable replacing an earlier one.
    narrowed: Vec<(usize, IntVar)>,
}

impl Node {
    /// The whole problem, not yet bounded.
    fn root() -> Self {
        Node {
            bound: f64::NEG_INFINITY,
            narrowed: vec![],
        }
    }

    fn ranges(&self, whole: &IntVars) -> IntVars {
        narrow(whole, &self.narrowed)
    }
}

/// `whole` with each range in `narrowed` replacing its variable's, later
/// entries over earlier ones.
fn narrow(whole: &IntVars, narrowed: &[(usize, IntVar)]) -> IntVars {
    let mut vars: Vec<IntVar> = whole.to_vec();
    for &(i, range) in narrowed {
        vars[i] = range;
    }
    IntVars::new(vars)
}

/// The heap pops the best bound first, and among equal bounds the deepest
/// node, which reaches a single assignment sooner.
impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .bound
            .total_cmp(&self.bound)
            .then(self.narrowed.len().cmp(&other.narrowed.len()))
    }
}

impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Node {}

impl<P: BranchSpace, R: Relaxation<P>> BranchAndBound<P, R> {
    /// A search that stops when no open node can beat the best solution, or
    /// earlier at `stop_condition`, whose fields may all be `None`.
    pub fn new(
        stop_condition: StopCondition,
        heuristic: Box<dyn Heuristic<P>>,
        relaxation: R,
    ) -> Self {
        Self {
            stop_condition,
            heuristic,
            relaxation,
            open: BinaryHeap::from([Node::root()]),
            incumbent: None,
        }
    }

    /// The best objective an assignment not yet ruled out could reach, in the
    /// direction of `incumbent`. It equals the incumbent's objective once the
    /// search has proven it optimal, and it is unbounded until the whole
    /// problem has been searched and split once.
    pub fn dual_bound(&self, incumbent: &P::Solution) -> Evaluable<f64> {
        self.dual_bound_against(incumbent.evaluate())
    }

    /// Whether no assignment can beat `incumbent`, as far as the relaxation is
    /// a bound.
    pub fn is_proven_optimal(&self, incumbent: &P::Solution) -> bool {
        self.proven_against(incumbent.evaluate())
    }

    /// The best solution's objective when the last run was last done with a
    /// node, which [`dual_bound_against`](Self::dual_bound_against) and
    /// [`proven_against`](Self::proven_against) can be trusted with: the
    /// nodes dropped were dropped against it or a worse one. `None` until a
    /// run takes a node.
    pub(crate) fn last_incumbent(&self) -> Option<Evaluable<f64>> {
        self.incumbent
    }

    /// [`dual_bound`](Self::dual_bound) of an objective.
    pub(crate) fn dual_bound_against(&self, incumbent: Evaluable<f64>) -> Evaluable<f64> {
        let open = self.open.peek().map_or(f64::INFINITY, |n| n.bound);
        directed_like(incumbent, open.min(incumbent.minimized()))
    }

    /// [`is_proven_optimal`](Self::is_proven_optimal) of an objective.
    pub(crate) fn proven_against(&self, incumbent: Evaluable<f64>) -> bool {
        let best = incumbent.minimized();
        self.open.peek().is_none_or(|n| n.bound >= best)
    }

    /// The bound of `vars`, lower being better, after checking the relaxation
    /// states it in the problem's direction.
    fn bound(
        &mut self,
        prob: &P,
        vars: &IntVars,
        incumbent: Evaluable<f64>,
    ) -> Result<f64, OptError> {
        let bound = self.relaxation.bound_against(prob, vars, incumbent);
        if std::mem::discriminant(&bound) != std::mem::discriminant(&incumbent) {
            return Err(OptError::Config(format!(
                "BranchAndBound: the relaxation returned {bound:?} for a problem whose \
                 solutions report {incumbent:?}"
            )));
        }
        Ok(bound.minimized())
    }
}

/// `minimized` read back in the direction of `like`.
fn directed_like(like: Evaluable<f64>, minimized: f64) -> Evaluable<f64> {
    match like {
        Evaluable::Maximize(_) => Evaluable::Maximize(-minimized),
        Evaluable::Minimize(_) => Evaluable::Minimize(minimized),
    }
}

impl<P: BranchSpace, R: Relaxation<P>> Heuristic<P> for BranchAndBound<P, R> {
    fn clear(&mut self) {
        self.open.clear();
        self.open.push(Node::root());
        self.incumbent = None;
    }

    fn stop_condition(&self) -> &StopCondition {
        &self.stop_condition
    }

    /// Done when the stop condition is met, or when no node is left open.
    fn is_done<'a>(&self, state: &SearchState<'a, P>) -> bool {
        self.stop_condition.is_done(state) || self.open.is_empty()
    }

    /// Takes the open node with the best bound, and prunes, evaluates or
    /// searches and splits it.
    fn run_once<'a>(&mut self, state: &mut SearchState<'a, P>) -> Result<(), OptError> {
        let taken = self.take_node(state);
        self.incumbent = Some(state.best_solution.evaluate());
        taken
    }
}

impl<P: BranchSpace, R: Relaxation<P>> BranchAndBound<P, R> {
    /// One iteration of [`run_once`](Heuristic::run_once).
    fn take_node(&mut self, state: &mut SearchState<'_, P>) -> Result<(), OptError> {
        let prob = state.instance;
        let whole = prob.ranges();
        let whole = whole.as_ref();
        let Some(node) = self.open.pop() else {
            return Ok(());
        };
        if node.narrowed.is_empty() && whole.is_permutation() {
            return Err(OptError::Config(
                "BranchAndBound narrows one variable at a time, which a permutation \
                 does not allow"
                    .into(),
            ));
        }
        state.progress_iteration();
        if node.bound >= state.best_solution.evaluate().minimized() {
            return Ok(());
        }

        let vars = node.ranges(whole);
        let Some(first_free) = vars.iter().position(|v| v.num_changes() > 0) else {
            let values = vars.iter().map(IntVar::lower).collect();
            state.solution = prob.solution_with(values);
            state.update_best();
            return Ok(());
        };

        let reduction = prob.node(&vars);
        state.solution = state.best_solution.clone();
        let mut sub = state.open_reduction(&reduction);
        self.heuristic.run(&mut sub)?;
        state.close_reduction(&reduction, &sub);

        let var = self
            .relaxation
            .branch_hint(prob, &vars)
            .filter(|&i| vars.get(i).is_some_and(|v| v.num_changes() > 0))
            .unwrap_or(first_free);
        let range = vars[var];
        let split = P::value(&state.best_solution, var).clamp(range.lower(), range.upper() - 1);
        let incumbent = state.best_solution.evaluate();
        for half in [
            IntVar::new(range.lower(), split),
            IntVar::new(split + 1, range.upper()),
        ] {
            let mut narrowed = node.narrowed.clone();
            narrowed.push((var, half));
            let bound = self
                .bound(prob, &narrow(whole, &narrowed), incumbent)?
                .max(node.bound);
            if bound < incumbent.minimized() {
                self.open.push(Node { bound, narrowed });
            }
        }
        Ok(())
    }
}
