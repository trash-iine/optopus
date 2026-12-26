//! Uniform crossover, path relinking, and the lifts back from a crossover's
//! sub-problem.

use rand::Rng;

use crate::error::OptError;
use crate::trait_defs::{BinaryProblem, MoveToNeighbor, Rankable, rank_cmp};

/// Uniform crossover over binary variables.
///
/// Clones `start` and flips each variable of `flips` with 50% probability.
/// Because the flips go through the problem's flip move, the offspring's
/// cached `gain` and objective stay consistent.
///
/// `flips` is the set of variables on which `start` differs from the other
/// parent. A caller with two parents passes [`differing_variables`], and a
/// problem where two assignments are the same solution passes the set that
/// leads to the nearer of them, as MaxCut does for a cut and its complement.
///
/// # Errors
///
/// Returns the first error the problem's flip move returns. The flips of the
/// built-in binary problems never fail.
pub fn uniform_binary_crossover<P: BinaryProblem>(
    prob: &P,
    start: &P::Solution,
    flips: impl IntoIterator<Item = usize>,
    rng: &mut rand::rngs::SmallRng,
) -> Result<P::Solution, OptError> {
    let mut sol = start.clone();
    for i in flips {
        if rng.random::<bool>() {
            prob.flip_move(&sol, i).apply_to_solution(prob, &mut sol)?;
        }
    }
    Ok(sol)
}

/// The order a relinking path flips its variables in.
#[derive(Debug, Clone, Copy)]
enum PathOrder {
    /// The flip that leaves the best solution, at every step.
    Greedy,
    /// A flip drawn uniformly, at every step.
    Random,
}

/// Path relinking as a crossover over binary variables.
///
/// The offspring is a solution on a path from the first parent toward the
/// second. The path flips, one at a time, the variables the parents disagree
/// on, so every solution on it keeps what the parents share. On MaxCut the
/// path may lead to the complement of the second parent instead, which is the
/// same cut, and then it keeps what the two cuts share. Of the solutions
/// that are at least `distance_scale` of the way from both parents, the best
/// is returned. A solution next to a parent would fall back into that parent
/// under the improvement a genetic search runs on its offspring, which is what
/// the distance is for.
///
/// It implements [`Crossover`](crate::trait_defs::Crossover) for MaxCut, QUBO,
/// MaxSAT and vertex cover. With [`greedy`](PathRelinkingCrossover::greedy) a path over `d`
/// disagreeing variables prices O(d²) flips, where the uniform crossover
/// applies `d / 2`.
///
/// ```
/// use optopus::building_blocks::representation::PathRelinkingCrossover;
/// use optopus::prelude::*;
///
/// let mc = MaxCut::new(Graph::from_edges([
///     (0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0),
/// ]));
/// let mut ga = GeneticAlgorithm::new(
///     StopCondition::iterations(200),
///     6,
///     PathRelinkingCrossover::greedy(),
///     Box::new(LocalSearch::<MaxCutFlipNeighbor>::new(
///         StopCondition::failed_updates(20),
///     )),
///     ParentSelection::Tournament,
/// );
/// let mut state = SearchState::new_with_seed(&mc, 1);
/// ga.run(&mut state).unwrap();
/// assert_eq!(state.best_solution.objective, 4.0);
/// ```
///
/// # References
///
/// - Wang, Y., Lü, Z., Glover, F. and Hao, J.-K. "Path relinking for
///   unconstrained binary quadratic programming." *European Journal of
///   Operational Research*, 223(3), 595-604, 2012.
#[derive(Debug, Clone, Copy)]
pub struct PathRelinkingCrossover {
    order: PathOrder,
    distance_scale: f64,
}

impl PathRelinkingCrossover {
    /// The share of the path an offspring keeps from each parent, unless
    /// [`with_distance_scale`](Self::with_distance_scale) says otherwise.
    pub const DEFAULT_DISTANCE_SCALE: f64 = 1.0 / 3.0;

    /// A relinking that takes the best flip at every step.
    pub fn greedy() -> Self {
        Self {
            order: PathOrder::Greedy,
            distance_scale: Self::DEFAULT_DISTANCE_SCALE,
        }
    }

    /// A relinking that draws its flips uniformly.
    pub fn random() -> Self {
        Self {
            order: PathOrder::Random,
            distance_scale: Self::DEFAULT_DISTANCE_SCALE,
        }
    }

    /// Builder-style: how far, as a share of the path, the offspring stays
    /// from both parents. The share of a path of `d` flips is rounded up to a
    /// whole number of flips and kept between one and `d / 2` rounded down.
    /// So on a short or odd path the offspring can be nearer a parent than
    /// the share asks, and every share from one half up gives the middle of
    /// the path.
    ///
    /// # Panics
    ///
    /// Panics if `distance_scale` is outside `(0, 1]`.
    pub fn with_distance_scale(mut self, distance_scale: f64) -> Self {
        assert!(
            distance_scale > 0.0 && distance_scale <= 1.0,
            "distance_scale must be in (0, 1]"
        );
        self.distance_scale = distance_scale;
        self
    }

    /// The offspring on the path from `start` that flips the variables of
    /// `flips`, each at most once.
    ///
    /// `flips` is the set of variables on which `start` differs from the
    /// solution the path leads to. A caller with two parents passes
    /// [`differing_variables`], and a problem where two assignments are the
    /// same solution passes the set that leads to the nearer of them.
    ///
    /// With fewer than two variables to flip there is no solution between the
    /// parents, and `start` is returned.
    ///
    /// # Errors
    ///
    /// Returns the first error the problem's flip move returns. The flips of
    /// the built-in binary problems never fail.
    pub fn relink<P>(
        &self,
        prob: &P,
        start: &P::Solution,
        mut flips: Vec<usize>,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<P::Solution, OptError>
    where
        P: BinaryProblem,
        P::Flip: Rankable,
    {
        let distance = flips.len();
        let mut sol = start.clone();
        if distance < 2 {
            return Ok(sol);
        }
        let nearest =
            ((self.distance_scale * distance as f64).ceil() as usize).clamp(1, distance / 2);
        let mut path = Vec::with_capacity(distance - nearest);
        for _ in 0..nearest {
            path.push(self.step(prob, &mut sol, &mut flips, rng)?);
        }
        // The best catches up with the walk by taking the flips `sol` took
        // since, in the same order, so it is copied once and ends as the
        // best solution the walk passed.
        let mut best = sol.clone();
        let mut caught_up = path.len();
        for _ in nearest..distance - nearest {
            path.push(self.step(prob, &mut sol, &mut flips, rng)?);
            if sol.is_better_than(&best) {
                for &i in &path[caught_up..] {
                    prob.flip_move(&best, i)
                        .apply_to_solution(prob, &mut best)?;
                }
                caught_up = path.len();
            }
        }
        Ok(best)
    }

    /// Takes one step of the path, flipping one variable of `flips` and
    /// taking it out of them, and says which.
    fn step<P>(
        &self,
        prob: &P,
        sol: &mut P::Solution,
        flips: &mut Vec<usize>,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<usize, OptError>
    where
        P: BinaryProblem,
        P::Flip: Rankable,
    {
        let (pick, flip) = match self.order {
            PathOrder::Random => {
                let pick = rng.random_range(0..flips.len());
                (pick, prob.flip_move(sol, flips[pick]))
            }
            // The first of the tied best, as `min_by` keeps the first.
            PathOrder::Greedy => flips
                .iter()
                .enumerate()
                .map(|(at, &i)| (at, prob.flip_move(sol, i)))
                .min_by(|(_, a), (_, b)| rank_cmp(b, a))
                .expect("a path step has a variable to flip"),
        };
        let var = flips.swap_remove(pick);
        flip.apply_to_solution(prob, sol)?;
        Ok(var)
    }
}

/// The variables on which `a` and `b` take different values, in index order.
pub fn differing_variables<P: BinaryProblem>(
    prob: &P,
    a: &P::Solution,
    b: &P::Solution,
) -> Vec<usize> {
    prob.variable_indices()
        .filter(|&i| P::variable(a, i) != P::variable(b, i))
        .collect()
}

/// Shared body for `SubProblemExtractable::lift_solution` when the sub-problem
/// keeps the parent's variable indices (MaxCut, VertexCover).
///
/// Clones `sol1`, then for every index in `sub_indices` where the parents
/// disagree (the sub-problem's free variables), flips the clone wherever it
/// differs from `sub_sol`. Fixed variables (parents agree) and free variables
/// absent from `sub_indices` inherit `sol1`. Because the flips go through the
/// problem's flip move, the lifted solution's cached `gain` and objective stay
/// consistent.
#[allow(
    clippy::missing_panics_doc,
    reason = "the flip `expect`s an index taken from the solutions themselves"
)]
pub fn lift_binary_solution<P: BinaryProblem>(
    prob: &P,
    sol1: &P::Solution,
    sol2: &P::Solution,
    sub_sol: &P::Solution,
    sub_indices: impl Iterator<Item = usize>,
) -> P::Solution {
    let mut sol = sol1.clone();
    for i in sub_indices {
        if P::variable(sol1, i) == P::variable(sol2, i) {
            continue; // fixed variable — both parents agree
        }
        if P::variable(&sol, i) != P::variable(sub_sol, i) {
            prob.flip_move(&sol, i)
                .apply_to_solution(prob, &mut sol)
                .expect("flip on a valid variable index cannot fail");
        }
    }
    sol
}

/// Shared body for `SubProblemExtractable::lift_solution` when the sub-problem
/// re-indexes the free variables compactly (MaxSAT): the k-th
/// disagreeing variable of the parents corresponds to variable `k` of `sub_sol`.
#[allow(
    clippy::missing_panics_doc,
    reason = "the flip `expect`s an index taken from the solutions themselves"
)]
pub fn lift_compact_binary_solution<P: BinaryProblem>(
    prob: &P,
    sol1: &P::Solution,
    sol2: &P::Solution,
    sub_sol: &P::Solution,
    n_vars: usize,
) -> P::Solution {
    let mut sol = sol1.clone();
    let mut sub_idx = 0;
    for i in 0..n_vars {
        if P::variable(sol1, i) == P::variable(sol2, i) {
            continue; // fixed variable — not part of the sub-problem
        }
        if P::variable(&sol, i) != P::variable(sub_sol, sub_idx) {
            prob.flip_move(&sol, i)
                .apply_to_solution(prob, &mut sol)
                .expect("flip on a valid variable index cannot fail");
        }
        sub_idx += 1;
    }
    sol
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_blocks::instance::Graph;
    use crate::problem::{MaxCut, MaxCutSolution};
    use crate::trait_defs::{Distance, ProblemTrait};
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    fn random_cut(n: usize, seed: u64) -> (MaxCut, SmallRng) {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mc = MaxCut::new(Graph::erdos_renyi(n, 0.2, &mut rng));
        (mc, rng)
    }

    /// The offspring keeps what the parents share, stays the asked distance
    /// from both, and carries caches a rebuild agrees with.
    #[test]
    fn the_offspring_lies_between_the_parents() {
        let (mc, mut rng) = random_cut(60, 1);
        for relinking in [
            PathRelinkingCrossover::greedy(),
            PathRelinkingCrossover::random(),
        ] {
            for _ in 0..20 {
                let a = mc.new_solution(&mut rng);
                let b = mc.new_solution(&mut rng);
                let flips = differing_variables(&mc, &a, &b);
                let d = flips.len();
                let child = relinking.relink(&mc, &a, flips, &mut rng).unwrap();
                for i in 0..60 {
                    if a.x[i] == b.x[i] {
                        assert_eq!(child.x[i], a.x[i]);
                    }
                }
                let from_a = child.distance(&a);
                assert_eq!(from_a + child.distance(&b), d);
                if d < 2 {
                    assert_eq!(child.x, a.x, "nothing lies between");
                    continue;
                }
                let share = PathRelinkingCrossover::DEFAULT_DISTANCE_SCALE;
                let nearest = ((share * d as f64).ceil() as usize).clamp(1, d / 2);
                assert!(from_a >= nearest && d - from_a >= nearest);
                let rebuilt = MaxCutSolution::new_from_assignment(&mc, child.x.clone());
                assert_eq!(child.objective, rebuilt.objective);
                assert_eq!(child.gain, rebuilt.gain);
            }
        }
    }

    /// With two flips the only admitted step is the first, so the greedy path
    /// returns the better of the two single flips.
    #[test]
    fn the_greedy_path_takes_the_better_flip() {
        let mc = MaxCut::new(Graph::from_edges([(0, 1, 1.0), (1, 2, 5.0), (2, 3, 1.0)]));
        let a = MaxCutSolution::new_from_assignment(&mc, vec![false, false, false, false]);
        let b = MaxCutSolution::new_from_assignment(&mc, vec![true, false, true, false]);
        let mut rng = SmallRng::seed_from_u64(0);
        let child = PathRelinkingCrossover::greedy()
            .relink(&mc, &a, differing_variables(&mc, &a, &b), &mut rng)
            .unwrap();
        // Flipping 2 cuts 5 + 1, flipping 0 cuts 1.
        assert_eq!(child.x, vec![false, false, true, false]);
        assert_eq!(child.objective, 6.0);
    }

    /// Parents one flip apart have nothing between them.
    #[test]
    fn parents_one_flip_apart_give_back_the_first() {
        let (mc, mut rng) = random_cut(10, 3);
        let a = mc.new_solution(&mut rng);
        let child = PathRelinkingCrossover::greedy()
            .relink(&mc, &a, vec![4], &mut rng)
            .unwrap();
        assert_eq!(child.x, a.x);
    }

    #[test]
    #[should_panic(expected = "distance_scale must be in (0, 1]")]
    fn a_zero_distance_scale_is_rejected() {
        let _ = PathRelinkingCrossover::greedy().with_distance_scale(0.0);
    }

    #[test]
    fn lift_binary_solution_fixes_agreeing_and_lifts_disagreeing_vars() {
        let mc = MaxCut::from_edges([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]);
        // Variables 0 and 3 agree between the parents (fixed); 1 and 2 disagree (free).
        let sol1 = MaxCutSolution::new_from_assignment(&mc, vec![true, false, true, false]);
        let sol2 = MaxCutSolution::new_from_assignment(&mc, vec![true, true, false, false]);
        // The sub-solution proposes values for the free variables.
        let sub_sol = MaxCutSolution::new_from_assignment(&mc, vec![true, true, true, false]);

        let lifted = lift_binary_solution(&mc, &sol1, &sol2, &sub_sol, 0..sub_sol.x.len());

        // Fixed variables keep sol1's values; free variables take sub_sol's.
        assert_eq!(lifted.x, vec![true, true, true, false]);
        // The lifted solution's cached objective must match a from-scratch build.
        let rebuilt = MaxCutSolution::new_from_assignment(&mc, lifted.x.clone());
        assert_eq!(lifted.objective, rebuilt.objective);
        assert_eq!(lifted.gain, rebuilt.gain);
    }
}
