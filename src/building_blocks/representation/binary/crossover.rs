//! Uniform crossover and the lifts back from a crossover's sub-problem.

use rand::Rng;

use crate::error::OptError;
use crate::trait_defs::{BinaryProblem, MoveToNeighbor};

/// Uniform crossover over binary variables.
///
/// Clones `sol1` and, for each variable where the parents disagree, flips it to
/// `sol2`'s value with 50% probability. Because the flips go through the
/// problem's flip move, the offspring's cached `gain` and objective stay
/// consistent.
///
/// The per-problem `*UniformCrossover` operators all delegate to this function.
///
/// # Errors
///
/// Returns the first error the problem's flip move returns. The flips of the
/// built-in binary problems never fail.
pub fn uniform_binary_crossover<P: BinaryProblem>(
    prob: &P,
    sol1: &P::Solution,
    sol2: &P::Solution,
    rng: &mut rand::rngs::SmallRng,
) -> Result<P::Solution, OptError> {
    let mut sol = sol1.clone();
    for i in prob.variable_indices() {
        if P::variable(&sol, i) != P::variable(sol2, i) && rng.random::<bool>() {
            prob.flip_move(&sol, i).apply_to_solution(prob, &mut sol)?;
        }
    }
    Ok(sol)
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

    #[test]
    fn lift_binary_solution_fixes_agreeing_and_lifts_disagreeing_vars() {
        use crate::problem::{MaxCut, MaxCutSolution};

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
