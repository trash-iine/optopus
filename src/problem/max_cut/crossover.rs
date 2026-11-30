use rand::Rng;

use crate::building_blocks::representation::{PathRelinkingCrossover, lift_binary_solution};
use crate::search_state::{Crossover, SubProblemExtractable};
use crate::trait_defs::{BinaryProblem, MoveToNeighbor};

use super::problem::{MaxCut, MaxCutSolution};

/// Uniform crossover for MaxCut.
///
/// For each vertex whose side differs between the two parents, the offspring
/// inherits the side from `sol1` or `sol2` with equal probability.
/// Vertices with the same side in both parents are inherited unchanged.
///
/// # Usage
///
/// ```
/// use optopus::prelude::*;
/// use optopus::problem::MaxCutUniformCrossover;
///
/// let mc = MaxCut::from_edges([
///     (0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0),
///     (2, 3, 1.0), (3, 4, 1.0),
/// ]);
///
/// let mut ga = GeneticAlgorithm::new(
///     StopCondition::iterations(10_000),
///     20,  // population size
///     MaxCutUniformCrossover,
///     Box::new(LocalSearch::<MaxCutFlipNeighbor>::new(
///         StopCondition::failed_updates(100),
///     )),
///     ParentSelection::Tournament,
/// );
/// let mut state = SearchState::new(&mc);
/// ga.run(&mut state).unwrap();
/// ```
pub struct MaxCutUniformCrossover;

impl Crossover<MaxCut> for MaxCutUniformCrossover {
    /// Produces an offspring by cloning `sol1` and then, for each vertex where
    /// `sol1` and `sol2` disagree, randomly choosing one parent's assignment
    /// with 50/50 probability. When `sol2`'s complement is the nearer
    /// labelling of the same cut, the vertices where the two agree are the
    /// ones drawn instead.
    ///
    /// The resulting solution has correct `gain` and `objective` values
    /// (maintained incrementally via flip moves).
    fn crossover(
        &mut self,
        prob: &MaxCut,
        sol1: &MaxCutSolution,
        sol2: &MaxCutSolution,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<MaxCutSolution, crate::error::OptError> {
        let mut sol = sol1.clone();
        for i in nearer_flips(prob, sol1, sol2) {
            if rng.random::<bool>() {
                prob.flip_move(&sol, i).apply_to_solution(prob, &mut sol)?;
            }
        }
        Ok(sol)
    }
}

/// The vertices to flip to take `sol1` to `sol2`, or to its complement when
/// that is nearer.
///
/// Swapping the two sides of a cut leaves the cut unchanged, so a solution
/// and its complement are one cut, and the shorter way is the one between
/// the two cuts.
fn nearer_flips(prob: &MaxCut, sol1: &MaxCutSolution, sol2: &MaxCutSolution) -> Vec<usize> {
    let (differ, agree): (Vec<usize>, Vec<usize>) = prob
        .variable_indices()
        .partition(|&i| sol1.x[i] != sol2.x[i]);
    if differ.len() > agree.len() {
        agree
    } else {
        differ
    }
}

impl Crossover<MaxCut> for PathRelinkingCrossover {
    /// Relinks from `sol1` toward `sol2`, or toward its complement when that is
    /// nearer, since the two are one cut.
    fn crossover(
        &mut self,
        prob: &MaxCut,
        sol1: &MaxCutSolution,
        sol2: &MaxCutSolution,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<MaxCutSolution, crate::error::OptError> {
        self.relink(prob, sol1, nearer_flips(prob, sol1, sol2), rng)
    }
}

impl SubProblemExtractable for MaxCut {
    /// Creates a sub-MaxCut containing only vertices whose side assignment
    /// differs between the two parent solutions.
    ///
    /// Only edges between free (disagreeing) vertices are included.
    /// Vertices that are isolated in the sub-problem (no edges to other free vertices)
    /// do not appear in the sub-solution and will inherit `sol1`'s assignment
    /// in [`Self::lift_solution`].
    ///
    /// This is the key building block for [`SubProblemBasedCrossover`](crate::heuristic::SubProblemBasedCrossover),
    /// which solves the sub-problem with a local heuristic before lifting.
    ///
    /// # Examples
    ///
    /// ```
    /// use optopus::prelude::*;
    ///
    /// let mc = MaxCut::from_edges([(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0)]);
    ///
    /// // Parent A: all false, Parent B: all true → all vertices disagree
    /// let sol_a = MaxCutSolution::new_from_assignment(&mc,vec![false; 3]);
    /// let sol_b = MaxCutSolution::new_from_assignment(&mc,vec![true; 3]);
    /// let sub = mc.extract_sub_problem(&sol_a, &sol_b);
    /// assert_eq!(sub.graph.num_vertices(), 3);  // all vertices are free
    /// assert_eq!(sub.graph.num_edges(), 3);
    ///
    /// // Same parents → no disagreement → empty sub-problem
    /// let sub_same = mc.extract_sub_problem(&sol_a, &sol_a);
    /// assert!(sub_same.graph.is_empty());
    /// ```
    fn extract_sub_problem(&self, sol1: &MaxCutSolution, sol2: &MaxCutSolution) -> MaxCut {
        MaxCut::new(self.graph.induced_subgraph(|v| sol1.x[v] != sol2.x[v]))
    }

    /// Lifts the sub-problem solution back into the full solution space.
    ///
    /// - Fixed vertices (same side in both parents): inherit from `sol1`.
    /// - Free vertices (different side): take from `sub_solution`.
    ///
    /// The returned solution has correct `gain` and `objective` values.
    ///
    /// # Examples
    ///
    /// ```
    /// use optopus::prelude::*;
    ///
    /// let mc = MaxCut::from_edges([(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0)]);
    ///
    /// // Vertex 0 agrees (false), vertices 1 and 2 disagree
    /// let sol_a = MaxCutSolution::new_from_assignment(&mc,vec![false, false, false]);
    /// let sol_b = MaxCutSolution::new_from_assignment(&mc,vec![false, true, true]);
    ///
    /// let sub = mc.extract_sub_problem(&sol_a, &sol_b);
    ///
    /// // Solve sub-problem: assign vertex 1=true, 2=false
    /// let sub_sol = MaxCutSolution::new_from_assignment(&sub,vec![false, true, false]);
    ///
    /// let lifted = mc.lift_solution(&sol_a, &sol_b, &sub_sol);
    /// assert_eq!(lifted.x[0], false);  // fixed from sol_a
    /// assert_eq!(lifted.x[1], true);   // from sub_solution
    /// assert_eq!(lifted.x[2], false);  // from sub_solution
    /// ```
    fn lift_solution(
        &self,
        sol1: &MaxCutSolution,
        sol2: &MaxCutSolution,
        sub_solution: &MaxCutSolution,
    ) -> MaxCutSolution {
        lift_binary_solution(
            self,
            sol1,
            sol2,
            sub_solution,
            sub_solution.iter_on_vertices(),
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::building_blocks::instance::Graph;
    use crate::building_blocks::representation::PathRelinkingCrossover;
    use crate::problem::max_cut::{MaxCut, MaxCutSolution};
    use crate::search_state::{Crossover, SubProblemExtractable};
    use crate::trait_defs::{Distance, ProblemTrait};
    use rand::SeedableRng;

    use super::MaxCutUniformCrossover;

    fn make_mc() -> MaxCut {
        MaxCut::from_edges([(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0)])
    }

    fn make_sol(mc: &MaxCut, assignments: &[(usize, bool)]) -> MaxCutSolution {
        let mut cut = vec![false; mc.graph.len()];
        for &(v, side) in assignments {
            cut[v] = side;
        }
        MaxCutSolution::new_from_assignment(mc, cut)
    }

    /// A cut and its complement are one cut, so the uniform crossover of a
    /// parent with its own complement gives back that parent, and the two are
    /// no distance apart.
    #[test]
    fn a_cut_and_its_complement_are_one_cut() {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(2);
        let mc = MaxCut::new(Graph::erdos_renyi(30, 0.3, &mut rng));
        let a = mc.new_solution(&mut rng);
        let flipped: Vec<bool> = a.x.iter().map(|v| !v).collect();
        let b = MaxCutSolution::new_from_assignment(&mc, flipped);
        assert_eq!(a.distance(&b), 0);
        assert_eq!(a.objective, b.objective);
        let child = MaxCutUniformCrossover
            .crossover(&mc, &a, &b, &mut rng)
            .unwrap();
        assert_eq!(child.x, a.x);
    }

    /// A cut and its complement are one solution, so relinking toward a
    /// parent's complement walks the short way.
    #[test]
    fn path_relinking_walks_toward_the_nearer_labelling() {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(5);
        let mc = MaxCut::new(Graph::erdos_renyi(40, 0.2, &mut rng));
        let a = mc.new_solution(&mut rng);
        // The complement of `a` with three vertices moved.
        let mut x: Vec<bool> = a.x.iter().map(|v| !v).collect();
        for i in [3, 17, 29] {
            x[i] = !x[i];
        }
        let b = MaxCutSolution::new_from_assignment(&mc, x);
        let child = PathRelinkingCrossover::greedy()
            .crossover(&mc, &a, &b, &mut rng)
            .unwrap();
        assert!(child.distance(&a) <= 2, "the path is three flips long");
        assert!(child.distance(&a) >= 1);
    }

    #[test]
    fn test_uniform_crossover_identical_parents() {
        let mc = make_mc();
        let s = make_sol(&mc, &[(0, false), (1, true), (2, false)]);
        let mut cx = MaxCutUniformCrossover;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
        let offspring = cx.crossover(&mc, &s, &s, &mut rng).unwrap();
        assert_eq!(offspring.x, s.x);
        assert_eq!(offspring.objective, s.objective);
    }

    #[test]
    fn test_uniform_crossover_gain_consistency() {
        let mc = make_mc();
        let a = make_sol(&mc, &[(0, false), (1, true), (2, false)]);
        let b = make_sol(&mc, &[(0, true), (1, false), (2, true)]);
        let mut cx = MaxCutUniformCrossover;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
        let offspring = cx.crossover(&mc, &a, &b, &mut rng).unwrap();
        for &v in mc.graph.iter_on_vertices() {
            let g = offspring.gain[v];
            let mut flipped = offspring.x.clone();
            flipped[v] = !flipped[v];
            let expected = mc.calculate_cut_size(&flipped) - offspring.objective;
            assert!(
                (g - expected).abs() < 1e-5,
                "gain[{v}] mismatch: {g} vs {expected}"
            );
        }
    }

    #[test]
    fn test_lift_solution() {
        let mc = make_mc();
        // Free: vertices 1 and 2 (differ); Fixed: vertex 0 (same: false)
        let parent_a = make_sol(&mc, &[(0, false), (1, false), (2, false)]);
        let parent_b = make_sol(&mc, &[(0, false), (1, true), (2, true)]);
        let sub = mc.extract_sub_problem(&parent_a, &parent_b);

        // Sub-problem keeps original vertex IDs: vertices 1 and 2 with edge weight 2.0
        let sub_sol = make_sol(&sub, &[(1, true), (2, false)]);
        let lifted = mc.lift_solution(&parent_a, &parent_b, &sub_sol);

        assert_eq!(
            lifted.x[0], parent_a.x[0],
            "fixed vertex 0 inherits from parent_a"
        );
        assert_eq!(
            lifted.x[1], sub_sol.x[1],
            "free vertex 1 comes from sub_solution"
        );
        assert_eq!(
            lifted.x[2], sub_sol.x[2],
            "free vertex 2 comes from sub_solution"
        );

        for &v in mc.graph.iter_on_vertices() {
            let g = lifted.gain[v];
            let mut flipped = lifted.x.clone();
            flipped[v] = !flipped[v];
            let expected = mc.calculate_cut_size(&flipped) - lifted.objective;
            assert!((g - expected).abs() < 1e-5, "lifted gain[{v}] mismatch");
        }
    }
}
