use crate::building_blocks::representation::{
    PathRelinkingCrossover, differing_variables, lift_binary_solution, uniform_binary_crossover,
};
use crate::search_state::{Crossover, SubProblemExtractable};

use super::problem::{VertexCover, VertexCoverSolution};

/// Uniform crossover for Vertex Cover.
///
/// For each vertex, the membership is taken from `sol1` or `sol2`
/// with equal probability.
pub struct VertexCoverUniformCrossover;

impl Crossover<VertexCover> for VertexCoverUniformCrossover {
    fn crossover(
        &mut self,
        prob: &VertexCover,
        sol1: &VertexCoverSolution,
        sol2: &VertexCoverSolution,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<VertexCoverSolution, crate::error::OptError> {
        uniform_binary_crossover(prob, sol1, differing_variables(prob, sol1, sol2), rng)
    }
}

impl Crossover<VertexCover> for PathRelinkingCrossover {
    /// Relinks from `sol1` toward `sol2`.
    fn crossover(
        &mut self,
        prob: &VertexCover,
        sol1: &VertexCoverSolution,
        sol2: &VertexCoverSolution,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<VertexCoverSolution, crate::error::OptError> {
        self.relink(prob, sol1, differing_variables(prob, sol1, sol2), rng)
    }
}

impl SubProblemExtractable for VertexCover {
    /// Builds a sub-VertexCover containing only the vertices whose membership
    /// differs between the two parents. Only edges between free vertices are kept.
    fn extract_sub_problem(
        &self,
        sol1: &VertexCoverSolution,
        sol2: &VertexCoverSolution,
    ) -> VertexCover {
        VertexCover::new(self.graph.induced_subgraph(|v| sol1.x[v] != sol2.x[v]))
    }

    /// Lifts the sub-solution back into the full solution space.
    ///
    /// - Fixed vertices (same membership in both parents): inherit from `sol1`.
    /// - Free vertices: take from `sub_solution`.
    fn lift_solution(
        &self,
        sol1: &VertexCoverSolution,
        sol2: &VertexCoverSolution,
        sub_solution: &VertexCoverSolution,
    ) -> VertexCoverSolution {
        lift_binary_solution(self, sol1, sol2, sub_solution, 0..sub_solution.x.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_blocks::instance::Graph;
    use crate::trait_defs::ProblemTrait;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    fn make_vc() -> VertexCover {
        let mut g = Graph::new();
        g.add_edge(0, 1);
        g.add_edge(1, 2);
        g.add_edge(0, 2);
        VertexCover::new(g)
    }

    /// The offspring keeps every vertex the parents agree on.
    #[test]
    fn path_relinking_keeps_what_the_parents_share() {
        let mut rng = SmallRng::seed_from_u64(9);
        let vc = VertexCover::new(Graph::erdos_renyi(30, 0.2, &mut rng));
        for mut relinking in [
            PathRelinkingCrossover::greedy(),
            PathRelinkingCrossover::random(),
        ] {
            let a = vc.new_solution(&mut rng);
            let b = vc.new_solution(&mut rng);
            let child = relinking.crossover(&vc, &a, &b, &mut rng).unwrap();
            for i in 0..30 {
                if a.x[i] == b.x[i] {
                    assert_eq!(child.x[i], a.x[i], "vertex {i}");
                }
            }
        }
    }

    #[test]
    fn test_uniform_crossover_identical_parents() {
        let vc = make_vc();
        let s = vc.solution_from_assignment(&[true, false, true]).unwrap();
        let mut cx = VertexCoverUniformCrossover;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
        let offspring = cx.crossover(&vc, &s, &s, &mut rng).unwrap();
        assert_eq!(offspring.x, s.x);
        assert_eq!(offspring.objective, s.objective);
    }

    #[test]
    fn test_uniform_crossover_gain_consistency() {
        let vc = make_vc();
        let a = vc.solution_from_assignment(&[true, false, true]).unwrap();
        let b = vc.solution_from_assignment(&[false, true, false]).unwrap();
        let mut cx = VertexCoverUniformCrossover;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(0);
        let offspring = cx.crossover(&vc, &a, &b, &mut rng).unwrap();

        let (gain, obj, cs, ue) = vc.calculate_state(&offspring.x);
        assert_eq!(offspring.gain, gain);
        assert_eq!(offspring.objective, obj);
        assert_eq!(offspring.cover_size, cs);
        assert_eq!(offspring.uncovered_edges, ue);
    }

    #[test]
    fn test_extract_sub_problem_size() {
        let vc = make_vc();
        let s = vc.solution_from_assignment(&[true, false, true]).unwrap();
        let sub_same = vc.extract_sub_problem(&s, &s);
        assert_eq!(sub_same.graph.len(), 0);

        let all_f = vc.solution_from_assignment(&[false, false, false]).unwrap();
        let all_t = vc.solution_from_assignment(&[true, true, true]).unwrap();
        let sub_diff = vc.extract_sub_problem(&all_f, &all_t);
        assert_eq!(sub_diff.graph.len(), 3);
    }

    #[test]
    fn test_lift_solution() {
        let vc = make_vc();
        // Free: vertices 1 and 2 (differ); Fixed: vertex 0 (same: false).
        let parent_a = vc.solution_from_assignment(&[false, false, false]).unwrap();
        let parent_b = vc.solution_from_assignment(&[false, true, true]).unwrap();
        let sub = vc.extract_sub_problem(&parent_a, &parent_b);

        let sub_sol = sub.solution_from_assignment(&[false, true, false]).unwrap();
        let lifted = vc.lift_solution(&parent_a, &parent_b, &sub_sol);

        // Fixed vertex 0 inherits from parent_a.
        assert_eq!(lifted.x[0], parent_a.x[0]);
        assert_eq!(lifted.x[1], sub_sol.x[1]);
        assert_eq!(lifted.x[2], sub_sol.x[2]);

        // Verify gain consistency.
        let (gain, obj, cs, ue) = vc.calculate_state(&lifted.x);
        assert_eq!(lifted.gain, gain);
        assert_eq!(lifted.objective, obj);
        assert_eq!(lifted.cover_size, cs);
        assert_eq!(lifted.uncovered_edges, ue);
    }
}
