use crate::building_blocks::instance::Graph;
use crate::error::OptError;
use crate::search_state::{Distance, ProblemTrait};
use crate::trait_defs::check_assignment;
use crate::trait_defs::{Evaluate, Rankable};

/// The Minimum Vertex Cover problem.
///
/// Given an undirected graph, Vertex Cover seeks the smallest subset of vertices
/// such that every edge has at least one endpoint in the subset.
///
/// Solutions rank by their uncovered edges first and their cover size second,
/// so a cover is better than any set that leaves an edge uncovered.
///
/// The number a solution reports is the penalized
/// `|cover| + penalty_weight * uncovered_edges`, with `penalty_weight = n + 1`.
/// The cover size is at most `n`, so this number orders solutions exactly as
/// the ranking does. The searches that weigh how much worse a candidate is
/// read this number.
pub struct VertexCover {
    /// The underlying graph.
    pub graph: Graph,
}

/// A solution for the Vertex Cover problem.
#[derive(Debug, Clone, Rankable, Evaluate, Distance)]
pub struct VertexCoverSolution {
    /// `cover[v] = true` iff vertex `v` is selected.
    #[distance(hamming)]
    pub x: Vec<bool>,
    /// `gain[v]` = change in `objective` if vertex `v` is flipped (negative = improving).
    pub gain: Vec<i32>,
    /// Penalty-augmented objective: `cover_size + penalty_weight * uncovered_edges`.
    #[objective(minimize)]
    pub objective: i32,
    /// Number of edges currently uncovered (both endpoints out of the cover),
    /// the first thing solutions are ranked by.
    #[rankable(minimize)]
    pub uncovered_edges: usize,
    /// Number of vertices currently in the cover, ranked by after the
    /// uncovered edges.
    #[rankable(minimize)]
    pub cover_size: usize,
}

impl VertexCover {
    /// Creates a [`VertexCover`] from a [`Graph`].
    pub fn new(graph: Graph) -> Self {
        Self { graph }
    }

    /// Loads a [`VertexCover`] instance from a file in the `N M / i j w` format.
    ///
    /// Wraps [`Graph::load_file`] and constructs the problem with
    /// [`VertexCover::new`]. Edge weights in the file are loaded into the
    /// graph but ignored by the vertex-cover objective (which counts
    /// uncovered edges, not their weights).
    ///
    /// # Errors
    ///
    /// As [`Graph::load_file`].
    pub fn load_file(path: impl AsRef<std::path::Path>) -> Result<Self, crate::error::OptError> {
        Graph::load_file(path).map(Self::new)
    }

    /// Returns the penalty weight applied to each uncovered edge (`graph.len() + 1`).
    pub fn penalty_weight(&self) -> i32 {
        (self.graph.len() as i32) + 1
    }

    /// The change in uncovered edges inside a penalized `gain` whose cover
    /// size changes by `cover_delta`. The cover size moves by at most one per
    /// move, less than the penalty weight, so the split is exact.
    pub(crate) fn uncovered_delta(&self, gain: i32, cover_delta: i32) -> i32 {
        let pw = self.penalty_weight();
        let uncovered = (gain - cover_delta) / pw;
        debug_assert_eq!(cover_delta + pw * uncovered, gain, "gain splits exactly");
        uncovered
    }

    /// Recomputes `(gain, objective, cover_size, uncovered_edges)` from scratch
    /// for the given assignment slice.
    pub(crate) fn calculate_state(&self, cover: &[bool]) -> (Vec<i32>, i32, usize, usize) {
        let n = self.graph.len();
        let pw = self.penalty_weight();
        let mut gain = vec![0i32; n];
        let mut cover_size: usize = 0;
        let mut uncovered_edges: usize = 0;

        for &v in self.graph.iter_on_vertices() {
            if cover[v] {
                cover_size += 1;
            }
        }

        // Count uncovered edges (each edge counted once via i < j).
        for &i in self.graph.iter_on_vertices() {
            for &(j, _w) in self.graph.iter_on_adjacency(i) {
                if i < j && !cover[i] && !cover[j] {
                    uncovered_edges += 1;
                }
            }
        }

        for &i in self.graph.iter_on_vertices() {
            // gain[i] = Δobjective if `i` is flipped.
            //   ΔcoverSize = +1 (insertion) or -1 (removal)
            //   For each neighbor j with !cover[j]: edge (i,j) flips between
            //     covered ↔ uncovered, contributing ±penalty_weight.
            let bi = cover[i];
            let mut neigh_uncovered_now: i32 = 0;
            for &(j, _w) in self.graph.iter_on_adjacency(i) {
                if !cover[j] {
                    neigh_uncovered_now += 1;
                }
            }
            gain[i] = if bi {
                // Removing i: +pw for each neighbor not in cover (these edges become uncovered),
                // minus 1 from cover size.
                -1 + pw * neigh_uncovered_now
            } else {
                // Inserting i: -pw for each neighbor not in cover (these edges become covered),
                // plus 1 in cover size.
                1 - pw * neigh_uncovered_now
            };
        }

        let objective = (cover_size as i32) + pw * (uncovered_edges as i32);
        (gain, objective, cover_size, uncovered_edges)
    }

    /// Builds a [`VertexCoverSolution`] from a boolean assignment, for
    /// starting a search somewhere other than a random cover.
    ///
    /// A shorter assignment than the graph is padded with `false`, out of the
    /// cover, for the vertices past it, which have no edge.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidState`] unless `assignment` covers every
    /// vertex with an edge and is no longer than the graph.
    pub fn solution_from_assignment(
        &self,
        assignment: &[bool],
    ) -> Result<VertexCoverSolution, OptError> {
        check_assignment(self, assignment, self.graph.len())?;
        let mut cover = assignment.to_vec();
        cover.resize(self.graph.len(), false);
        let (gain, objective, cover_size, uncovered_edges) = self.calculate_state(&cover);
        Ok(VertexCoverSolution {
            x: cover,
            gain,
            objective,
            cover_size,
            uncovered_edges,
        })
    }
}

impl ProblemTrait for VertexCover {
    type Solution = VertexCoverSolution;
    fn new_solution(&self, rng: &mut impl rand::Rng) -> Self::Solution {
        let n = self.graph.len();
        let mut cover = vec![false; n];
        for &i in self.graph.iter_on_vertices() {
            cover[i] = rng.random_bool(0.5);
        }
        let (gain, objective, cover_size, uncovered_edges) = self.calculate_state(&cover);
        VertexCoverSolution {
            x: cover,
            gain,
            objective,
            cover_size,
            uncovered_edges,
        }
    }
}

impl crate::trait_defs::BinaryProblem for VertexCover {
    type Flip = super::VertexCoverFlipNeighbor;

    fn variable_indices(&self) -> impl Iterator<Item = usize> + Send + '_ {
        self.graph.iter_on_vertices().copied()
    }

    fn random_variable(&self, rng: &mut impl rand::Rng) -> Option<usize> {
        let v = &self.graph.vertices;
        (!v.is_empty()).then(|| v[rng.random_range(0..v.len())])
    }

    fn variable(sol: &VertexCoverSolution, i: usize) -> bool {
        sol.x[i]
    }

    fn flip_move(&self, sol: &VertexCoverSolution, i: usize) -> Self::Flip {
        let gain = sol.gain[i];
        let cover_delta = if sol.x[i] { -1 } else { 1 };
        super::VertexCoverFlipNeighbor {
            i,
            uncovered_delta: self.uncovered_delta(gain, cover_delta),
            cover_delta,
            gain,
        }
    }

    fn solution_from_assignment(&self, values: &[bool]) -> Result<VertexCoverSolution, OptError> {
        VertexCover::solution_from_assignment(self, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::vertex_cover::VertexCoverFlipNeighbor;
    use crate::search_state::MoveToNeighbor;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// Triangle graph: vertices 0,1,2 with edges (0,1), (0,2), (1,2). Min VC = 2.
    fn make_triangle() -> VertexCover {
        let mut vc = VertexCover::new(Graph::new());
        vc.graph.add_edge(0, 1);
        vc.graph.add_edge(0, 2);
        vc.graph.add_edge(1, 2);
        vc
    }

    /// Path P4: 0-1-2-3 with edges (0,1), (1,2), (2,3). Min VC = 2 (e.g. {1, 2}).
    fn make_path4() -> VertexCover {
        let mut vc = VertexCover::new(Graph::new());
        vc.graph.add_edge(0, 1);
        vc.graph.add_edge(1, 2);
        vc.graph.add_edge(2, 3);
        vc
    }

    /// Too few values to cover the vertices with an edge, or more than the
    /// graph holds, are errors rather than being padded or cut.
    #[test]
    fn solution_from_assignment_rejects_wrong_lengths() {
        let vc = VertexCover::new(Graph::from_edges([(0, 1, 1.0), (1, 2, 1.0)]));
        assert!(vc.solution_from_assignment(&[true, false, true]).is_ok());
        assert!(vc.solution_from_assignment(&[true, false]).is_err());
        assert!(
            vc.solution_from_assignment(&[true, false, true, false])
                .is_err()
        );
    }

    #[test]
    fn test_load_file_roundtrip() {
        use std::io::Write;
        let mut path = std::env::temp_dir();
        path.push(format!("optopus_vc_{}.txt", std::process::id()));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            writeln!(f, "3 3").unwrap();
            writeln!(f, "1 2 1").unwrap();
            writeln!(f, "1 3 1").unwrap();
            writeln!(f, "2 3 1").unwrap();
        }
        let vc = VertexCover::load_file(&path).expect("load_file should succeed");
        assert_eq!(vc.graph.num_vertices(), 3);
        assert_eq!(vc.graph.num_edges(), 3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_calculate_state_triangle_all_false() {
        let vc = make_triangle();
        let (gain, obj, cover_size, uncov) = vc.calculate_state(&[false, false, false]);
        assert_eq!(cover_size, 0);
        assert_eq!(uncov, 3);
        // pw = 4. Inserting any vertex covers its 2 neighbors → gain = 1 - 4*2 = -7.
        let pw = vc.penalty_weight();
        assert_eq!(pw, 4);
        for &g in &gain {
            assert_eq!(g, 1 - 4 * 2);
        }
        assert_eq!(obj, (4 * 3));
    }

    #[test]
    fn test_calculate_state_triangle_one_in() {
        let vc = make_triangle();
        // cover {0}: edges (0,1) and (0,2) covered, edge (1,2) still uncovered.
        let (gain, obj, cover_size, uncov) = vc.calculate_state(&[true, false, false]);
        assert_eq!(cover_size, 1);
        assert_eq!(uncov, 1);
        let pw = vc.penalty_weight();
        // gain[0]: removing 0 → covers vanish. Both 1 and 2 are not in cover, so the
        //   2 covered edges (0,1) and (0,2) become uncovered. gain = -1 + pw*2 = 7.
        assert_eq!(gain[0], -1 + pw * 2);
        // gain[1]: inserting 1 → only neighbor not in cover is 2 (edge (1,2) becomes covered);
        //   neighbor 0 is already in cover. gain = 1 - pw*1 = -3.
        assert_eq!(gain[1], 1 - pw);
        // gain[2]: symmetric.
        assert_eq!(gain[2], 1 - pw);
        // obj = 1 + pw*1 = 5.
        assert_eq!(obj, 1 + pw);
    }

    #[test]
    fn test_random_walk_gain_consistency() {
        // Apply 200 random flips and ensure the incrementally-maintained solution
        // matches a from-scratch recomputation at every step.
        let vc = make_path4();
        let mut rng = StdRng::seed_from_u64(42);
        let mut sol = vc.new_solution(&mut rng);
        for _ in 0..200 {
            let i = rand::Rng::random_range(&mut rng, 0..vc.graph.len());
            let neighbor = VertexCoverFlipNeighbor::new(&vc, &sol, i);
            let (cover_before, uncovered_before) = (sol.cover_size, sol.uncovered_edges);
            neighbor.apply_to_solution(&vc, &mut sol).unwrap();
            assert_eq!(
                sol.cover_size as i32 - cover_before as i32,
                neighbor.cover_delta,
                "cover_delta is the change in cover size"
            );
            assert_eq!(
                sol.uncovered_edges as i32 - uncovered_before as i32,
                neighbor.uncovered_delta,
                "uncovered_delta is the change in uncovered edges"
            );

            let (gain, obj, cs, ue) = vc.calculate_state(&sol.x);
            assert_eq!(sol.gain, gain, "gain drift");
            assert_eq!(sol.objective, obj, "objective drift");
            assert_eq!(sol.cover_size, cs, "cover_size drift");
            assert_eq!(sol.uncovered_edges, ue, "uncovered_edges drift");
        }
    }

    #[test]
    fn test_local_search_finds_min_cover_triangle() {
        use crate::heuristic::{Heuristic, LocalSearch, StopCondition};
        use crate::search_state::SearchState;

        let vc = make_triangle();
        let mut state = SearchState::new(&vc);
        let mut ls = LocalSearch::<VertexCoverFlipNeighbor>::new(StopCondition::iterations(1000));
        ls.run(&mut state).unwrap();

        // The triangle's minimum vertex cover has size 2; LocalSearch should find a feasible one.
        assert_eq!(state.best_solution.uncovered_edges, 0);
        assert_eq!(state.best_solution.cover_size, 2);
        assert_eq!(state.best_solution.objective, 2);
    }

    #[test]
    fn test_local_search_finds_min_cover_path4() {
        use crate::heuristic::{Heuristic, LocalSearch, StopCondition};
        use crate::search_state::SearchState;

        let vc = make_path4();
        let mut state = SearchState::new(&vc);
        let mut ls = LocalSearch::<VertexCoverFlipNeighbor>::new(StopCondition::iterations(1000));
        ls.run(&mut state).unwrap();

        assert_eq!(state.best_solution.uncovered_edges, 0);
        assert_eq!(state.best_solution.cover_size, 2);
    }
}
