//! Exact data reduction (kernelization) for [`VertexCover`].
//!
//! Every rule removes vertices whose place in or out of the cover follows from
//! what remains, so a smallest cover of the kernel lifts to a smallest cover
//! of the original.
//!
//! # Rules
//!
//! - Degree zero, the vertex stays out.
//! - Degree one, the neighbor goes in.
//! - Degree two, both neighbors go in when they are adjacent, and otherwise
//!   the vertex and its neighbors are folded into one vertex.
//! - Unconfined, a vertex goes in when assuming that every smallest cover
//!   leaves it out runs into a contradiction. This covers domination, a vertex
//!   whose closed neighborhood contains that of a neighbor.
//! - Linear relaxation, the vertices at 0 and at 1 in an optimum of the
//!   relaxation stay out and go in.
//!
//! # References
//!
//! - Akiba, T. and Iwata, Y. "Branch-and-Reduce Exponential/FPT Algorithms in
//!   Practice: A Case Study of Vertex Cover."
//!   [arXiv:1411.2680](https://arxiv.org/abs/1411.2680)
//!
//! # Example
//!
//! ```
//! use optopus::prelude::*;
//! use optopus::problem::VertexCoverKernel;
//!
//! // A path reduces away, so the offset is the size of a smallest cover.
//! let vc = VertexCover::new(Graph::from_edges([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]));
//! let kernel = VertexCoverKernel::new(&vc);
//! assert!(kernel.kernel().graph.is_empty());
//! assert_eq!(kernel.offset(), 2);
//! ```

use std::collections::{BTreeSet, VecDeque};

use super::problem::{VertexCover, VertexCoverSolution};
use crate::building_blocks::instance::Graph;
use crate::trait_defs::ProblemReduction;

/// The most vertices the unconfined rule assumes out of the cover at once
/// before it gives up, which keeps one test local.
const MAX_ASSUMED_OUT: usize = 32;

/// One applied reduction, replayed in reverse to restore what it removed. A
/// removed vertex that no step names is out of the cover.
#[derive(Debug, Clone, PartialEq)]
enum Reduction {
    /// The vertex is in the cover.
    Taken { v: usize },
    /// `v` and its two neighbors `a` and `b`, not adjacent to each other, are
    /// the one vertex `merged`. It is in the cover when `a` and `b` are, and
    /// out of it when `v` is in instead.
    Folded {
        v: usize,
        a: usize,
        b: usize,
        merged: usize,
    },
}

/// An exactly reduced [`VertexCover`] instance plus the trace needed to lift a
/// kernel solution back to the original vertex set.
///
/// For every kernel assignment `y`, cover or not, `lift(y)` has
/// [`offset`](Self::offset) more vertices in it than `y`, and it covers every
/// edge exactly when `y` does. The best covers of the two instances therefore
/// correspond. The penalized objective is not shifted by a constant, because
/// the penalty of an uncovered edge follows the size of its instance.
pub struct VertexCoverKernel {
    kernel: VertexCover,
    offset: usize,
    /// The node each kernel vertex is, ascending. A node is an original vertex
    /// or, from `original_len` on, a folded one.
    node_of: Vec<usize>,
    /// Applied reductions in application order.
    trace: Vec<Reduction>,
    /// Length of an assignment of the original instance.
    original_len: usize,
    /// Number of nodes, the original vertices and the folded ones.
    num_nodes: usize,
}

impl VertexCoverKernel {
    /// Reduces `problem` until no rule applies.
    pub fn new(problem: &VertexCover) -> Self {
        let n = problem.graph.len();
        let mut reducer = Reducer::new(&problem.graph);
        reducer.run();
        let Reducer {
            adj, trace, offset, ..
        } = reducer;

        // Only vertices with an edge survive, so the kernel graph has exactly
        // one vertex per entry of `node_of`.
        let node_of: Vec<usize> = (0..adj.len()).filter(|&v| !adj[v].is_empty()).collect();
        let mut kernel_of = vec![usize::MAX; adj.len()];
        for (k, &v) in node_of.iter().enumerate() {
            kernel_of[v] = k;
        }
        let mut graph = Graph::new();
        for &u in &node_of {
            for &v in adj[u].range(u + 1..) {
                graph.add_edge(kernel_of[u], kernel_of[v]);
            }
        }

        Self {
            kernel: VertexCover::new(graph),
            offset,
            node_of,
            trace,
            original_len: n,
            num_nodes: adj.len(),
        }
    }

    /// The reduced instance.
    pub fn kernel(&self) -> &VertexCover {
        &self.kernel
    }

    /// How many more vertices the lifted cover holds than the kernel's.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Whether no rule applied, i.e. the kernel has every edge of the input.
    /// A caller can then skip the crossing.
    pub fn is_trivial(&self) -> bool {
        self.trace.is_empty()
    }

    /// Maps a kernel assignment back to the original vertex set.
    ///
    /// # Panics
    ///
    /// Panics if `kernel_x` is shorter than the kernel's vertex count.
    pub fn lift(&self, kernel_x: &[bool]) -> Vec<bool> {
        let mut x = vec![false; self.num_nodes];
        for (k, &v) in self.node_of.iter().enumerate() {
            x[v] = kernel_x[k];
        }
        // Reverse order, since a fold may name nodes that were removed later.
        for reduction in self.trace.iter().rev() {
            match *reduction {
                Reduction::Taken { v } => x[v] = true,
                Reduction::Folded { v, a, b, merged } => {
                    x[a] = x[merged];
                    x[b] = x[merged];
                    x[v] = !x[merged];
                }
            }
        }
        x.truncate(self.original_len);
        x
    }

    /// Restricts a full assignment to the kernel, for warm starts. A cover
    /// projects to a cover.
    ///
    /// # Panics
    ///
    /// Panics if `full_x` is shorter than the original instance.
    pub fn project(&self, full_x: &[bool]) -> Vec<bool> {
        let mut x = full_x[..self.original_len].to_vec();
        x.resize(self.num_nodes, false);
        for reduction in &self.trace {
            if let Reduction::Folded { a, b, merged, .. } = *reduction {
                x[merged] = x[a] || x[b];
            }
        }
        self.node_of.iter().map(|&v| x[v]).collect()
    }
}

/// Source and target are both `VertexCover`. A lifted solution is evaluated on
/// the original instance, so its objective carries that instance's penalty.
impl ProblemReduction for VertexCoverKernel {
    type Source = VertexCover;
    type Target = VertexCover;

    fn target(&self) -> &VertexCover {
        self.kernel()
    }

    fn project(&self, sol: &VertexCoverSolution) -> VertexCoverSolution {
        self.kernel
            .solution_from_assignment(&VertexCoverKernel::project(self, &sol.x))
            .expect("one value per kernel vertex")
    }

    fn lift(
        &self,
        source: &VertexCover,
        _base: &VertexCoverSolution,
        sol: &VertexCoverSolution,
    ) -> VertexCoverSolution {
        source
            .solution_from_assignment(&VertexCoverKernel::lift(self, &sol.x))
            .expect("one value per original vertex")
    }
}

/// The graph while it is being reduced.
struct Reducer {
    /// Neighbors of every node. A removed node has none, like an isolated one,
    /// which no rule needs to tell apart.
    adj: Vec<BTreeSet<usize>>,
    trace: Vec<Reduction>,
    offset: usize,
    /// Nodes to examine, and whether each node is among them.
    queue: VecDeque<usize>,
    queued: Vec<bool>,
}

impl Reducer {
    fn new(graph: &Graph) -> Self {
        let mut adj = vec![BTreeSet::new(); graph.len()];
        for (u, v, _) in graph.edges() {
            if u != v {
                adj[u].insert(v);
                adj[v].insert(u);
            }
        }
        Self {
            queued: vec![false; adj.len()],
            adj,
            trace: Vec::new(),
            offset: 0,
            queue: VecDeque::new(),
        }
    }

    /// Applies the rules until none does.
    ///
    /// A removal queues the neighbors it touched, which is enough for the
    /// degree rules. The unconfined rule looks further, so every node is
    /// examined again until a whole pass removes nothing.
    fn run(&mut self) {
        loop {
            let applied = self.trace.len();
            for v in 0..self.adj.len() {
                self.push(v);
            }
            while let Some(v) = self.queue.pop_front() {
                self.queued[v] = false;
                self.reduce(v);
            }
            self.reduce_by_relaxation();
            if self.trace.len() == applied {
                return;
            }
        }
    }

    /// Applies the first local rule that fits `v`, if any.
    fn reduce(&mut self, v: usize) {
        let mut neighbors = self.adj[v].iter().copied();
        match (neighbors.next(), neighbors.next(), neighbors.next()) {
            (None, ..) => {}
            (Some(a), None, _) => self.take(a),
            (Some(a), Some(b), None) => {
                if self.adj[a].contains(&b) {
                    self.take(a);
                    self.take(b);
                } else {
                    self.fold(v, a, b);
                }
            }
            _ => {
                if is_unconfined(&self.adj, v) {
                    self.take(v);
                }
            }
        }
    }

    /// Puts `v` in the cover.
    fn take(&mut self, v: usize) {
        self.detach(v);
        self.trace.push(Reduction::Taken { v });
        self.offset += 1;
    }

    /// Replaces `v` and its neighbors `a` and `b` by one node next to
    /// everything `a` or `b` was next to.
    fn fold(&mut self, v: usize, a: usize, b: usize) {
        let mut around: BTreeSet<usize> = self.adj[a].union(&self.adj[b]).copied().collect();
        around.remove(&v);
        self.detach(a);
        self.detach(b);
        let merged = self.adj.len();
        for &u in &around {
            self.adj[u].insert(merged);
        }
        self.adj.push(around);
        self.queued.push(false);
        self.push(merged);
        self.trace.push(Reduction::Folded { v, a, b, merged });
        self.offset += 1;
    }

    /// Removes every edge of `v` and queues its former neighbors.
    fn detach(&mut self, v: usize) {
        for u in std::mem::take(&mut self.adj[v]) {
            self.adj[u].remove(&v);
            self.push(u);
        }
    }

    fn push(&mut self, v: usize) {
        if !self.queued[v] && !self.adj[v].is_empty() {
            self.queued[v] = true;
            self.queue.push_back(v);
        }
    }

    /// Takes the vertices at 1 in an optimum of the linear relaxation, which
    /// isolates the ones at 0 (Nemhauser and Trotter).
    ///
    /// The relaxation is solved as a smallest cover of the bipartite double
    /// cover, a left and a right copy of every vertex with each edge joining
    /// opposite copies. A vertex is worth half the number of its copies in it.
    fn reduce_by_relaxation(&mut self) {
        let reached = reached_from_unmatched(&self.adj);
        // By König's theorem the cover is the left copies not reached and the
        // right copies next to a reached left one.
        let at_one: Vec<usize> = (0..self.adj.len())
            .filter(|&v| !self.adj[v].is_empty() && !reached[v])
            .filter(|&v| self.adj[v].iter().any(|&u| reached[u]))
            .collect();
        for v in at_one {
            self.take(v);
        }
    }
}

/// Whether some smallest cover holds `v`, shown by contradiction (Akiba and
/// Iwata).
///
/// Suppose every smallest cover leaves `v` out, and let `out` be vertices all
/// of them then leave out. A neighbor `u` of just one of `out` is in the
/// covers, and swapping it for that one must uncover an edge, so `u` has a
/// neighbor outside `out` and its neighborhood that is left out as well. With
/// no such neighbor the assumption fails, and with a single one it joins `out`.
fn is_unconfined(adj: &[BTreeSet<usize>], v: usize) -> bool {
    let mut out = BTreeSet::from([v]);
    let mut around = adj[v].clone();
    while out.len() <= MAX_ASSUMED_OUT {
        let mut forced = None;
        for &u in &around {
            if out.iter().filter(|&w| adj[u].contains(w)).take(2).count() != 1 {
                continue;
            }
            let mut free = adj[u]
                .iter()
                .filter(|&w| !out.contains(w) && !around.contains(w));
            match (free.next(), free.next()) {
                (None, _) => return true,
                (Some(&w), None) => forced = Some(w),
                _ => {}
            }
        }
        let Some(w) = forced else { return false };
        out.insert(w);
        around.extend(&adj[w]);
    }
    false
}

/// Finds a largest matching of the bipartite double cover of `adj` (Hopcroft
/// and Karp), and returns which left copies an alternating path reaches from
/// an unmatched left copy.
fn reached_from_unmatched(adj: &[BTreeSet<usize>]) -> Vec<bool> {
    const NONE: usize = usize::MAX;
    let n = adj.len();
    let neighbors: Vec<Vec<usize>> = adj.iter().map(|s| s.iter().copied().collect()).collect();
    // The right copy each left one is matched to, and the other way round.
    let mut right_of = vec![NONE; n];
    let mut left_of = vec![NONE; n];
    loop {
        // Layers of left copies by alternating distance from an unmatched one.
        let mut layer = vec![NONE; n];
        let mut queue = VecDeque::new();
        for u in 0..n {
            if right_of[u] == NONE && !neighbors[u].is_empty() {
                layer[u] = 0;
                queue.push_back(u);
            }
        }
        let mut augmentable = false;
        while let Some(u) = queue.pop_front() {
            for &r in &neighbors[u] {
                let next = left_of[r];
                if next == NONE {
                    augmentable = true;
                } else if layer[next] == NONE {
                    layer[next] = layer[u] + 1;
                    queue.push_back(next);
                }
            }
        }
        if !augmentable {
            return layer.into_iter().map(|l| l != NONE).collect();
        }

        // Augment along paths that go down one layer at a time. `tried[u]`
        // counts the edges of `u` already used, so each is walked once.
        let mut tried = vec![0; n];
        for root in 0..n {
            if right_of[root] != NONE || neighbors[root].is_empty() {
                continue;
            }
            // Left copies on the path, and the right copy each one leaves by.
            let mut path = vec![root];
            let mut exits: Vec<usize> = Vec::new();
            while let Some(&u) = path.last() {
                let Some(&r) = neighbors[u].get(tried[u]) else {
                    path.pop();
                    exits.pop();
                    continue;
                };
                tried[u] += 1;
                let next = left_of[r];
                if next == NONE {
                    exits.push(r);
                    for (&u, &r) in path.iter().zip(&exits) {
                        right_of[u] = r;
                        left_of[r] = u;
                    }
                    break;
                }
                if layer[next] == layer[u] + 1 {
                    exits.push(r);
                    path.push(next);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    fn cover_size(x: &[bool]) -> usize {
        x.iter().filter(|&&c| c).count()
    }

    fn covers(vc: &VertexCover, x: &[bool]) -> bool {
        vc.graph.edges().all(|(u, v, _)| x[u] || x[v])
    }

    fn assignments(n: usize) -> impl Iterator<Item = Vec<bool>> {
        assert!(n <= 16, "enumeration is exponential");
        (0u32..1 << n).map(move |mask| (0..n).map(|i| mask >> i & 1 == 1).collect())
    }

    /// The size of a smallest cover, by enumeration.
    fn smallest_cover(vc: &VertexCover) -> usize {
        assignments(vc.graph.len())
            .filter(|x| covers(vc, x))
            .map(|x| cover_size(&x))
            .min()
            .expect("all vertices are a cover")
    }

    fn random_graph(rng: &mut SmallRng, n: usize, p: f64) -> VertexCover {
        let mut graph = Graph::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if rng.random_bool(p) {
                    graph.add_edge(i, j);
                }
            }
        }
        VertexCover::new(graph)
    }

    /// Small graphs over the densities where the kernel is empty, partial and
    /// the whole graph.
    fn small_graphs(max_n: usize, per_setting: usize) -> Vec<VertexCover> {
        let mut rng = SmallRng::seed_from_u64(20261230);
        let mut graphs = Vec::new();
        for n in 2..=max_n {
            for p in [0.15, 0.3, 0.45, 0.6] {
                for _ in 0..per_setting {
                    graphs.push(random_graph(&mut rng, n, p));
                }
            }
        }
        graphs
    }

    #[test]
    fn the_smallest_cover_keeps_its_size() {
        let mut partial = 0;
        for vc in small_graphs(12, 25) {
            let kernel = VertexCoverKernel::new(&vc);
            assert_eq!(
                smallest_cover(kernel.kernel()) + kernel.offset(),
                smallest_cover(&vc),
                "{:?}",
                vc.graph
            );
            partial += usize::from(!kernel.is_trivial() && !kernel.kernel().graph.is_empty());
        }
        assert!(partial > 0, "some kernel must be neither empty nor whole");
    }

    /// Each rule alone, since in a full run an earlier one can hide a mistake
    /// in a later one.
    #[test]
    fn every_rule_alone_keeps_the_size() {
        let mut fired = [0; 2];
        for vc in small_graphs(10, 25) {
            let optimum = smallest_cover(&vc);
            let left = |reducer: &Reducer| {
                let edges = reducer.adj.iter().enumerate();
                let edges = edges.flat_map(|(u, s)| s.range(u + 1..).map(move |&v| (u, v, 1.0)));
                smallest_cover(&VertexCover::new(Graph::from_edges(edges)))
            };
            for v in 0..vc.graph.len() {
                let mut reducer = Reducer::new(&vc.graph);
                if is_unconfined(&reducer.adj, v) && !reducer.adj[v].is_empty() {
                    reducer.take(v);
                    fired[0] += 1;
                    assert_eq!(left(&reducer) + 1, optimum, "vertex {v} of {:?}", vc.graph);
                }
            }
            let mut reducer = Reducer::new(&vc.graph);
            reducer.reduce_by_relaxation();
            fired[1] += reducer.offset;
            assert_eq!(left(&reducer) + reducer.offset, optimum, "{:?}", vc.graph);
        }
        assert!(
            fired.iter().all(|&f| f > 0),
            "both rules must fire: {fired:?}"
        );
    }

    #[test]
    fn lifting_shifts_the_size_and_keeps_coverage_for_every_assignment() {
        for vc in small_graphs(11, 25) {
            let kernel = VertexCoverKernel::new(&vc);
            for y in assignments(kernel.kernel().graph.len()) {
                let x = kernel.lift(&y);
                assert_eq!(x.len(), vc.graph.len());
                assert_eq!(cover_size(&x), cover_size(&y) + kernel.offset());
                assert_eq!(covers(&vc, &x), covers(kernel.kernel(), &y));
            }
        }
    }

    #[test]
    fn a_cover_projects_to_a_cover() {
        for vc in small_graphs(9, 25) {
            let kernel = VertexCoverKernel::new(&vc);
            for x in assignments(vc.graph.len()).filter(|x| covers(&vc, x)) {
                assert!(covers(kernel.kernel(), &kernel.project(&x)));
            }
        }
    }

    #[test]
    fn reducing_a_kernel_again_finds_nothing() {
        let mut rng = SmallRng::seed_from_u64(99);
        for n in [20usize, 60, 200] {
            for degree in [3.0, 4.0, 6.0] {
                for _ in 0..5 {
                    let vc = random_graph(&mut rng, n, degree / n as f64);
                    let kernel = VertexCoverKernel::new(&vc);
                    assert!(VertexCoverKernel::new(kernel.kernel()).is_trivial());
                }
            }
        }
    }

    /// `K_{3,4}`, where the only optimum of the relaxation is the smaller side.
    #[test]
    fn the_relaxation_takes_the_smaller_side_of_a_bipartite_graph() {
        let edges = (0..3).flat_map(|u| (3..7).map(move |v| (u, v, 1.0)));
        let mut reducer = Reducer::new(&Graph::from_edges(edges));
        reducer.reduce_by_relaxation();
        assert_eq!(reducer.offset, 3);
        assert!(reducer.adj.iter().all(BTreeSet::is_empty));
    }

    #[test]
    fn a_four_regular_torus_is_untouched() {
        let l = 5usize;
        let edges = (0..l * l).flat_map(|v| {
            let (r, c) = (v / l, v % l);
            [(v, r * l + (c + 1) % l, 1.0), (v, (r + 1) % l * l + c, 1.0)]
        });
        let vc = VertexCover::new(Graph::from_edges(edges));
        let kernel = VertexCoverKernel::new(&vc);
        assert!(kernel.is_trivial());
        assert_eq!(kernel.offset(), 0);
        assert_eq!(kernel.kernel().graph.num_edges(), vc.graph.num_edges());
    }
}
