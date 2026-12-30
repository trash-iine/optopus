//! Exact data reduction (kernelization) for [`GraphColoring`].
//!
//! A clique of `b` vertices shows that every proper coloring uses at least `b`
//! colors, and a cycle of odd length that it uses at least three. A vertex that can be colored with one of those `b` whatever the
//! others look like is then no part of the difficulty, and is removed.
//!
//! # Rules
//!
//! With `b` the size of a clique found greedily, or three when that is two and
//! the graph has an odd cycle,
//!
//! - Low degree, a vertex with fewer than `b` neighbors is removed. One of
//!   `b` colors is always free for it.
//! - Dominated, a vertex whose neighbors are all neighbors of another vertex
//!   is removed. It takes the other one's color.
//! - Colored component, a connected component that a greedy coloring colors
//!   with `b` colors is removed, and keeps that coloring. This covers every
//!   bipartite component.
//!
//! # References
//!
//! - Brélaz, D. "New methods to color the vertices of a graph."
//!   *Communications of the ACM* 22(4), pp. 251-256, 1979. (The greedy
//!   coloring, DSATUR.)
//!
//! # Example
//!
//! ```
//! use optopus::prelude::*;
//! use optopus::problem::GraphColoringKernel;
//!
//! // A cycle of four vertices is bipartite, so the reduction solves it.
//! let edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)];
//! let gc = GraphColoring::new(Graph::from_edges(edges));
//! let kernel = GraphColoringKernel::new(&gc);
//! assert!(kernel.kernel().graph().is_empty());
//! assert_eq!(kernel.lower_bound(), 2);
//! assert_eq!(kernel.lift(&[]), vec![0, 1, 0, 1]);
//! ```

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use super::problem::{GraphColoring, GraphColoringSolution};
use crate::building_blocks::instance::Graph;
use crate::trait_defs::ProblemReduction;

/// One applied reduction, replayed in reverse to color what it removed.
#[derive(Debug, Clone, PartialEq)]
enum Reduction {
    /// `v` had these neighbors left, fewer than the lower bound. It takes the
    /// lowest color none of them has.
    LowDegree { v: usize, neighbors: Vec<usize> },
    /// `v` takes the color of `by`, which had all of its neighbors.
    Dominated { v: usize, by: usize },
    /// The vertices of a component, each with its color.
    Colored(Vec<(usize, usize)>),
}

/// An exactly reduced [`GraphColoring`] instance plus the trace needed to lift
/// a kernel coloring back to the original vertex set.
///
/// For every proper coloring `y` of the kernel, `lift(y)` is a proper coloring
/// of the original and uses
///
/// ```text
/// max(colors_used(y), lower_bound)
/// ```
///
/// colors, so a best coloring of the kernel lifts to a best one of the
/// original. A coloring with conflicts lifts to one with conflicts, though not
/// always the same number of them.
pub struct GraphColoringKernel {
    kernel: GraphColoring,
    lower_bound: usize,
    /// The original vertex each kernel vertex is, ascending.
    vertex_of: Vec<usize>,
    /// Applied reductions in application order.
    trace: Vec<Reduction>,
    /// Number of vertices of the original instance.
    original_len: usize,
}

impl GraphColoringKernel {
    /// Reduces `problem` until no rule applies.
    pub fn new(problem: &GraphColoring) -> Self {
        let mut reducer = Reducer::new(problem.graph());
        reducer.run();
        let Reducer {
            adj,
            removed,
            trace,
            lower_bound,
        } = reducer;

        // Only vertices with an edge survive, so the kernel graph has exactly
        // one vertex per entry of `vertex_of`.
        let vertex_of: Vec<usize> = (0..adj.len()).filter(|&v| !removed[v]).collect();
        let mut kernel_of = vec![usize::MAX; adj.len()];
        for (k, &v) in vertex_of.iter().enumerate() {
            kernel_of[v] = k;
        }
        let mut graph = Graph::new();
        for &u in &vertex_of {
            for &v in adj[u].range(u + 1..) {
                graph.add_edge(kernel_of[u], kernel_of[v]);
            }
        }

        Self {
            kernel: GraphColoring::new(graph),
            lower_bound,
            vertex_of,
            trace,
            original_len: adj.len(),
        }
    }

    /// The reduced instance.
    pub fn kernel(&self) -> &GraphColoring {
        &self.kernel
    }

    /// A number of colors that every proper coloring of the original needs,
    /// from a clique or an odd cycle in it. A kernel coloring with this many colors or
    /// fewer lifts to an optimal one.
    pub fn lower_bound(&self) -> usize {
        self.lower_bound
    }

    /// Whether no rule applied, i.e. the kernel is the input. A caller can
    /// then skip the crossing.
    pub fn is_trivial(&self) -> bool {
        self.trace.is_empty()
    }

    /// Maps a kernel coloring back to the original vertex set. The colors of
    /// the result are renumbered from 0.
    ///
    /// # Panics
    ///
    /// Panics if `kernel_colors` is shorter than the kernel's vertex count.
    pub fn lift(&self, kernel_colors: &[usize]) -> Vec<usize> {
        // Renumbering lets the removed vertices, whose colors lie below the
        // lower bound, share the kernel's colors.
        let mut number_of = vec![usize::MAX; self.kernel.k()];
        let mut used = 0;
        let mut colors = vec![0; self.original_len];
        for (k, &v) in self.vertex_of.iter().enumerate() {
            let number = &mut number_of[kernel_colors[k]];
            if *number == usize::MAX {
                *number = used;
                used += 1;
            }
            colors[v] = *number;
        }
        for reduction in self.trace.iter().rev() {
            match reduction {
                Reduction::LowDegree { v, neighbors } => {
                    colors[*v] = lowest_free(neighbors.iter().map(|&u| colors[u]), neighbors.len());
                }
                Reduction::Dominated { v, by } => colors[*v] = colors[*by],
                Reduction::Colored(component) => {
                    for &(v, c) in component {
                        colors[v] = c;
                    }
                }
            }
        }
        colors
    }

    /// Restricts a full coloring to the kernel, for warm starts. The result
    /// has no more conflicts and no more colors.
    ///
    /// The kernel's palette can be the smaller one. The largest color classes
    /// keep a color each, and a vertex of any other class takes a free one.
    ///
    /// # Panics
    ///
    /// Panics if `full_colors` is shorter than the original instance.
    pub fn project(&self, full_colors: &[usize]) -> Vec<usize> {
        let k = self.kernel.k();
        let of = |v: &usize| full_colors[*v];
        let mut class_size = vec![0usize; self.vertex_of.iter().map(of).max().map_or(0, |c| c + 1)];
        for v in &self.vertex_of {
            class_size[of(v)] += 1;
        }
        let mut classes: Vec<usize> = (0..class_size.len()).collect();
        classes.sort_by_key(|&c| Reverse(class_size[c]));
        let mut number_of = vec![0; classes.len()];
        for (number, &c) in classes.iter().enumerate() {
            number_of[c] = number;
        }

        let mut colors: Vec<usize> = self.vertex_of.iter().map(|v| number_of[of(v)]).collect();
        let graph = self.kernel.graph();
        for v in 0..colors.len() {
            if colors[v] >= k {
                let around = graph.iter_on_adjacency(v).map(|&(u, _)| colors[u]);
                colors[v] = lowest_free(around, graph.degree(v));
            }
        }
        colors
    }
}

/// Source and target are both `GraphColoring`. A lifted solution is evaluated
/// on the original instance, so its objective carries that instance's penalty.
impl ProblemReduction for GraphColoringKernel {
    type Source = GraphColoring;
    type Target = GraphColoring;

    fn target(&self) -> &GraphColoring {
        self.kernel()
    }

    fn project(&self, sol: &GraphColoringSolution) -> GraphColoringSolution {
        self.kernel
            .solution_from_colors(GraphColoringKernel::project(self, &sol.colors))
            .expect("a projected color lies in the kernel's palette")
    }

    fn lift(
        &self,
        source: &GraphColoring,
        _base: &GraphColoringSolution,
        sol: &GraphColoringSolution,
    ) -> GraphColoringSolution {
        source
            .solution_from_colors(GraphColoringKernel::lift(self, &sol.colors))
            .expect("a lifted color lies in the original palette")
    }
}

/// The lowest color not among `around`, which holds `len` colors. It is at
/// most `len`.
fn lowest_free(around: impl Iterator<Item = usize>, len: usize) -> usize {
    let mut taken = vec![false; len + 1];
    for c in around {
        if let Some(t) = taken.get_mut(c) {
            *t = true;
        }
    }
    taken
        .iter()
        .position(|t| !t)
        .expect("one more color than there are neighbors")
}

/// The graph while it is being reduced.
struct Reducer {
    /// Neighbors of every vertex. A removed vertex has none.
    adj: Vec<BTreeSet<usize>>,
    removed: Vec<bool>,
    trace: Vec<Reduction>,
    lower_bound: usize,
}

impl Reducer {
    fn new(graph: &Graph) -> Self {
        let mut adj = vec![BTreeSet::new(); graph.len()];
        for (u, v, _) in graph.edges() {
            adj[u].insert(v);
            adj[v].insert(u);
        }
        let mut reducer = Self {
            lower_bound: greedy_clique(&adj),
            removed: vec![false; adj.len()],
            adj,
            trace: Vec::new(),
        };
        // The greedy coloring needs a third color exactly when there is an odd
        // cycle, which needs one too.
        if reducer.lower_bound == 2
            && reducer
                .components()
                .iter()
                .any(|component| greedy_coloring(&reducer.adj, component, 2).is_none())
        {
            reducer.lower_bound = 3;
        }
        reducer
    }

    /// Applies the rules until none does.
    fn run(&mut self) {
        loop {
            let applied = self.trace.len();
            self.reduce_low_degree();
            self.reduce_dominated();
            if self.trace.len() == applied {
                self.reduce_colored_components();
                // A component leaves the others as they were, so nothing new
                // can apply.
                return;
            }
        }
    }

    /// Removes every vertex with fewer neighbors than the lower bound, and the
    /// ones that drop below it by that.
    fn reduce_low_degree(&mut self) {
        let mut stack: Vec<usize> = (0..self.adj.len()).collect();
        while let Some(v) = stack.pop() {
            if self.removed[v] || self.adj[v].len() >= self.lower_bound {
                continue;
            }
            let neighbors = self.remove(v);
            stack.extend(&neighbors);
            self.trace.push(Reduction::LowDegree { v, neighbors });
        }
    }

    /// Removes every vertex whose neighbors another vertex has as well.
    fn reduce_dominated(&mut self) {
        for v in 0..self.adj.len() {
            // Such a vertex is next to each neighbor of `v`, so looking around
            // the one with the fewest neighbors finds it.
            let Some(&a) = self.adj[v].iter().min_by_key(|&&u| self.adj[u].len()) else {
                continue;
            };
            let neighbors = &self.adj[v];
            let by = self.adj[a].iter().copied().find(|&u| {
                u != v && self.adj[u].len() >= neighbors.len() && neighbors.is_subset(&self.adj[u])
            });
            if let Some(by) = by {
                self.remove(v);
                self.trace.push(Reduction::Dominated { v, by });
            }
        }
    }

    /// Removes every component that the greedy coloring colors within the
    /// lower bound.
    fn reduce_colored_components(&mut self) {
        for component in self.components() {
            if let Some(colored) = greedy_coloring(&self.adj, &component, self.lower_bound) {
                for &v in &component {
                    self.remove(v);
                }
                self.trace.push(Reduction::Colored(colored));
            }
        }
    }

    /// The connected components of what is left.
    fn components(&self) -> Vec<Vec<usize>> {
        let mut seen = self.removed.clone();
        let mut components = Vec::new();
        for root in 0..self.adj.len() {
            if seen[root] {
                continue;
            }
            seen[root] = true;
            let mut component = vec![root];
            let mut next = 0;
            while let Some(&v) = component.get(next) {
                next += 1;
                for &u in &self.adj[v] {
                    if !seen[u] {
                        seen[u] = true;
                        component.push(u);
                    }
                }
            }
            components.push(component);
        }
        components
    }

    /// Removes `v` and returns the neighbors it had.
    fn remove(&mut self, v: usize) -> Vec<usize> {
        self.removed[v] = true;
        let neighbors: Vec<usize> = std::mem::take(&mut self.adj[v]).into_iter().collect();
        for &u in &neighbors {
            self.adj[u].remove(&v);
        }
        neighbors
    }
}

/// The size of a clique, found greedily.
///
/// Vertices leave in an order where each has the fewest neighbors among those
/// still there. A clique lies within its first vertex and the neighbors that
/// leave later, so one is grown there from every vertex.
fn greedy_clique(adj: &[BTreeSet<usize>]) -> usize {
    let n = adj.len();
    let mut degree: Vec<usize> = adj.iter().map(BTreeSet::len).collect();
    let mut heap: BinaryHeap<_> = (0..n).map(|v| Reverse((degree[v], v))).collect();
    let mut left = vec![false; n];
    let mut best = 0;
    while let Some(Reverse((d, v))) = heap.pop() {
        if left[v] || d != degree[v] {
            continue;
        }
        left[v] = true;
        let mut candidates: Vec<usize> = adj[v].iter().copied().filter(|&u| !left[u]).collect();
        for &u in &candidates {
            degree[u] -= 1;
            heap.push(Reverse((degree[u], u)));
        }
        let mut size = 1;
        while size + candidates.len() > best {
            // The candidate that keeps the most of the others.
            let kept = |u: &usize| candidates.iter().filter(|&w| adj[*u].contains(w)).count();
            let Some(u) = candidates.iter().copied().max_by_key(kept) else {
                best = size;
                break;
            };
            size += 1;
            candidates.retain(|w| adj[u].contains(w));
        }
    }
    best
}

/// Colors `component` greedily with at most `limit` colors, always the
/// vertex that sees the most colors next (DSATUR, Brélaz), or returns `None`
/// when that needs more.
fn greedy_coloring(
    adj: &[BTreeSet<usize>],
    component: &[usize],
    limit: usize,
) -> Option<Vec<(usize, usize)>> {
    // The colors each uncolored vertex sees. A colored one has no entry left.
    let mut sees: BTreeMap<usize, BTreeSet<usize>> =
        component.iter().map(|&v| (v, BTreeSet::new())).collect();
    let mut heap: BinaryHeap<(usize, usize, usize)> =
        component.iter().map(|&v| (0, adj[v].len(), v)).collect();
    let mut colored = Vec::with_capacity(component.len());
    while let Some((saturation, _, v)) = heap.pop() {
        if sees.get(&v).is_none_or(|s| s.len() != saturation) {
            continue;
        }
        let seen = sees.remove(&v).expect("checked above");
        let color = (0..limit).find(|c| !seen.contains(c))?;
        colored.push((v, color));
        for u in &adj[v] {
            if let Some(s) = sees.get_mut(u)
                && s.insert(color)
            {
                heap.push((s.len(), adj[*u].len(), *u));
            }
        }
    }
    Some(colored)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    fn colors_used(colors: &[usize]) -> usize {
        colors.iter().collect::<BTreeSet<_>>().len()
    }

    fn is_proper(gc: &GraphColoring, colors: &[usize]) -> bool {
        gc.graph().edges().all(|(u, v, _)| colors[u] != colors[v])
    }

    /// Every assignment of `n` vertices to colors `0..k`.
    fn assignments(n: usize, k: usize) -> impl Iterator<Item = Vec<usize>> {
        let total = k.pow(n as u32);
        assert!(total <= 1 << 20, "enumeration is exponential");
        (0..total).map(move |code| (0..n).map(|i| code / k.pow(i as u32) % k).collect())
    }

    /// The chromatic number, by enumerating the partitions into color classes.
    fn chromatic_number(gc: &GraphColoring) -> usize {
        fn extend(gc: &GraphColoring, colors: &mut Vec<usize>, used: usize, best: &mut usize) {
            let v = colors.len();
            if v == gc.graph().len() {
                *best = used.min(*best);
                return;
            }
            for c in 0..=used {
                if (0..v).all(|u| colors[u] != c || !gc.graph().has_edge(u, v)) {
                    colors.push(c);
                    extend(gc, colors, used.max(c + 1), best);
                    colors.pop();
                }
            }
        }
        let mut best = usize::MAX;
        extend(gc, &mut Vec::new(), 0, &mut best);
        best
    }

    fn random_graph(rng: &mut SmallRng, n: usize, p: f64) -> GraphColoring {
        let mut graph = Graph::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if rng.random_bool(p) {
                    graph.add_edge(i, j);
                }
            }
        }
        GraphColoring::new(graph)
    }

    /// Small graphs over the densities where the kernel is empty, partial and
    /// the whole graph.
    fn small_graphs(
        sizes: std::ops::RangeInclusive<usize>,
        per_setting: usize,
    ) -> Vec<GraphColoring> {
        let mut rng = SmallRng::seed_from_u64(20261230);
        let mut graphs = Vec::new();
        for n in sizes {
            for p in [0.2, 0.35, 0.5, 0.65] {
                for _ in 0..per_setting {
                    graphs.push(random_graph(&mut rng, n, p));
                }
            }
        }
        graphs
    }

    /// A cycle of five vertices around a hub, vertex 5. It needs four colors
    /// and its largest clique is a triangle.
    fn wheel() -> Vec<(usize, usize, f32)> {
        (0..5)
            .flat_map(|i| [(i, (i + 1) % 5, 1.0), (i, 5, 1.0)])
            .collect()
    }

    #[test]
    fn the_chromatic_number_is_kept() {
        let (mut empty, mut partial) = (0, 0);
        for gc in small_graphs(2..=9, 60) {
            let kernel = GraphColoringKernel::new(&gc);
            assert_eq!(
                chromatic_number(kernel.kernel()).max(kernel.lower_bound()),
                chromatic_number(&gc),
                "{:?}",
                gc.graph()
            );
            let left = kernel.kernel().graph().len();
            empty += usize::from(left == 0);
            partial += usize::from(left > 0 && !kernel.is_trivial());
        }
        assert!(empty > 0 && partial > 0, "{empty} empty, {partial} partial");
    }

    /// Each rule alone, since in a full run an earlier one can hide a mistake
    /// in a later one.
    #[test]
    fn every_rule_alone_keeps_the_chromatic_number() {
        let rules = [
            Reducer::reduce_low_degree,
            Reducer::reduce_dominated,
            Reducer::reduce_colored_components,
        ];
        let mut fired = [0; 3];
        for gc in small_graphs(2..=8, 40) {
            let optimum = chromatic_number(&gc);
            for (rule, fired) in rules.iter().zip(&mut fired) {
                let mut reducer = Reducer::new(gc.graph());
                rule(&mut reducer);
                *fired += reducer.trace.len();
                let edges = reducer.adj.iter().enumerate();
                let edges = edges.flat_map(|(u, s)| s.range(u + 1..).map(move |&v| (u, v, 1.0)));
                let left = GraphColoring::new(Graph::from_edges(edges));
                let left = if left.graph().is_empty() {
                    0
                } else {
                    chromatic_number(&left)
                };
                assert_eq!(left.max(reducer.lower_bound), optimum, "{:?}", gc.graph());
            }
        }
        assert!(fired.iter().all(|&f| f > 0), "all must fire: {fired:?}");
    }

    /// The guarantee holds for every coloring of the kernel, not only the best
    /// ones, and the lifted colors fit the original palette.
    #[test]
    fn lifting_keeps_the_colors_used_and_properness_for_every_coloring() {
        let mut lifted = 0;
        for gc in small_graphs(6..=8, 60) {
            let kernel = GraphColoringKernel::new(&gc);
            let (n, k) = (kernel.kernel().graph().len(), kernel.kernel().k());
            if n > 6 {
                continue;
            }
            for y in assignments(n, k) {
                let x = kernel.lift(&y);
                assert!(gc.solution_from_colors(x.clone()).is_ok());
                let proper = is_proper(kernel.kernel(), &y);
                assert_eq!(is_proper(&gc, &x), proper);
                if proper {
                    assert_eq!(colors_used(&x), colors_used(&y).max(kernel.lower_bound()));
                    lifted += usize::from(n > 0 && !kernel.is_trivial());
                }
            }
        }
        assert!(lifted > 0, "some partial kernel must be lifted");
    }

    /// A palette larger than the kernel's is squeezed into it without a new
    /// conflict or color.
    #[test]
    fn projecting_adds_no_conflict_and_no_color() {
        let mut rng = SmallRng::seed_from_u64(5);
        let mut squeezed = 0;
        for gc in small_graphs(6..=9, 60) {
            let kernel = GraphColoringKernel::new(&gc);
            for _ in 0..50 {
                let x: Vec<usize> = (0..gc.graph().len())
                    .map(|_| rng.random_range(0..gc.k()))
                    .collect();
                let y = kernel.project(&x);
                let kept: Vec<usize> = kernel.vertex_of.iter().map(|&v| x[v]).collect();
                let before = kernel.kernel().graph().edges();
                let before = before.filter(|&(u, v, _)| kept[u] == kept[v]).count();
                let after = kernel.kernel().solution_from_colors(y.clone()).unwrap();
                assert!(after.conflicts <= before);
                assert!(after.colors_used <= colors_used(&kept));
                squeezed += usize::from(colors_used(&kept) > kernel.kernel().k());
            }
        }
        assert!(
            squeezed > 0,
            "some coloring must exceed the kernel's palette"
        );
    }

    /// The bound found on a kernel can be lower than the original's, so the
    /// check keeps the bound and asks only whether a rule still applies.
    #[test]
    fn no_rule_applies_to_a_kernel() {
        let mut rng = SmallRng::seed_from_u64(99);
        for n in [20usize, 60, 200] {
            for degree in [3.0, 5.0, 8.0] {
                for _ in 0..5 {
                    let gc = random_graph(&mut rng, n, degree / n as f64);
                    let kernel = GraphColoringKernel::new(&gc);
                    let mut again = Reducer::new(kernel.kernel().graph());
                    again.lower_bound = kernel.lower_bound();
                    again.run();
                    assert!(again.trace.is_empty());
                }
            }
        }
    }

    /// An even torus has degree four and no dominated vertex, and the greedy
    /// coloring finds its two colors.
    #[test]
    fn an_even_torus_is_solved() {
        let l = 6usize;
        let edges = (0..l * l).flat_map(|v| {
            let (r, c) = (v / l, v % l);
            [(v, r * l + (c + 1) % l, 1.0), (v, (r + 1) % l * l + c, 1.0)]
        });
        let gc = GraphColoring::new(Graph::from_edges(edges));
        let kernel = GraphColoringKernel::new(&gc);
        assert!(kernel.kernel().graph().is_empty());
        let sol = gc.solution_from_colors(kernel.lift(&[])).unwrap();
        assert_eq!((sol.conflicts, sol.colors_used), (0, 2));
    }

    /// Three colors are proven by the odd cycle, though there is no triangle.
    #[test]
    fn an_odd_cycle_is_solved() {
        let edges = (0..5).map(|i| (i, (i + 1) % 5, 1.0));
        let gc = GraphColoring::new(Graph::from_edges(edges));
        let kernel = GraphColoringKernel::new(&gc);
        assert!(kernel.kernel().graph().is_empty());
        assert_eq!(kernel.lower_bound(), 3);
        assert_eq!(colors_used(&kernel.lift(&[])), 3);
    }

    #[test]
    fn a_wheel_is_untouched() {
        let gc = GraphColoring::new(Graph::from_edges(wheel()));
        let kernel = GraphColoringKernel::new(&gc);
        assert!(kernel.is_trivial());
        assert_eq!(kernel.lower_bound(), 3);
        assert_eq!(kernel.kernel().graph().num_edges(), 10);
    }

    /// A larger clique elsewhere in the graph removes what it makes easy.
    #[test]
    fn a_clique_removes_what_it_makes_easy() {
        let clique = (6..10).flat_map(|u| (u + 1..10).map(move |v| (u, v, 1.0)));
        let gc = GraphColoring::new(Graph::from_edges(wheel().into_iter().chain(clique)));
        let kernel = GraphColoringKernel::new(&gc);
        assert!(kernel.kernel().graph().is_empty());
        assert_eq!(colors_used(&kernel.lift(&[])), 4);
    }
}
