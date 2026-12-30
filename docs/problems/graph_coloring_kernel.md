# GraphColoringKernel

**API:** [`GraphColoringKernel`](../api/optopus/problem/graph_coloring/struct.GraphColoringKernel.html)

Exact data reduction (kernelization) for [Graph Coloring](graph_coloring.md).

`GraphColoringKernel::new` finds a number of colors that every proper coloring
needs, and removes the vertices that can always be colored within it. What is
left is a smaller instance, that lower bound, and a trace that colors every
removed vertex.

## Example

`GraphColoringKernel` implements [`ProblemReduction`](../traits.md#problemreduction),
so a heuristic reaches the kernel through the two `SearchState` methods that
own the crossing.

```rust
use optopus::prelude::*;
use optopus::problem::GraphColoringKernel;

let gc = GraphColoring::load_file("data/instances/max_cut/G55")?;
let kernel = GraphColoringKernel::new(&gc);    // run the rules once, not per cycle
let mut state = SearchState::new_with_seed(&gc, 42);

let mut sub = state.open_reduction(&kernel);   // project the warm start
inner.run(&mut sub)?;
state.close_reduction(&kernel, &sub);          // merge counters, install the lifted coloring

println!("colors used = {}", state.best_solution.colors_used);
```

When the kernel is empty the reduction has already solved the instance, and
`kernel.lift(&[])` is a proper coloring with `kernel.lower_bound()` colors.

## The rules

The lower bound `b` is the size of a clique, found greedily. When that is two
and the graph has an odd cycle, `b` is three.

| Rule | Precondition | Color of what is removed |
|---|---|---|
| Low degree | `deg(v) < b` | the lowest color no neighbor of `v` has |
| Dominated | every neighbor of `v` is a neighbor of some other vertex `u` | the color of `u` |
| Colored component | a greedy coloring of the component uses at most `b` colors | that coloring |

Low degree. The neighbors of `v` take fewer than `b` colors, so one of `b` is
free for it. Removing `v` lowers the degree of its neighbors, which can bring
them below `b` as well.

Dominated. `u` and `v` are not adjacent, and a color that suits `u` suits `v`.

Colored component. The greedy coloring is DSATUR, which always colors the
vertex that sees the most colors next. It colors every bipartite component with
two colors, so those are always removed.

The first two rules repeat until neither applies, and the third follows.

## What the kernel keeps

For every proper coloring `y` of the kernel, `lift(y)` is proper and

```text
colors_used(lift(y)) == max(colors_used(y), lower_bound)
```

so a search can be stopped at any point and lifted. A kernel coloring with
`lower_bound` colors or fewer lifts to an optimal one, and there is no reason
to search further.

A coloring with conflicts lifts to one with conflicts, though not always the
same number of them. The penalized `objective` differs between the two
instances, because the penalty of a conflict is `n + 1` for the `n` of its own
instance. `lift` evaluates the solution on the original instance.

The palette of the kernel follows its own largest degree and can be smaller. A
projected coloring is squeezed into it without a new conflict or color. The
colors of a lifted coloring are renumbered from 0.

## What reduces and what does not

| instance | n | lower bound | kernel n | removed |
|---|---|---|---|---|
| G11, G57, G81 (even torus) | 800 to 20000 | 2 | 0 | 100% |
| G13, G33, G50 (odd torus) | 800 to 3000 | 3 | 0 | 100% |
| G70 | 10000 | 3 | 0 | 100% |
| `ba_n10000_m002` | 10000 | 3 | 0 | 100% |
| `er_n20000_d003_pm10` | 20000 | 3 | 0 | 100% |
| `er_n10000_d004` | 10000 | 3 | 6642 | 34% |
| G55 / G60 | 5000 / 7000 | 3 | 4239 / 5888 | 15% / 16% |
| G14 / G63 | 800 / 7000 | 6 | 784 / 6880 | 2% |
| G1, G22 | 800 / 2000 | 4 / 3 | unchanged | 0% |

`n` counts isolated vertices too. The reduction pays where it solves the
instance. Where it only shrinks it, a search on the kernel ends about where it
would have without it.

## References

- Brélaz, D. "New methods to color the vertices of a graph." *Communications of
  the ACM* 22(4), pp. 251-256, 1979. (DSATUR.)
