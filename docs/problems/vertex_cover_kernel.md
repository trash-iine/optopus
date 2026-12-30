# VertexCoverKernel

**API:** [`VertexCoverKernel`](../api/optopus/problem/vertex_cover/struct.VertexCoverKernel.html)

Exact data reduction (kernelization) for [Vertex Cover](vertex_cover.md).

`VertexCoverKernel::new` shrinks an instance by rules that keep a smallest
cover, leaving a smaller instance, a constant offset, and a trace that places
every removed vertex in or out of the cover.

## Example

`VertexCoverKernel` implements [`ProblemReduction`](../traits.md#problemreduction),
so a heuristic reaches the kernel through the two `SearchState` methods that
own the crossing.

```rust
use optopus::prelude::*;
use optopus::problem::VertexCoverKernel;

let vc = VertexCover::load_file("data/instances/max_cut/G55")?;
let kernel = VertexCoverKernel::new(&vc);      // run the rules once, not per cycle
let mut state = SearchState::new_with_seed(&vc, 42);

let mut sub = state.open_reduction(&kernel);   // project the warm start
inner.run(&mut sub)?;
state.close_reduction(&kernel, &sub);          // merge counters, install the lifted cover

println!("cover size = {}", state.best_solution.cover_size);
```

When the kernel is empty the reduction has already solved the instance, and
`kernel.lift(&[])` is a smallest cover of size `kernel.offset()`.

## The rules

| Rule | Precondition | Operation | Offset |
|---|---|---|---|
| Isolated | `deg(v) = 0` | leave `v` out | `0` |
| Pendant | `deg(v) = 1`, neighbor `a` | take `a` | `1` |
| Triangle | `deg(v) = 2`, neighbors `a`, `b` adjacent | take `a` and `b` | `2` |
| Fold | `deg(v) = 2`, neighbors `a`, `b` not adjacent | replace `v`, `a`, `b` by one vertex next to all their other neighbors | `1` |
| Unconfined | see below | take `v` | `1` |
| Relaxation | `v` is at 1 in an optimum of the linear relaxation | take `v` | `1` |

Fold. A smallest cover holds either `v` alone or `a` and `b`, of the three. The
merged vertex stands for the second choice, so lifting takes `a` and `b` when
it is in the cover and `v` when it is not.

Unconfined. Suppose every smallest cover leaves `v` out. Then all neighbors of
`v` are in, and each of them must have a neighbor of its own that is left out
too, or swapping it for `v` would give a cover just as small. A neighbor with no
such candidate contradicts the assumption, so some smallest cover holds `v`. A
neighbor with a single candidate forces that one out as well, and the argument
repeats with both. The rule contains domination, where the closed neighborhood
of `v` contains that of a neighbor.

Relaxation. Letting every `x_v` range over `0 ≤ x_v ≤ 1` gives a problem whose
optimum can always be read in values 0, 1/2 and 1, and some smallest cover
agrees with it wherever it is 0 or 1 (Nemhauser and Trotter). The optimum comes
from a largest matching of a bipartite graph. An optimum at 1/2 everywhere
decides nothing.

The rules repeat until a pass over every vertex and the relaxation removes
nothing.

## What the kernel keeps

For every assignment `y` of the kernel, a cover or not,

```text
cover_size(lift(y)) == cover_size(y) + offset
lift(y) covers every edge  exactly when  y does
```

so a search can be stopped at any point and lifted. The penalized `objective`
is not shifted by a constant, because the penalty of an uncovered edge is
`n + 1` for the `n` of its own instance. `lift` evaluates the solution on the
original instance.

A cover projects to a cover, which makes a warm start usable. Lifting it back
can give a larger cover than the one it started from, since the kernel's own
choices replace that cover's on the removed vertices.

## What reduces and what does not

| instance | n | avg degree | kernel n | removed |
|---|---|---|---|---|
| G70 | 8646 | 2.3 | 0 | 100% |
| `ba_n10000_m002` | 10000 | 4.0 | 0 | 100% |
| G17 / G21 | 800 | 12 | 0 | 100% |
| `er_n20000_d003_pm10` | 19055 | 3.2 | 1827 | 90% |
| `er_n10000_d004` | 9807 | 4.1 | 4618 | 53% |
| G55 / G60 | 4969 / 6957 | 5.0 / 4.9 | 3640 / 5077 | 27% |
| G16 | 800 | 12 | 691 | 14% |
| G35 / G63 | 2000 / 7000 | 12 | 1964 / 6983 | 2% / 0.2% |
| G57 (4-regular) | 5000 | 4 | unchanged | 0% |
| G1, G22 | 800 / 2000 | 48 / 20 | unchanged | 0% |

Low degree is not the whole story here. G17 has no vertex of degree below five,
and the unconfined rule starts a cascade that solves it.

## References

- Akiba, T. and Iwata, Y. "Branch-and-Reduce Exponential/FPT Algorithms in
  Practice: A Case Study of Vertex Cover."
  [arXiv:1411.2680](https://arxiv.org/abs/1411.2680)
