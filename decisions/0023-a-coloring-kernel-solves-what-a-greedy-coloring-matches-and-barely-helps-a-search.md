# A graph coloring kernel solves what a greedy coloring matches, and barely helps a search

- Status: adopted
- Area: graph_coloring
- Date: 2026-12-30
- Code: src/problem/graph_coloring/kernel.rs

## Decision

`GraphColoringKernel` takes a lower bound from a greedy clique, or three from an
odd cycle, and removes vertices of lower degree, dominated vertices, and
components that DSATUR colors within the bound. It is crossed to as record 0005
describes, with no wrapper heuristic.

The component rule is what solves instances. The degree and domination rules
remove nothing from a torus, and the component rule solves every torus of the
G-set. The odd cycle bound matters as much, since without it a torus of odd
length and G70 keep a bound of two and are not solved.

On a partly reduced instance the kernel is not a way to better colorings. The
searches the library has end far above DSATUR, with or without the kernel,
because the colors used only change when a class empties. What that problem needs
is a better start or another formulation, not a smaller instance.

## Do not retry

Do not replace the greedy clique by an exact one for the graphs below. It was
already a largest clique on all 77.

Do not claim that a coloring with conflicts keeps their number when lifted. A
dominated vertex copies the conflicts of the one it follows.

## Appendix

Of the 71 G-set instances, 18 are solved (the 17 toroidal ones and G70), 28
shrink (G55, G56, G60 and G61 by 15% to 16%, the planar unions by 0.4% to 3.1%),
and the 25 random ones of average degree 20 or more do not. Reducing took at
most 24 ms.

Colors used after 15 s, 4 seeds in parallel on 4 cores, range. Recolor moves,
tabu tenure 10 to 30, annealing at a constant temperature of 0.3. DSATUR is one
greedy pass over the original graph, from a prototype outside the library.

| graph | bound | DSATUR | annealing, original | annealing, kernel | tabu, original | tabu, kernel |
|---|---|---|---|---|---|---|
| G11 | 2 | 2 | 5 | 2, solved | 5 | 2, solved |
| G13 | 3 | 3 | 5 | 3, solved | 5 | 3, solved |
| G70 | 3 | 3 | 10 | 3, solved | 10 | 3, solved |
| G14 | 6 | 7 | 116 to 118 | 115 to 116 | 126 to 130 | 126 to 129 |
| G55 | 3 | 4 | 16 | 16 | 16 | 16 |
| G63 | 6 | 7 | 587 to 588 | 579 to 580 | 590 | 582 |

Colder annealing is better on G14 and still far off, 56 to 59 colors at a
temperature of 0.03 after 5 s.
