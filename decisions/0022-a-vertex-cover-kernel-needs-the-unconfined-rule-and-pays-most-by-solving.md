# A vertex cover kernel needs the unconfined rule, and pays most where it solves the instance

- Status: adopted
- Area: vertex_cover
- Date: 2026-12-30
- Code: src/problem/vertex_cover/kernel.rs

## Decision

`VertexCoverKernel` runs the degree rules up to two, the unconfined rule and the
linear relaxation, and repeats them until a whole pass removes nothing. It is
crossed to as record 0005 describes, with no wrapper heuristic.

Each of the three groups removes something the others do not. The degree rules
alone solve a sparse random graph such as G70. The unconfined rule is the only one that
starts on the G-set's planar unions and on clustered graphs. The relaxation adds
nothing on those, and is kept for bipartite graphs, where it can solve what the
other two leave.

The whole pass matters. Queueing only the vertices near a removed one misses some
the unconfined rule could take, since it looks further than that.

A partly reduced instance gains little over a search that already suits the
problem. A reduction is therefore judged against simulated annealing here, not
against tabu search with a fixed tenure, which stalls and makes any reduction
look large.

## Do not retry

Do not drop the unconfined rule for speed. Reducing took at most 53 ms on the
instances below.

Do not claim that the penalized objective shifts by the offset. The penalty
follows the size of the instance, and only the cover size shifts.

## Appendix

Kernel size by rules, each column adding to the one before. The first three
come from a prototype that queued only vertices within two steps of a removed
one, the last is the library.

| graph | n | degree | + unconfined | + relaxation | whole passes |
|---|---|---|---|---|---|
| G70 | 8646 | 0 | 0 | 0 | 0 |
| G55 | 4969 | 3640 | 3640 | 3640 | 3640 |
| G17 | 800 | 800 | 630 | 630 | 0 |
| Clustered preferential attachment, d 6 | 10000 | 10000 | 0 | 0 | 0 |
| Random bipartite, 4000 + 4000, d 4 | 7839 | 3739 | 3739 | 0 | 0 |

Of the 71 G-set instances, G17, G21 and G70 are solved, 26 more shrink, by 0.2%
to 27%, and the toroidal and dense ones do not.

Cover size after 15 s, 4 seeds in parallel on 4 cores, mean and range. Simulated
annealing over flips starts at temperature 1 and cools by about e^-7 over the
run. Tabu search has a tenure of 10 to 30. The time to reduce is not counted.

| graph | annealing, original | annealing, kernel | tabu, original | tabu, kernel |
|---|---|---|---|---|
| G70 | 3941.0 (3938 to 3945) | 3923, solved | 4395.2 | 3923, solved |
| G17 | 515.5 (515 to 516) | 514, solved | 562.5 | 514, solved |
| G55 | 2835.5 (2832 to 2839) | 2829.0 (2824 to 2835) | 3116.2 | 3035.8 |
| G60 | 3964.2 (3960 to 3968) | 3948.5 (3947 to 3951) | 4376.0 | 4237.8 |
| G63 | 4534.5 (4530 to 4540) | 4531.2 (4528 to 4534) | 4970.8 | 4947.2 |

Besides the enumeration in the tests, the optimum was checked with an exact
solver on 440 graphs of up to 60 vertices, random ones and pieces of the
G-set.
