# An exact reduction is crossed to by any heuristic rather than wrapped, and pays only where the instance shrinks

- Status: adopted
- Area: heuristic, max_cut
- Date: 2026-08, extended 2026-12-30
- Code: src/trait_defs/reduction.rs, src/search_state/mod.rs (`open_reduction`, `close_reduction`), src/problem/max_cut/kernel.rs

## Decision

A `ProblemReduction` is searched by crossing to it. `open_reduction` gives any
heuristic of the target a state of the reduced instance, and `close_reduction`
lifts what it found back. There is no wrapper heuristic. One existed for the
MaxCut kernel and was deleted once `ProblemReduction` existed, because it held
nothing else, and `tests/reduction_crossing.rs` reproduced its trajectory.

Whether an exact reduction pays is a property of the instance, not of tuning. It
pays where the instance shrinks, and where it does not the crossing buys
nothing. So a reduction is worth a cheap test of whether it shrank, and a caller
skips the crossing when it did not. `MaxCutKernel::is_trivial()` is that test
for the kernel, one comparison. It is the kernel's own method, not part of the
trait.

The rules of an exact reduction are validated against exhaustive enumeration
on small instances rather than transcribed from a paper. The kernel's rules
were checked that way on instances of nine vertices or fewer.

A constant and a triangle replace any vertex of degree three, whatever its
weights. Degree four has eight splits against seven unknowns, so it does not.

The evidence is MaxCut's kernel only, where sparse graphs shrink and 4-regular
and dense graphs do not shrink at all.

## Do not retry

Do not add a wrapper heuristic around a reduction. The crossing is the whole
of what it would hold.

Do not take a reduction's rules from a paper without checking them against
enumeration.

## Appendix

MaxCut kernel with the rules up to degree two. G70 goes from 8646 to 2164 vertices, and a tree reduces to zero
vertices, which solves it exactly without any search. Regular and dense graphs
do not shrink.

Searching the kernel beats searching the original on 9 of 9 sparse instances,
worth 5673 cut points in total under Breakout Local Search.

The degree-three rule, added 2026-12-30. Breakout Local Search for 15 s on the
kernel, 4 seeds in parallel on 4 cores, cut with the offset, mean and range. The
time to reduce, under 0.2 s, is not counted. ER is a uniform random graph and
BA a preferential attachment one, `d` the average degree. The first three are
from `generate_sparse_maxcut`. Every new result was lifted and its cut checked.

| graph | kernel n, up to degree 2 | up to degree 3 | cut, up to degree 2 | up to degree 3 |
|---|---|---|---|---|
| BA 10000, d 4 | 4955 | 3343 | 16568.0 (16539 to 16594) | 16684.8 (16664 to 16704) |
| ER 10000, d 4 | 7472 | 5918 | 16776.2 (16770 to 16788) | 16854.0 (16838 to 16874) |
| ER 5000, d 5, weights in ±10 | 3887 | 3603 | 57586.5 (57465 to 57802) | 57835.5 (57742 to 57900) |
| ER 5000, d 5 | 4358 | 3718 | 10112.2 (10068 to 10140) | 10152.5 (10140 to 10177) |
| ER 5000, d 5, weights ±1 | 4364 | 3719 | 3912.5 (3903 to 3928) | 3957.8 (3945 to 3985) |
| G55 | 4351 | 3710 | 10123.2 (10116 to 10131) | 10164.2 (10124 to 10188) |
| G56 | 4351 | 3710 | 3852.5 (3835 to 3888) | 3877.2 (3862 to 3887) |
| G60 | 6073 | 5155 | 13907.2 (13876 to 13923) | 13991.5 (13965 to 14003) |
| G61 | 6073 | 5155 | 5524.8 (5499 to 5551) | 5596.8 (5583 to 5607) |
| G70 | 2164 | 1464 | 9569.5 (9560 to 9575) | 9581.2 (9576 to 9587) |

These five are the only ones of the 71 G-set instances that shrink. In all the
others every vertex has degree four or more.

A test that merges a pair of vertices whenever every assignment of their
neighbors, up to eight of them, agrees on their relative side, which covers domination, twins and
triangles, removed about 1% more vertices at most on eleven sparse graphs once
the degree-three rule was in, and was left out.
