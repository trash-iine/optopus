# AILS keeps its diversity control and borrows the granular descent

- Status: adopted
- Area: heuristic, vrp
- Date: 2026-11-17
- Code: src/heuristic/specific/vrp/ails.rs

## Decision

`AdaptiveIteratedLocalSearch` is the variant of AILS for large instances, as
a VRP heuristic. Its loop was read in the paper and its details in the code
the authors publish under the MIT license, and written again in this crate's
structures. Taken from there are the two removals, the two insertions with
the depot's turn among a customer's nearest, the degree of each removal
multiplied every `gamma` uses by the ideal distance over the average distance
reached, the distance as the result's edges the reference lacks, the
threshold `low + eta · (mean − low)` with its two windows, and the two
geometric schedules, whose estimate under a time limit is here taken over the
time the first iteration leaves.

The descent is not the published one. That search has a feasibility phase
that ranks moves by cost per unit of overload removed, and a local search with
SHIFT, SWAP, 2-opt, SWAP\* and 2-opt\*, both limited to the routes a
perturbation touched. Here `AnchoredRouteDescent` does both, the granular
descent anchored at the customers that were moved, under the problem's
penalty, which outweighs any distance and so repairs before it shortens.
Writing a second move set and a second way to price an overload for one
heuristic was the alternative, and the measurement below did not ask for it.

It is not built on `BreakoutLocalSearch`. That loop always continues from
the local optimum it reached, and this one returns to a reference unless the
result passes a threshold, which is the step the two differ in.

## Do not retry

A separate feasibility phase is worth writing only if runs end on solutions
that break capacity. Every run below ended feasible.

SWAP\* is the one published move the descent lacks. It belongs in the descent.

## Appendix

`data/benchmarks/vrp/ails_x.toml`, five runs, seed 42, 60 s, the three
searches in one run of the benchmark on an Apple M4. Average objective with
the standard deviation, every run feasible.

| Instance | AdaptiveIteratedLocalSearch | AdaptiveLargeNeighborhoodSearch | HybridGeneticSearch |
|---|---|---|---|
| X-n214-k11 | 10972.6 (38) | 10967.4 (41) | 11072.0 (29) |
| X-n303-k21 | 21904.6 (82) | 22042.2 (30) | 22185.2 (46) |
| X-n401-k29 | 66527.4 (76) | 67297.2 (356) | 67590.6 (94) |
| X-n1001-k43 | 73354.2 (116) | 81566.4 (343) | 77238.6 (115) |

On X-n214-k11 it is level with ALNS. From X-n303-k21 up it leads, and on
X-n1001-k43 by 5% over the next best. It made 82 to 101 thousand iterations
per run on every instance, so the cost of an iteration did not grow with the
instance.

The AILS column was taken four times as the search changed, and the table is
the last, with the other two searches beside it in the same run. The first
three readings put the ALNS and HGS columns of the first beside it, and on
X-n214-k11 they fell on either side of ALNS.

| Reading | X-n214-k11 | X-n303-k21 | X-n401-k29 | X-n1001-k43 |
|---|---|---|---|---|
| First | 10971.8 | 21864.8 | 66580.6 | 73443.0 |
| Second | 10994.2 | 21921.2 | 66557.2 | 73581.6 |
| Third | 10945.2 | 21932.6 | 66470.2 | 73510.2 |

The ALNS and HGS columns of the first reading were 10967.4 and 11033.8,
22020.8 and 22185.2, 67868.4 and 67541.0, and 81213.8 and 77436.2.

Between the first and second, the time estimate came to count from the first
iteration, as the authors' code does, where it had counted the first descent
too and so ran both schedules out early, and the window of the best recent
cost came to turn over on every `gamma`-th iteration, not only on a feasible
one. Between the second and third, under a time limit the schedules came to be
laid over the time left after the first iteration, where dividing by the whole
limit, as the authors' code does, kept them from reaching their ends, and the
decay of the ideal distance to be renewed at every iteration as theirs is. A
degree came to be bounded by `n − 1`, as theirs is, and the concentric one by
the 100 nearest customers it can take, and the depot to get its turn in an
insertion by cost when it is farther than every customer of a complete list.
The fourth ran the code of the third.

One run of 20 s each with a granularity of 20 instead of 40 gave 10979 against 10990
on X-n214-k11 and 73876 against 73822 on X-n1001-k43, with twice the
iterations. That does not separate the two, and the published 40 stays.
