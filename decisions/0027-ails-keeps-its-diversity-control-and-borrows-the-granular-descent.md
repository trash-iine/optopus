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

`data/benchmarks/vrp/ails_x.toml`, five runs, seed 42, 60 s, the five runs in
parallel on an Apple M4. Average objective, every run feasible.

| Instance | AdaptiveIteratedLocalSearch | AdaptiveLargeNeighborhoodSearch | HybridGeneticSearch |
|---|---|---|---|
| X-n214-k11 | 10945.2 | 10967.4 | 11033.8 |
| X-n303-k21 | 21932.6 | 22020.8 | 22185.2 |
| X-n401-k29 | 66470.2 | 67868.4 | 67541.0 |
| X-n1001-k43 | 73510.2 | 81213.8 | 77436.2 |

It leads on every instance, on X-n214-k11 by 22 over ALNS with standard
deviations of 11 and 41, and by 5% over the next best on X-n1001-k43. It made
82 to 102 thousand iterations per run on every instance, so the cost of an
iteration did not grow with the instance.

The AILS column was measured again after two fixes. The time estimate now
counts from the first iteration, as the authors' code does, where it had
counted the first descent too and so ran both schedules out early. The window
of the best recent cost now turns over on every `gamma`-th iteration, not only
on a feasible one. The earlier column read 10971.8, 21864.8, 66580.6 and
73443.0, so the averages moved by −23 to +139, about one standard deviation or
less. The ALNS and HGS columns are from the first measurement, their code
unchanged.

One run of 20 s each with a granularity of 20 instead of 40 gave 10979 against 10990
on X-n214-k11 and 73876 against 73822 on X-n1001-k43, with twice the
iterations. That does not separate the two, and the published 40 stays.

The AILS column was taken a third time after these changes. Under a time
limit the schedules are laid over the time left after the first iteration,
where dividing by the whole limit, as the authors' code does, kept them from
reaching their ends, and the decay of the ideal distance is renewed at every
iteration as theirs is. A degree is bounded by `n − 1`, as theirs is, and the
concentric one by the 100 nearest customers it can take. The depot gets its
turn in an insertion by cost when it is farther than every customer of a
complete list. The second column read 10994.2, 21921.2, 66557.2 and 73581.6.
