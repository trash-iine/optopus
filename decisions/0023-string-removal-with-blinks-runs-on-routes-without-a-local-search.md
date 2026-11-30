# String removal with blinks runs on routes without a local search, and stays a VRP heuristic

- Status: adopted
- Area: heuristic, vrp
- Date: 2026-11-15
- Code: src/heuristic/specific/vrp/sisr.rs, src/problem/vrp/ruin.rs

## Decision

`SlackInductionByStringRemoval` is a VRP ruin-and-recreate search with one
ruin, one recreate and no local search. The ruin takes one string of
consecutive customers from each of a few routes near a seed customer, the
recreate inserts greedily and skips each place with a small probability, and
simulated annealing accepts. The constants are the original paper's: 10
removed customers on average, strings of at most 10, split strings half of the
time with a stop rate of 0.01, a blink rate of 0.01, and a temperature falling
from 100 to 1.

It lives under `heuristic/specific/vrp` and reads the routes through two
accessors on `VrpPartial`, not over `Ruinable`. A string is a run of
consecutive elements in one container among several, and two insertion orders
read a demand and a depot. Only the VRP has all of that.

It differs from the paper in three things. A place is priced with the
problem's penalty, where the paper opens a route when none has room, so an
idle vehicle is one more place. The search starts from the problem's initial
solution, not one route per customer. The cooling has its own length,
`cooling_iterations`, since a run stopped by time has no iteration count. The
fleet minimisation stage is not implemented.

## Do not retry

The anchored route descent after the recreate was not measured and is the
first thing that looks like an improvement. The search wins by making two
orders of magnitude more iterations than ALNS in the same time, so measure a
descent at equal time before keeping it.

Each iteration converts the solution to a partial and back in O(n). Keeping
the partial and undoing a rejected candidate would remove it, and is not done.

## Appendix

`data/benchmarks/vrp/sisr_medium.toml`, five runs, seed 42, 60 s, the five
runs in parallel on an Apple M4. Average objective, every run feasible.

| Instance | SlackInductionByStringRemoval | AdaptiveLargeNeighborhoodSearch | HybridGeneticSearch |
|---|---|---|---|
| X-n214-k11 | 10954.2 | 10967.4 | 11072.0 |
| X-n303-k21 | 21852.6 | 22045.4 | 22185.2 |
| X-n401-k29 | 66354.8 | 67890.2 | 67590.6 |

The lead on X-n214-k11 is inside the spread of the runs, 28 for the string
removal and 41 for ALNS. Iterations per run were 2.8, 2.1 and 1.9 million for
the string removal, against 40, 16 and 10 thousand for ALNS. The cooling
length was 2 million, so the run on X-n401-k29 ended at a temperature near 3
and has not finished cooling.

The string removal column was taken again after three changes that keep the
rule. The ruin walks a list of each customer's 100 nearest built once per run
and sorts the rest only past it, the blinks are drawn as geometric gaps
between skipped places, and the acceptance goes through `boltzmann_accept`.
At a fixed 300000 iterations on X-n401-k29 the run takes 9.5% fewer
instructions, 204.5 billion against 226.0. The earlier build gave 10950.6,
21890.6 and 66388.4 under the same conditions, 2.5, 2.0 and 1.6 million
iterations.
