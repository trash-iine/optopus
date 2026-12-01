# Benchmarking

**API:** [`BenchmarkConfig`](../api/optopus/benchmark/struct.BenchmarkConfig.html)

Optopus ships with a CLI benchmark runner that takes a TOML config, runs each
heuristic on each instance N times in parallel, and writes a TOML report.

## CLI

```sh
cargo run --release -- path/to/config.toml
```

Output is written to `result/<config_stem>_<timestamp>.toml`.

`cargo run --release -- generate path/to/spec.toml` writes instance files
instead, as [Generating instances](generating_instances.md) describes.

## Config schema

```toml
num_runs = 10                          # repetitions per (instance, heuristic) pair
seed = 42                              # optional master seed; when set, reruns are
                                       # bit-identical (each run derives its own seed),
                                       # except runs cut short by max_duration_secs

[[instances]]
path = "data/instances/max_cut/G*"     # file path or glob (Gset files have no extension)
problem = "MaxCut"                     # MaxCut | Qubo | Sat | Tsp | VertexCover | JobShop | FlowShop | Qap | BinPacking | Vrp | GraphColoring
# initial_solution = [0, 3, 5]        # optional; every run starts here (see below)

[[heuristics]]
kind = "LocalSearch"                   # see kinds below
neighbor = "Flip"                      # Flip | Swap | TwoOpt | Relocate
[heuristics.stop_condition]
max_iteration = 100_000                # any subset of fields; ANY-met semantics
max_duration_secs = 30.0
max_failed_update = 5_000
```

Multiple `[[instances]]` and `[[heuristics]]` blocks are allowed; the runner
takes the Cartesian product.

A `max_duration_secs` stop ends on whatever iteration the clock reaches, which
changes from one rerun to the next, so a seeded run that stops on time repeats
its result only when it found its best before either stop. To give each run a
time budget and still rerun it bit for bit, run the config once with
`max_duration_secs`, so that the runs share the cores as they will later, and
replace it with a `max_iteration` no larger than the smallest
`n_accepted + n_rejected` a run reached, which is how many iterations it got
through.

Each run's seed is derived from the master seed and three positions: the
instance's among the files the `[[instances]]` entries match, in order (a
glob's matches sorted by path), the heuristic's among the `[[heuristics]]`, and
the run's index. The path does not enter, so the same instance read from
another path, such as a new temporary file, repeats its runs. Inserting an
instance or a heuristic, or a glob matching one more file, shifts the seeds of
the ones after it. For other runs of the same config, give it another `seed`.

An `initial_solution` starts every run on the instance from that solution
instead of a random one, so the best solution of one benchmark can continue in
the next. It is written as a report's `solution` is (see the encoding table
under [Output report](#output-report)), and a solution that does not fit the
instance fails each run with `initial solution error: …`. It names one
instance, so a `path` matching more than one file is a config error. A heuristic that draws fresh solutions of its
own (`PopulationAnnealing`, `ParallelTempering`, `GeneticAlgorithm`, `Restart`
after its first restart, `GreedyRandomizedConstruction`) starts only its first
incumbent there, and a warm start draws other random numbers than a random
start under the same seed.

`Benchmark::evaluate_solution(problem, path, solution)` scores a solution in
the same encoding without running anything: the `best_objective` a run ending
on it would report.

## Heuristic kinds

Every value below is a valid `kind` tag for a `[[heuristics]]` block. Each links
to the fields it takes (required, optional, and their defaults) on the
algorithm's own page; this table is only the index.

| `kind` | Applies to |
|---|---|
| [`LocalSearch`](../heuristics/local_search.md#benchmark-config) | all |
| [`TabuSearch`](../heuristics/tabu_search.md#benchmark-config) | all |
| [`SimulatedAnnealing`](../heuristics/simulated_annealing.md#benchmark-config) | all |
| [`LateAcceptanceHillClimbing`](../heuristics/late_acceptance.md#benchmark-config) | all |
| [`BeamSearch`](../heuristics/beam_search.md#benchmark-config) | all |
| [`RandomWalk`](../heuristics/random_walk.md#benchmark-config) | all |
| [`ReinforcementLearningSearch`](../heuristics/rl_search.md#benchmark-config) | all |
| [`PopulationAnnealing`](../heuristics/population_annealing.md#benchmark-config) | all |
| [`ParallelTempering`](../heuristics/parallel_tempering.md#benchmark-config) | all |
| [`Sequential` / `Iterated` / `VariableNeighborhoodSearch` / `Restart`](../heuristics/meta.md#benchmark-config) | all |
| [`GeneticAlgorithm`](../heuristics/genetic_algorithm.md#benchmark-config) | all |
| [`BreakoutLocalSearch`](../heuristics/breakout_local_search.md#benchmark-config) | MaxCut so far |
| [`LinKernighanHelsgaun`](../heuristics/lkh.md#benchmark-config) | TSP only |
| [`WalkSat`](../heuristics/walksat.md#benchmark-config) | SAT only |
| [`AdaptiveLargeNeighborhoodSearch`](../heuristics/alns.md#benchmark-config) | VRP, TSP, FlowShop, BinPacking |
| [`IteratedGreedy`](../heuristics/iterated_greedy.md#benchmark-config) | FlowShop only |
| [`GreedyRandomizedConstruction`](../heuristics/greedy_randomized_construction.md#benchmark-config) | VRP, TSP, FlowShop, BinPacking |
| [`HybridGeneticSearch`](../heuristics/hgs.md#benchmark-config) | VRP only |
| [`BranchAndBound`](../heuristics/branch_and_bound.md#benchmark-config) | MaxCut, Qubo, Sat, VertexCover |

Unknown kinds and missing required fields fail at parse time, before any run
starts.

A [VRP](../problems/vrp.md) instance is CVRPLIB or, when the path ends in
`.toml`, a heterogeneous fleet; every `kind` above that runs on the one runs
on the other.

## Fields shared by every kind

`stop_condition` accepts any subset of `max_iteration`, `max_duration_secs`,
`max_failed_update`; the heuristic stops when any of them is met. It is the TOML
form of the builder in [Stop Conditions](stop_conditions.md), which explains what
each limit counts.

`steps` is a nested array of heuristic tables (`[[heuristics.steps]]`, see the
example below). Which slot plays which role is per kind, and is documented with
that kind.

`neighbor` is per-problem:

| Problem | Valid neighbors |
|---|---|
| MaxCut, QUBO, SAT, VertexCover | `Flip`, `Swap` |
| TSP | `TwoOpt`, `Relocate` |
| JobShop, FlowShop | `Swap`, `Relocate` |
| Qap | `Swap` |
| BinPacking | `Relocate`, `Swap` |
| VRP | `Relocate`, `Swap`, `TwoOpt` |
| GraphColoring | `Flip` (recolor one vertex), `Swap` |

The problem-specific kinds (`BreakoutLocalSearch`, `LinKernighanHelsgaun`,
`AdaptiveLargeNeighborhoodSearch`, `WalkSat`, …) take no `neighbor`, they own
their move sets.

## Nested example: ILS in TOML

```toml
[[heuristics]]
kind = "Iterated"
[heuristics.stop_condition]
max_iteration = 1_000_000

[[heuristics.steps]]                   # search phase
kind = "LocalSearch"
neighbor = "Flip"
[heuristics.steps.stop_condition]
max_failed_update = 1

[[heuristics.steps]]                   # perturbation phase
kind = "RandomWalk"                    # unconditional random move = randomizing kick
neighbor = "Flip"
[heuristics.steps.stop_condition]
max_iteration = 200
```

## Output report

Each run produces a `BenchmarkReport`:

```text
BenchmarkReport
├── timestamp: String
├── config_file: String
└── results: Vec<InstanceHeuristicResult>
    ├── instance_path: String
    ├── problem: ProblemKind
    ├── heuristic: HeuristicConfig
    ├── summary: Summary
    │   ├── num_successful_runs: usize
    │   ├── num_feasible_runs: Option<usize>    (problems with constraints only)
    │   ├── best_objective / avg_objective / worst_objective: f64
    │   ├── std_objective: f64                  (population std)
    │   ├── best_time_to_best_secs / avg_time_to_best_secs: f64
    │   ├── avg_total_time_secs: f64
    │   ├── avg_initial_objective / avg_improvement: Option<f64>
    │   └── avg_n_accepted / avg_n_rejected / avg_acceptance_rate
    │       / avg_n_best_updates: Option<f64>
    └── runs: Vec<SingleRunResult>
        ├── run_index: usize
        ├── status: String                       ("success" | "error: …")
        ├── best_objective: f64
        ├── feasible: Option<bool>               (problems with constraints only)
        ├── best_iteration: u64
        ├── time_to_best_secs / total_time_secs: f64
        ├── initial_objective / improvement: Option<f64>
        ├── n_accepted / n_rejected / n_best_updates: Option<u64>
        ├── seed: Option<u64>                    (this run's derived seed)
        ├── proven_optimal / dual_bound: Option  (BranchAndBound only)
        ├── solution: Vec<usize>                 (0-indexed, problem-specific encoding)
        └── trajectory: Vec<(f64, f64)>          (elapsed_secs, objective) per improvement
```

`trajectory` is the anytime curve, monotone in the problem's optimization
direction. It ends at the run's best, so a run whose initial solution is
already its best has an empty curve and a `time_to_best_secs` of 0. It is what
the benchmark viewer plots. The `Option` fields are
absent for runs that ended in an error. `proven_optimal` and `dual_bound` are
set only for a top-level `BranchAndBound`: whether the run proved
`best_objective` optimal, and the best objective a solution not yet ruled out
could reach, equal to `best_objective` once proven.

`feasible` says whether the run's best solution meets every constraint, and is
set for the problems whose solutions can break one, VRP, VertexCover and
GraphColoring. `num_feasible_runs` counts the successful runs that ended
feasible. The objective statistics are over every successful run, so on these
problems an infeasible run's penalized objective is among them.

Solution encoding:

| Problem | `solution` |
|---|---|
| MaxCut | vertex indices on the cut side |
| QUBO | variable indices set to 1 |
| SAT | variable indices set to `true` |
| TSP | city visit order |
| VertexCover | vertex indices in the cover |
| JobShop | operation sequence (job indices, each repeated `n_machines` times) |
| FlowShop | job sequence |
| Qap | the location of each facility |
| BinPacking | the bin of each item |
| VRP | all routes flattened with the depot (`0`) as separator: `0, r0…, 0, r1…, 0`. Idle slots are omitted when every vehicle is of one type; a fleet of several types lists every slot, an idle one as `0, 0`, so the encoding says which type ran each route |
