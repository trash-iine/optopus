# GeneticAlgorithm

**API:** [`GeneticAlgorithm`](../api/optopus/heuristic/struct.GeneticAlgorithm.html)

Population-based search, where a population of solutions is recombined pairwise by a
`Crossover<P>` operator, with a `Heuristic<P>` as the mutation operator.

## Example

An HEA-style hybrid GA: `SubProblemBasedCrossover` recombination with a
`TabuSearch` mutation operator, every random initial individual improved first.

```rust
use optopus::prelude::*;

let mc = MaxCut::new(Graph::from_edges([(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)]));
let mut state = SearchState::new(&mc);

let mut ga = GeneticAlgorithm::new(
    StopCondition::iterations(10_000),
    /* population_size  = */ 50,
    SubProblemBasedCrossover {
        sub_heuristic: Box::new(LocalSearch::<MaxCutFlipNeighbor>::new(
            StopCondition::failed_updates(1),
        )),
    },
    /* mutation         = */ Box::new(TabuSearch::<MaxCutFlipNeighbor>::new(
        StopCondition::failed_updates(100),
        (5, 10),
    )),
    ParentSelection::Tournament,
)
.with_init_improvement(Box::new(LocalSearch::<MaxCutFlipNeighbor>::new(
    StopCondition::failed_updates(1),
)));
ga.run(&mut state)?;
println!("cut weight = {}", state.best_solution.objective);
```

## Algorithm sketch

Each iteration:

1. Select two parents.
2. Cross them with operator `C`.
3. Mutate the offspring.
4. Insert into the population, evicting the worst when at capacity.

## Constructor

```rust
GeneticAlgorithm::<P, C>::new(
    stop_condition: StopCondition,
    population_size: usize,
    crossover: C,
    mutation: Box<dyn Heuristic<P>>,
    parent_selection: ParentSelection,
) -> Self
```

`stop_condition` decides when the run ends, see [Stop
conditions](../guide/stop_conditions.md).

`C: Crossover<P>` and `P::Solution: Distance` (the distance impl is required
even when using `Tournament` selection because the type bound is on the
`Heuristic<P>` impl).

Panics if `population_size < 2`.

## HEA-style init

```rust
.with_init_improvement(op: Box<dyn Heuristic<P>>)
```

Every random initial individual is also passed through `op`, using the sub-run
clone/merge pattern. Pair this with a `TabuSearch` mutation operator to
reproduce the Hybrid Evolutionary Algorithm (HEA) for graph coloring. The population
is not built until the first `run_once`, so this may be set at any point before
then.

`clear()` drops the population; the population is re-seeded on the first
`run_once` after a `run`.

## Parent selection

The last constructor argument, one of:

```rust
pub enum ParentSelection {
    Tournament,                          // two binary tournaments, the config default
    DistantTopK { top_k: usize },        // pick A randomly, B from top-k by distance
    BiasedFitness { n_elite: usize, n_closest: usize },  // rank by cost and diversity
}
```

`BiasedFitness` ranks the population by a blend of cost rank and
diversity rank, the same scheme
[HybridGeneticSearch](hgs.md) uses, and runs the binary tournament on that rank.
It changes survivor selection as well, trimming by the same rank with clones
evicted first. The two halves go together, since ranking parents by diversity
while evicting on cost alone lets the population converge one eviction at a
time. The quality rank is the solution's own `Rankable` order, so it needs no
number and works on a problem whose order is not one.

`n_closest` is how many nearest members are averaged into a member's diversity
contribution, the `nbClose` of HGS. `n_elite` is how many members the cost rank
alone keeps alive, the `nbElite` of HGS, and it enters the blend as `1 - n_elite / N`,
so **a population of `n_elite` or fewer ranks on cost alone**. The diversity
half is multiplied by zero and the strategy becomes the cost-only selection it
exists to replace. The benchmark refuses a config where `n_elite >=
population_size` for that reason. From Rust the same combination is legal and
silently degenerate. The enum variant carries both, so it has no default. The
config falls back to `4` and `5`.

`DistantTopK` requires `P::Solution: Distance` and promotes diversity by
preferring distant parents.

## Replacement

Worst-replacement: when the population is full, replace the worst member iff
the offspring is strictly better. The best member is then looked up with one
scan of the population, which is small next to the crossover and mutation
of a generation.

## Crossover trait

```rust
pub trait Crossover<P: ProblemTrait> {
    fn crossover(
        &mut self,
        prob: &P,
        sol1: &P::Solution,
        sol2: &P::Solution,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<P::Solution, OptError>;
}
```

`&mut self` lets stateful operators (such as
[`SubProblemBasedCrossover`](../api/optopus/heuristic/struct.SubProblemBasedCrossover.html),
which runs an inner heuristic) hold mutable state across calls. The RNG is
passed in explicitly so seeded runs stay reproducible.

## SubProblemBasedCrossover

A generic crossover for any `P: SubProblemExtractable`:

1. `extract_sub_problem(sol1, sol2)`, variables that agree in both parents
   are fixed; the disagreeing variables form a sub-instance.
2. `sub_heuristic.run(...)` solves the sub-instance from scratch.
3. `lift_solution(sol1, sol2, sub_solution)` reconstructs the full solution.

```rust
let crossover = SubProblemBasedCrossover {
    sub_heuristic: Box::new(LocalSearch::<MaxCutFlipNeighbor>::new(
        StopCondition::failed_updates(1),
    )),
};
```

Implemented by MaxCut, QUBO, SAT, Vertex Cover, and Formula.

## PathRelinkingCrossover

A crossover for the binary problems, MaxCut, QUBO, MaxSAT and vertex cover.
The offspring is a solution on a path from the first parent toward the second.

1. The variables the parents disagree on are listed. The path flips them one
   at a time, so every solution on it keeps what the parents share. On
   MaxCut it may lead to the complement of the second parent instead, the
   same cut, and then it keeps what the two cuts share.
2. `PathRelinkingCrossover::greedy()` takes at every step the flip that leaves
   the best solution. `PathRelinkingCrossover::random()` draws the flip.
3. Of the solutions at least a third of the path away from both parents, the
   best is the offspring.

```rust
use optopus::building_blocks::representation::PathRelinkingCrossover;

let crossover = PathRelinkingCrossover::greedy().with_distance_scale(0.25);
```

The distance is what keeps the offspring from falling back into a parent
under the mutation step, and `with_distance_scale` sets it as a share of the
path, `1/3` by default. The share is rounded up to whole flips and kept
between one and half the path rounded down, so a short path can leave the
offspring nearer a parent than asked, and any share from one half up gives the
middle of the path. With two parents `d` variables apart the greedy path
prices O(d²) flips, where the uniform crossover applies `d / 2`, so it pays
when the mutation step costs more than that. Parents fewer than two variables
apart have nothing between them and give back the first parent.

On MaxCut the two sides of a cut can be swapped without changing it, so a
parent and its complement are the same solution. The path leads to whichever
of the two is nearer.

The operator is path relinking as the reference below applies it to QUBO,
with the tabu search of that method left to the mutation step. Its reference
set, which pairs every member with every other in turn, is not reproduced.
The parents here are the ones `parent_selection` picks.

## Benchmark config

```toml
[[heuristics]]
kind = "GeneticAlgorithm"
population_size = 20         # required, at least 2
crossover_kind = "Uniform"   # optional, default is per-problem (see below)
parent_selection = "Tournament"  # optional, Tournament (default) | DistantTopK | BiasedFitness
parent_top_k = 5             # required when parent_selection = "DistantTopK"
n_elite = 4                  # optional (default shown), BiasedFitness only, below population_size
n_closest = 5                # optional (default shown), BiasedFitness only
[heuristics.stop_condition]
max_duration_secs = 30.0

[[heuristics.steps]]         # steps[0] = mutation (required)
kind = "TabuSearch"
neighbor = "Flip"
tabu_tenure = [5, 150]
[heuristics.steps.stop_condition]
max_iteration = 2_000

[[heuristics.steps]]         # steps[1] = init_improvement (optional, HEA pattern)
kind = "LocalSearch"
neighbor = "Flip"
[heuristics.steps.stop_condition]
max_failed_update = 1
```

`crossover_kind` defaults to `"Uniform"`, except `"Order"` for TSP and CVRP
and `"Ppx"` for JobShop. MaxCut additionally accepts `"SubProblem"`, memetic
recombination that solves the sub-MaxCut of the disagreeing variables with an
internal bounded BLS (see
[SubProblemBasedCrossover](#subproblembasedcrossover)). MaxCut, QUBO, SAT and
VertexCover accept `"PathRelinking"` and `"RandomPathRelinking"`, the greedy
and the random path of [PathRelinkingCrossover](#pathrelinkingcrossover) at
the default distance.

## References

- Holland, J. H. *Adaptation in Natural and Artificial Systems*. University of
  Michigan Press, 1975.
- Goldberg, D. E. *Genetic Algorithms in Search, Optimization, and Machine
  Learning*. Addison-Wesley, 1989.
- Galinier, P. and Hao, J.-K. "Hybrid Evolutionary Algorithms for Graph
  Coloring." Journal of Combinatorial Optimization, 3(4), 379-397, 1999.
- Vidal, T. et al. "A Hybrid Genetic Algorithm for Multidepot and Periodic
  Vehicle Routing Problems." *Operations Research*, 60(3), 611-624, 2012.
  (Biased fitness.)
- Wang, Y., Lü, Z., Glover, F. and Hao, J.-K. "Path relinking for
  unconstrained binary quadratic programming." *European Journal of
  Operational Research*, 223(3), 595-604, 2012. (Path relinking.)
