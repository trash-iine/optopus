# Path relinking is a crossover of the binary problems, and the greedy path pays on the large graphs

- Status: adopted
- Area: heuristic, max_cut, qubo
- Date: 2026-11-15
- Code: src/building_blocks/representation/binary/crossover.rs, src/problem/max_cut/crossover.rs

## Decision

Path relinking is `PathRelinkingCrossover`, a `Crossover` of MaxCut, QUBO,
MaxSAT and vertex cover, and not a heuristic of its own. The path flips the
variables the parents disagree on, greedily or at random, and the offspring
is the best solution at least a third of the path from both parents. The
operator, the two orders and the third were read in the path relinking paper
for QUBO that the genetic algorithm's page cites. That method's tabu search is
the mutation step of `GeneticAlgorithm`, so the method is a config. Its
reference set, which relinks every pair of members in both directions and is
rebuilt when no pair is left, is not reproduced. The parents are whatever
`parent_selection` picks.

There is one type and four `Crossover` impls, not a blanket impl over
`BinaryProblem`. MaxCut needs its own. A cut and its complement are the same
solution, so its impl relinks toward whichever labelling of the second parent
is nearer. A blanket impl would have walked the long way through assignments
that keep nothing of either cut.

## Do not retry

The random path is registered and is the worse of the two on every large
graph below, behind the uniform crossover as well. It stays because the paper
has it and it costs one constructor. Do not make it the default.

On the dense graph G1, on G43 and on the QUBO of 500 variables the three
crossovers are within their spread at 30 s, so a claim about those sizes needs
harder instances. The QUBO of 1000 variables is the one smaller instance where
the greedy path leads (appendix).

## Appendix

`data/benchmarks/maxcut/path_relinking_gset.toml`, five runs, seed 42, 60 s,
the five runs in parallel on an Apple M4. `GeneticAlgorithm` with a population
of 10, tournament selection, and a tabu search of tenure 15 to 300 stopped
after 10000 moves without improvement, on each offspring and on each initial
member. Only `crossover_kind` differs. Average cut, higher is better.

| Graph | Vertices | PathRelinking | RandomPathRelinking | Uniform |
|---|---|---|---|---|
| G22 | 2000 | 13338.2 | 13323.8 | 13344.4 |
| G55 | 5000 | 10074.0 | 10018.0 | 10050.0 |
| G60 | 7000 | 13800.2 | 13628.6 | 13742.2 |
| G70 | 10000 | 9287.6 | 9016.4 | 9140.6 |

The standard deviations are 12 to 59, so G22 is a tie and the greedy path
leads from G55 up, by 24, 58 and 147. The greedy path made fewer moves than
the uniform crossover on G60, 8.3 against 11.4 million, which is the time its
O(d²) pricing takes.

The table was taken again after the uniform crossover on MaxCut was made to
mix toward the nearer labelling of the second parent, and the greedy step was
written over `rank_cmp` with the same choice of flip, which takes 42% less
time on a relink of two random cuts of G60. The two relinking columns read the
same as before. The uniform column had read 13343.0, 10036.2, 13740.4 and
9132.0.

`data/benchmarks/maxcut/path_relinking_small.toml`, the same search at 30 s.
Average cut on MaxCut, higher is better, and average objective on QUBO, lower
is better.

| Instance | PathRelinking | RandomPathRelinking | Uniform |
|---|---|---|---|
| G1 | 11612.4 | 11609.8 | 11607.8 |
| G43 | 6651.2 | 6650.6 | 6651.0 |
| bqp500_1 | -60640.6 | -60646.0 | -60652.6 |
| bqp1000_1 | -156495.0 | -156350.8 | -156311.4 |

The standard deviations are 3 to 32 on the first three, so they are ties. On
bqp1000_1 they are 134, 36 and 82, and the greedy path leads the uniform
crossover by 184.
