# Generating instances

**API:** [`GenerateSpec`](../api/optopus/benchmark/struct.GenerateSpec.html)

`optopus generate` writes instance files from a TOML spec, in the format the
problem's loader reads, so a benchmark config can name them like any other
instance. Each entry picks a model, which fixes the structure of the instance,
and a vertex count `n`, which fixes its size. Every other parameter is a
quantity that keeps its meaning as `n` grows, such as an average degree instead
of an edge probability. Raising `n` in an entry and keeping the rest therefore
gives a larger instance of the same kind, which is how a set of instances is
scaled up once the current size no longer separates the heuristics.

MaxCut, VertexCover and GraphColoring have generators so far. They read the
same edge-list file, so the graph models below serve all three.

## CLI

```sh
cargo run --release -- generate path/to/spec.toml
```

The files go to the spec's `out_dir`, one `<name>.txt` per entry, with a
`manifest.toml` beside them. The same spec writes the same bytes on every
machine, because every entry draws from its own seed through
[`seeded_rng`](../api/optopus/building_blocks/instance/fn.seeded_rng.html), so
generated files need not be kept or committed.

## Spec

```toml
out_dir = "data/instances/max_cut/mine"   # created if missing

[[instances]]
name = "er_d10_n2000"                     # written to out_dir/er_d10_n2000.txt
problem = "MaxCut"                        # MaxCut | VertexCover | GraphColoring
seed = 1
model = "ErdosRenyi"                      # see the table below
n = 2000
avg_degree = 10.0
weights = { min = -1, max = 1 }           # optional, every edge weighs 1 without it

[[instances]]
name = "planted_k3_n2000"
problem = "GraphColoring"
seed = 1
model = "PlantedPartition"
n = 2000
k = 3
avg_degree = 12.0
```

`weights` draws an integer weight for every edge uniformly from `min` to `max`,
leaving out zero, so `{ min = -1, max = 1 }` gives the plus and minus one
weights of the toroidal G-set graphs. VertexCover and GraphColoring ignore
weights.

A spec with a bad entry writes nothing. Names must be unique plain file stems,
and each model checks its parameters before any file is written.

## Models

| `model` | Problems | Structure | Parameters besides `n` |
|---|---|---|---|
| `ErdosRenyi` | all three | every pair joined independently | `avg_degree` |
| `BarabasiAlbert` | all three | scale-free, a few hubs of high degree | `m`, edges per new vertex (average degree `2m`) |
| `WattsStrogatz` | all three | ring lattice with rewired shortcuts, high clustering | `k` (even ring degree), `beta` (rewiring probability) |
| `Torus2d` | all three | 4-regular square lattice wrapped on both axes | none |
| `Torus3d` | all three | 6-regular cubic lattice | none |
| `PlantedPartition` | all three | `k` hidden classes with no edge inside a class, so at most `k` colors are needed | `k`, `avg_degree` |
| `TilePlanting2d` | MaxCut | square-lattice torus built around a planted cut | `p1`, `p2`, `p3` |
| `TilePlanting3d` | MaxCut | cubic-lattice torus built around a planted cut | `p_2fp`, `p_4fp` |
| `Wishart` | MaxCut | complete graph built around a planted cut | `kernel_dim`, `couplers` (`Gaussian` or `Discrete`) |

The lattice models round `n` to the side whose square or cube is nearest, and
the tile-planting ones to an even side of at least 4. The written size is in
the manifest.

The three planted models are the ones of
[PlantedMaxCut](../api/optopus/problem/max_cut/struct.PlantedMaxCut.html), described
under [Instances with a known optimum](../problems/max_cut.md#instances-with-a-known-optimum).
They set their own weights and take no `weights`. `Wishart` takes `kernel_dim`,
which is `n` minus the number of columns of its Wishart matrix, rather than
`alpha`. The hardness of a Wishart instance follows that difference, so a
fixed `kernel_dim` keeps the same regime at every `n`.

## Manifest

`manifest.toml` holds one `[[instance]]` per entry with its file, its
parameters, and the vertex and edge counts actually written. For the planted
models it also records `planted_cut`, the weight of the cut the instance was
built around, which no cut can exceed, and `exact_optimum`, whether that
weight is exact. Nothing in the library reads the manifest. It is there for
analysing results afterwards.

## From code

The models are the graph constructors in
[`building_blocks::instance`](../api/optopus/building_blocks/instance/index.html)
(`Graph::erdos_renyi`, `Graph::planted_partition` and the others) and the
constructors of `PlantedMaxCut`. A spec can also be built and written from
code with `GenerateSpec::generate`.
