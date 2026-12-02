# Benchmark Instance Inventory

This document catalogs every benchmark instance file in this directory
(`data/instances/`) used by the optopus benchmark pipeline (`src/benchmark/`),
with sources and licensing. Instances are pure numerical descriptions of
optimization problems (adjacency lists, processing times, CNF clauses, city
coordinates). Paths below are relative to this directory unless noted.

The OR-Library QUBO, JSSP, flow shop and bin packing sets are bundled directly in this repository. The
SATLIB, TSPLIB, GSET, and CVRPLIB sets are **not bundled**; fetch them locally
with the commands in
[Obtaining instances not bundled](#obtaining-instances-not-bundled).

## QUBO — `qubo/`

**Bundled in this repository.**

| Set | Files | Size (n vars) | Source |
|---|---|---|---|
| Beasley OR-Library bqp | `bqp/bqp{50,100,250,500,1000}_{1..10}.txt` (50 files) | 50 / 100 / 250 / 500 / 1000 | [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/bqpinfo.html), J.E. Beasley |
| Ad-hoc samples | `sample.txt`, `test_data.txt` | tiny | repo-local |

Conversion: each `bqpN.txt` from OR-Library is a multi-instance text bundle
(first line `n_instances`, then per instance `n m` header + `m` lines of
`i j v`). Split into per-instance files by `scripts/split_bqp.py`. The
per-instance format matches `Qubo::load_file` directly.

## JSSP — `jssp/`

**Bundled in this repository.**

| Set | Files | Size (jobs × machines) | Source |
|---|---|---|---|
| OR-Library jobshop1 | `orlib/{ft06,ft10,ft20,la01..la40,abz5..abz9,orb01..orb10,swv01..swv20,yn1..yn4,...}.txt` (82 files) | 6×6 up to 50×10 | [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/jobshopinfo.html), compiled by D.C. Mattfeld & R.J.M. Vaessens |
| Existing | `ft06.txt` | 6×6 | duplicate of `orlib/ft06.txt`; kept for sample TOMLs |

Conversion: `scripts/split_jobshop.py` parses `instance NAME` markers and
extracts each block's `n m` dimensions + the following `n` operation rows.
Output format matches `JobShopScheduling::load_file` (machines 0-indexed,
operations as `(machine, time)` pairs per row).

## Flow shop — `flow_shop/`

**Bundled in this repository.**

| Set | Files | Size (jobs × machines) | Source |
|---|---|---|---|
| Taillard | `taillard/ta001.txt` … `ta120.txt` (120 files) | 20×5 up to 500×20 | E. Taillard 1993, generator and seeds from [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/flowshopinfo.html) |

Conversion: `scripts/gen_taillard_pfsp.py` regenerates every instance from its
time seed with Taillard's `unif` generator, the processing times drawn machine
by machine on 1..99. Each file is `n_jobs n_machines` followed by one row of
processing times per machine, the layout `FlowShop::load_file` reads. The
upper and lower bounds Taillard publishes are left out.

## QAP — `qap/`

**Not bundled — fetch locally (see [Obtaining instances not bundled](#obtaining-instances-not-bundled)).**

| Set | Files | Size (n) | Source |
|---|---|---|---|
| QAPLIB | `tai{12..100}a.dat`, `nug{12,20,30}.dat`, `sko{42,56,72,100a}.dat` (19 files) | 12 to 100 | [QAPLIB](https://coral.ise.lehigh.edu/data-sets/qaplib/), Burkard, Karisch and Rendl |

The QAPLIB files are read by `Qap::load_file` as they are. QAPLIB states no
redistribution terms, so they are fetched rather than bundled.

## Bin packing — `bin_packing/`

**Bundled in this repository.**

| Set | Files | Size (items) | Source |
|---|---|---|---|
| Falkenauer uniform | `falkenauer/u{120,250,500,1000}_{00..19}.txt` (80 files) | 120 / 250 / 500 / 1000, capacity 150 | [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/binpackinfo.html), E. Falkenauer |
| Falkenauer triplets | `falkenauer/t{60,120,249,501}_{00..19}.txt` (80 files) | 60 / 120 / 249 / 501, capacity 1000 | same, optimum `n / 3` by construction |

Conversion: `scripts/split_binpack.py` splits each OR-Library bundle into one
file per instance, `n capacity` followed by the `n` sizes, the layout
`BinPacking::load_file` reads. The triplet files give sizes with one decimal,
so those instances are scaled by ten. The best known bin counts are left out.

## SAT — `sat/`

**Not bundled — fetch locally (see [Obtaining instances not bundled](#obtaining-instances-not-bundled)).**

| Set | Files | Variables × Clauses | Source |
|---|---|---|---|
| SATLIB uniform 3-SAT (sat) | `satlib/uf{50-218,75-325,100-430,150-645,200-860}/*.cnf` (10 each, 50 files) | 50/75/100/150/200 vars at phase-transition density | [SATLIB](https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html), H.H. Hoos & T. Stützle |
| SAT Competition 2026 (large) | `satcomp2026/*.cnf` (7 files) | 303–115k vars, 1.8e4–2.5e6 clauses | [SAT Competition 2026](https://github.com/satcompetition/2026) selection, files via [GBD](https://benchmark-database.de/) |
| Ad-hoc | `sample.cnf` | 20 vars | repo-local |

Conversion: tarballs from SATLIB extracted, the first 10 lexically-sorted
`.cnf` files per family copied. DIMACS CNF is directly compatible with
`Sat::load_file`. The `uuf` (unsatisfiable) families are deliberately omitted —
MaxSAT framing makes them equivalent to `uf` for this benchmark suite.

The `satcomp2026/` set is a curated large-scale MaxSAT sample. The SAT
Competition 2026 benchmark selection
(`downloads/benchmark-compilation-script/selected_benchmarks.csv` in the repo
above) lists instances by md5 hash; the actual `p cnf` files are fetched from
the Global Benchmark Database (GBD) at `https://benchmark-database.de/file/<hash>?context=cnf`
and xz-decompressed. Seven crafted/combinatorial instances spanning
~1.8e4–2.5e6 clauses were chosen (families: quasigroup-completion, waerden,
sliding-puzzle, hamiltonian-cycle, coloring-mycielski-graph, station-repacking,
coloring). These are unweighted CNF; under the MaxSAT framing the objective is
the number of satisfied clauses (an over-constrained/UNSAT instance simply has
an optimum below its clause count).

## TSP — `tsp/`

**Not bundled — fetch locally (see [Obtaining instances not bundled](#obtaining-instances-not-bundled)).**

| Set | Files | Cities | Source |
|---|---|---|---|
| TSPLIB | `att48.tsp`, `berlin52.tsp`, `burma14.tsp`, `ch150.tsp`, `dsj1000.tsp`, `eil51.tsp`, `eil101.tsp` (7 files) | 14–1000 | [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/), G. Reinelt |
| Ad-hoc | `sample.tsp`, `test_data.txt` | tiny | repo-local |

## CVRP — `vrp/`

**X set not bundled — fetch locally (see [Obtaining instances not bundled](#obtaining-instances-not-bundled)).**

| Set | Files | Customers | Source |
|---|---|---|---|
| CVRPLIB "X" | `X-n101-k25` … `X-n1001-k43` (21 files, `.vrp` + `.sol`) | 100–1000 | [CVRPLIB](http://vrp.atd-lab.inf.puc-rio.br/), Uchoa et al. 2017 |
| Ad-hoc | `demo16.vrp` | 15 | repo-local |

The `.sol` files carry the best-known solutions and are used for reporting gaps
only; the solvers never read them. X-set files have no `No of trucks: K`
comment, so the fleet size is computed rather than read — the demands packed
first-fit-decreasing plus a 10% margin (`default_fleet_size` in
`src/problem/vrp/problem.rs`). It does not match the `k` in the file name, which
is the best-known solution's vehicle count: first-fit-decreasing alone already
needs 26 bins for `X-n101-k25`.

## MaxCut & VertexCover — `max_cut/`

**Not bundled — fetch locally (see [Obtaining instances not bundled](#obtaining-instances-not-bundled)).**

| Set | Files | Vertices | Source |
|---|---|---|---|
| GSET | `G1`..`G81` (varies, 73 present) | 800–20000 | [GSET](https://web.stanford.edu/~yyye/yyye/Gset/), Y. Ye / Stanford |
| Ad-hoc | `sample.txt`, `test_data.txt` | tiny | repo-local |

VertexCover reuses MaxCut graph files via `VertexCover::load_file`
(see `src/benchmark/problems.rs`).

### Generated locally — not bundled, not committed

Three suites are produced by examples in this repository rather than fetched.
Each comes from fixed seeds, so re-running reproduces the files byte for byte;
that is why none of them are committed.

| Directory | Generator | What it covers |
|---|---|---|
| `max_cut/generated/` | `cargo run --release --example generate_dense_maxcut` | 2000–5000 vertices at 10–30% density, all three random-graph models × three weight regimes. The G-set tops out near 6% density, so this is the band it does not reach. ~250 MB |
| `max_cut/generated_sparse/` | `cargo run --release --example generate_sparse_maxcut` | Average degree 1–5, the regime where `MaxCutKernel` reduction fires |
| `max_cut/hard/` | `cargo run --release --example generate_hard_maxcut` | **Planted-solution instances whose optimum is exact by construction** |

Other sets, at any size and for MaxCut, VertexCover and GraphColoring, come
from a TOML spec through `cargo run --release -- generate spec.toml`, as
`docs/guide/generating_instances.md` describes.

The `hard/` suite is the only one whose correct answer is known. Two families,
both from Perera et al.'s `chook` (arXiv:2005.14344):

- **Tile planting** — square (`tp2d_*`, degree 4) and cubic (`tp3d_*`, degree 6)
  lattice tori. The 2D set sits in the same degree band as the G-set `toroidal`
  group, so results carry over to an existing comparison.
  (arXiv:1907.10809)
- **Wishart planting** — the complete graph (`wp_*`), with `alpha` tuning
  ruggedness. Small by MaxCut standards and severe for its size.
  (arXiv:1906.00275)

`hard/manifest.toml` records each instance's exact optimum, seed and
construction parameters. **Nothing in the library reads it** — it exists for
analysing results, in the same way best-known values are kept out of heuristics
and benchmark configs. Entries marked `exact_optimum = false` are real-weighted,
where the `f32` objective cannot represent the cut value exactly and a run can
only be scored against the optimum up to rounding.

Parameters for the suite come from a hardness sweep that varies each family's
knob and scores by how often a run reaches the planted optimum. Where each
family becomes hard moves with instance size, so published values do not
transfer — `generate_hard_maxcut.rs` records the measurement behind every value
it bakes in.

## Excluded

- `FormulaProblem` and `IntegerProblem` (`src/problem/integer/`) are not
  wired into `ProblemKind` in `src/benchmark/config.rs`, so no benchmark
  instance files are required. Both are library-API only.
- OR-Library `bqp2500.txt` returned an HTML error page at fetch time and is
  excluded.

## Licensing

- The OR-Library data bundled here (QUBO `bqp/`, JSSP `orlib/`, flow shop
  `taillard/`, bin packing `falkenauer/`) is redistributed under the **MIT
  License** (© 2010 J E Beasley). Full license text is included in
  `qubo/NOTICE`, `jssp/NOTICE`, `flow_shop/NOTICE` and `bin_packing/NOTICE`.
  Source: <https://people.brunel.ac.uk/~mastjjb/jeb/orlib/legal.html>
- The SATLIB, TSPLIB, GSET, CVRPLIB and QAPLIB instances are **not bundled** in this
  repository. Obtain them from their original sites (see below) and follow each
  site's own terms of use.
- The tiny `sample.*` / `test_data.*` files in each problem directory are
  original to this repository.
- When publishing results, please also cite the originating libraries:
  Beasley 1990 (OR-Library), Taillard 1993 (flow shop), Falkenauer 1996 (bin packing), Hoos & Stützle 2000 (SATLIB), Reinelt 1991
  (TSPLIB), Helmberg & Rendl 2000 (GSET), Uchoa et al. 2017 (CVRPLIB X), Burkard, Karisch and Rendl 1997 (QAPLIB).

## Obtaining instances not bundled

Each non-bundled set has a fetch script under `scripts/`. The scripts are
idempotent (existing files are skipped) and write into the matching data
directory. Run them from this directory (`data/instances/`):

```sh
bash scripts/fetch_sat.sh          # SATLIB uniform random 3-SAT (uf*)
bash scripts/fetch_satcomp2026.sh  # SAT Competition 2026 large instances (via GBD)
bash scripts/fetch_tsp.sh          # TSPLIB symmetric instances
bash scripts/fetch_maxcut.sh       # GSET graphs
bash scripts/fetch_cvrp.sh         # CVRPLIB "X" instances (+ best-known .sol)
bash scripts/fetch_qaplib.sh       # QAPLIB (Taillard's tai*a, nug, sko)
```

The downloaded files stay out of version control via each directory's
`.gitignore`; the fetch scripts themselves are tracked.

### Regenerating the bundled OR-Library files (optional)

The QUBO, JSSP, flow shop and bin packing sets are already bundled; these scripts download the
upstream OR-Library bundles and split them back into the per-instance files in
place.

```sh
bash scripts/fetch_qubo.sh  # → qubo/bqp/
bash scripts/fetch_jssp.sh  # → jssp/orlib/
bash scripts/fetch_pfsp.sh  # → flow_shop/taillard/ (regenerated from the seeds)
bash scripts/fetch_binpack.sh  # → bin_packing/falkenauer/
```
