//! Instance files from a TOML spec, written for the benchmark to read back.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::problems::ProblemKind;
use crate::building_blocks::instance::{Graph, seeded_rng};
use crate::error::OptError;
use crate::problem::{
    GraphColoring, MaxCut, PlantedMaxCut, TileProbs2d, TileProbs3d, VertexCover, WishartCouplers,
};

/// A set of instances to generate, read from a TOML file.
///
/// Each entry names its problem, a seed and a model with its parameters. The
/// size of every model is its vertex count `n`, and every other parameter is
/// a quantity that stays meaningful as `n` grows (an average degree rather
/// than an edge probability), so one entry with a larger `n` gives a larger
/// instance of the same kind. The same spec always writes the same bytes.
///
/// [`generate`](Self::generate) writes `<out_dir>/<name>.txt` for each entry
/// and `<out_dir>/manifest.toml`, which records every instance's parameters,
/// its actual size and, for the planted MaxCut models, the cut of the planted
/// solution.
///
/// # Examples
///
/// ```
/// use optopus::benchmark::GenerateConfig;
///
/// let dir = std::env::temp_dir().join("optopus_generate_doc");
/// let spec = format!(
///     r#"
/// out_dir = "{}"
///
/// [[instances]]
/// name = "er_d6"
/// problem = "MaxCut"
/// seed = 1
/// model = "ErdosRenyi"
/// n = 200
/// avg_degree = 6.0
/// weights = {{ min = -1, max = 1 }}
/// "#,
///     dir.display()
/// );
/// let config: GenerateConfig = toml::from_str(&spec).unwrap();
/// let files = config.generate().unwrap();
/// assert_eq!(files, vec![dir.join("er_d6.txt")]);
/// assert!(dir.join("manifest.toml").exists());
/// # std::fs::remove_dir_all(&dir).unwrap();
/// ```
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerateConfig {
    /// The directory the instance files and `manifest.toml` are written to,
    /// created if missing. A relative path is taken from the working directory.
    pub out_dir: String,
    /// The instances to write. At least one.
    pub instances: Vec<InstanceSpec>,
}

/// One instance of a [`GenerateConfig`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstanceSpec {
    /// The file stem, so the instance is written to `<out_dir>/<name>.txt`.
    pub name: String,
    /// The problem the file is for, which decides the models it may use.
    pub problem: ProblemKind,
    /// The seed of [`seeded_rng`], the only source of randomness.
    pub seed: u64,
    /// The model and its parameters, `model = "..."` beside them in TOML.
    #[serde(flatten)]
    pub model: GraphModel,
    /// Integer edge weights drawn uniformly from this range, zero excluded.
    /// Every edge weighs 1 when absent. The planted models set their own
    /// weights and do not take this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<WeightRange>,
}

/// The inclusive range of [`Graph::with_random_weights`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct WeightRange {
    /// The smallest weight.
    pub min: i64,
    /// The largest weight.
    pub max: i64,
}

/// A graph model for MaxCut, VertexCover and GraphColoring, which read the
/// same edge-list file.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "model")]
pub enum GraphModel {
    /// [`Graph::erdos_renyi`] with edge probability `avg_degree / (n - 1)`.
    ErdosRenyi {
        /// Vertices.
        n: usize,
        /// Expected number of edges at a vertex.
        avg_degree: f64,
    },
    /// [`Graph::barabasi_albert`], scale-free with hubs.
    BarabasiAlbert {
        /// Vertices.
        n: usize,
        /// Edges each new vertex attaches with, half the average degree.
        m: usize,
    },
    /// [`Graph::watts_strogatz`], a rewired ring lattice.
    WattsStrogatz {
        /// Vertices.
        n: usize,
        /// Even ring degree, which every vertex keeps on average.
        k: usize,
        /// Probability that a lattice edge is rewired.
        beta: f64,
    },
    /// [`Graph::grid_torus_2d`] on the square nearest to `n` vertices,
    /// 4-regular like the toroidal G-set graphs.
    Torus2d {
        /// Vertices, rounded to the nearest `l * l` with `l >= 3`.
        n: usize,
    },
    /// [`Graph::grid_torus_3d`] on the cube nearest to `n` vertices, 6-regular.
    Torus3d {
        /// Vertices, rounded to the nearest `l³` with `l >= 3`.
        n: usize,
    },
    /// [`Graph::planted_partition`], `k`-colorable by construction.
    PlantedPartition {
        /// Vertices.
        n: usize,
        /// Hidden classes, so the chromatic number is at most `k`.
        k: usize,
        /// Expected number of edges at a vertex.
        avg_degree: f64,
    },
    /// [`PlantedMaxCut::tile_planting_2d`], MaxCut only, optimum known.
    TilePlanting2d {
        /// Vertices, rounded to the nearest `l * l` with `l` even and `>= 4`.
        n: usize,
        /// Share of class-1 plaquettes.
        p1: f64,
        /// Share of class-2 plaquettes.
        p2: f64,
        /// Share of class-3 plaquettes.
        p3: f64,
    },
    /// [`PlantedMaxCut::tile_planting_3d`], MaxCut only, optimum known.
    TilePlanting3d {
        /// Vertices, rounded to the nearest `l³` with `l` even and `>= 4`.
        n: usize,
        /// Share of voxels with two frustrated facets.
        p_2fp: f64,
        /// Share of voxels with four frustrated facets.
        p_4fp: f64,
    },
    /// [`PlantedMaxCut::wishart`] on the complete graph, MaxCut only.
    Wishart {
        /// Vertices.
        n: usize,
        /// `n - M` for the `M` columns of the Wishart matrix, so `alpha` is
        /// `(n - kernel_dim) / n`. Hardness follows this difference rather
        /// than `alpha`, so it is the parameter that keeps its meaning as `n`
        /// grows.
        kernel_dim: usize,
        /// Gaussian or discrete couplers.
        couplers: WishartCouplers,
    },
}

impl GraphModel {
    fn n(&self) -> usize {
        match *self {
            Self::ErdosRenyi { n, .. }
            | Self::BarabasiAlbert { n, .. }
            | Self::WattsStrogatz { n, .. }
            | Self::Torus2d { n }
            | Self::Torus3d { n }
            | Self::PlantedPartition { n, .. }
            | Self::TilePlanting2d { n, .. }
            | Self::TilePlanting3d { n, .. }
            | Self::Wishart { n, .. } => n,
        }
    }

    fn is_planted(&self) -> bool {
        matches!(
            self,
            Self::TilePlanting2d { .. } | Self::TilePlanting3d { .. } | Self::Wishart { .. }
        )
    }

    /// The reason these parameters cannot be generated, if any. Checked
    /// before anything is written, so a bad entry never leaves half a set.
    fn invalid(&self) -> Option<String> {
        let n = self.n();
        match *self {
            Self::ErdosRenyi { avg_degree, .. } => (n < 2
                || !(0.0..=(n - 1) as f64).contains(&avg_degree))
            .then(|| format!("needs n >= 2 and avg_degree in [0, n - 1], got n {n}")),
            Self::BarabasiAlbert { m, .. } => {
                (m == 0 || m >= n).then(|| format!("needs 0 < m < n, got m {m}, n {n}"))
            }
            Self::WattsStrogatz { k, beta, .. } => {
                (k == 0 || !k.is_multiple_of(2) || k >= n || !(0.0..=1.0).contains(&beta)).then(
                    || format!("needs an even k in (0, n) and beta in [0, 1], got k {k}, n {n}"),
                )
            }
            Self::Torus2d { .. } => (n < 9).then(|| format!("needs n >= 9, got {n}")),
            Self::Torus3d { .. } => (n < 27).then(|| format!("needs n >= 27, got {n}")),
            Self::PlantedPartition { k, avg_degree, .. } => {
                if k < 2 || k > n {
                    return Some(format!("needs 2 <= k <= n, got k {k}, n {n}"));
                }
                // The degree Graph::planted_partition reaches when it joins
                // every pair across classes.
                let inside: usize = (0..k)
                    .map(|c| n / k + usize::from(c < n % k))
                    .map(|s| s * (s - 1) / 2)
                    .sum();
                let most = 2.0 * (n * (n - 1) / 2 - inside) as f64 / n as f64;
                (!(0.0..=most).contains(&avg_degree)).then(|| {
                    format!("needs avg_degree in [0, {most}] for k {k}, n {n}, got {avg_degree}")
                })
            }
            Self::TilePlanting2d { p1, p2, p3, .. } => {
                (n < 16 || p1 < 0.0 || p2 < 0.0 || p3 < 0.0 || p1 + p2 + p3 > 1.0).then(|| {
                    format!("needs n >= 16 and p1, p2, p3 >= 0 summing to at most 1, got n {n}")
                })
            }
            Self::TilePlanting3d { p_2fp, p_4fp, .. } => {
                (n < 64 || p_2fp < 0.0 || p_4fp < 0.0 || p_2fp + p_4fp > 1.0).then(|| {
                    format!("needs n >= 64 and p_2fp, p_4fp >= 0 summing to at most 1, got n {n}")
                })
            }
            Self::Wishart { kernel_dim, .. } => (kernel_dim == 0 || kernel_dim >= n)
                .then(|| format!("needs 0 < kernel_dim < n, got kernel_dim {kernel_dim}, n {n}")),
        }
    }

    /// The graph, and for the planted models the planted cut and whether its
    /// weight is exact.
    fn build(&self, seed: u64, weights: Option<WeightRange>) -> Result<Built, OptError> {
        let rng = &mut seeded_rng(seed);
        let n = self.n();
        let graph = match *self {
            Self::ErdosRenyi { avg_degree, .. } => {
                Graph::erdos_renyi(n, avg_degree / (n - 1) as f64, rng)
            }
            Self::BarabasiAlbert { m, .. } => Graph::barabasi_albert(n, m, rng),
            Self::WattsStrogatz { k, beta, .. } => Graph::watts_strogatz(n, k, beta, rng),
            Self::Torus2d { .. } => Graph::grid_torus_2d(side(n, 2, 3, 1)),
            Self::Torus3d { .. } => Graph::grid_torus_3d(side(n, 3, 3, 1)),
            Self::PlantedPartition { k, avg_degree, .. } => {
                Graph::planted_partition(n, k, avg_degree, rng)
            }
            Self::TilePlanting2d { p1, p2, p3, .. } => {
                let p = TileProbs2d::new(p1, p2, p3);
                return planted(PlantedMaxCut::tile_planting_2d(side(n, 2, 4, 2), p, rng));
            }
            Self::TilePlanting3d { p_2fp, p_4fp, .. } => {
                let p = TileProbs3d::new(p_2fp, p_4fp);
                return planted(PlantedMaxCut::tile_planting_3d(side(n, 3, 4, 2), p, rng));
            }
            Self::Wishart {
                kernel_dim,
                couplers,
                ..
            } => {
                let alpha = (n - kernel_dim) as f64 / n as f64;
                return planted(PlantedMaxCut::wishart(n, alpha, couplers, rng));
            }
        };
        let graph = match weights {
            Some(w) => graph.with_random_weights((w.min, w.max), rng),
            None => graph,
        };
        Ok(Built {
            graph,
            planted: None,
        })
    }
}

struct Built {
    graph: Graph,
    /// The planted solution of a planted model, with its weight.
    planted: Option<Planted>,
}

struct Planted {
    cut: Vec<bool>,
    weight: f32,
    exact: bool,
}

fn planted(p: PlantedMaxCut) -> Result<Built, OptError> {
    // A discrete Wishart instance can outgrow the f32 objective, and then its
    // recorded optimum would not be one a run can reach.
    p.verify()?;
    let exact = p.has_exact_optimum();
    Ok(Built {
        planted: Some(Planted {
            cut: p.planted,
            weight: p.optimum,
            exact,
        }),
        graph: p.problem.graph,
    })
}

/// The lattice side `l` whose `l^dim` is nearest to `n`, at least `min` and a
/// multiple of `step`.
fn side(n: usize, dim: i32, min: usize, step: usize) -> usize {
    let root = (n as f64).powf(1.0 / dim as f64);
    let l = ((root / step as f64).round() as usize) * step;
    l.max(min)
}

/// One `[[instance]]` of `manifest.toml`.
#[derive(Serialize)]
struct ManifestEntry<'a> {
    file: String,
    name: &'a str,
    problem: &'a ProblemKind,
    seed: u64,
    #[serde(flatten)]
    model: &'a GraphModel,
    #[serde(skip_serializing_if = "Option::is_none")]
    weights: Option<WeightRange>,
    /// Vertices and edges of the written file, which the rounding of the
    /// lattice models and dropped isolated vertices can move away from `n`.
    vertices: usize,
    edges: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    planted_cut: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exact_optimum: Option<bool>,
}

#[derive(Serialize)]
struct Manifest<'a> {
    instance: Vec<ManifestEntry<'a>>,
}

impl GenerateConfig {
    /// Writes every instance and `manifest.toml` to [`out_dir`](Self::out_dir),
    /// reads each file back with its problem's loader, and returns the paths
    /// of the instance files in spec order.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::Config`] before writing anything when the spec is
    /// empty, two entries share a name, a name is not a plain file stem, a
    /// problem has no generator yet, a planted model names a problem other
    /// than MaxCut or carries `weights`, or a model's parameters are out of
    /// range. Returns [`OptError::Io`] when a file cannot be written, and a
    /// load error when a written file does not read back.
    pub fn generate(&self) -> Result<Vec<PathBuf>, OptError> {
        self.validate()?;
        let out = Path::new(&self.out_dir);
        std::fs::create_dir_all(out)?;
        let mut files = Vec::with_capacity(self.instances.len());
        let mut entries = Vec::with_capacity(self.instances.len());
        for spec in &self.instances {
            let built = spec.model.build(spec.seed, spec.weights)?;
            let path = out.join(format!("{}.txt", spec.name));
            built.graph.write_to_file(&path)?;
            read_back(&spec.problem, &path, &built)?;
            entries.push(ManifestEntry {
                file: format!("{}.txt", spec.name),
                name: &spec.name,
                problem: &spec.problem,
                seed: spec.seed,
                model: &spec.model,
                weights: spec.weights,
                vertices: built.graph.len(),
                edges: built.graph.num_edges(),
                planted_cut: built.planted.as_ref().map(|p| p.weight),
                exact_optimum: built.planted.as_ref().map(|p| p.exact),
            });
            files.push(path);
        }
        let manifest = format!(
            "# Written by `optopus generate`. planted_cut is the weight of the solution\n\
             # each planted instance was built around, an optimum by construction.\n\
             # Nothing in the library reads this file.\n\n{}",
            toml::to_string(&Manifest { instance: entries })?
        );
        std::fs::write(out.join("manifest.toml"), manifest)?;
        Ok(files)
    }

    fn validate(&self) -> Result<(), OptError> {
        if self.instances.is_empty() {
            return Err(OptError::Config("the spec has no [[instances]]".into()));
        }
        let mut names = std::collections::HashSet::new();
        for spec in &self.instances {
            let bad = |why: String| OptError::Config(format!("instance '{}': {why}", spec.name));
            let plain = !spec.name.is_empty()
                && spec.name != "manifest"
                && spec
                    .name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c))
                && !spec.name.starts_with('.');
            if !plain {
                return Err(bad(
                    "a name is a file stem of letters, digits, '_', '-' and '.', \
                     not 'manifest'"
                        .into(),
                ));
            }
            if !names.insert(&spec.name) {
                return Err(bad("the name is used twice".into()));
            }
            if !matches!(
                spec.problem,
                ProblemKind::MaxCut | ProblemKind::VertexCover | ProblemKind::GraphColoring
            ) {
                return Err(bad(format!(
                    "no generator for {:?} yet (MaxCut, VertexCover and GraphColoring have one)",
                    spec.problem
                )));
            }
            if spec.model.is_planted() && spec.problem != ProblemKind::MaxCut {
                return Err(bad(
                    "a planted model is a MaxCut instance built around its optimum, \
                     so its problem must be MaxCut"
                        .into(),
                ));
            }
            if spec.model.is_planted() && spec.weights.is_some() {
                return Err(bad("a planted model sets its own weights".into()));
            }
            if let Some(w) = spec.weights {
                let limit = 1 << 24;
                if w.min > w.max || (w.min, w.max) == (0, 0) || w.min < -limit || w.max > limit {
                    return Err(bad(format!(
                        "weights need min <= max, a nonzero value between them and \
                         |min|, |max| <= 2^24, got {} to {}",
                        w.min, w.max
                    )));
                }
            }
            if let Some(why) = spec.model.invalid() {
                return Err(bad(why));
            }
        }
        Ok(())
    }
}

/// Loads the written file as its problem and checks it is the graph that was
/// written, and for a planted instance that the planted cut still weighs
/// what the manifest says.
fn read_back(problem: &ProblemKind, path: &Path, built: &Built) -> Result<(), OptError> {
    let graph = match problem {
        ProblemKind::MaxCut => {
            let mc = MaxCut::load_file(path)?;
            if let Some(p) = &built.planted {
                let read = mc.calculate_cut_size(&p.cut);
                if read != p.weight {
                    return Err(OptError::Config(format!(
                        "{}: the planted cut weighs {read} read back, not the {} built",
                        path.display(),
                        p.weight
                    )));
                }
            }
            mc.graph
        }
        ProblemKind::VertexCover => VertexCover::load_file(path)?.graph,
        ProblemKind::GraphColoring => GraphColoring::load_file(path)?.graph().clone(),
        _ => unreachable!("validate admits only the graph problems"),
    };
    if graph.len() != built.graph.len() || graph.num_edges() != built.graph.num_edges() {
        return Err(OptError::Config(format!(
            "{} read back as {} vertices and {} edges, not the {} and {} written",
            path.display(),
            graph.len(),
            graph.num_edges(),
            built.graph.len(),
            built.graph.num_edges()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &str, problem: ProblemKind, model: GraphModel) -> InstanceSpec {
        InstanceSpec {
            name: name.into(),
            problem,
            seed: 7,
            model,
            weights: None,
        }
    }

    /// One small entry per model.
    fn every_model() -> Vec<InstanceSpec> {
        use GraphModel::*;
        let mut pm1 = spec(
            "er",
            ProblemKind::MaxCut,
            ErdosRenyi {
                n: 60,
                avg_degree: 5.0,
            },
        );
        pm1.weights = Some(WeightRange { min: -1, max: 1 });
        vec![
            pm1,
            spec(
                "ba",
                ProblemKind::VertexCover,
                BarabasiAlbert { n: 60, m: 2 },
            ),
            spec(
                "ws",
                ProblemKind::MaxCut,
                WattsStrogatz {
                    n: 60,
                    k: 4,
                    beta: 0.2,
                },
            ),
            spec("t2", ProblemKind::GraphColoring, Torus2d { n: 60 }),
            spec("t3", ProblemKind::MaxCut, Torus3d { n: 60 }),
            spec(
                "pp",
                ProblemKind::GraphColoring,
                PlantedPartition {
                    n: 60,
                    k: 3,
                    avg_degree: 6.0,
                },
            ),
            spec(
                "tp2",
                ProblemKind::MaxCut,
                TilePlanting2d {
                    n: 64,
                    p1: 0.35,
                    p2: 0.0,
                    p3: 0.0,
                },
            ),
            spec(
                "tp3",
                ProblemKind::MaxCut,
                TilePlanting3d {
                    n: 64,
                    p_2fp: 0.125,
                    p_4fp: 0.125,
                },
            ),
            spec(
                "wp",
                ProblemKind::MaxCut,
                Wishart {
                    n: 40,
                    kernel_dim: 10,
                    couplers: WishartCouplers::Gaussian,
                },
            ),
        ]
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("optopus_generate_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn config(dir: &Path, instances: Vec<InstanceSpec>) -> GenerateConfig {
        GenerateConfig {
            out_dir: dir.display().to_string(),
            instances,
        }
    }

    #[test]
    fn every_model_writes_a_file_that_reads_back_and_repeats_byte_for_byte() {
        let (a, b) = (temp_dir("a"), temp_dir("b"));
        let files_a = config(&a, every_model()).generate().unwrap();
        let files_b = config(&b, every_model()).generate().unwrap();
        assert_eq!(files_a.len(), every_model().len());
        for (fa, fb) in files_a.iter().zip(&files_b) {
            let (ba, bb) = (std::fs::read(fa).unwrap(), std::fs::read(fb).unwrap());
            assert_eq!(ba, bb, "{} differs between two runs", fa.display());
        }
        let manifest: toml::Value =
            toml::from_str(&std::fs::read_to_string(a.join("manifest.toml")).unwrap()).unwrap();
        let entries = manifest["instance"].as_array().unwrap();
        assert_eq!(entries.len(), files_a.len());
        // Only the planted models record a planted cut.
        for e in entries {
            let planted = ["tp2", "tp3", "wp"].contains(&e["name"].as_str().unwrap());
            assert_eq!(e.get("planted_cut").is_some(), planted, "{e:?}");
        }
        std::fs::remove_dir_all(&a).unwrap();
        std::fs::remove_dir_all(&b).unwrap();
    }

    #[test]
    fn the_planted_cut_in_the_manifest_is_the_cut_of_the_written_file() {
        let dir = temp_dir("planted");
        let models = every_model();
        let tp2 = models.into_iter().find(|s| s.name == "tp2").unwrap();
        config(&dir, vec![tp2.clone()]).generate().unwrap();
        let manifest: toml::Value =
            toml::from_str(&std::fs::read_to_string(dir.join("manifest.toml")).unwrap()).unwrap();
        let recorded = manifest["instance"][0]["planted_cut"].as_float().unwrap() as f32;
        let built = tp2.model.build(tp2.seed, None).unwrap();
        let planted = built.planted.unwrap();
        let mc = MaxCut::load_file(dir.join("tp2.txt")).unwrap();
        assert_eq!(mc.calculate_cut_size(&planted.cut), recorded);
        assert!(planted.exact);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lattice_models_round_n_to_a_side() {
        assert_eq!(side(800, 2, 3, 1), 28);
        assert_eq!(side(4, 2, 3, 1), 3);
        assert_eq!(side(800, 2, 4, 2), 28);
        assert_eq!(side(800, 3, 4, 2), 10);
        assert_eq!(side(10, 3, 4, 2), 4);
    }

    #[test]
    fn a_bad_entry_is_refused_before_anything_is_written() {
        use GraphModel::*;
        let er = |n, avg_degree| ErdosRenyi { n, avg_degree };
        let mut weighted_planted = every_model().into_iter().find(|s| s.name == "tp2").unwrap();
        weighted_planted.weights = Some(WeightRange { min: 1, max: 3 });
        let mut zero_weights = spec("z", ProblemKind::MaxCut, er(10, 2.0));
        zero_weights.weights = Some(WeightRange { min: 0, max: 0 });
        let cases: Vec<(Vec<InstanceSpec>, &str)> = vec![
            (vec![], "no [[instances]]"),
            (
                vec![
                    spec("x", ProblemKind::MaxCut, er(10, 2.0)),
                    spec("x", ProblemKind::MaxCut, er(10, 2.0)),
                ],
                "used twice",
            ),
            (
                vec![spec("../x", ProblemKind::MaxCut, er(10, 2.0))],
                "file stem",
            ),
            (
                vec![spec("manifest", ProblemKind::MaxCut, er(10, 2.0))],
                "file stem",
            ),
            (
                vec![spec("x", ProblemKind::Tsp, er(10, 2.0))],
                "no generator",
            ),
            (
                vec![spec("x", ProblemKind::VertexCover, Torus2d { n: 64 })],
                "",
            ),
            (
                vec![spec(
                    "x",
                    ProblemKind::VertexCover,
                    TilePlanting2d {
                        n: 64,
                        p1: 0.3,
                        p2: 0.0,
                        p3: 0.0,
                    },
                )],
                "must be MaxCut",
            ),
            (vec![weighted_planted], "own weights"),
            (vec![zero_weights], "nonzero"),
            (
                vec![spec("x", ProblemKind::MaxCut, er(10, 9.5))],
                "avg_degree",
            ),
            (
                vec![spec(
                    "x",
                    ProblemKind::GraphColoring,
                    PlantedPartition {
                        n: 9,
                        k: 3,
                        avg_degree: 6.5,
                    },
                )],
                "avg_degree",
            ),
            (
                vec![spec(
                    "x",
                    ProblemKind::MaxCut,
                    Wishart {
                        n: 10,
                        kernel_dim: 10,
                        couplers: WishartCouplers::Gaussian,
                    },
                )],
                "kernel_dim",
            ),
        ];
        for (instances, expected) in cases {
            let dir = temp_dir("bad");
            let result = config(&dir, instances.clone()).generate();
            if expected.is_empty() {
                // The control case, a valid entry that generates.
                assert!(result.is_ok(), "{result:?}");
                std::fs::remove_dir_all(&dir).unwrap();
                continue;
            }
            let err = result.unwrap_err().to_string();
            assert!(err.contains(expected), "{err} lacks '{expected}'");
            assert!(!dir.exists(), "a refused spec wrote {}", dir.display());
        }
    }
}
