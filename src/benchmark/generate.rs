//! Instance files from a TOML spec, written for the benchmark to read back.

use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::problems::ProblemKind;
use crate::building_blocks::instance::{
    Graph, MAX_EXACT_F32_INT, planted_partition_max_degree, seeded_rng,
};
use crate::error::OptError;
use crate::problem::{MaxCut, PlantedMaxCut, TileProbs2d, TileProbs3d, WishartCouplers};

/// A set of instances to generate, read from a TOML file.
///
/// Each entry names its problem, a seed, a model and a vertex count `n`.
/// Every other parameter of a model is a quantity that stays meaningful as
/// `n` grows (an average degree rather than an edge probability), so one entry
/// with a larger `n` gives a larger instance of the same kind. The same spec
/// always writes the same bytes.
///
/// [`generate`](Self::generate) writes `<out_dir>/<name>.txt` for each entry
/// and `<out_dir>/manifest.toml`, which records every instance's parameters,
/// its actual size and, for the planted MaxCut models, the cut of the planted
/// solution.
///
/// # Examples
///
/// ```
/// use optopus::benchmark::GenerateSpec;
///
/// let dir = std::env::temp_dir().join(format!("optopus_generate_doc_{}", std::process::id()));
/// let text = format!(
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
/// let spec: GenerateSpec = toml::from_str(&text).unwrap();
/// let files = spec.generate().unwrap();
/// assert_eq!(files, vec![dir.join("er_d6.txt")]);
/// assert!(dir.join("manifest.toml").exists());
/// # std::fs::remove_dir_all(&dir).unwrap();
/// ```
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerateSpec {
    /// The directory the instance files and `manifest.toml` are written to,
    /// created if missing. A relative path is taken from the working directory.
    pub out_dir: String,
    /// The instances to write. At least one.
    pub instances: Vec<InstanceSpec>,
}

/// One instance of a [`GenerateSpec`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstanceSpec {
    /// The file stem, so the instance is written to `<out_dir>/<name>.txt`.
    pub name: String,
    /// The problem the file is for, which decides the models it may use.
    pub problem: ProblemKind,
    /// The seed of [`seeded_rng`], the only source of randomness.
    pub seed: u64,
    /// Vertices. The lattice models round it to the nearest side they take.
    pub n: usize,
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
/// same edge-list file. The vertex count is [`InstanceSpec::n`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "model")]
pub enum GraphModel {
    /// [`Graph::erdos_renyi`] with edge probability `avg_degree / (n - 1)`.
    ErdosRenyi {
        /// Expected number of edges at a vertex.
        avg_degree: f64,
    },
    /// [`Graph::barabasi_albert`], scale-free with hubs.
    BarabasiAlbert {
        /// Edges each new vertex attaches with, half the average degree.
        m: usize,
    },
    /// [`Graph::watts_strogatz`], a rewired ring lattice.
    WattsStrogatz {
        /// Even ring degree, which every vertex keeps on average.
        k: usize,
        /// Probability that a lattice edge is rewired.
        beta: f64,
    },
    /// [`Graph::grid_torus_2d`], 4-regular like the toroidal G-set graphs, on
    /// the side `l >= 3` whose `l * l` is nearest to `n`.
    Torus2d,
    /// [`Graph::grid_torus_3d`], 6-regular, on the side `l >= 3` whose `l³`
    /// is nearest to `n`.
    Torus3d,
    /// [`Graph::planted_partition`], `k`-colorable by construction.
    PlantedPartition {
        /// Hidden classes, so the chromatic number is at most `k`.
        k: usize,
        /// Expected number of edges at a vertex.
        avg_degree: f64,
    },
    /// [`PlantedMaxCut::tile_planting_2d`], MaxCut only, on an even side of
    /// at least 4.
    TilePlanting2d {
        /// Share of class-1 plaquettes.
        p1: f64,
        /// Share of class-2 plaquettes.
        p2: f64,
        /// Share of class-3 plaquettes.
        p3: f64,
    },
    /// [`PlantedMaxCut::tile_planting_3d`], MaxCut only, on an even side of
    /// at least 4.
    TilePlanting3d {
        /// Share of voxels with two frustrated facets.
        p_2fp: f64,
        /// Share of voxels with four frustrated facets.
        p_4fp: f64,
    },
    /// [`PlantedMaxCut::wishart`] on the complete graph, MaxCut only.
    Wishart {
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
    fn is_planted(&self) -> bool {
        matches!(
            self,
            Self::TilePlanting2d { .. } | Self::TilePlanting3d { .. } | Self::Wishart { .. }
        )
    }

    /// The reason these parameters at `n` vertices cannot be generated, if
    /// any. Checked before anything is built, so the library constructors'
    /// panics are never reached from a spec.
    fn why_invalid(&self, n: usize) -> Option<String> {
        match *self {
            Self::ErdosRenyi { avg_degree } => (n < 2
                || !(0.0..=(n - 1) as f64).contains(&avg_degree))
            .then(|| format!("needs n >= 2 and avg_degree in [0, n - 1], got n {n}")),
            Self::BarabasiAlbert { m } => {
                (m == 0 || m >= n).then(|| format!("needs 0 < m < n, got m {m}, n {n}"))
            }
            Self::WattsStrogatz { k, beta } => {
                (k == 0 || !k.is_multiple_of(2) || k >= n || !(0.0..=1.0).contains(&beta)).then(
                    || format!("needs an even k in (0, n) and beta in [0, 1], got k {k}, n {n}"),
                )
            }
            Self::Torus2d => (n < 9).then(|| format!("needs n >= 9, got {n}")),
            Self::Torus3d => (n < 27).then(|| format!("needs n >= 27, got {n}")),
            Self::PlantedPartition { k, avg_degree } => {
                if k < 2 || k > n {
                    return Some(format!("needs 2 <= k <= n, got k {k}, n {n}"));
                }
                let most = planted_partition_max_degree(n, k);
                (!(0.0..=most).contains(&avg_degree)).then(|| {
                    format!("needs avg_degree in [0, {most}] for k {k}, n {n}, got {avg_degree}")
                })
            }
            // Written as negations so that a NaN share is refused too.
            Self::TilePlanting2d { p1, p2, p3 } => {
                (n < 16 || !(p1 >= 0.0 && p2 >= 0.0 && p3 >= 0.0 && p1 + p2 + p3 <= 1.0)).then(
                    || format!("needs n >= 16 and p1, p2, p3 >= 0 summing to at most 1, got n {n}"),
                )
            }
            Self::TilePlanting3d { p_2fp, p_4fp } => {
                (n < 64 || !(p_2fp >= 0.0 && p_4fp >= 0.0 && p_2fp + p_4fp <= 1.0)).then(|| {
                    format!("needs n >= 64 and p_2fp, p_4fp >= 0 summing to at most 1, got n {n}")
                })
            }
            Self::Wishart { kernel_dim, .. } => (kernel_dim == 0 || kernel_dim >= n)
                .then(|| format!("needs 0 < kernel_dim < n, got kernel_dim {kernel_dim}, n {n}")),
        }
    }
}

/// The solution a planted model was built around, as the manifest records it.
#[derive(Serialize)]
struct Planted {
    #[serde(skip)]
    cut: Vec<bool>,
    planted_cut: f32,
    exact_optimum: bool,
}

impl InstanceSpec {
    /// The reason this entry cannot be generated, if any.
    fn why_invalid(&self) -> Option<String> {
        let plain = !self.name.is_empty()
            && self.name != "manifest"
            && !self.name.starts_with('.')
            && self
                .name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c));
        if !plain {
            return Some(
                "a name is a file stem of letters, digits, '_', '-' and '.', not 'manifest'".into(),
            );
        }
        if !matches!(
            self.problem,
            ProblemKind::MaxCut | ProblemKind::VertexCover | ProblemKind::GraphColoring
        ) {
            return Some(format!(
                "no generator for {:?} yet (MaxCut, VertexCover and GraphColoring have one)",
                self.problem
            ));
        }
        if self.model.is_planted()
            && (self.problem != ProblemKind::MaxCut || self.weights.is_some())
        {
            return Some(
                "a planted model is a MaxCut instance built around its optimum, so its problem \
                 must be MaxCut and it sets its own weights"
                    .into(),
            );
        }
        if let Some(WeightRange { min, max }) = self.weights {
            let limit = MAX_EXACT_F32_INT as i64;
            if min > max || (min, max) == (0, 0) || min < -limit || max > limit {
                return Some(format!(
                    "weights need min <= max, a nonzero value between them and \
                     |min|, |max| <= 2^24, got {min} to {max}"
                ));
            }
        }
        self.model.why_invalid(self.n)
    }

    /// The graph, and for the planted models the solution it was built around.
    fn build(&self) -> Result<(Graph, Option<Planted>), OptError> {
        let rng = &mut seeded_rng(self.seed);
        let n = self.n;
        let graph = match self.model {
            GraphModel::ErdosRenyi { avg_degree } => {
                Graph::erdos_renyi(n, avg_degree / (n - 1) as f64, rng)
            }
            GraphModel::BarabasiAlbert { m } => Graph::barabasi_albert(n, m, rng),
            GraphModel::WattsStrogatz { k, beta } => Graph::watts_strogatz(n, k, beta, rng),
            GraphModel::Torus2d => Graph::grid_torus_2d(side(n, 2, 1)),
            GraphModel::Torus3d => Graph::grid_torus_3d(side(n, 3, 1)),
            GraphModel::PlantedPartition { k, avg_degree } => {
                let p = avg_degree / planted_partition_max_degree(n, k);
                Graph::planted_partition(n, k, p, rng)
            }
            GraphModel::TilePlanting2d { p1, p2, p3 } => {
                let p = TileProbs2d::new(p1, p2, p3);
                return planted(PlantedMaxCut::tile_planting_2d(side(n, 2, 2), p, rng));
            }
            GraphModel::TilePlanting3d { p_2fp, p_4fp } => {
                let p = TileProbs3d::new(p_2fp, p_4fp);
                return planted(PlantedMaxCut::tile_planting_3d(side(n, 3, 2), p, rng));
            }
            GraphModel::Wishart {
                kernel_dim,
                couplers,
            } => {
                let alpha = (n - kernel_dim) as f64 / n as f64;
                return planted(PlantedMaxCut::wishart(n, alpha, couplers, rng));
            }
        };
        let graph = match self.weights {
            Some(w) => graph.with_random_weights((w.min, w.max), rng),
            None => graph,
        };
        Ok((graph, None))
    }
}

fn planted(p: PlantedMaxCut) -> Result<(Graph, Option<Planted>), OptError> {
    // A discrete Wishart instance can outgrow the f32 objective, and then its
    // recorded optimum would not be one a run can reach.
    p.verify()?;
    let exact_optimum = p.has_exact_optimum();
    let planted = Planted {
        cut: p.planted,
        planted_cut: p.optimum,
        exact_optimum,
    };
    Ok((p.problem.graph, Some(planted)))
}

/// The lattice side `l`, a multiple of `step`, whose `l^dim` is nearest to
/// `n`. The smallest `n` each lattice model accepts rounds to its smallest
/// side.
fn side(n: usize, dim: u32, step: usize) -> usize {
    let below = ((n as f64).powf(1.0 / dim as f64) / step as f64).floor() as usize * step;
    let gap = |l: usize| l.pow(dim).abs_diff(n);
    if gap(below + step) < gap(below) {
        below + step
    } else {
        below
    }
}

/// One `[[instance]]` of `manifest.toml`.
#[derive(Serialize)]
struct ManifestEntry<'a> {
    file: String,
    #[serde(flatten)]
    spec: &'a InstanceSpec,
    /// Vertices and edges of the written file, which the rounding of the
    /// lattice models and dropped isolated vertices can move away from `n`.
    vertices: usize,
    edges: usize,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    planted: Option<&'a Planted>,
}

#[derive(Serialize)]
struct Manifest<'a> {
    instance: Vec<ManifestEntry<'a>>,
}

impl GenerateSpec {
    /// Builds every instance (in parallel, each from its own seed), then
    /// writes them and `manifest.toml` to [`out_dir`](Self::out_dir), reads
    /// each file back, and returns the paths of the instance files in spec
    /// order.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::Config`] before writing anything when the spec is
    /// empty, two entries share a name, a name is not a plain file stem, a
    /// problem has no generator yet, a planted model names a problem other
    /// than MaxCut or carries `weights`, or a model's parameters are out of
    /// range. Also before writing anything, returns the error of
    /// [`PlantedMaxCut::verify`] when a planted instance's optimum does not
    /// survive the `f32` objective. Returns [`OptError::Io`] when a file
    /// cannot be written, and a load error when a written file does not read
    /// back.
    pub fn generate(&self) -> Result<Vec<PathBuf>, OptError> {
        self.validate()?;
        let built = self
            .instances
            .par_iter()
            .map(InstanceSpec::build)
            .collect::<Result<Vec<_>, _>>()?;
        let out = Path::new(&self.out_dir);
        std::fs::create_dir_all(out)?;
        // A run that fails halfway must not leave an older manifest describing
        // the new files.
        let manifest_path = out.join("manifest.toml");
        if manifest_path.exists() {
            std::fs::remove_file(&manifest_path)?;
        }
        let mut files = Vec::with_capacity(self.instances.len());
        let mut entries = Vec::with_capacity(self.instances.len());
        for (spec, (graph, planted)) in self.instances.iter().zip(&built) {
            let file = format!("{}.txt", spec.name);
            let path = out.join(&file);
            graph.write_to_file(&path)?;
            read_back(&path, graph, planted.as_ref())?;
            entries.push(ManifestEntry {
                file,
                spec,
                vertices: graph.len(),
                edges: graph.num_edges(),
                planted: planted.as_ref(),
            });
            files.push(path);
        }
        let manifest = format!(
            "# Written by `optopus generate`. planted_cut is the weight of the solution\n\
             # each planted instance was built around, an optimum by construction.\n\
             # Nothing in the library reads this file.\n\n{}",
            toml::to_string(&Manifest { instance: entries })?
        );
        std::fs::write(manifest_path, manifest)?;
        Ok(files)
    }

    fn validate(&self) -> Result<(), OptError> {
        if self.instances.is_empty() {
            return Err(OptError::Config("the spec has no [[instances]]".into()));
        }
        let mut names = std::collections::HashSet::new();
        for spec in &self.instances {
            // Case-insensitive file systems would write two such names to one file.
            let why = if names.insert(spec.name.to_ascii_lowercase()) {
                spec.why_invalid()
            } else {
                Some("the name is used twice (names are compared ignoring case)".into())
            };
            if let Some(why) = why {
                return Err(OptError::Config(format!("instance '{}': {why}", spec.name)));
            }
        }
        Ok(())
    }
}

/// Reads the written file back, which MaxCut, VertexCover and GraphColoring
/// all load through [`Graph::load_file`], and checks it is the graph that was
/// written, and for a planted instance that the planted cut still weighs what
/// the manifest says.
fn read_back(path: &Path, written: &Graph, planted: Option<&Planted>) -> Result<(), OptError> {
    let graph = Graph::load_file(path)?;
    if graph.len() != written.len() || graph.num_edges() != written.num_edges() {
        return Err(OptError::Config(format!(
            "{} read back as {} vertices and {} edges, not the {} and {} written",
            path.display(),
            graph.len(),
            graph.num_edges(),
            written.len(),
            written.num_edges()
        )));
    }
    if let Some(p) = planted {
        let read = MaxCut::new(graph).calculate_cut_size(&p.cut);
        if read != p.planted_cut {
            return Err(OptError::Config(format!(
                "{}: the planted cut weighs {read} read back, not the {} built",
                path.display(),
                p.planted_cut
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One small entry per model, written as a user writes a spec.
    const EVERY_MODEL: &str = r#"
        [[instances]]
        name = "er"
        problem = "MaxCut"
        seed = 7
        model = "ErdosRenyi"
        n = 60
        avg_degree = 5.0
        weights = { min = -1, max = 1 }

        [[instances]]
        name = "ba"
        problem = "VertexCover"
        seed = 7
        model = "BarabasiAlbert"
        n = 60
        m = 2

        [[instances]]
        name = "ws"
        problem = "MaxCut"
        seed = 7
        model = "WattsStrogatz"
        n = 60
        k = 4
        beta = 0.2

        [[instances]]
        name = "t2"
        problem = "GraphColoring"
        seed = 7
        model = "Torus2d"
        n = 60

        [[instances]]
        name = "t3"
        problem = "MaxCut"
        seed = 7
        model = "Torus3d"
        n = 60

        [[instances]]
        name = "pp"
        problem = "GraphColoring"
        seed = 7
        model = "PlantedPartition"
        n = 60
        k = 3
        avg_degree = 6.0

        [[instances]]
        name = "tp2"
        problem = "MaxCut"
        seed = 7
        model = "TilePlanting2d"
        n = 64
        p1 = 0.35
        p2 = 0.0
        p3 = 0.0

        [[instances]]
        name = "tp3"
        problem = "MaxCut"
        seed = 7
        model = "TilePlanting3d"
        n = 64
        p_2fp = 0.125
        p_4fp = 0.125

        [[instances]]
        name = "wp"
        problem = "MaxCut"
        seed = 7
        model = "Wishart"
        n = 40
        kernel_dim = 10
        couplers = "Gaussian"
    "#;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("optopus_generate_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// The spec with these `[[instances]]` tables, writing to `dir`.
    fn spec_in(dir: &Path, instances: &str) -> GenerateSpec {
        let text = format!("out_dir = {:?}\n{instances}", dir.display().to_string());
        toml::from_str(&text).unwrap()
    }

    #[test]
    fn every_model_writes_a_file_that_reads_back_and_repeats_byte_for_byte() {
        let (a, b) = (temp_dir("a"), temp_dir("b"));
        let files_a = spec_in(&a, EVERY_MODEL).generate().unwrap();
        let files_b = spec_in(&b, EVERY_MODEL).generate().unwrap();
        assert_eq!(files_a.len(), 9);
        for (fa, fb) in files_a.iter().zip(&files_b) {
            let (ba, bb) = (std::fs::read(fa).unwrap(), std::fs::read(fb).unwrap());
            assert_eq!(ba, bb, "{} differs between two runs", fa.display());
        }
        let manifest: toml::Value =
            toml::from_str(&std::fs::read_to_string(a.join("manifest.toml")).unwrap()).unwrap();
        let entries = manifest["instance"].as_array().unwrap();
        assert_eq!(entries.len(), files_a.len());
        for e in entries {
            // Only the planted models record a planted cut, and the lattices
            // record the size they rounded n to.
            let name = e["name"].as_str().unwrap();
            let planted = ["tp2", "tp3", "wp"].contains(&name);
            assert_eq!(e.get("planted_cut").is_some(), planted, "{e:?}");
            assert_eq!(e.get("exact_optimum").is_some(), planted, "{e:?}");
            if name == "t3" {
                assert_eq!(e["vertices"].as_integer(), Some(64));
            }
        }
        std::fs::remove_dir_all(&a).unwrap();
        std::fs::remove_dir_all(&b).unwrap();
    }

    #[test]
    fn lattice_models_round_n_to_a_side() {
        assert_eq!(side(800, 2, 1), 28);
        assert_eq!(side(800, 2, 2), 28);
        assert_eq!(side(800, 3, 2), 10);
        // Nearest in size, not in root: 27 is nearer 43 than 64 is, and 16 nearer 25 than 36.
        assert_eq!(side(43, 3, 1), 3);
        assert_eq!(side(25, 2, 2), 4);
        // The smallest n each lattice model accepts gives its smallest side,
        // 3 for the tori and 4 for tile planting.
        assert_eq!(side(9, 2, 1), 3);
        assert_eq!(side(27, 3, 1), 3);
        assert_eq!(side(16, 2, 2), 4);
        assert_eq!(side(64, 3, 2), 4);
    }

    #[test]
    fn a_bad_entry_is_refused_before_anything_is_written() {
        let entry = |name: &str, problem: &str, rest: &str| {
            format!("[[instances]]\nname = {name:?}\nproblem = {problem:?}\nseed = 1\n{rest}\n")
        };
        let er = "model = \"ErdosRenyi\"\nn = 10\navg_degree = 2.0";
        let tile = "model = \"TilePlanting2d\"\nn = 64\np1 = 0.3\np2 = 0.0\np3 = 0.0";
        let cases = [
            ("instances = []".to_string(), "no [[instances]]"),
            (
                entry("x", "MaxCut", er) + &entry("x", "MaxCut", er),
                "used twice",
            ),
            (
                entry("G1", "MaxCut", er) + &entry("g1", "MaxCut", er),
                "used twice",
            ),
            (
                entry(
                    "x",
                    "MaxCut",
                    "model = \"TilePlanting2d\"\nn = 64\np1 = nan\np2 = 0.0\np3 = 0.0",
                ),
                "p1, p2, p3",
            ),
            (entry("../x", "MaxCut", er), "file stem"),
            (entry("manifest", "MaxCut", er), "file stem"),
            (entry("x", "Tsp", er), "no generator"),
            (entry("x", "VertexCover", tile), "must be MaxCut"),
            (
                entry(
                    "x",
                    "MaxCut",
                    &format!("{tile}\nweights = {{ min = 1, max = 3 }}"),
                ),
                "own weights",
            ),
            (
                entry(
                    "x",
                    "MaxCut",
                    &format!("{er}\nweights = {{ min = 0, max = 0 }}"),
                ),
                "nonzero",
            ),
            (
                entry(
                    "x",
                    "MaxCut",
                    "model = \"ErdosRenyi\"\nn = 10\navg_degree = 9.5",
                ),
                "avg_degree",
            ),
            (
                entry(
                    "x",
                    "GraphColoring",
                    "model = \"PlantedPartition\"\nn = 9\nk = 3\navg_degree = 6.5",
                ),
                "avg_degree",
            ),
            (
                entry(
                    "x",
                    "MaxCut",
                    "model = \"Wishart\"\nn = 10\nkernel_dim = 10\ncouplers = \"Gaussian\"",
                ),
                "kernel_dim",
            ),
        ];
        for (instances, expected) in cases {
            let dir = temp_dir("bad");
            let err = spec_in(&dir, &instances)
                .generate()
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "{err} lacks '{expected}'");
            assert!(!dir.exists(), "a refused spec wrote {}", dir.display());
        }
    }

    #[test]
    fn planted_partition_accepts_the_largest_degree_it_reports() {
        let most = planted_partition_max_degree(9, 3);
        let dir = temp_dir("pp_most");
        let spec = format!(
            "[[instances]]\nname = \"pp\"\nproblem = \"GraphColoring\"\nseed = 1\n\
             model = \"PlantedPartition\"\nn = 9\nk = 3\navg_degree = {most:?}\n"
        );
        spec_in(&dir, &spec).generate().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
