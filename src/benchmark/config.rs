//! TOML-facing configuration types and config validation.

use serde::{Deserialize, Serialize};

use super::problems::ProblemKind;
use crate::error::OptError;
use crate::heuristic::StopCondition;

// ---------------------------------------------------------------------------
// Config types (Deserialize + Serialize) — used as input from a TOML file
// ---------------------------------------------------------------------------

/// Stop condition as expressed in a config file (duration in seconds instead of `Duration`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StopConditionConfig {
    /// Maximum number of iterations to run the heuristic.
    pub max_iteration: Option<u64>,
    /// Maximum wall-clock time to run the heuristic, in seconds.
    pub max_duration_secs: Option<f64>,
    /// Maximum number of iterations without improvement to run the heuristic.
    pub max_failed_update: Option<u64>,
}

impl StopConditionConfig {
    /// The [`StopCondition`] this stands for, the seconds read as a
    /// [`Duration`](std::time::Duration).
    pub fn to_stop_condition(&self) -> StopCondition {
        StopCondition::new(
            self.max_iteration,
            self.max_duration_secs
                .map(std::time::Duration::from_secs_f64),
            self.max_failed_update,
        )
    }
}

/// Neighborhood move type used in config files.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum NeighborKind {
    /// Changes one variable, a bit or, on GraphColoring, a vertex's color.
    Flip,
    /// Exchanges two elements, values, positions or items.
    Swap,
    /// Reverses a segment of a tour or a route.
    TwoOpt,
    /// Moves one element to another position, bin or route.
    Relocate,
}

/// Heuristic configuration as expressed in a config file.
///
/// Internally tagged by `kind`, so a TOML entry looks like:
///
/// ```toml
/// [[heuristics]]
/// kind = "TabuSearch"
/// neighbor = "Flip"
/// tabu_tenure = [5, 10]
///
/// [heuristics.stop_condition]
/// max_iteration = 100000
/// ```
///
/// Missing required fields and unknown `kind` values are rejected at parse
/// time. The problem type is inferred from the instance being benchmarked and
/// does not need to be specified here.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum HeuristicConfig {
    /// Best-improvement descent to the first local optimum. Its
    /// `max_failed_update` is forced to 1, so it stops there.
    LocalSearch {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Takes the best non-tabu move each iteration, a tabu one only when it
    /// beats the best solution.
    TabuSearch {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// Tabu tenure range `(min, max)` in iterations.
        tabu_tenure: (u64, u64),
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Simulated annealing with geometric cooling.
    SimulatedAnnealing {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// Starting temperature `T`.
        initial_temperature: f64,
        /// Multiplied into `T` after every step.
        cooling_rate: f64,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Accepts a random move no worse than the objective `history_length`
    /// iterations ago.
    LateAcceptanceHillClimbing {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// How far back the acceptance compares. Must be >= 1.
        history_length: usize,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Keeps the best `beam_width` candidates of every expanded neighborhood.
    BeamSearch {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// Number of candidates kept per step. Must be >= 1.
        beam_width: usize,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Uniform random walk with unconditional acceptance; useful as a shake /
    /// perturbation step inside a meta-heuristic. Always give it a
    /// `stop_condition` (e.g. `max_iteration`), an empty one never terminates.
    RandomWalk {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// REINFORCE policy-gradient move selection.
    ReinforcementLearningSearch {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// Learning rate (0.0 = evaluation mode). Default: 0.01.
        #[serde(skip_serializing_if = "Option::is_none")]
        learning_rate: Option<f64>,
        /// Deprecated and ignored (single-step REINFORCE has no discount
        /// factor); accepted for config compatibility, warns at build time.
        #[serde(skip_serializing_if = "Option::is_none")]
        discount: Option<f64>,
        /// Softmax temperature. Default: 1.0.
        #[serde(skip_serializing_if = "Option::is_none")]
        softmax_temperature: Option<f64>,
        /// Reward shaping strategy: `"Raw"`, `"Normalized"` (default), `"BestImprovement"`.
        #[serde(skip_serializing_if = "Option::is_none")]
        reward_shaping: Option<String>,
        /// Pre-trained policy weights (`NUM_FEATURES` = 21 elements).
        #[serde(skip_serializing_if = "Option::is_none")]
        policy_weights: Option<Vec<f64>>,
        /// Max candidate moves sampled (before evaluation) per step.
        #[serde(skip_serializing_if = "Option::is_none")]
        max_candidates: Option<usize>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Breakout Local Search (MaxCut only).
    BreakoutLocalSearch {
        /// Tabu tenure range `(min, max)` in iterations, the same meaning it
        /// has under `TabuSearch`. The Max-Cut paper counts its `γ` twice, so a
        /// range written in the paper's terms is doubled here, `[3, |V|/10]`
        /// becomes `[6, |V|/5]`.
        tabu_tenure: (u64, u64),
        /// Period of the `omega` counter before it resets.
        t: u64,
        /// Initial perturbation length.
        l0: u64,
        /// Minimum probability of a directed perturbation.
        p0: f64,
        /// Fraction of directed perturbations that flip rather than swap.
        q: f64,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Population Annealing Monte Carlo. Runs on any problem whose solution
    /// implements `Evaluate`.
    PopulationAnnealing {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// Number of replicas `R` (>= 2).
        population_size: usize,
        /// Starting inverse temperature. Default: 0.1.
        #[serde(skip_serializing_if = "Option::is_none")]
        initial_beta: Option<f64>,
        /// Inverse-temperature increment per step. Default: 0.02.
        #[serde(skip_serializing_if = "Option::is_none")]
        delta_beta: Option<f64>,
        /// Metropolis sweeps per replica per step. Default: 50.
        #[serde(skip_serializing_if = "Option::is_none")]
        sweeps_per_step: Option<usize>,
        /// Reset `β` to `initial_beta` every this many steps. Default: 400
        /// (set to 0 to disable resets).
        #[serde(skip_serializing_if = "Option::is_none")]
        reset_period: Option<usize>,
        /// Moves proposed in one sweep. Default: the size of `neighbor`'s
        /// neighborhood, counted once per episode.
        #[serde(skip_serializing_if = "Option::is_none")]
        sweep_length: Option<usize>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Parallel tempering (replica exchange) over any problem's `neighbor`.
    ParallelTempering {
        /// The move it searches with. The valid values depend on the problem.
        neighbor: NeighborKind,
        /// Number of replicas on the temperature ladder (>= 2).
        num_replicas: usize,
        /// Inverse temperature of the hottest replica. Default: 0.1.
        #[serde(skip_serializing_if = "Option::is_none")]
        beta_min: Option<f64>,
        /// Inverse temperature of the coldest replica. Default: 5.0.
        #[serde(skip_serializing_if = "Option::is_none")]
        beta_max: Option<f64>,
        /// Metropolis sweeps per replica between exchanges. Default: 1.
        #[serde(skip_serializing_if = "Option::is_none")]
        sweeps_per_exchange: Option<usize>,
        /// Moves proposed in one sweep. Default: the size of `neighbor`'s
        /// neighborhood, counted once per episode.
        #[serde(skip_serializing_if = "Option::is_none")]
        sweep_length: Option<usize>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Lin-Kernighan-Helsgaun (TSP only).
    LinKernighanHelsgaun {
        /// Candidate neighbors per city. Default: 5.
        #[serde(skip_serializing_if = "Option::is_none")]
        num_neighbors: Option<usize>,
        /// Max LK move depth. Default: 5.
        #[serde(skip_serializing_if = "Option::is_none")]
        max_depth: Option<usize>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Adaptive Large Neighborhood Search (VRP, TSP, FlowShop and BinPacking).
    AdaptiveLargeNeighborhoodSearch {
        /// Fraction of elements ruined each iteration. Default: 0.15.
        #[serde(skip_serializing_if = "Option::is_none")]
        removal_fraction: Option<f64>,
        /// Geometric cooling factor applied per iteration. Default: 0.9995.
        #[serde(skip_serializing_if = "Option::is_none")]
        cooling_rate: Option<f64>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Iterated Greedy (FlowShop).
    IteratedGreedy {
        /// Elements taken out and put back each iteration (`d`). Default: 4.
        #[serde(skip_serializing_if = "Option::is_none")]
        removal_count: Option<usize>,
        /// Scales the acceptance temperature (`T`). Default: 0.4.
        #[serde(skip_serializing_if = "Option::is_none")]
        temperature_factor: Option<f64>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// One GRASP construction (TSP, VRP, FlowShop, BinPacking). GRASP is
    /// `Iterated` with this as `steps[1]`.
    GreedyRandomizedConstruction {
        /// Width of the restricted candidate list, in `[0, 1]`. Default: 0.2.
        #[serde(skip_serializing_if = "Option::is_none")]
        alpha: Option<f64>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Slack Induction by String Removals (VRP only).
    SlackInductionByStringRemoval {
        /// Iterations over which the temperature falls to its final value.
        cooling_iterations: u64,
        /// Temperature the search starts at, in objective units. Default: 100.
        #[serde(skip_serializing_if = "Option::is_none")]
        initial_temperature: Option<f64>,
        /// Temperature the search ends at. Default: 1.
        #[serde(skip_serializing_if = "Option::is_none")]
        final_temperature: Option<f64>,
        /// Average number of customers removed per iteration. Default: 10.
        #[serde(skip_serializing_if = "Option::is_none")]
        average_removal: Option<f64>,
        /// Longest string removed from one route. Default: 10.
        #[serde(skip_serializing_if = "Option::is_none")]
        max_string_length: Option<usize>,
        /// Probability that a string is split around a run that stays.
        /// Default: 0.5.
        #[serde(skip_serializing_if = "Option::is_none")]
        split_rate: Option<f64>,
        /// Probability that the run a split string keeps stops growing.
        /// Default: 0.01.
        #[serde(skip_serializing_if = "Option::is_none")]
        split_stop_rate: Option<f64>,
        /// Probability that the recreate skips a place. Default: 0.01.
        #[serde(skip_serializing_if = "Option::is_none")]
        blink_rate: Option<f64>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Hybrid Genetic Search (VRP only).
    HybridGeneticSearch {
        /// Target size of each sub-population (μ). Default: 25.
        #[serde(skip_serializing_if = "Option::is_none")]
        min_population_size: Option<usize>,
        /// Offspring accumulated before culling back to μ (λ). Default: 40.
        #[serde(skip_serializing_if = "Option::is_none")]
        generation_size: Option<usize>,
        /// Nearest customers considered as move partners (Γ). Default: 20.
        #[serde(skip_serializing_if = "Option::is_none")]
        granularity: Option<usize>,
        /// Share of offspring the adaptive penalty steers toward feasibility.
        /// Default: 0.2.
        #[serde(skip_serializing_if = "Option::is_none")]
        target_feasible: Option<f64>,
        /// Generations without improvement before the population is reseeded.
        /// Default: 20000.
        #[serde(skip_serializing_if = "Option::is_none")]
        restart_generations: Option<u64>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// WalkSAT/SKC stochastic local search (SAT/MaxSAT only).
    WalkSat {
        /// Random-walk probability within the chosen unsatisfied clause. Default: 0.3.
        #[serde(skip_serializing_if = "Option::is_none")]
        noise: Option<f64>,
        /// Enable the adaptive noise adjustment (uses `noise` as the start). Default: false.
        #[serde(skip_serializing_if = "Option::is_none")]
        adaptive_noise: Option<bool>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Branch-and-bound (MaxCut, Qubo, Sat and VertexCover): `steps[0]`
    /// searches each node, its stop condition a budget per node. A run that
    /// searches every node proves its best solution optimal, which the report
    /// gives as `proven_optimal` and `dual_bound`.
    BranchAndBound {
        /// The nested heuristics, in the slots this kind names.
        steps: Vec<HeuristicConfig>,
        /// The bound a node is pruned by: "Binary" (default), or "Eigenvalue"
        /// on MaxCut, the eigenvalue bound of Delorme and Poljak.
        #[serde(skip_serializing_if = "Option::is_none")]
        relaxation: Option<String>,
        /// Eigenvalue bound only: subgradient steps per bound. Default: 100.
        #[serde(skip_serializing_if = "Option::is_none")]
        eigen_max_iterations: Option<usize>,
        /// Eigenvalue bound only: Lanczos steps per eigenvalue estimate.
        /// Default: 30.
        #[serde(skip_serializing_if = "Option::is_none")]
        eigen_lanczos_steps: Option<usize>,
        /// Eigenvalue bound only: the largest folded graph the bound is
        /// certified on; above it the positive weights bound the node instead.
        /// Its dense factorization costs the cube of this. Default: 3000.
        #[serde(skip_serializing_if = "Option::is_none")]
        eigen_certify_limit: Option<usize>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Repeats its `steps` cycle until `stop_condition` is met.
    Sequential {
        /// The nested heuristics, in the slots this kind names.
        steps: Vec<HeuristicConfig>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// ILS: `steps[0]` = search phase, `steps[1]` = perturbation phase.
    Iterated {
        /// The nested heuristics, in the slots this kind names.
        steps: Vec<HeuristicConfig>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Basic VNS: `steps[0]` = local search, `steps[1..]` = shake
    /// neighborhoods `N_1..N_kmax` in order of growing strength.
    VariableNeighborhoodSearch {
        /// The nested heuristics, in the slots this kind names.
        steps: Vec<HeuristicConfig>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// Runs `steps[0]`, resetting to a fresh random solution whenever
    /// `restart_condition` is met.
    Restart {
        /// The nested heuristics, in the slots this kind names.
        steps: Vec<HeuristicConfig>,
        /// When to reseed `steps[0]` with a random solution.
        restart_condition: StopConditionConfig,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
    /// `steps[0]` = mutation, optional `steps[1]` = `init_improvement` (HEA pattern).
    GeneticAlgorithm {
        /// Must be >= 2.
        population_size: usize,
        /// The nested heuristics, in the slots this kind names.
        steps: Vec<HeuristicConfig>,
        /// Crossover operator. Defaults: "Uniform" ("Order" for TSP, Vrp,
        /// FlowShop and Qap, "Ppx" for JobShop, "Group" for BinPacking).
        /// MaxCut also accepts `"SubProblem"` (memetic recombination: solves the
        /// sub-MaxCut of disagreeing variables with an internal bounded BLS).
        #[serde(skip_serializing_if = "Option::is_none")]
        crossover_kind: Option<String>,
        /// `"Tournament"` (default), `"DistantTopK"` or `"BiasedFitness"`.
        #[serde(skip_serializing_if = "Option::is_none")]
        parent_selection: Option<String>,
        /// `top_k` for `parent_selection = "DistantTopK"` (must be >= 1).
        #[serde(skip_serializing_if = "Option::is_none")]
        parent_top_k: Option<usize>,
        /// The `nbElite` of HGS for `parent_selection = "BiasedFitness"`, how many
        /// members the cost rank alone keeps alive. Default: 4. Must be at
        /// least 1 and below `population_size`, since a population of
        /// `n_elite` or fewer ranks on cost alone.
        #[serde(skip_serializing_if = "Option::is_none")]
        n_elite: Option<usize>,
        /// The `nbClose` of HGS for `parent_selection = "BiasedFitness"`, how many
        /// nearest members are averaged into a diversity contribution.
        /// Default: 5. Must be at least 1.
        #[serde(skip_serializing_if = "Option::is_none")]
        n_closest: Option<usize>,
        /// When this heuristic stops, at the first limit met. Omitted, it has none.
        #[serde(default)]
        stop_condition: StopConditionConfig,
    },
}

/// Writes the accessors of [`HeuristicConfig`] from one list of its kinds,
/// grouped by what they carry besides `stop_condition`: a `neighbor`,
/// nested `steps`, or neither. Each accessor is one match over every kind, so
/// a kind missing from the list does not compile.
macro_rules! heuristic_kinds {
    (
        neighbor: $($n:ident),+;
        steps: $($s:ident),+;
        other: $($o:ident),+;
    ) => {
        impl HeuristicConfig {
            /// The `kind` tag as it appears in config files.
            pub fn kind_name(&self) -> &'static str {
                match self {
                    $(Self::$n { .. } => stringify!($n),)+
                    $(Self::$s { .. } => stringify!($s),)+
                    $(Self::$o { .. } => stringify!($o),)+
                }
            }

            /// The neighborhood move this config selects, when the kind uses one.
            pub fn neighbor(&self) -> Option<&NeighborKind> {
                match self {
                    $(Self::$n { neighbor, .. })|+ => Some(neighbor),
                    $(Self::$s { .. })|+ | $(Self::$o { .. })|+ => None,
                }
            }

            /// Nested sub-heuristics (empty for non-composite kinds).
            pub fn steps(&self) -> &[HeuristicConfig] {
                match self {
                    $(Self::$s { steps, .. })|+ => steps,
                    $(Self::$n { .. })|+ | $(Self::$o { .. })|+ => &[],
                }
            }

            /// The outer stop condition (every kind carries one).
            pub fn stop_condition(&self) -> &StopConditionConfig {
                match self {
                    $(Self::$n { stop_condition, .. })|+
                    | $(Self::$s { stop_condition, .. })|+
                    | $(Self::$o { stop_condition, .. })|+ => stop_condition,
                }
            }
        }
    };
}

heuristic_kinds! {
    neighbor: LocalSearch, TabuSearch, SimulatedAnnealing, LateAcceptanceHillClimbing, BeamSearch,
        RandomWalk, ReinforcementLearningSearch, PopulationAnnealing, ParallelTempering;
    steps: BranchAndBound, Sequential, Iterated, VariableNeighborhoodSearch, Restart,
        GeneticAlgorithm;
    other: BreakoutLocalSearch, LinKernighanHelsgaun, AdaptiveLargeNeighborhoodSearch,
        IteratedGreedy, GreedyRandomizedConstruction, HybridGeneticSearch,
        SlackInductionByStringRemoval, WalkSat;
}

/// A single instance entry in the config file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstanceConfig {
    /// Path to the instance file; glob patterns (e.g. `"data/instances/max_cut/G[1-9]*"`) are supported.
    pub path: String,
    /// The problem the file holds, which picks its loader and the valid
    /// `neighbor` values.
    pub problem: ProblemKind,
    /// Starts every run on this instance from this solution instead of a random
    /// one, written as a report's `solution` is (the problem's index encoding).
    /// A solution that does not fit the instance fails every run on it. It
    /// names one instance: a `path` matching more than one file is a config
    /// error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_solution: Option<Vec<usize>>,
}

/// Top-level benchmark configuration read from a TOML file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    /// Runs per `(instance, heuristic)` pair. Must be >= 1.
    pub num_runs: usize,
    /// The instances, each file a `path` matches being one. At least one.
    pub instances: Vec<InstanceConfig>,
    /// The heuristics, each run on every instance. At least one.
    pub heuristics: Vec<HeuristicConfig>,
    /// Optional master seed. When set, each `(instance, heuristic, run_index)`
    /// triple is run with a deterministic per-run seed derived from this master,
    /// so re-running the same config produces bit-identical TOML output.
    /// When `None`, every run is entropy-seeded (the original behavior).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

pub(crate) fn validate_config(config: &BenchmarkConfig) -> Result<(), OptError> {
    if config.num_runs == 0 {
        return Err(OptError::Config(
            "'num_runs' must be at least 1".to_string(),
        ));
    }
    if config.instances.is_empty() {
        return Err(OptError::Config(
            "at least one [[instances]] entry is required".to_string(),
        ));
    }
    if config.heuristics.is_empty() {
        return Err(OptError::Config(
            "at least one [[heuristics]] entry is required".to_string(),
        ));
    }
    // Build every heuristic for every problem once, before opening any file,
    // so a typo in a long benchmark TOML fails at startup, not mid-run. The
    // builders are the one place each parameter is checked.
    for inst in &config.instances {
        for h in &config.heuristics {
            super::factory::check_build(&inst.problem, h).map_err(|e| {
                let detail = match e {
                    OptError::Config(m) => m,
                    other => other.to_string(),
                };
                OptError::Config(format!(
                    "instance '{}' ({:?}), heuristic '{}': {detail}",
                    inst.path,
                    inst.problem,
                    h.kind_name()
                ))
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod validate_tests {
    use super::*;

    fn instance(problem: ProblemKind) -> InstanceConfig {
        InstanceConfig {
            path: "dummy".to_string(),
            problem,
            initial_solution: None,
        }
    }

    fn local_search(neighbor: NeighborKind) -> HeuristicConfig {
        HeuristicConfig::LocalSearch {
            neighbor,
            stop_condition: StopConditionConfig::default(),
        }
    }

    fn cfg(instances: Vec<InstanceConfig>, heuristics: Vec<HeuristicConfig>) -> BenchmarkConfig {
        BenchmarkConfig {
            num_runs: 1,
            instances,
            heuristics,
            seed: None,
        }
    }

    /// A config that asks for no work at all is a mistake, not a no-op run:
    /// a benchmark that writes an empty report looks like it succeeded.
    #[test]
    fn validate_rejects_a_config_that_would_run_nothing() {
        let ok = || {
            cfg(
                vec![instance(ProblemKind::MaxCut)],
                vec![local_search(NeighborKind::Flip)],
            )
        };

        let mut zero_runs = ok();
        zero_runs.num_runs = 0;
        let err = validate_config(&zero_runs).expect_err("num_runs = 0 must fail");
        assert!(err.to_string().contains("num_runs"), "{err}");

        let mut no_instances = ok();
        no_instances.instances.clear();
        let err = validate_config(&no_instances).expect_err("no instances must fail");
        assert!(err.to_string().contains("instances"), "{err}");

        let mut no_heuristics = ok();
        no_heuristics.heuristics.clear();
        let err = validate_config(&no_heuristics).expect_err("no heuristics must fail");
        assert!(err.to_string().contains("heuristics"), "{err}");

        validate_config(&ok()).expect("a config with all three is valid");
    }

    #[test]
    fn validate_rejects_tsp_with_flip() {
        let c = cfg(
            vec![instance(ProblemKind::Tsp)],
            vec![local_search(NeighborKind::Flip)],
        );
        let err = validate_config(&c).expect_err("Tsp x Flip must fail");
        let msg = format!("{err}");
        assert!(msg.contains("Tsp"), "error mentions Tsp: {msg}");
        assert!(msg.contains("Flip"), "error mentions Flip: {msg}");
        assert!(
            msg.contains("TwoOpt"),
            "error suggests valid neighbors: {msg}"
        );
    }

    #[test]
    fn validate_recurses_into_nested_steps() {
        // Iterated whose search step has an invalid neighbor for the problem.
        let outer = HeuristicConfig::Iterated {
            steps: vec![
                local_search(NeighborKind::Flip),
                local_search(NeighborKind::Flip),
            ],
            stop_condition: StopConditionConfig::default(),
        };
        let c = cfg(vec![instance(ProblemKind::Tsp)], vec![outer]);
        let err = validate_config(&c).expect_err("nested invalid neighbor must fail");
        let msg = format!("{err}");
        assert!(msg.contains("Flip"), "error mentions Flip: {msg}");
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;

    /// Every documented TOML shape must keep parsing unchanged -- this is the
    /// compatibility contract for the internally-tagged enum.
    #[test]
    fn parses_flat_base_heuristic_toml() {
        let h: HeuristicConfig = toml::from_str(
            r#"
kind = "TabuSearch"
neighbor = "Flip"
tabu_tenure = [5, 10]

[stop_condition]
max_iteration = 1000
"#,
        )
        .expect("TabuSearch TOML parses");
        match &h {
            HeuristicConfig::TabuSearch {
                neighbor,
                tabu_tenure,
                stop_condition,
            } => {
                assert_eq!(*neighbor, NeighborKind::Flip);
                assert_eq!(*tabu_tenure, (5, 10));
                assert_eq!(stop_condition.max_iteration, Some(1000));
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn parses_nested_steps_toml() {
        let h: HeuristicConfig = toml::from_str(
            r#"
kind = "Iterated"

[stop_condition]
max_iteration = 100

[[steps]]
kind = "LocalSearch"
neighbor = "Flip"

[[steps]]
kind = "SimulatedAnnealing"
neighbor = "Flip"
initial_temperature = 1.0
cooling_rate = 0.99
"#,
        )
        .expect("Iterated TOML parses");
        assert_eq!(h.kind_name(), "Iterated");
        assert_eq!(h.steps().len(), 2);
        assert_eq!(h.steps()[1].kind_name(), "SimulatedAnnealing");
    }

    #[test]
    fn parses_walksat_toml() {
        // All WalkSat fields are optional; a bare kind must parse.
        let bare: HeuristicConfig = toml::from_str(r#"kind = "WalkSat""#).expect("bare WalkSat");
        assert_eq!(bare.kind_name(), "WalkSat");
        assert!(bare.neighbor().is_none());

        let h: HeuristicConfig = toml::from_str(
            r#"
kind = "WalkSat"
noise = 0.4
adaptive_noise = true
[stop_condition]
max_duration_secs = 30.0
"#,
        )
        .expect("WalkSat TOML parses");
        match h {
            HeuristicConfig::WalkSat {
                noise,
                adaptive_noise,
                ..
            } => {
                assert_eq!(noise, Some(0.4));
                assert_eq!(adaptive_noise, Some(true));
            }
            _ => panic!("expected WalkSat"),
        }
    }

    #[test]
    fn missing_required_field_fails_at_parse_time() {
        let err = toml::from_str::<HeuristicConfig>(
            r#"
kind = "TabuSearch"
neighbor = "Flip"
"#,
        )
        .expect_err("missing tabu_tenure must fail");
        assert!(
            err.to_string().contains("tabu_tenure"),
            "error names the missing field: {err}"
        );
    }

    /// The two halves of the compatibility contract, which pull in opposite
    /// directions and so are easiest to read side by side: a kind that does
    /// not exist is an error, because it names a search nobody can run, while
    /// a field that no longer exists is not, because an old TOML naming a
    /// dropped option should degrade to the current defaults rather than stop
    /// loading. `plateau_prob` went with the plateau perturbations.
    #[test]
    fn an_unknown_kind_fails_to_parse_but_an_unknown_field_does_not() {
        toml::from_str::<HeuristicConfig>(r#"kind = "NoSuchHeuristic""#)
            .expect_err("unknown kind must fail");

        let with_dropped_option = r#"
kind = "BreakoutLocalSearch"
tabu_tenure = [2, 5]
t = 100
l0 = 3
p0 = 0.8
q = 0.5
plateau_prob = 0.4
"#;
        let parsed: HeuristicConfig =
            toml::from_str(with_dropped_option).expect("a dropped option must not break parsing");
        assert!(matches!(
            parsed,
            HeuristicConfig::BreakoutLocalSearch { l0: 3, .. }
        ));
    }

    #[test]
    fn serialization_round_trips() {
        let h = HeuristicConfig::SimulatedAnnealing {
            neighbor: NeighborKind::Swap,
            initial_temperature: 2.5,
            cooling_rate: 0.9,
            stop_condition: StopConditionConfig {
                max_iteration: Some(42),
                max_duration_secs: None,
                max_failed_update: None,
            },
        };
        let toml_str = toml::to_string(&h).expect("serializes");
        assert!(
            toml_str.contains("kind = \"SimulatedAnnealing\""),
            "tag serializes as kind: {toml_str}"
        );
        let back: HeuristicConfig = toml::from_str(&toml_str).expect("round-trips");
        assert_eq!(back.kind_name(), "SimulatedAnnealing");
        assert_eq!(back.stop_condition().max_iteration, Some(42));
    }
}
