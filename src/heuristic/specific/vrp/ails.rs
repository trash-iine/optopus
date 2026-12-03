//! Adaptive Iterated Local Search for vehicle routing, the variant for large
//! instances.

use rand::Rng;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;

use crate::error::OptError;
use crate::heuristic::{Heuristic, StopCondition};
use crate::problem::Vrp;
use crate::problem::vrp::ops::{build_neighbor_lists, insertion_cost};
use crate::problem::vrp::{AnchoredRouteDescent, RouteAdjacency, VrpPartial};
use crate::search_state::SearchState;
use crate::trait_defs::{LocalRepair, Rankable, Ruinable};

/// An average that is the plain mean of its first `window` values and an
/// exponential one of weight `1 / window` after that.
#[derive(Debug, Clone)]
struct MovingMean {
    window: u64,
    seen: u64,
    value: f64,
}

impl MovingMean {
    fn new(window: u64) -> Self {
        Self {
            window,
            seen: 0,
            value: 0.0,
        }
    }

    fn push(&mut self, x: f64) {
        self.seen += 1;
        if self.seen < self.window {
            self.value = (self.value * (self.seen - 1) as f64 + x) / self.seen as f64;
        } else {
            let weight = 1.0 / self.window as f64;
            self.value = self.value * (1.0 - weight) + x * weight;
        }
    }
}

/// Which customers a perturbation takes out.
#[derive(Debug, Clone, Copy)]
enum Removal {
    /// The customers nearest one drawn customer.
    Concentric,
    /// Runs of consecutive customers, each following one drawn customer on
    /// its route.
    Sequential,
}

/// A removal with the number of customers it takes, which follows how far
/// its perturbations have been ending from the reference solution.
#[derive(Debug, Clone)]
struct Operator {
    removal: Removal,
    /// The perturbation degree, the number of customers to remove.
    degree: f64,
    /// How far from the reference the local search has been ending after
    /// this removal, its count the uses of the removal.
    reached: MovingMean,
}

/// Adaptive Iterated Local Search, the variant for large instances.
///
/// Every iteration perturbs a reference solution, descends, and decides
/// whether the result becomes the new reference. Two things adapt while it
/// runs, how many customers a perturbation removes and how good a result has
/// to be to replace the reference, and both tighten toward the end of the
/// run.
///
/// # The perturbation
///
/// A removal and an insertion are drawn. The concentric removal takes the
/// customers nearest one drawn customer, and the sequential removal takes
/// runs of consecutive customers that follow a drawn customer on its route.
/// The removed customers go back in a random order. Insertion by distance
/// puts each beside its nearest placed customer, and insertion by cost beside
/// whichever of its `granularity` nearest placed customers makes the smallest
/// detour. Neither looks at capacity.
///
/// The descent that follows is the granular route descent anchored at the
/// customers that were moved, run to a local optimum. It prices an overload
/// at the penalty [`Vrp`] charges, which outweighs any distance, so it
/// restores feasibility first and shortens the routes after.
///
/// # The perturbation degree
///
/// Each removal keeps its own degree, the number of customers it takes.
/// The distance between a result and the reference is the number of the
/// result's edges the reference does not have. Every `gamma` uses of a
/// removal, its degree is multiplied by the ideal distance over the distance
/// its results have been ending at, so a removal whose results fall back
/// onto the reference removes more, and one whose results land far away
/// removes less. The ideal distance itself falls geometrically from
/// `distance_max` to `distance_min` over the run.
///
/// # The acceptance
///
/// A feasible result of cost `f` becomes the reference when
/// `f ≤ low + eta · (mean − low)`, where `mean` is a moving average of the
/// costs the descent has been ending at and `low` the best of them over the
/// last `gamma` to `2 · gamma` iterations. `eta` falls geometrically from one
/// to `eta_min` over the run, so the search accepts an average result at the
/// start and nearly only a recent best at the end.
///
/// # The length of the run
///
/// Both schedules need the number of iterations the run will make. It is, in
/// this order, the one set by
/// [`with_expected_iterations`](Self::with_expected_iterations), the stop
/// condition's iteration limit, or an estimate from the share of the stop
/// condition's time limit that has passed since the first iteration, renewed
/// every `gamma` iterations. The descent that makes the first reference is
/// not counted, so a long one does not shorten the schedules.
/// A run with none of the three is an error.
///
/// # Example
///
/// ```
/// use optopus::prelude::*;
///
/// let mut coords = vec![(0.0, 0.0)];
/// let mut demands = vec![0];
/// for i in 0..24 {
///     let theta = std::f64::consts::TAU * i as f64 / 24.0;
///     coords.push((10.0 * theta.cos(), 10.0 * theta.sin()));
///     demands.push(1);
/// }
/// let vrp = Vrp::new("ring", coords, demands, 6, 5);
/// let mut state = SearchState::new_with_seed(&vrp, 1);
/// AdaptiveIteratedLocalSearchForVrp::new(StopCondition::iterations(300))
///     .run(&mut state)?;
/// assert!(state.best_solution.is_feasible());
/// # Ok::<(), optopus::error::OptError>(())
/// ```
///
/// # References
///
/// - Máximo, V. R., Cordeau, J.-F. and Nascimento, M. C. V. "AILS-II: An
///   Adaptive Iterated Local Search Heuristic for the Large-Scale Capacitated
///   Vehicle Routing Problem." *INFORMS Journal on Computing*, 36(4),
///   974-986, 2024.
pub struct AdaptiveIteratedLocalSearch {
    stop_condition: StopCondition,
    gamma: u64,
    distance_min: f64,
    distance_max: f64,
    eta_min: f64,
    granularity: usize,
    /// The iterations the schedules are laid out over, the stop condition's
    /// limit unless the builder says otherwise. Without one the length is
    /// estimated from the time limit.
    expected_iterations: Option<u64>,
    /// What the current run adapts, unset until it starts.
    run: Option<Run>,

    descent: AnchoredRouteDescent,
    /// For each customer, its nearest customers and how many of them are
    /// nearer than the depot.
    nearest: Vec<Vec<usize>>,
    depot_rank: Vec<usize>,
    removed: Vec<usize>,
    absent: Vec<bool>,
}

/// What one run adapts, built when the run starts.
struct Run {
    /// The two removals, the sequential one first.
    operators: [Operator; 2],
    ideal_distance: f64,
    eta: f64,
    /// The factors the ideal distance and `eta` are multiplied by each
    /// iteration, from the current estimate of the run's length.
    distance_decay: f64,
    eta_decay: f64,
    costs: MovingMean,
    /// The best cost since the window before last opened, and since the last
    /// one did.
    low: f64,
    low_next: f64,
    /// The edges of the reference solution.
    reference: RouteAdjacency,
    /// The state's clock when the first iteration ended, from which the
    /// iterations a time limit leaves room for are estimated.
    begun_at: f64,
}

impl AdaptiveIteratedLocalSearch {
    /// Iterations between two adjustments of a removal's degree, and the
    /// window of the two averages, unless [`with_gamma`](Self::with_gamma)
    /// says otherwise.
    pub const DEFAULT_GAMMA: u64 = 30;
    /// The distance from the reference a result should end at, at the end of
    /// the run, unless [`with_distances`](Self::with_distances) says
    /// otherwise.
    pub const DEFAULT_DISTANCE_MIN: f64 = 15.0;
    /// The distance from the reference a result should end at, at the start
    /// of the run.
    pub const DEFAULT_DISTANCE_MAX: f64 = 30.0;
    /// What `eta` falls to, unless [`with_eta_min`](Self::with_eta_min) says
    /// otherwise.
    pub const DEFAULT_ETA_MIN: f64 = 0.01;
    /// The nearest customers an insertion by cost and a move of the descent
    /// consider, unless [`with_granularity`](Self::with_granularity) says
    /// otherwise.
    pub const DEFAULT_GRANULARITY: usize = 40;
    /// The nearest customers kept per customer, which bounds a concentric
    /// removal.
    const KEPT: usize = 100;

    /// A search with the published parameters.
    pub fn new(stop_condition: StopCondition) -> Self {
        Self {
            expected_iterations: stop_condition.max_iteration,
            stop_condition,
            gamma: Self::DEFAULT_GAMMA,
            distance_min: Self::DEFAULT_DISTANCE_MIN,
            distance_max: Self::DEFAULT_DISTANCE_MAX,
            eta_min: Self::DEFAULT_ETA_MIN,
            granularity: Self::DEFAULT_GRANULARITY,
            run: None,
            descent: Self::descent(Self::DEFAULT_GRANULARITY),
            nearest: Vec::new(),
            depot_rank: Vec::new(),
            removed: Vec::new(),
            absent: Vec::new(),
        }
    }

    /// The descent of an iteration, run until a pass changes nothing.
    fn descent(granularity: usize) -> AnchoredRouteDescent {
        AnchoredRouteDescent::new()
            .with_granularity(granularity)
            .with_max_passes(usize::MAX)
    }

    /// Builder-style: the iterations between two adjustments of a removal's
    /// degree, which is also the window of the two averages.
    ///
    /// # Panics
    ///
    /// Panics if `gamma` is zero.
    pub fn with_gamma(mut self, gamma: u64) -> Self {
        assert!(gamma >= 1, "gamma must be at least 1");
        self.gamma = gamma;
        self
    }

    /// Builder-style: the distance from the reference a result should end
    /// at, at the end and at the start of the run.
    ///
    /// # Panics
    ///
    /// Panics unless `0 < min <= max`.
    pub fn with_distances(mut self, min: f64, max: f64) -> Self {
        assert!(
            min > 0.0 && min <= max,
            "distances must satisfy 0 < min <= max, got ({min}, {max})"
        );
        self.distance_min = min;
        self.distance_max = max;
        self
    }

    /// Builder-style: what `eta` falls to by the end of the run.
    ///
    /// # Panics
    ///
    /// Panics if `eta_min` is outside `(0, 1]`.
    pub fn with_eta_min(mut self, eta_min: f64) -> Self {
        assert!(eta_min > 0.0 && eta_min <= 1.0, "eta_min must be in (0, 1]");
        self.eta_min = eta_min;
        self
    }

    /// Builder-style: how many nearest customers an insertion by cost and a
    /// move of the descent consider.
    ///
    /// # Panics
    ///
    /// Panics if `granularity` is zero.
    pub fn with_granularity(mut self, granularity: usize) -> Self {
        assert!(granularity >= 1, "granularity must be at least 1");
        self.granularity = granularity;
        self.descent = Self::descent(granularity);
        self
    }

    /// Builder-style: the number of iterations the two schedules are laid
    /// out over, in place of the stop condition's.
    ///
    /// # Panics
    ///
    /// Panics if `iterations` is zero.
    pub fn with_expected_iterations(mut self, iterations: u64) -> Self {
        assert!(iterations >= 1, "expected_iterations must be at least 1");
        self.expected_iterations = Some(iterations);
        self
    }

    /// The iterations the run is expected to make, counted from its first,
    /// or `None` before a time limit has given a rate to go by.
    ///
    /// Under a time limit it is the iterations so far over the share of the
    /// time left after the first iteration that they took.
    fn expected_total(&self, state: &SearchState<'_, Vrp>, run: &Run) -> Option<f64> {
        match (self.expected_iterations, self.stop_condition.max_duration) {
            (Some(total), _) => Some(total as f64),
            (None, Some(limit)) => {
                let left = limit.as_secs_f64() - run.begun_at;
                let share = (state.duration().as_secs_f64() - run.begun_at) / left;
                (left > 0.0 && share > 0.0).then(|| state.iterations_this_run() as f64 / share)
            }
            (None, None) => None,
        }
    }

    /// Renews the decay of the ideal distance from the iterations the run is
    /// now expected to make.
    fn renew_distance_decay(&self, state: &SearchState<'_, Vrp>, run: &mut Run) {
        if let Some(total) = self.expected_total(state, run).filter(|&t| t >= 1.0) {
            run.distance_decay = (self.distance_min / self.distance_max).powf(1.0 / total);
        }
    }

    /// Renews the decay of `eta` the same way.
    fn renew_eta_decay(&self, state: &SearchState<'_, Vrp>, run: &mut Run) {
        if let Some(total) = self.expected_total(state, run).filter(|&t| t >= 1.0) {
            run.eta_decay = self.eta_min.powf(1.0 / total);
        }
    }

    /// Reads the instance and takes the incumbent to a local optimum, which
    /// becomes the first reference.
    fn start(&mut self, state: &mut SearchState<'_, Vrp>) {
        let prob: &Vrp = state.instance;
        let n = prob.get_n();
        self.nearest = build_neighbor_lists(prob, Self::KEPT);
        self.depot_rank = (0..=n)
            .map(|c| {
                let to_depot = prob.distance(c, 0);
                // A list of every other customer, all nearer than the depot,
                // gives the depot the turn after the last of them.
                let complete = self.nearest[c].len() + 1 == n;
                self.nearest[c]
                    .iter()
                    .position(|&o| prob.distance(c, o) >= to_depot)
                    .unwrap_or(if complete {
                        self.nearest[c].len()
                    } else {
                        usize::MAX
                    })
            })
            .collect();
        self.absent = vec![false; n + 1];

        let mut partial = prob.to_partial(&state.solution);
        let everyone: Vec<usize> = (1..=n).collect();
        self.descent
            .repair_around(prob, &mut partial, &everyone, &mut state.rng);
        state.solution = prob.finish(&partial);
        let operator = |removal| Operator {
            removal,
            degree: self.distance_max,
            reached: MovingMean::new(self.gamma),
        };
        let mut run = Run {
            operators: [operator(Removal::Sequential), operator(Removal::Concentric)],
            ideal_distance: self.distance_max,
            eta: 1.0,
            distance_decay: 1.0,
            eta_decay: 1.0,
            costs: MovingMean::new(self.gamma),
            low: f64::INFINITY,
            low_next: f64::INFINITY,
            reference: RouteAdjacency::from_routes(n, &state.solution.routes),
            begun_at: state.duration().as_secs_f64(),
        };
        self.renew_distance_decay(state, &mut run);
        self.renew_eta_decay(state, &mut run);
        self.run = Some(run);
        state.iteration += 1;
        state.n_accepted += 1;
        state.update_best();
    }

    /// Takes customers out of `partial` by `removal`, about `degree` of
    /// them, leaving them in `self.removed`.
    fn remove(
        &mut self,
        prob: &Vrp,
        partial: &mut VrpPartial,
        removal: Removal,
        degree: f64,
        rng: &mut SmallRng,
    ) {
        let n = prob.get_n();
        self.removed.clear();
        match removal {
            Removal::Concentric => {
                let center = rng.random_range(1..=n);
                let count = (degree.ceil() as usize).min(self.nearest[center].len());
                self.removed
                    .extend_from_slice(&self.nearest[center][..count]);
                self.take_from(prob, partial, 0);
            }
            Removal::Sequential => {
                let wanted = (degree as usize).clamp(1, n);
                while self.removed.len() < wanted {
                    let anchor = loop {
                        let c = rng.random_range(1..=n);
                        if !self.absent[c] {
                            break c;
                        }
                    };
                    // The customers after the anchor, around the route and
                    // back to the anchor itself.
                    let (r, pos) = partial.locate(anchor);
                    let route = &partial.routes()[r];
                    let take = (wanted - self.removed.len()).min(route.len());
                    let first = self.removed.len();
                    self.removed
                        .extend((1..=take).map(|k| route[(pos + k) % route.len()]));
                    self.take_from(prob, partial, first);
                }
            }
        }
    }

    /// Marks absent and takes out of `partial` the customers of
    /// `self.removed` from `first` on.
    fn take_from(&mut self, prob: &Vrp, partial: &mut VrpPartial, first: usize) {
        for &c in &self.removed[first..] {
            self.absent[c] = true;
        }
        prob.remove_all(partial, &self.removed[first..]);
    }

    /// Where `c` goes back, as a route and a gap in it.
    ///
    /// The customers of `c`'s nearest list that are placed are walked nearest
    /// first, up to `reach` of them, and the one after which `c` makes the
    /// smallest detour is kept. The depot takes its turn where it falls in
    /// that order, standing for the start of every route. `c` then goes
    /// after or before the one kept, whichever is cheaper.
    fn place(&self, prob: &Vrp, partial: &VrpPartial, c: usize, reach: usize) -> (usize, usize) {
        let routes = partial.routes();
        let cost_at = |r: usize, gap: usize| insertion_cost(prob, &routes[r], gap, c, c);
        // (cost, route, gap, the gap on the other side of the same neighbor)
        type Candidate = (f64, usize, usize, usize);
        let consider = |best: &mut Option<Candidate>, candidate: Candidate| {
            if best.is_none_or(|held| candidate.0 < held.0) {
                *best = Some(candidate);
            }
        };
        // The depot, after it at the start of a route or before it at the end.
        let starts = |best: &mut Option<Candidate>| {
            let mut any = false;
            for (r, route) in routes.iter().enumerate() {
                // An idle vehicle stands for every idle one of its type.
                if prob.num_places(partial, r) == 0 {
                    continue;
                }
                any = true;
                consider(best, (cost_at(r, 0), r, 0, route.len()));
            }
            any
        };

        let mut best = None;
        let mut seen = 0;
        for (rank, &o) in self.nearest[c].iter().enumerate() {
            if seen >= reach {
                break;
            }
            if rank == self.depot_rank[c] && starts(&mut best) {
                seen += 1;
                if seen >= reach {
                    break;
                }
            }
            if self.absent[o] {
                continue;
            }
            seen += 1;
            let (r, pos) = partial.locate(o);
            consider(&mut best, (cost_at(r, pos + 1), r, pos + 1, pos));
        }
        if seen < reach && self.depot_rank[c] == self.nearest[c].len() {
            starts(&mut best);
        }
        if best.is_none() {
            // Nothing near `c` is placed, so every place is priced.
            starts(&mut best);
            for (r, route) in routes.iter().enumerate() {
                for pos in 0..route.len() {
                    consider(&mut best, (cost_at(r, pos + 1), r, pos + 1, pos));
                }
            }
        }
        let (cost, r, gap, other) = best.expect("a solution has at least one route to start");
        if cost < cost_at(r, other) {
            (r, gap)
        } else {
            (r, other)
        }
    }

    /// Runs one iteration, which perturbs the reference, descends, adapts and
    /// decides.
    fn step(&mut self, state: &mut SearchState<'_, Vrp>) {
        let prob: &Vrp = state.instance;
        let n = prob.get_n();
        let mut run = self.run.take().expect("the search has started");
        let which = state.rng.random_range(0..run.operators.len());
        let removal = run.operators[which].removal;
        // At most every customer but one, and for the concentric removal no
        // more than the nearest customers it can take.
        let max_degree = match removal {
            Removal::Sequential => n.saturating_sub(1),
            Removal::Concentric => n.saturating_sub(1).min(Self::KEPT),
        }
        .max(1) as f64;
        let degree = run.operators[which].degree.clamp(1.0, max_degree);
        // Insertion by distance looks at the nearest placed customer, and
        // insertion by cost at the `granularity` nearest.
        let reach = if state.rng.random_bool(0.5) {
            1
        } else {
            self.granularity
        };

        let mut partial = prob.to_partial(&state.solution);
        self.remove(prob, &mut partial, removal, degree, &mut state.rng);
        self.removed.shuffle(&mut state.rng);
        for k in 0..self.removed.len() {
            let c = self.removed[k];
            let (r, place) = self.place(prob, &partial, c, reach);
            prob.insert(&mut partial, r, place, c);
            self.absent[c] = false;
        }
        self.descent
            .repair_around(prob, &mut partial, &self.removed, &mut state.rng);

        let adjacency = RouteAdjacency::from_routes(n, partial.routes());
        let distance = adjacency.broken_pairs_from(&run.reference) as f64;

        let iteration = state.iterations_this_run();
        // Under a time limit the distance follows the clock at every
        // iteration and `eta` every `gamma`, as the published search does.
        if self.expected_iterations.is_none() {
            self.renew_distance_decay(state, &mut run);
        }
        if iteration.is_multiple_of(self.gamma) {
            if self.expected_iterations.is_none() {
                self.renew_eta_decay(state, &mut run);
            }
            run.low = run.low_next;
            run.low_next = f64::INFINITY;
        }
        // The decay is at most one, so the distance only falls.
        run.ideal_distance = (run.ideal_distance * run.distance_decay).max(self.distance_min);
        run.eta = (run.eta * run.eta_decay).max(self.eta_min);

        let op = &mut run.operators[which];
        op.reached.push(distance);
        if op.reached.seen.is_multiple_of(self.gamma) {
            // A removal whose results all fell back onto the reference
            // divides by zero here, and the bound below is its degree.
            op.degree = (op.degree / op.reached.value * run.ideal_distance).clamp(1.0, max_degree);
        }

        // A feasible result is turned into a solution only when accepted.
        let accepted = if partial.is_feasible() {
            let cost = prob.partial_energy(&partial);
            run.costs.push(cost);
            run.low_next = run.low_next.min(cost);
            run.low = run.low.min(cost);
            (cost <= run.low + run.eta * (run.costs.value - run.low)).then(|| prob.finish(&partial))
        } else {
            // A result that breaks a constraint stays out of the averages,
            // and replaces only a reference that breaks one worse.
            let result = prob.finish(&partial);
            result.is_better_than(&state.solution).then_some(result)
        };

        if let Some(result) = accepted {
            state.solution = result;
            run.reference = adjacency;
            state.iteration += 1;
            state.n_accepted += 1;
            state.update_best();
        } else {
            state.progress_iteration();
        }
        self.run = Some(run);
    }
}

impl Heuristic<Vrp> for AdaptiveIteratedLocalSearch {
    fn clear(&mut self) {
        self.run = None;
    }

    fn stop_condition(&self) -> &StopCondition {
        &self.stop_condition
    }

    fn run_once<'a>(&mut self, state: &mut SearchState<'a, Vrp>) -> Result<(), OptError> {
        if state.instance.get_n() == 0 {
            state.progress_iteration();
            return Ok(());
        }
        if self.run.is_none() {
            if self.expected_iterations.is_none() && self.stop_condition.max_duration.is_none() {
                return Err(OptError::InvalidState(
                    "AdaptiveIteratedLocalSearch needs the length of the run: an iteration or \
                     time limit in its stop condition, or with_expected_iterations"
                        .into(),
                ));
            }
            self.start(state);
            return Ok(());
        }
        self.step(state);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// Customers on three rings around the depot.
    fn rings(n: usize, capacity: i64, vehicles: usize) -> Vrp {
        let mut coords = vec![(0.0, 0.0)];
        let mut demands = vec![0];
        for i in 0..n {
            let theta = std::f64::consts::TAU * i as f64 / n as f64;
            let radius = 10.0 * (1 + i % 3) as f64;
            coords.push((radius * theta.cos(), radius * theta.sin()));
            demands.push(1 + (i % 4) as i64);
        }
        Vrp::new("rings", coords, demands, capacity, vehicles)
    }

    fn started(vrp: &Vrp, seed: u64) -> (AdaptiveIteratedLocalSearch, SearchState<'_, Vrp>) {
        let mut state = SearchState::new_with_seed(vrp, seed);
        let mut search = AdaptiveIteratedLocalSearch::new(StopCondition::iterations(1_000));
        search.run_once(&mut state).unwrap();
        (search, state)
    }

    #[test]
    fn it_improves_stays_feasible_and_replays_under_a_seed() {
        let vrp = rings(30, 15, 6);
        let run = || {
            let mut state = SearchState::new_with_seed(&vrp, 3);
            let initial = state.best_solution.objective;
            AdaptiveIteratedLocalSearch::new(StopCondition::iterations(60))
                .run(&mut state)
                .unwrap();
            let best = &state.best_solution;
            assert!(best.objective < initial);
            assert!(best.is_feasible());
            vrp.validate_routes(&best.routes).unwrap();
            assert_eq!(
                vrp.objective_under(best, vrp.penalty_weight()),
                best.objective
            );
            best.routes.clone()
        };
        assert_eq!(run(), run());
    }

    /// Both removals take about the asked number of customers, each once,
    /// and what they take is what is missing afterward.
    #[test]
    fn a_removal_takes_the_asked_number_of_customers() {
        let vrp = rings(60, 25, 10);
        let (mut search, state) = started(&vrp, 5);
        let mut rng = SmallRng::seed_from_u64(1);
        for removal in [Removal::Concentric, Removal::Sequential] {
            for degree in [1.0, 7.4, 30.0] {
                let mut partial = vrp.to_partial(&state.solution);
                search.remove(&vrp, &mut partial, removal, degree, &mut rng);
                let expected = match removal {
                    Removal::Concentric => degree.ceil() as usize,
                    Removal::Sequential => degree as usize,
                };
                assert_eq!(search.removed.len(), expected);
                let mut sorted = search.removed.clone();
                sorted.sort_unstable();
                sorted.dedup();
                assert_eq!(sorted.len(), expected, "no customer is taken twice");
                let left: usize = partial.routes().iter().map(Vec::len).sum();
                assert_eq!(left + expected, 60);
                for &c in &search.removed {
                    assert!(search.absent[c]);
                    search.absent[c] = false;
                }
            }
        }
    }

    /// A sequential removal takes customers that followed one another on a
    /// route of the reference.
    #[test]
    fn a_sequential_removal_takes_a_run_of_a_route() {
        let vrp = rings(60, 25, 10);
        let (mut search, state) = started(&vrp, 7);
        let mut rng = SmallRng::seed_from_u64(2);
        let mut partial = vrp.to_partial(&state.solution);
        search.remove(&vrp, &mut partial, Removal::Sequential, 3.0, &mut rng);
        let route = state
            .solution
            .routes
            .iter()
            .find(|r| r.contains(&search.removed[0]))
            .unwrap();
        assert!(route.len() >= 3, "the route holds the whole run");
        let at = route.iter().position(|&c| c == search.removed[0]).unwrap();
        for (k, &c) in search.removed.iter().enumerate() {
            assert_eq!(c, route[(at + k) % route.len()]);
        }
    }

    /// Insertion by distance puts a customer next to its nearest placed
    /// customer.
    #[test]
    fn insertion_by_distance_goes_beside_the_nearest_customer() {
        let vrp = rings(60, 25, 10);
        let (mut search, state) = started(&vrp, 9);
        let mut partial = vrp.to_partial(&state.solution);
        let c = 17;
        vrp.remove_all(&mut partial, &[c]);
        search.absent[c] = true;
        let (r, place) = search.place(&vrp, &partial, c, 1);
        let route = &partial.routes()[r];
        let nearest = search.nearest[c][0];
        assert!(
            search.depot_rank[c] > 0,
            "a customer is nearer than the depot"
        );
        let beside = [place.checked_sub(1), Some(place)]
            .into_iter()
            .flatten()
            .filter_map(|p| route.get(p))
            .any(|&o| o == nearest);
        assert!(
            beside,
            "customer {c} went to {place} of {route:?}, not by {nearest}"
        );
    }

    /// Every removal is measured and moves its degree off its start, and the
    /// two schedules reach their ends.
    #[test]
    fn the_schedules_reach_their_ends() {
        let vrp = rings(30, 15, 6);
        let mut state = SearchState::new_with_seed(&vrp, 11);
        let mut search = AdaptiveIteratedLocalSearch::new(StopCondition::iterations(90));
        search.run(&mut state).unwrap();
        let run = search.run.as_ref().expect("the run started");
        assert!((run.eta - AdaptiveIteratedLocalSearch::DEFAULT_ETA_MIN).abs() < 2e-3);
        assert!(run.ideal_distance < AdaptiveIteratedLocalSearch::DEFAULT_DISTANCE_MIN + 0.2);
        for op in &run.operators {
            assert!(op.reached.seen > 0);
            assert_ne!(op.degree, AdaptiveIteratedLocalSearch::DEFAULT_DISTANCE_MAX);
        }
    }

    #[test]
    fn the_moving_mean_is_plain_then_exponential() {
        let mut mean = MovingMean::new(3);
        mean.push(3.0);
        mean.push(5.0);
        assert_eq!(mean.value, 4.0);
        mean.push(10.0);
        assert!((mean.value - (4.0 * 2.0 / 3.0 + 10.0 / 3.0)).abs() < 1e-12);
    }

    /// With nothing to say how long the run is, the schedules have no
    /// length, and the run says so.
    #[test]
    fn a_run_without_a_length_is_an_error() {
        let vrp = rings(20, 25, 4);
        let mut state = SearchState::new_with_seed(&vrp, 1);
        let err = AdaptiveIteratedLocalSearch::new(StopCondition::failed_updates(10))
            .run(&mut state)
            .unwrap_err();
        assert!(err.to_string().contains("length of the run"), "{err}");

        let mut state = SearchState::new_with_seed(&vrp, 1);
        AdaptiveIteratedLocalSearch::new(StopCondition::failed_updates(10))
            .with_expected_iterations(100)
            .run(&mut state)
            .unwrap();
    }

    #[test]
    #[should_panic(expected = "distances must satisfy")]
    fn a_minimum_above_the_maximum_is_rejected() {
        let _ =
            AdaptiveIteratedLocalSearch::new(StopCondition::iterations(1)).with_distances(5.0, 2.0);
    }

    /// With the depot farther than every other customer and every customer
    /// in the lists, the depot gets the turn after the last of them.
    #[test]
    fn a_far_depot_comes_after_every_customer() {
        let mut coords = vec![(0.0, 0.0)];
        let mut demands = vec![0];
        for i in 0..12 {
            coords.push((100.0 + (i % 4) as f64, 100.0 + (i / 4) as f64));
            demands.push(1);
        }
        let vrp = Vrp::new("far", coords, demands, 4, 4);
        let (search, _) = started(&vrp, 3);
        for c in 1..=12 {
            assert_eq!(search.nearest[c].len(), 11);
            assert_eq!(search.depot_rank[c], 11, "customer {c}");
        }
    }
}
