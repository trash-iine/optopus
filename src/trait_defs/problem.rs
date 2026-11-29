use super::rankable::Rankable;

/// Is a combinatorial optimization problem.
///
/// Implement this trait to define a custom problem. You must specify the associated
/// [`ProblemTrait::Solution`] type and provide a method to generate a random initial solution.
///
/// # Example
///
/// ```rust
/// use optopus::prelude::*;
/// use optopus::rand::{self, Rng};
///
/// /// Pick `n` bits, scoring one per bit set.
/// struct OneMax { n: usize }
///
/// // The order is the objective, so Rankable is derived from Evaluate.
/// #[derive(Clone, Evaluate, Rankable)]
/// #[objective(maximize = ones())]
/// struct Bits { bits: Vec<bool> }
///
/// impl Bits {
///     fn ones(&self) -> usize { self.bits.iter().filter(|&&b| b).count() }
/// }
///
/// impl ProblemTrait for OneMax {
///     type Solution = Bits;
///     fn new_solution(&self, rng: &mut impl rand::Rng) -> Bits {
///         Bits { bits: (0..self.n).map(|_| rng.random_bool(0.5)).collect() }
///     }
/// }
///
/// // A search state starts from `new_solution`, drawn from its own RNG.
/// let state = SearchState::new_with_seed(&OneMax { n: 8 }, 1);
/// assert_eq!(state.solution.bits.len(), 8);
/// ```
///
/// A heuristic also needs a move over the solution, a [`MoveToNeighbor`]
/// implementation. The example on that trait builds one for this problem
/// and runs [`LocalSearch`] and [`TabuSearch`] on it.
///
/// [`MoveToNeighbor`]: crate::trait_defs::MoveToNeighbor
/// [`LocalSearch`]: crate::heuristic::LocalSearch
/// [`TabuSearch`]: crate::heuristic::TabuSearch
pub trait ProblemTrait {
    type Solution: Clone + Rankable;
    fn new_solution(&self, rng: &mut impl rand::Rng) -> Self::Solution;
}
