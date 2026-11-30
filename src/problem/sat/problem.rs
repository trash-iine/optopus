use crate::error::OptError;
use crate::search_state::{Distance, ProblemTrait};
use crate::trait_defs::check_assignment;
use crate::trait_defs::{Evaluate, Rankable};

fn insert_unique_sorted(v: &mut Vec<usize>, x: usize) {
    if let Err(pos) = v.binary_search(&x) {
        v.insert(pos, x);
    }
}

/// A solution to the MaxSAT problem.
#[derive(Debug, Clone, Rankable, Evaluate, Distance)]
pub struct SatSolution {
    /// Variable assignment; `x[i]` is the truth value of variable `i + 1`
    /// (DIMACS literals are 1-indexed, `x` is 0-indexed).
    #[distance(hamming)]
    pub x: Vec<bool>,
    /// Incremental change in satisfied-clause count when flipping each variable
    /// (`gain[i] > 0` means flipping variable `i` increases the number of
    /// satisfied clauses).
    pub gain: Vec<i64>,
    /// Number of currently satisfied clauses.
    #[objective(maximize)]
    pub n_satisfied: usize,
}

impl SatSolution {
    /// Builds the solution for assignment `x`, with the per-variable gains
    /// and the satisfied-clause count computed from scratch.
    ///
    /// # Examples
    ///
    /// ```
    /// use optopus::prelude::*;
    ///
    /// let mut sat = Sat::new(2);
    /// sat.add_clause([1, 2]);
    /// sat.add_clause([-1]);
    /// let sol = SatSolution::new_from_assignment(&sat, vec![false, true]);
    /// assert_eq!(sol.n_satisfied, 2);
    /// ```
    pub fn new_from_assignment(sat: &Sat, x: Vec<bool>) -> Self {
        let mut gain = vec![0; sat.n_vars()];
        sat.fill_gains(&x, &mut gain);
        let n_satisfied = sat.calc_satisfied(&x);
        Self {
            x,
            gain,
            n_satisfied,
        }
    }
}

/// MaxSAT problem instance in DIMACS CNF format.
///
/// Variables are 1-indexed in the DIMACS format; internally, `clauses_per_var[i]`
/// stores the indices of clauses that contain variable `i+1` (0-indexed).
#[derive(Debug, Clone)]
pub struct Sat {
    /// Number of variables.
    n_vars: usize,
    /// All clauses (literals are signed integers, variables are 1-indexed).
    clauses: Vec<Vec<i64>>,
    /// Inverted index: `clauses_per_var[i]` lists every clause index that
    /// references variable `i` (0-indexed, sign-agnostic).
    ///
    /// # Note
    ///
    /// This field is maintained only by [`Sat::add_clause`].
    /// If `clauses_per_var[i]` contains `c`, then `clauses[c]` contains some
    /// literal `lit` with `lit.unsigned_abs() as usize - 1 == i`.
    ///
    /// Mutating `clauses` directly without updating this index breaks the
    /// invariant and triggers an `unreachable!()` in [`Sat::calc_gain`] /
    /// [`Sat::calc_gain_with_virtual_flip`].
    clauses_per_var: Vec<Vec<usize>>,
    /// For each variable `i`, the sorted, deduplicated set of other variables
    /// that share at least one clause with `i`. Used in flip-move incremental
    /// updates to avoid recomputing this set on every iteration.
    var_neighbors: Vec<Vec<usize>>,
    /// Lazily built, deduplicated list of clause-sharing pairs `(i, j)` with
    /// `i < j`, the swap-move neighborhood. Built on first use and reset by
    /// [`Sat::add_clause`].
    swap_pairs: std::sync::OnceLock<Vec<(usize, usize)>>,
    /// `distinct_vars[c]` is true when no variable occurs twice in clause
    /// `c`, which lets [`Sat::add_clause_shares`] take its O(length) path.
    distinct_vars: Vec<bool>,
}

impl Sat {
    /// An instance over `n_vars` variables with no clause yet. Add them with
    /// [`Sat::add_clause`].
    pub fn new(n_vars: usize) -> Self {
        Self {
            n_vars,
            clauses: Vec::new(),
            clauses_per_var: vec![vec![]; n_vars],
            var_neighbors: vec![vec![]; n_vars],
            swap_pairs: std::sync::OnceLock::new(),
            distinct_vars: Vec::new(),
        }
    }

    /// The number of variables.
    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// The number of clauses.
    pub fn n_clauses(&self) -> usize {
        self.clauses.len()
    }

    /// Adds a clause. Literals are signed integers (1-indexed variables).
    ///
    /// # Panics
    ///
    /// Panics if a literal is `0` or its variable exceeds `n_vars`; such a
    /// literal would otherwise cause an out-of-bounds access during search.
    pub fn add_clause(&mut self, literals: impl IntoIterator<Item = i64>) {
        let clause_idx = self.clauses.len();
        let clause: Vec<i64> = literals.into_iter().collect();

        // Collect the in-clause variable indices once to set up both
        // `clauses_per_var` and the pairwise `var_neighbors` entries.
        let mut vars: Vec<usize> = clause
            .iter()
            .map(|&lit| {
                assert!(
                    lit != 0 && lit.unsigned_abs() as usize <= self.n_vars,
                    "literal {lit} is out of range for a problem with {} variables",
                    self.n_vars
                );
                lit.unsigned_abs() as usize - 1
            })
            .collect();
        vars.sort_unstable();
        vars.dedup();

        for &v in &vars {
            self.clauses_per_var[v].push(clause_idx);
        }
        for (a_idx, &a) in vars.iter().enumerate() {
            for &b in &vars[a_idx + 1..] {
                insert_unique_sorted(&mut self.var_neighbors[a], b);
                insert_unique_sorted(&mut self.var_neighbors[b], a);
            }
        }
        self.swap_pairs = std::sync::OnceLock::new();
        self.distinct_vars.push(vars.len() == clause.len());
        self.clauses.push(clause);
    }

    /// The deduplicated clause-sharing pairs `(i, j)` with `i < j`, the
    /// swap-move neighborhood. Built lazily from `var_neighbors` on first
    /// call, then cached until the next [`Sat::add_clause`].
    pub(crate) fn clause_sharing_pairs(&self) -> &[(usize, usize)] {
        self.swap_pairs.get_or_init(|| {
            let mut pairs = Vec::new();
            for (i, neighbors) in self.var_neighbors.iter().enumerate() {
                // var_neighbors[i] is sorted, so the j > i suffix is contiguous.
                let start = neighbors.partition_point(|&j| j <= i);
                pairs.extend(neighbors[start..].iter().map(|&j| (i, j)));
            }
            pairs
        })
    }

    /// Returns the literals of clause `idx`.
    pub fn clause(&self, idx: usize) -> &[i64] {
        &self.clauses[idx]
    }

    /// Returns an iterator over all clauses.
    pub fn all_clauses(&self) -> impl Iterator<Item = &[i64]> {
        self.clauses.iter().map(|c| c.as_slice())
    }

    /// Returns the sorted, deduplicated set of variables that share at least
    /// one clause with variable `i` (0-indexed), excluding `i` itself.
    ///
    /// This is the precomputed set of variables whose gain may change when
    /// variable `i` is flipped, and the swap neighborhood is built from it.
    pub fn var_neighbors(&self, i: usize) -> &[usize] {
        &self.var_neighbors[i]
    }

    /// Returns `true` if the given clause is satisfied under assignment `x`.
    pub fn is_clause_satisfied(clause: &[i64], x: &[bool]) -> bool {
        clause.iter().any(|&lit| {
            let var = lit.unsigned_abs() as usize - 1;
            x[var] == (lit > 0)
        })
    }

    /// Counts the number of satisfied clauses under assignment `x`.
    pub fn calc_satisfied(&self, x: &[bool]) -> usize {
        self.clauses
            .iter()
            .filter(|c| Self::is_clause_satisfied(c, x))
            .count()
    }

    /// Calculates the change in satisfied-clause count when variable `i` (0-indexed) is flipped.
    ///
    /// Returns `gain` such that `calc_satisfied(x') = calc_satisfied(x) + gain`
    /// where `x'` is `x` with variable `i` flipped.
    pub fn calc_gain(&self, x: &[bool], i: usize) -> i64 {
        self.gain_of(i, |var| x[var])
    }

    /// Calculates the gain of variable `j` (0-indexed) assuming variable `flipped` has been
    /// virtually flipped (without actually modifying `x`).
    ///
    /// Used for efficiently computing swap-neighbor gain values.
    pub fn calc_gain_with_virtual_flip(&self, x: &[bool], flipped: usize, j: usize) -> i64 {
        self.gain_of(j, |var| if var == flipped { !x[var] } else { x[var] })
    }

    /// The gain of flipping variable `i` under the assignment `x_at` reads.
    /// `calc_gain` reads the assignment as is, the virtual-flip variant reads
    /// one variable inverted; the clause walk is the same.
    ///
    /// Each clause holding `i` is judged whole before and after the flip, so a
    /// clause that holds `i` more than once counts right. One that holds `i`
    /// and its negation is satisfied either way, and one that repeats a
    /// literal of `i` loses all its occurrences at once.
    fn gain_of(&self, i: usize, x_at: impl Fn(usize) -> bool) -> i64 {
        let mut gain = 0i64;
        for &clause_idx in &self.clauses_per_var[i] {
            let (mut was_sat, mut will_be_sat) = (false, false);
            for &lit in &self.clauses[clause_idx] {
                let var = lit.unsigned_abs() as usize - 1;
                let sat_now = x_at(var) == (lit > 0);
                was_sat |= sat_now;
                will_be_sat |= sat_now != (var == i);
            }
            gain += will_be_sat as i64 - was_sat as i64;
        }
        gain
    }

    /// Adds `sign` times clause `c`'s share of every flip gain to `gain`,
    /// reading the assignment `x`.
    ///
    /// A clause adds to the gain of each variable in it the change in its own
    /// satisfaction if that variable flipped, and nothing to any other
    /// variable. Taking out the shares of the clauses that hold `i` before
    /// flipping `i` and adding them back after updates every gain the flip
    /// changes, in O(length) per clause. A variable that occurs twice flips
    /// all its occurrences at once, as in [`Sat::calc_gain`].
    pub(crate) fn add_clause_shares(&self, c: usize, x: &[bool], gain: &mut [i64], sign: i64) {
        self.clause_shares(c, x, |v, share| gain[v] += sign * share);
    }

    /// Hands `add` clause `c`'s share of the flip gain of each variable in
    /// it, as [`add_clause_shares`](Self::add_clause_shares) adds them, and
    /// returns whether `x` satisfies the clause. Several gains can be kept in
    /// one walk of the clause this way.
    #[inline(always)]
    pub(crate) fn clause_shares(
        &self,
        c: usize,
        x: &[bool],
        mut add: impl FnMut(usize, i64),
    ) -> bool {
        let clause = &self.clauses[c];
        let var = |lit: i64| lit.unsigned_abs() as usize - 1;
        let sat = |lit: i64| x[var(lit)] == (lit > 0);
        let true_now = clause.iter().filter(|&&lit| sat(lit)).count();
        let was = (true_now > 0) as i64;
        if self.distinct_vars[c] {
            for &lit in clause {
                let s = sat(lit) as usize;
                let after = true_now - s + (1 - s);
                add(var(lit), (after > 0) as i64 - was);
            }
            return true_now > 0;
        }
        for (p, &lit) in clause.iter().enumerate() {
            let v = var(lit);
            if clause[..p].iter().any(|&l| var(l) == v) {
                continue;
            }
            let (mut s, mut u) = (0, 0);
            for &l in clause.iter().filter(|&&l| var(l) == v) {
                if sat(l) {
                    s += 1;
                } else {
                    u += 1;
                }
            }
            let after = true_now - s + u;
            add(v, (after > 0) as i64 - was);
        }
        true_now > 0
    }

    /// Sets `gain[i]` to [`Sat::calc_gain`] of every variable under `x`.
    ///
    /// Every clause adds its share to the gains of its own variables, so one
    /// pass over the clauses gives every gain, where asking each variable
    /// walks every clause once per variable in it.
    pub(crate) fn fill_gains(&self, x: &[bool], gain: &mut [i64]) {
        gain.fill(0);
        for c in 0..self.clauses.len() {
            self.add_clause_shares(c, x, gain, 1);
        }
    }

    /// The indices of the clauses that hold variable `i` (0-indexed).
    pub(crate) fn clauses_of(&self, i: usize) -> &[usize] {
        &self.clauses_per_var[i]
    }

    /// Loads a MaxSAT instance from a DIMACS CNF file.
    ///
    /// Lines starting with `c` or `%` are skipped, and so is an empty clause.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::FileLoad`] if the file cannot be read, if it has no
    /// `p cnf <n_vars> <n_clauses>` header or a clause comes before it, if a
    /// number does not parse, if a literal exceeds `n_vars`, or if the number
    /// of clauses differs from the header's.
    pub fn load_file(path: impl AsRef<std::path::Path>) -> Result<Self, crate::error::OptError> {
        use crate::building_blocks::instance::InstanceLines;

        let mut lines = InstanceLines::open(path)?;

        let mut n_clauses = 0usize;
        let mut sat = None::<Self>;

        while let Some(line) = lines.next_line()? {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('c') || trimmed.starts_with('%') {
                continue; // skip comments and SATLIB '%' terminator
            }
            if trimmed.starts_with('p') {
                // "p cnf <n_vars> <n_clauses>"
                let mut tokens = trimmed.split_whitespace();
                tokens.next(); // "p"
                tokens.next(); // "cnf"
                let n_vars: usize = lines
                    .parse_next(&mut tokens, "n_vars in header 'p cnf <n_vars> <n_clauses>'")?;
                n_clauses = lines.parse_next(
                    &mut tokens,
                    "n_clauses in header 'p cnf <n_vars> <n_clauses>'",
                )?;
                sat = Some(Self::new(n_vars));
                continue;
            }
            let s = sat.as_mut().ok_or_else(|| {
                lines.err("clause data found before header 'p cnf <n_vars> <n_clauses>'")
            })?;
            // clause line: space-separated literals terminated by 0
            let literals: Vec<i64> = trimmed
                .split_whitespace()
                .map(|t| t.parse::<i64>())
                .collect::<Result<_, _>>()
                .map_err(|e| lines.err(format!("failed to parse literal in clause: {e}")))?;
            let clause: Vec<i64> = literals.into_iter().take_while(|&v| v != 0).collect();
            if let Some(&lit) = clause
                .iter()
                .find(|&&lit| lit.unsigned_abs() as usize > s.n_vars)
            {
                return Err(lines.err(format!(
                    "literal {lit} exceeds n_vars = {} declared in the header",
                    s.n_vars
                )));
            }
            if !clause.is_empty() {
                s.add_clause(clause);
            }
        }

        let s = sat.ok_or_else(|| {
            lines.err_at(
                0,
                "file is empty or contains no header 'p cnf <n_vars> <n_clauses>'",
            )
        })?;
        if s.n_clauses() != n_clauses {
            return Err(lines.err_at(
                0,
                format!(
                    "clause count mismatch: header declares {} clauses, but {} were found",
                    n_clauses,
                    s.n_clauses()
                ),
            ));
        }
        Ok(s)
    }
}

impl ProblemTrait for Sat {
    type Solution = SatSolution;

    fn new_solution(&self, rng: &mut impl rand::Rng) -> SatSolution {
        let x = (0..self.n_vars).map(|_| rng.random_bool(0.5)).collect();
        SatSolution::new_from_assignment(self, x)
    }
}

impl crate::trait_defs::BinaryProblem for Sat {
    type Flip = super::SatFlipNeighbor;

    fn variable_indices(&self) -> impl Iterator<Item = usize> + Send + '_ {
        0..self.n_vars
    }

    fn random_variable(&self, rng: &mut impl rand::Rng) -> Option<usize> {
        (self.n_vars > 0).then(|| rng.random_range(0..self.n_vars))
    }

    fn variable(sol: &SatSolution, i: usize) -> bool {
        sol.x[i]
    }

    fn flip_move(&self, sol: &SatSolution, i: usize) -> Self::Flip {
        super::SatFlipNeighbor {
            i,
            gain: sol.gain[i],
        }
    }

    fn solution_from_assignment(&self, values: &[bool]) -> Result<SatSolution, OptError> {
        check_assignment(self, values, self.n_vars)?;
        Ok(SatSolution::new_from_assignment(self, values.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 3-variable, 3-clause SAT instance: (x1 ∨ x2), (¬x1 ∨ x3), (¬x2 ∨ ¬x3)
    fn make_sat() -> Sat {
        let mut sat = Sat::new(3);
        sat.add_clause([1, 2]); // x1 ∨ x2
        sat.add_clause([-1, 3]); // ¬x1 ∨ x3
        sat.add_clause([-2, -3]); // ¬x2 ∨ ¬x3
        sat
    }

    #[test]
    fn test_calc_satisfied() {
        let sat = make_sat();
        // x = [true, false, true]: (T∨F)=T, (F∨T)=T, (T∨F)=T → all satisfied
        assert_eq!(sat.calc_satisfied(&[true, false, true]), 3);
        // x = [false, false, false]: (F∨F)=F, (T∨F)=T, (T∨T)=T → 2 satisfied
        assert_eq!(sat.calc_satisfied(&[false, false, false]), 2);
    }

    #[test]
    fn test_calc_gain_matches_delta() {
        let sat = make_sat();
        let x = vec![true, false, true];
        let n_sat = sat.calc_satisfied(&x);
        for i in 0..3 {
            let mut x2 = x.clone();
            x2[i] = !x2[i];
            let expected_delta = sat.calc_satisfied(&x2) as i64 - n_sat as i64;
            assert_eq!(sat.calc_gain(&x, i), expected_delta, "gain[{}] mismatch", i);
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn test_add_clause_rejects_out_of_range_literal() {
        let mut sat = Sat::new(3);
        sat.add_clause([1, 4]);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn test_add_clause_rejects_zero_literal() {
        let mut sat = Sat::new(3);
        sat.add_clause([1, 0]);
    }

    #[test]
    fn test_load_file_rejects_literal_exceeding_n_vars() {
        use std::io::Write;
        let mut path = std::env::temp_dir();
        path.push(format!("optopus_sat_oob_{}.cnf", std::process::id()));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            writeln!(f, "p cnf 3 2").unwrap();
            writeln!(f, "1 -2 0").unwrap();
            writeln!(f, "2 -4 0").unwrap(); // variable 4 > n_vars = 3
        }
        let result = Sat::load_file(&path);
        let _ = std::fs::remove_file(&path);
        let err = result.expect_err("literal exceeding n_vars must be rejected");
        assert!(err.to_string().contains("exceeds n_vars"), "{err}");
    }

    #[test]
    fn test_var_neighbors_construction() {
        // (x1 ∨ x2): pairs (0,1)
        // (¬x1 ∨ x3): pairs (0,2)
        // (¬x2 ∨ ¬x3): pairs (1,2)
        let sat = make_sat();
        assert_eq!(sat.var_neighbors(0), &[1, 2]);
        assert_eq!(sat.var_neighbors(1), &[0, 2]);
        assert_eq!(sat.var_neighbors(2), &[0, 1]);

        // Variables appearing together in multiple clauses are not duplicated.
        let mut sat2 = Sat::new(3);
        sat2.add_clause([1, 2]);
        sat2.add_clause([1, 2, 3]);
        sat2.add_clause([-1, -2]);
        assert_eq!(sat2.var_neighbors(0), &[1, 2]);
        assert_eq!(sat2.var_neighbors(1), &[0, 2]);
        assert_eq!(sat2.var_neighbors(2), &[0, 1]);

        // A variable not co-occurring with anything has an empty neighbor list.
        let mut sat3 = Sat::new(3);
        sat3.add_clause([1]);
        sat3.add_clause([-2, 3]);
        assert_eq!(sat3.var_neighbors(0), &[] as &[usize]);
        assert_eq!(sat3.var_neighbors(1), &[2]);
        assert_eq!(sat3.var_neighbors(2), &[1]);
    }
}
