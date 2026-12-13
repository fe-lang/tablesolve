use std::{
    collections::{HashMap, VecDeque},
    hash::Hash,
    mem,
};

// Scan visits charged as one step against `Limits::max_steps`.
const SCAN_BATCH: usize = 256;

/// Result type returned by [`ResolutionContext::canonicalize`].
pub type CanonicalizeResult<K, B, R, E> = Result<CanonicalizeOutcome<K, B, R>, E>;

/// Result type returned by [`ResolutionContext::clauses`].
pub type ClausesResult<C, R, E> = Result<CallbackOutcome<Vec<C>, R>, E>;

/// The language-specific operations needed by the tabled search engine.
///
/// The engine owns only the proof-forest mechanics. Implementations keep type
/// normalization, unification, candidate filtering, substitutions, evidence,
/// and source information in their associated types and in these callbacks.
///
/// # Correctness contract
///
/// The engine cannot validate the semantic laws of an adapter:
///
/// - `Key` equality must be a congruence for resolution, not merely a pretty
///   syntactic equality. Canonicalization must preserve variable sharing,
///   binders, flex/rigid status and stable rigid origins; assumptions, local
///   givens, environment revisions, or other candidate-changing context must
///   also distinguish keys.
/// - `canonicalize`, `clauses`, and `answer_key` must be stable during one solve.
///   Candidate enumeration must be finite and may over-approximate matching,
///   but must not omit an applicable clause.
/// - `Rebase` must actualize answers capture-avoidably and allocate answer-local
///   variables fresh in the target branch. Rebasing should preserve answer
///   identity unless outputs are deliberately post-processed by the caller.
/// - `State` must isolate branch-local unification/evidence state. Advancing a
///   `(State, Answer)` pair must make finite progress: under the bounded
///   term-size assumption, only finitely many reachable continuation steps may
///   be produced. Re-suspending an unchanged state on the same goal forever is
///   invalid even though the goal table itself is finite.
/// - Every goal returned in [`Transition::Suspend`] must be expressed in the
///   caller coordinates paired with its `State`, after applying every
///   substitution and unification accumulated by that branch. Returning a
///   stale pre-unification goal can make canonical table sharing and candidate
///   indexing unsound. The engine cannot validate this invariant.
/// - Answer keys must satisfy the congruence documented on [`answer_key`](Self::answer_key).
/// - A goal returned in [`Transition::Collect`] obeys the same coordinate and
///   rebasing laws as a suspended goal. `resume_collected` must not depend on
///   the order of its answers or on which answer represents an answer key,
///   and must make finite progress like `resume`. It may suspend, collect
///   again, answer, or reject.
/// - Collecting is stratified: a collected subgoal must not depend, through
///   any chain of suspensions and collections, on the table that collects it.
///   The engine does not guess an answer set for such a cycle; the solve stops
///   with [`Completion::CollectCycle`].
/// - Observer callbacks and interior adapter caches must not change search
///   semantics during the run.
pub trait ResolutionContext {
    /// A goal in the coordinate system of the caller that produced it.
    type Goal;
    /// A canonical table key. Alpha-equivalent goals must produce equal keys.
    type Key: Clone + Eq + Hash;
    /// A candidate program clause or instance.
    type Clause;
    /// A canonical answer stored in a table entry.
    type Answer: Clone;
    /// Hashable identity used to suppress duplicate table answers.
    type AnswerKey: Eq + Hash;
    /// A root answer mapped back into the original caller's coordinates.
    type Output;
    /// A suspended, partially solved clause.
    type State: Clone;
    /// A mapping from a canonical table entry back to a caller's coordinates.
    type Rebase: Clone;
    /// A fatal adapter error. Ordinary matching failure is [`Transition::Reject`].
    type Error;
    /// A non-fatal, domain-specific reason that makes the result incomplete,
    /// such as a type-depth bound or cooperative cancellation.
    type StopReason;

    /// Canonicalize a goal for table lookup and retain how answers map back to
    /// the goal's caller.
    ///
    /// Return [`CanonicalizeOutcome::Stop`] when this callback discovers a
    /// controlled bound. The stopped outcome must still contain the real
    /// canonical key and caller mapping so the engine can build a valid report.
    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> CanonicalizeResult<Self::Key, Self::Rebase, Self::StopReason, Self::Error>;

    /// Return clauses applicable to `key`, in language-defined resolution
    /// order. Indexing, local givens, defaults, and coherence rules belong here.
    ///
    /// Use [`CallbackOutcome::Stop`] for a bound discovered while performing
    /// this callback. External cancellation belongs in [`check_stop`](Self::check_stop).
    fn clauses(
        &mut self,
        key: &Self::Key,
    ) -> ClausesResult<Self::Clause, Self::StopReason, Self::Error>;

    /// Match and instantiate one clause against `key`.
    fn apply_clause(
        &mut self,
        key: &Self::Key,
        clause: Self::Clause,
    ) -> Result<ContextTransition<Self>, Self::Error>;

    /// Resume a suspended clause with one answer to its current subgoal.
    ///
    /// `rebase` maps the tabled answer into the coordinate system captured by
    /// `state`. Implementations commonly restore a persistent unification
    /// environment here, merge the answer substitution, and either emit an
    /// answer or suspend on the next condition.
    fn resume(
        &mut self,
        parent: &Self::Key,
        state: Self::State,
        answer: Self::Answer,
        rebase: Self::Rebase,
    ) -> Result<ContextTransition<Self>, Self::Error>;

    /// Resume a [`Transition::Collect`] branch with the complete answer set of
    /// its subgoal.
    ///
    /// `answers` holds one canonical answer per answer key, in admission order,
    /// and may be empty. `rebase` maps them into the coordinate system captured
    /// by `state`, as for [`resume`](Self::resume). The engine calls this once
    /// per registration, only after the subgoal's table is sealed, and never
    /// with a partial set.
    ///
    /// The default implementation panics. Adapters that never return
    /// [`Transition::Collect`] need not implement it.
    fn resume_collected(
        &mut self,
        parent: &Self::Key,
        state: Self::State,
        answers: &[Self::Answer],
        rebase: Self::Rebase,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        let _ = (parent, state, answers, rebase);
        panic!("an adapter that returns `Transition::Collect` must implement `resume_collected`")
    }

    /// Map a root table answer back into the original caller's coordinates.
    fn rebase_answer(
        &mut self,
        answer: &Self::Answer,
        rebase: &Self::Rebase,
    ) -> Result<Self::Output, Self::Error>;

    /// Compute an answer's identity for tabling purposes.
    ///
    /// This is deliberately language-defined. For example, a compiler may
    /// compare only a canonical substitution and instance origin while keeping
    /// evidence payloads out of duplicate detection. Equality of answer keys
    /// must be a congruence for `resume`: replacing one answer with another
    /// having the same key must not change any consumer's possible transitions.
    /// The mapping must also remain stable for the duration of a solve, and
    /// every table must have only finitely many reachable answer keys under the
    /// bounded term-size assumption. Do not include ever-growing recursive
    /// evidence or allocation identities unless they affect resumption.
    fn answer_key(&self, key: &Self::Key, answer: &Self::Answer) -> Self::AnswerKey;

    /// Poll externally changing state at an engine work-item boundary.
    ///
    /// This is intended for IDE cancellation or a quota controlled outside the
    /// current callback. Bounds discovered inside `canonicalize`, `clauses`,
    /// `apply_clause`, or `resume` should be returned directly from that
    /// callback instead.
    fn check_stop(&mut self) -> Option<Self::StopReason> {
        None
    }
}

/// A canonical table key paired with a mapping back to its caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Canonical<K, R> {
    /// Canonical identity used to find or create the goal's table.
    pub key: K,
    /// Mapping from answers in canonical coordinates back to the caller.
    pub rebase: R,
}

impl<K, R> Canonical<K, R> {
    /// Pair a canonical table key with its caller-specific answer mapping.
    pub fn new(key: K, rebase: R) -> Self {
        Self { key, rebase }
    }
}

/// The result of canonicalizing a goal.
///
/// Even a controlled stop carries the canonical key and caller mapping. This
/// lets a root canonicalization stop produce a normal [`Report`] without
/// inventing or losing its root key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanonicalizeOutcome<K, B, R> {
    /// Continue resolution with the canonicalized goal.
    Continue(Canonical<K, B>),
    /// Preserve the canonicalized goal but stop resolution as incomplete.
    Stop {
        /// Canonical key and caller mapping discovered before the stop.
        canonical: Canonical<K, B>,
        /// Adapter-defined reason for stopping.
        reason: R,
    },
}

impl<K, B, R> CanonicalizeOutcome<K, B, R> {
    /// Construct a continuing canonicalization outcome.
    pub fn continuing(canonical: Canonical<K, B>) -> Self {
        Self::Continue(canonical)
    }

    /// Construct a stopped canonicalization outcome that retains its key and mapping.
    pub fn stopped(canonical: Canonical<K, B>, reason: R) -> Self {
        Self::Stop { canonical, reason }
    }

    fn into_parts(self) -> (Canonical<K, B>, Option<R>) {
        match self {
            Self::Continue(canonical) => (canonical, None),
            Self::Stop { canonical, reason } => (canonical, Some(reason)),
        }
    }
}

impl<K, B, R> From<Canonical<K, B>> for CanonicalizeOutcome<K, B, R> {
    fn from(canonical: Canonical<K, B>) -> Self {
        Self::Continue(canonical)
    }
}

/// A callback value or a controlled, non-fatal stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallbackOutcome<T, R> {
    /// Continue resolution with the callback's value.
    Continue(T),
    /// Stop resolution as incomplete for the supplied adapter-defined reason.
    Stop(R),
}

impl<T, R> CallbackOutcome<T, R> {
    /// Construct a continuing callback outcome.
    pub fn continuing(value: T) -> Self {
        Self::Continue(value)
    }
}

impl<T, R> From<T> for CallbackOutcome<T, R> {
    fn from(value: T) -> Self {
        Self::Continue(value)
    }
}

/// The result of advancing a generator or consumer once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transition<G, S, A, R> {
    /// The clause/answer combination does not apply on this branch.
    Reject,
    /// The branch has proved its ancestor goal.
    Answer(A),
    /// The branch has proved its ancestor goal, and no other answer of that
    /// goal's table can be observed.
    ///
    /// The engine admits the answer as for [`Answer`](Self::Answer), then
    /// completes the table, even if the answer is a duplicate: the table
    /// admits no further answer and is sealed at once, its remaining work
    /// and held [`DeferredAnswer`](Self::DeferredAnswer)s are discarded, and
    /// tables that only it waits on no longer matter to the solve.
    ///
    /// The adapter must ensure that this answer makes every other answer of
    /// the table unobservable to its consumers and collectors; the engine
    /// cannot check it. Otherwise the result depends on scheduling: if the
    /// table also has another answer, a collector that counts the table's
    /// answers sees 2 when that answer is admitted first, and 1 when it is
    /// discarded.
    FinalAnswer(A),
    /// The branch has proved its ancestor goal with an answer that is
    /// admitted only when no other work remains.
    ///
    /// The engine holds the answer, and its table cannot seal while it is
    /// held. When the work queue is empty, every held answer is admitted, in
    /// the order produced, as for [`Answer`](Self::Answer), unless its table
    /// was completed by a [`FinalAnswer`](Self::FinalAnswer) meanwhile, and
    /// the solve continues. For an adapter that meets the `FinalAnswer`
    /// obligation, which ordinary and final answers exist when the queue
    /// empties does not depend on scheduling, so neither does whether a
    /// deferred answer is discarded. A stopped solve never admits held
    /// answers.
    DeferredAnswer(A),
    /// The branch depends on another goal and must be resumed for each answer.
    ///
    /// `goal` must have every substitution/unification accumulated in `state`
    /// applied and must use that state's caller coordinates. The
    /// canonicalization mapping returned for this goal must map answers back to
    /// those same coordinates.
    Suspend {
        /// Next caller-local goal on which this branch depends.
        goal: G,
        /// Partially solved branch state to resume for each subgoal answer.
        state: S,
    },
    /// The branch depends on the complete answer set of another goal and must
    /// be resumed once with all of it.
    ///
    /// `goal` follows the same rules as for [`Suspend`](Self::Suspend). The
    /// engine calls [`ResolutionContext::resume_collected`] once, after the
    /// goal's table is sealed: it has no queued work, no held deferred
    /// answer, and every table it waits on is sealed, or it was completed by a
    /// [`FinalAnswer`](Self::FinalAnswer). A sealed table never receives
    /// another answer. The set may be empty, so a collector can decide
    /// absence, priority, or uniqueness. A collected table on a cycle through
    /// its collector stops the solve with [`Completion::CollectCycle`] if the
    /// root still needs it. An incomplete solve can leave a registration
    /// unresumed, but never resumes one with a partial set. A collector
    /// registered by a completed table is discarded.
    Collect {
        /// Next caller-local goal whose complete answer set this branch needs.
        goal: G,
        /// Partially solved branch state to resume once with that set.
        state: S,
    },
    /// Stop with a partial report rather than misclassifying it as saturated.
    Stop(R),
}

/// The transition type produced by a particular [`ResolutionContext`].
pub type ContextTransition<C> = Transition<
    <C as ResolutionContext>::Goal,
    <C as ResolutionContext>::State,
    <C as ResolutionContext>::Answer,
    <C as ResolutionContext>::StopReason,
>;

/// Work-item scheduling policy.
///
/// For a monotone, finite, stratified search satisfying the adapter correctness
/// contract, both policies compute the same saturated answer set, but answer
/// order differs. With `max_root_answers`, the returned subset is therefore
/// scheduler-dependent. Outside the bounded term-size assumption, depth-first
/// scheduling can starve later clauses on an infinitely growing first branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scheduling {
    /// The paper's two-stack policy: resumptions have priority and generators
    /// are expanded depth-first.
    DepthFirst,
    /// A single FIFO worklist that fairly interleaves generators and resumptions.
    Fair,
}

/// Resource and result bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Limits {
    /// Maximum generator, resumption, and collection work items processed.
    ///
    /// When the queue is empty while collectors wait on open tables, the
    /// engine scans the open dependency graph for components it can seal.
    /// Each scan charges one step per started batch of 256 node and edge
    /// visits, so this limit also bounds scan work. Adapters that never
    /// collect never scan.
    pub max_steps: Option<usize>,
    /// Maximum number of distinct canonical subgoals.
    pub max_tables: Option<usize>,
    /// Stop after this many distinct canonical root answer keys.
    ///
    /// A cutoff such as `Some(2)` is valid for uniqueness-versus-ambiguity only
    /// if canonical answer identity matches final candidate identity, rebasing
    /// preserves it, and no later priority/coherence phase can discard or
    /// prefer answers. It also makes the returned answer subset scheduler-
    /// dependent. Collectors waiting on open tables and held deferred
    /// answers count as outstanding work, and the cutoff never seals a
    /// table, so a collector is never resumed with a truncated set.
    pub max_root_answers: Option<usize>,
    /// Maximum number of queued generator, resumption, and collection work
    /// items. This bounds a single answer's fan-out before the step limit can
    /// take effect. Collectors waiting on an open table are not queued work;
    /// each was registered by a processed step.
    pub max_pending_work: Option<usize>,
}

impl Limits {
    /// No engine-level bounds. Termination then relies on the bounded term-size
    /// assumption of tabled resolution.
    pub const UNBOUNDED: Self = Self {
        max_steps: None,
        max_tables: None,
        max_root_answers: None,
        max_pending_work: None,
    };
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_steps: Some(100_000),
            max_tables: Some(10_000),
            max_root_answers: None,
            max_pending_work: Some(100_000),
        }
    }
}

/// Tabled-engine configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Config {
    /// Policy used to order generator and resumption work.
    pub scheduling: Scheduling,
    /// Resource and result bounds applied during resolution.
    pub limits: Limits,
}

impl Config {
    /// The paper's scheduling policy without resource bounds.
    pub const fn unbounded() -> Self {
        Self {
            scheduling: Scheduling::DepthFirst,
            limits: Limits::UNBOUNDED,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            scheduling: Scheduling::DepthFirst,
            limits: Limits::default(),
        }
    }
}

/// Why the engine stopped.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Completion<R> {
    /// The root table was sealed, or all scheduled generators and consumers
    /// reached a fixpoint. Every collector was resumed with a complete answer
    /// set, except those of tables that the root reaches only through tables
    /// completed by [`Transition::FinalAnswer`].
    Saturated,
    /// Enough root answers were found for the caller's requested classification.
    RootAnswerLimit {
        /// Configured root-answer cutoff that was reached.
        limit: usize,
    },
    /// The work-item budget was exhausted before saturation.
    StepLimit {
        /// Configured maximum number of processed work items.
        limit: usize,
    },
    /// A fresh canonical subgoal would have exceeded the table budget.
    TableLimit {
        /// Configured maximum number of canonical tables.
        limit: usize,
    },
    /// Enqueuing another generator or resumption would exceed the pending-work
    /// budget.
    PendingWorkLimit {
        /// Configured maximum number of queued work items.
        limit: usize,
    },
    /// Remaining work waits on a collection whose table depends on its own
    /// collector, so no table on the cycle can be sealed.
    ///
    /// The result is incomplete, but not because of a resource bound. No
    /// collector was resumed with a partial answer set.
    CollectCycle {
        /// A closed dependency path, each edge's `subgoal` being the next
        /// edge's `parent`, containing at least one collecting edge. Map table
        /// IDs to keys through [`Event::TableCreated`].
        witness: Vec<CycleEdge>,
    },
    /// The language adapter requested a controlled, incomplete stop.
    Adapter(R),
}

impl<R> Completion<R> {
    /// Whether the result represents a complete least-fixpoint computation.
    pub fn is_saturated(&self) -> bool {
        matches!(self, Self::Saturated)
    }

    /// Whether an engine-owned step, table, or pending-work limit stopped the
    /// computation. Adapter stop reasons are intentionally not classified; the
    /// caller decides whether they represent a resource bound or cancellation.
    pub fn resource_exhausted(&self) -> bool {
        matches!(
            self,
            Self::StepLimit { .. } | Self::TableLimit { .. } | Self::PendingWorkLimit { .. }
        )
    }
}

/// Stable counters useful for regression tests, telemetry, and diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Stats {
    /// Number of distinct canonical goal tables created.
    pub tables_created: usize,
    /// Number of work items processed plus scan batches charged by
    /// [`Limits::max_steps`].
    pub steps: usize,
    /// Number of candidate clauses passed to the adapter for matching.
    pub clauses_tried: usize,
    /// Number of consumer occurrences registered on subgoal tables.
    pub consumers_suspended: usize,
    /// Number of consumer-answer pairs passed to the adapter for resumption.
    pub resumptions: usize,
    /// Number of collector occurrences registered on subgoal tables.
    pub collects_registered: usize,
    /// Number of complete answer sets passed to the adapter.
    pub collects_resumed: usize,
    /// Number of queued collections discarded because their parent table was
    /// completed by [`Transition::FinalAnswer`].
    pub collects_discarded: usize,
    /// Number of dependency-graph scans run while collectors waited.
    pub scc_scans: usize,
    /// Number of nodes and edges visited by those scans.
    pub scc_visits: usize,
    /// Number of distinct canonical answers admitted across all tables.
    pub answers_added: usize,
    /// Number of candidate answers rejected by answer-key deduplication.
    pub duplicate_answers: usize,
    /// Number of answers held by [`Transition::DeferredAnswer`], whether or
    /// not they were later admitted.
    pub deferred_answers: usize,
    /// Largest number of generator, resumption, and collection work items
    /// queued at once.
    pub max_pending_work: usize,
}

/// A table identifier stable only within one solve.
///
/// IDs are assigned in creation order. They are opaque correlation tokens for
/// observers, not persistent identities and not stable across schedulers or
/// separate calls to `solve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TableId(usize);

impl TableId {
    /// Return the table's zero-based creation index within its solve.
    pub const fn index(self) -> usize {
        self.0
    }
}

/// A suspension occurrence identifier stable only within one solve.
///
/// Every registered consumer receives a distinct ID, even when another
/// consumer has the same parent and canonical subgoal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ConsumerId(usize);

impl ConsumerId {
    /// Return the consumer's zero-based registration index within its solve.
    pub const fn index(self) -> usize {
        self.0
    }
}

/// An admitted canonical answer identifier stable only within one solve.
///
/// Duplicate candidates do not receive a fresh ID; their observer event points
/// at the already admitted answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AnswerId(usize);

impl AnswerId {
    /// Return the answer's zero-based admission index within its solve.
    pub const fn index(self) -> usize {
        self.0
    }
}

/// The resume operation that produced a continuation or answer.
///
/// The pair identifies one exact branch: the same consumer resumed by two
/// admitted answers has two different provenance values. A collector is
/// resumed once, so its consumer alone identifies the branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResumeProvenance {
    /// Consumer or collector occurrence that was resumed.
    pub consumer: ConsumerId,
    /// Admitted subgoal answer used for the resumption, or `None` when a
    /// collector was resumed with its subgoal's complete answer set.
    pub answer: Option<AnswerId>,
}

/// One dependency edge of a [`Completion::CollectCycle`] witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CycleEdge {
    /// Table whose branch registered the dependency.
    pub parent: TableId,
    /// Table on which the branch waits.
    pub subgoal: TableId,
    /// Whether the branch collects the subgoal rather than suspending on it.
    pub collect: bool,
}

/// Whether to collect answerless dependency information.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnswerlessMode {
    /// Skip dependency-graph post-processing and its key cloning/hashing.
    Omit,
    /// Collect the deduplicated answerless table dependency graph.
    DependencyGraph,
}

/// Optional report post-processing independent of search semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReportOptions {
    answerless: AnswerlessMode,
}

impl ReportOptions {
    /// Construct options that collect the answerless dependency graph.
    pub const fn new() -> Self {
        Self {
            answerless: AnswerlessMode::DependencyGraph,
        }
    }

    /// Select whether answerless dependency information is collected.
    pub const fn with_answerless(mut self, mode: AnswerlessMode) -> Self {
        self.answerless = mode;
        self
    }

    /// Return the configured answerless reporting mode.
    pub const fn answerless_mode(self) -> AnswerlessMode {
        self.answerless
    }
}

impl Default for ReportOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// One deduplicated dependency from an answerless parent table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnswerlessEdge<K> {
    /// Canonical key of the answerless subgoal.
    pub subgoal: K,
    /// Number of distinct registered consumers represented by this edge.
    ///
    /// This aggregate is not continuation lineage. Use the observer's
    /// `ConsumerId` and `ResumeProvenance` events when exact branches matter.
    pub consumer_count: usize,
    /// Number of distinct registered collectors represented by this edge,
    /// whether or not they were resumed.
    pub collector_count: usize,
}

/// One answerless table and the answerless subgoals on which its consumers or
/// collectors are registered.
///
/// This is intentionally structural rather than textual. A compiler can map
/// the keys back to predicates and spans, hide inaccessible/private predicates,
/// collapse cycles, or select a single actionable leaf for its diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnswerlessTable<K> {
    /// Canonical key of this answerless table.
    pub key: K,
    /// Deduplicated answerless subgoals with consumers or collectors registered
    /// by this table.
    pub waiting_on: Vec<AnswerlessEdge<K>>,
}

/// Answerless diagnostics requested for a solve.
///
/// `Omitted` is intentionally distinct from an empty collected graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnswerlessReport<K> {
    /// Dependency collection was disabled by [`ReportOptions`].
    Omitted,
    /// Collected answerless tables and their deduplicated dependencies.
    DependencyGraph(Vec<AnswerlessTable<K>>),
}

impl<K> AnswerlessReport<K> {
    /// Whether dependency-graph collection was omitted.
    pub fn is_omitted(&self) -> bool {
        matches!(self, Self::Omitted)
    }

    /// Borrow the collected dependency graph, or return `None` when omitted.
    pub fn as_dependency_graph(&self) -> Option<&[AnswerlessTable<K>]> {
        match self {
            Self::Omitted => None,
            Self::DependencyGraph(graph) => Some(graph),
        }
    }

    /// Consume the report and return its dependency graph, or `None` when omitted.
    pub fn into_dependency_graph(self) -> Option<Vec<AnswerlessTable<K>>> {
        match self {
            Self::Omitted => None,
            Self::DependencyGraph(graph) => Some(graph),
        }
    }
}

/// The result of one tabled-resolution run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report<K, O, R> {
    /// Canonical root key, useful for correlating traces and answerless tables.
    pub root: K,
    /// Root answers with distinct canonical answer keys, mapped back to the
    /// original caller. `Output` values are not deduplicated again, so adapters
    /// should preserve answer identity across rebasing or post-process them.
    pub answers: Vec<O>,
    /// Reason resolution saturated or stopped with a partial result.
    pub completion: Completion<R>,
    /// Work and result counters accumulated during the solve.
    pub stats: Stats,
    /// Optional answerless dependency graph in table creation order.
    ///
    /// This is a proven failure graph only when resolution saturated without a
    /// root answer. Otherwise it is a partial snapshot that may include failed
    /// alternatives beside a successful root proof.
    pub answerless: AnswerlessReport<K>,
}

/// The report type produced by a particular [`ResolutionContext`].
pub type SolveReport<C> = Report<
    <C as ResolutionContext>::Key,
    <C as ResolutionContext>::Output,
    <C as ResolutionContext>::StopReason,
>;

/// The complete result type produced by a particular [`ResolutionContext`].
pub type SolveResult<C> = Result<SolveReport<C>, <C as ResolutionContext>::Error>;

impl<K, O, R> Report<K, O, R> {
    /// Whether `answers` is the complete saturated root answer set.
    pub fn answers_complete(&self) -> bool {
        self.completion.is_saturated()
    }

    /// Whether saturation proves that the root has no answer.
    pub fn proves_no_answer(&self) -> bool {
        self.answers_complete() && self.answers.is_empty()
    }

    /// Alias for [`answers_complete`](Self::answers_complete).
    pub fn is_saturated(&self) -> bool {
        self.answers_complete()
    }

    /// Whether an engine-owned resource bound stopped resolution.
    pub fn resource_exhausted(&self) -> bool {
        self.completion.resource_exhausted()
    }
}

/// A zero-copy observation emitted by the engine.
///
/// Observers are the optional high-detail diagnostics boundary. Production
/// callers can use `()` for no overhead beyond the callback dispatch, while a
/// compiler can retain only source-bearing events relevant to an error.
///
/// All IDs are opaque and scoped to one solve. `predecessor` and `produced_by`
/// correlate a continuation with the exact consumer-answer resume, or collector
/// resume, that created it. References to keys, clauses, states, rebasing mappings, and answers are
/// valid only for the duration of [`Observer::observe`]. Clone or translate any
/// data needed after the callback; neither the event stream nor [`Report`]
/// retains `State` or `Rebase` values.
pub enum Event<'a, C>
where
    C: ResolutionContext,
{
    /// A canonical table was created after its clauses were enumerated.
    TableCreated {
        /// Identifier assigned to the new table.
        table_id: TableId,
        /// Canonical key stored by the table.
        key: &'a C::Key,
        /// Number of clauses returned by the adapter for this table.
        clause_count: usize,
    },
    /// A generator is about to ask the adapter to apply one clause.
    ClauseAttempt {
        /// Identifier of the table whose generator is advancing.
        table_id: TableId,
        /// Canonical goal against which the clause will be matched.
        key: &'a C::Key,
        /// Candidate clause about to be passed to [`ResolutionContext::apply_clause`].
        clause: &'a C::Clause,
    },
    /// A clause attempt returned [`Transition::Reject`].
    ClauseRejected {
        /// Identifier of the table whose clause was rejected.
        table_id: TableId,
        /// Canonical goal against which the rejected clause was matched.
        key: &'a C::Key,
    },
    /// A branch registered a consumer or collector on a canonical subgoal table.
    ///
    /// Consumers and collectors share one ID space.
    Suspended {
        /// Identifier assigned to this suspension occurrence.
        consumer_id: ConsumerId,
        /// Resume operation that produced this suspension, if any.
        predecessor: Option<ResumeProvenance>,
        /// Identifier of the table whose branch suspended.
        parent_table_id: TableId,
        /// Identifier of the table that will supply answers to the consumer.
        subgoal_table_id: TableId,
        /// Canonical key of the table whose branch suspended.
        parent: &'a C::Key,
        /// Canonical key of the subgoal table supplying answers.
        subgoal: &'a C::Key,
        /// Partially solved adapter state retained by the consumer.
        state: &'a C::State,
        /// Mapping from canonical subgoal answers into the consumer's coordinates.
        rebase: &'a C::Rebase,
        /// Whether the branch returned [`Transition::Collect`] rather than
        /// [`Transition::Suspend`].
        collect: bool,
    },
    /// A consumer is about to be resumed with one admitted subgoal answer.
    ResumeAttempt {
        /// Identifier of the consumer being resumed.
        consumer_id: ConsumerId,
        /// Identifier of the admitted answer used for this attempt.
        answer_id: AnswerId,
        /// Identifier of the consumer's parent table.
        parent_table_id: TableId,
        /// Identifier of the table that owns the answer.
        subgoal_table_id: TableId,
        /// Canonical key of the consumer's parent table.
        parent: &'a C::Key,
        /// Canonical key of the table that owns the answer.
        subgoal: &'a C::Key,
        /// Partially solved adapter state being resumed.
        state: &'a C::State,
        /// Mapping from the canonical answer into the consumer's coordinates.
        rebase: &'a C::Rebase,
        /// Canonical answer about to be passed to [`ResolutionContext::resume`].
        answer: &'a C::Answer,
    },
    /// A consumer resumption returned [`Transition::Reject`].
    ResumeRejected {
        /// Identifier of the rejected consumer occurrence.
        consumer_id: ConsumerId,
        /// Identifier of the answer rejected by that consumer.
        answer_id: AnswerId,
        /// Identifier of the consumer's parent table.
        parent_table_id: TableId,
        /// Identifier of the table that owns the rejected answer.
        subgoal_table_id: TableId,
        /// Canonical key of the consumer's parent table.
        parent: &'a C::Key,
        /// Canonical key of the table that owns the rejected answer.
        subgoal: &'a C::Key,
    },
    /// A collector is about to be resumed with its subgoal's complete answer set.
    CollectAttempt {
        /// Identifier of the collector being resumed.
        consumer_id: ConsumerId,
        /// Identifier of the collector's parent table.
        parent_table_id: TableId,
        /// Identifier of the sealed table that owns the answers.
        subgoal_table_id: TableId,
        /// Canonical key of the collector's parent table.
        parent: &'a C::Key,
        /// Canonical key of the sealed table that owns the answers.
        subgoal: &'a C::Key,
        /// Partially solved adapter state being resumed.
        state: &'a C::State,
        /// Mapping from the canonical answers into the collector's coordinates.
        rebase: &'a C::Rebase,
        /// Identifiers of the admitted answers, parallel to `answers`.
        answer_ids: &'a [AnswerId],
        /// Answers about to be passed to [`ResolutionContext::resume_collected`].
        answers: &'a [C::Answer],
    },
    /// A collector resumption returned [`Transition::Reject`].
    CollectRejected {
        /// Identifier of the rejected collector occurrence.
        consumer_id: ConsumerId,
        /// Identifier of the collector's parent table.
        parent_table_id: TableId,
        /// Identifier of the sealed table whose answer set was rejected.
        subgoal_table_id: TableId,
        /// Canonical key of the collector's parent table.
        parent: &'a C::Key,
        /// Canonical key of the sealed table whose answer set was rejected.
        subgoal: &'a C::Key,
    },
    /// A candidate answer had a new answer key and was admitted to its table.
    AnswerAdded {
        /// Identifier of the table receiving the answer.
        table_id: TableId,
        /// Identifier assigned to the admitted answer.
        answer_id: AnswerId,
        /// Resume operation that produced the answer, or `None` for a generator.
        produced_by: Option<ResumeProvenance>,
        /// Canonical key of the table receiving the answer.
        key: &'a C::Key,
        /// Canonical answer admitted to the table.
        answer: &'a C::Answer,
    },
    /// A candidate answer had an answer key already admitted to its table.
    DuplicateAnswer {
        /// Identifier of the table that already contains the answer key.
        table_id: TableId,
        /// Identifier of the previously admitted answer with the same key.
        existing_answer_id: AnswerId,
        /// Resume operation that produced the duplicate, or `None` for a generator.
        produced_by: Option<ResumeProvenance>,
        /// Canonical key of the table that rejected the duplicate.
        key: &'a C::Key,
        /// Candidate answer rejected by answer-key deduplication.
        answer: &'a C::Answer,
    },
    /// Resolution recorded its first non-saturated completion reason.
    Stopped {
        /// Completion reason that will be returned in the final report.
        completion: &'a Completion<C::StopReason>,
    },
}

/// Receives optional proof-forest events without coupling the engine to a
/// particular diagnostics or tracing framework.
pub trait Observer<C>
where
    C: ResolutionContext,
{
    /// Receive one structural event during resolution.
    ///
    /// References in `event` are valid only for this call. Implementations that
    /// need a durable trace must clone or translate the relevant values.
    fn observe(&mut self, event: Event<'_, C>);
}

impl<C> Observer<C> for ()
where
    C: ResolutionContext,
{
    #[inline]
    fn observe(&mut self, _event: Event<'_, C>) {}
}

/// Solve with the default no-op observer.
pub fn solve<C>(context: &mut C, goal: C::Goal, config: Config) -> SolveResult<C>
where
    C: ResolutionContext,
{
    solve_with_options(context, goal, config, ReportOptions::default())
}

/// Solve with report post-processing options and the default no-op observer.
pub fn solve_with_options<C>(
    context: &mut C,
    goal: C::Goal,
    config: Config,
    options: ReportOptions,
) -> SolveResult<C>
where
    C: ResolutionContext,
{
    solve_with_observer_and_options(context, goal, config, options, &mut ())
}

/// Solve while emitting structural events to `observer`.
pub fn solve_with_observer<C, O>(
    context: &mut C,
    goal: C::Goal,
    config: Config,
    observer: &mut O,
) -> SolveResult<C>
where
    C: ResolutionContext,
    O: Observer<C>,
{
    solve_with_observer_and_options(context, goal, config, ReportOptions::default(), observer)
}

/// Solve with both structural observation and report post-processing options.
pub fn solve_with_observer_and_options<C, O>(
    context: &mut C,
    goal: C::Goal,
    config: Config,
    options: ReportOptions,
    observer: &mut O,
) -> SolveResult<C>
where
    C: ResolutionContext,
    O: Observer<C>,
{
    let (canonical, callback_stop) = context.canonicalize(goal)?.into_parts();
    let Canonical {
        key: root,
        rebase: root_rebase,
    } = canonical;
    let mut engine = Engine::new(context, observer, root.clone(), config, options);

    if let Some(reason) = callback_stop {
        engine.stop(Completion::Adapter(reason));
    } else if let Some(reason) = engine.context.check_stop() {
        engine.stop(Completion::Adapter(reason));
    } else if config.limits.max_root_answers == Some(0) {
        engine.stop(Completion::RootAnswerLimit { limit: 0 });
    } else {
        engine.ensure_entry(root.clone())?;
        engine.run()?;
    }

    engine.finish(root_rebase)
}

struct Engine<'a, C, O>
where
    C: ResolutionContext,
    O: Observer<C>,
{
    context: &'a mut C,
    observer: &'a mut O,
    root: C::Key,
    config: Config,
    options: ReportOptions,
    table: HashMap<C::Key, TableEntry<C>>,
    table_order: Vec<C::Key>,
    nodes: Vec<Node<C>>,
    work: WorkQueues<C>,
    // Deferred answers in the order produced, each holding a pending count
    // on its table.
    held: VecDeque<HeldAnswer<C>>,
    completion: Option<Completion<C::StopReason>>,
    stats: Stats,
    next_table_id: usize,
    next_consumer_id: usize,
    next_answer_id: usize,
}

impl<'a, C, O> Engine<'a, C, O>
where
    C: ResolutionContext,
    O: Observer<C>,
{
    fn new(
        context: &'a mut C,
        observer: &'a mut O,
        root: C::Key,
        config: Config,
        options: ReportOptions,
    ) -> Self {
        Self {
            context,
            observer,
            root,
            config,
            options,
            table: HashMap::new(),
            table_order: Vec::new(),
            nodes: Vec::new(),
            work: WorkQueues::new(config.scheduling),
            held: VecDeque::new(),
            completion: None,
            stats: Stats::default(),
            next_table_id: 0,
            next_consumer_id: 0,
            next_answer_id: 0,
        }
    }

    fn run(&mut self) -> Result<(), C::Error> {
        // The root is the first table. Once it is sealed its answers are
        // final, and any work left belongs to tables it no longer needs.
        while self.completion.is_none() && !self.nodes[0].sealed {
            if self.work.is_empty() {
                // Nothing else can happen, so admit the held answers, all of
                // them before any of their tables is released.
                if !self.held.is_empty() {
                    let tables: Vec<_> = self.held.iter().map(|held| held.table_id).collect();
                    while self.completion.is_none()
                        && let Some(held) = self.held.pop_front()
                    {
                        if !self.nodes[held.table_id.0].completed {
                            self.produce_answer(
                                held.table_id,
                                held.key,
                                held.answer,
                                held.produced_by,
                            );
                        }
                    }
                    for table_id in tables {
                        self.release(table_id);
                    }
                    continue;
                }
                // Without parked collectors nothing waits for a seal, and the
                // remaining open tables are saturated positive cycles.
                if self.stats.collects_registered
                    == self.stats.collects_resumed + self.stats.collects_discarded
                {
                    break;
                }
                match self.positive_sinks() {
                    Ok(ready) => self.seal(ready),
                    Err(completion) => self.stop(completion),
                }
                continue;
            }

            let item = self.work.pop().expect("non-empty work queues");
            let destination = item.destination();
            // A completed table admits no answer, so its work is dropped
            // without a step.
            if self.nodes[destination.0].completed {
                self.stats.collects_discarded += usize::from(matches!(item, WorkItem::Collect(_)));
            } else {
                if let Some(reason) = self.context.check_stop() {
                    self.stop(Completion::Adapter(reason));
                    break;
                }
                if let Some(limit) = self.config.limits.max_steps
                    && self.stats.steps >= limit
                {
                    self.stop(Completion::StepLimit { limit });
                    break;
                }
                self.stats.steps += 1;
                match item {
                    WorkItem::Generator(node) => self.step_generator(node)?,
                    WorkItem::Resume { consumer, answer } => {
                        self.step_consumer(consumer, answer)?;
                    }
                    WorkItem::Collect(consumer) => self.step_collector(consumer)?,
                }
            }
            // The item has queued its successors and registered its
            // dependencies, so it is safe to release its pending count.
            self.release(destination);
        }
        if self.completion.is_none()
            && let Some(reason) = self.context.check_stop()
        {
            self.stop(Completion::Adapter(reason));
        }
        Ok(())
    }

    fn release(&mut self, id: TableId) {
        let node = &mut self.nodes[id.0];
        node.pending -= 1;
        if node.pending == 0 && !node.sealed && self.completion.is_none() {
            self.seal(vec![id]);
        }
    }

    // Seal `ready`, then every parent left with no pending count. All of
    // `ready` is marked before any parent is released, and each collector
    // takes a pending count on its parent before the parent's dependency
    // count is released, so no parent seals early.
    fn seal(&mut self, mut ready: Vec<TableId>) {
        for id in &ready {
            self.nodes[id.0].sealed = true;
        }
        while let Some(id) = ready.pop() {
            for consumer in mem::take(&mut self.nodes[id.0].parked) {
                if !self.push(WorkItem::Collect(consumer)) {
                    return;
                }
            }
            for parent in mem::take(&mut self.nodes[id.0].parents) {
                let node = &mut self.nodes[parent.0];
                node.pending -= 1;
                if node.pending == 0 && !node.sealed {
                    node.sealed = true;
                    ready.push(parent);
                }
            }
        }
    }

    // Called only when the queue is empty, nothing is held, and the root is
    // open, so every open table's pending count is its dependencies on open
    // tables. Only the open tables the root reaches through open tables
    // matter: the rest are waited on only by completed tables. An iterative
    // Kosaraju pass over that region finds the components with no open
    // dependency outside themselves: a depth-first pass over parent edges
    // finishes sinks last, so the pass over child edges in reverse finishing
    // order meets each sink component before anything that depends on it.
    // Return the sinks without an internal collect edge. If every sink has
    // one, return a closed path through it.
    fn positive_sinks(&mut self) -> Result<Vec<TableId>, Completion<C::StopReason>> {
        self.stats.scc_scans += 1;
        let nodes = &self.nodes;
        let start = self.stats.scc_visits;
        let mut visit = || {
            if (self.stats.scc_visits - start).is_multiple_of(SCAN_BATCH) {
                if let Some(reason) = self.context.check_stop() {
                    return Err(Completion::Adapter(reason));
                }
                if let Some(limit) = self.config.limits.max_steps
                    && self.stats.steps >= limit
                {
                    return Err(Completion::StepLimit { limit });
                }
                self.stats.steps += 1;
            }
            self.stats.scc_visits += 1;
            Ok(())
        };

        // The region the root reaches. The first Kosaraju pass clears each
        // table as it visits it.
        let mut unvisited = vec![false; nodes.len()];
        unvisited[0] = true;
        let mut stack = vec![TableId(0)];
        while let Some(id) = stack.pop() {
            for &(child, _) in &nodes[id.0].children {
                visit()?;
                if !nodes[child.0].sealed && !unvisited[child.0] {
                    unvisited[child.0] = true;
                    stack.push(child);
                }
            }
        }

        let mut order = Vec::new();
        for (index, node) in nodes.iter().enumerate() {
            visit()?;
            if !unvisited[index] {
                continue;
            }
            unvisited[index] = false;
            let mut stack = vec![(TableId(index), node.parents.iter())];
            while let Some((id, parents)) = stack.last_mut() {
                if let Some(&parent) = parents.next() {
                    visit()?;
                    if unvisited[parent.0] {
                        unvisited[parent.0] = false;
                        stack.push((parent, nodes[parent.0].parents.iter()));
                    }
                } else {
                    order.push(*id);
                    stack.pop();
                }
            }
        }

        let mut component = vec![None; nodes.len()];
        let mut ready = Vec::new();
        let mut blocked = None;
        for root in order.into_iter().rev() {
            visit()?;
            if component[root.0].is_some() {
                continue;
            }
            component[root.0] = Some(root);
            let mut stack = vec![root];
            let mut members = Vec::new();
            let mut sink = true;
            let mut strict = None;
            while let Some(id) = stack.pop() {
                members.push(id);
                for &(child, collect) in &nodes[id.0].children {
                    visit()?;
                    if nodes[child.0].sealed {
                        continue;
                    }
                    let owner = &mut component[child.0];
                    if owner.is_none() {
                        *owner = Some(root);
                        stack.push(child);
                    }
                    if *owner != Some(root) {
                        sink = false;
                    } else if collect {
                        strict = Some((id, child));
                    }
                }
            }
            match (sink, strict) {
                (true, None) => ready.extend(members),
                (true, Some(edge)) => blocked = Some(edge),
                (false, _) => {}
            }
        }
        if !ready.is_empty() {
            return Ok(ready);
        }

        // Every sink needs one of its own collections. Close the collect
        // edge with a path back to its parent inside the component.
        let (parent, child) = blocked.expect("the open root's region has a sink");
        let mut previous = vec![None; nodes.len()];
        let mut stack = vec![child];
        while let Some(id) = stack.pop() {
            if id == parent {
                break;
            }
            for &(next, collect) in &nodes[id.0].children {
                visit()?;
                if component[next.0] == component[parent.0]
                    && next != child
                    && previous[next.0].is_none()
                {
                    previous[next.0] = Some((id, collect));
                    stack.push(next);
                }
            }
        }
        let mut witness = Vec::new();
        let mut subgoal = parent;
        while subgoal != child {
            visit()?;
            let (parent, collect) = previous[subgoal.0].expect("a component is strongly connected");
            witness.push(CycleEdge {
                parent,
                subgoal,
                collect,
            });
            subgoal = parent;
        }
        witness.push(CycleEdge {
            parent,
            subgoal: child,
            collect: true,
        });
        witness.reverse();
        Err(Completion::CollectCycle { witness })
    }

    fn ensure_entry(&mut self, key: C::Key) -> Result<Option<TableId>, C::Error> {
        if let Some(entry) = self.table.get(&key) {
            return Ok(Some(entry.id));
        }
        if self.completion.is_some() {
            return Ok(None);
        }
        if let Some(limit) = self.config.limits.max_tables
            && self.table.len() >= limit
        {
            self.stop(Completion::TableLimit { limit });
            return Ok(None);
        }

        let clauses = match self.context.clauses(&key)? {
            CallbackOutcome::Continue(clauses) => clauses,
            CallbackOutcome::Stop(reason) => {
                self.stop(Completion::Adapter(reason));
                return Ok(None);
            }
        };
        let table_id = TableId(self.next_table_id);
        self.next_table_id += 1;
        self.nodes.push(Node {
            pending: 0,
            sealed: false,
            completed: false,
            parents: Vec::new(),
            children: Vec::new(),
            parked: Vec::new(),
        });
        let clause_count = clauses.len();
        self.observer.observe(Event::TableCreated {
            table_id,
            key: &key,
            clause_count,
        });
        self.table.insert(key.clone(), TableEntry::new(table_id));
        if self.options.answerless == AnswerlessMode::DependencyGraph {
            self.table_order.push(key.clone());
        }
        self.stats.tables_created += 1;
        if !self.push(WorkItem::Generator(GeneratorNode {
            table_id,
            key,
            clauses: clauses.into(),
        })) {
            return Ok(None);
        }
        Ok(Some(table_id))
    }

    fn step_generator(&mut self, mut node: GeneratorNode<C>) -> Result<(), C::Error> {
        let Some(clause) = node.clauses.pop_front() else {
            return Ok(());
        };
        let table_id = node.table_id;
        let key = node.key.clone();
        if !node.clauses.is_empty() {
            self.push(WorkItem::Generator(node));
        }

        self.stats.clauses_tried += 1;
        self.observer.observe(Event::ClauseAttempt {
            table_id,
            key: &key,
            clause: &clause,
        });
        let transition = self.context.apply_clause(&key, clause)?;
        if matches!(transition, Transition::Reject) {
            self.observer.observe(Event::ClauseRejected {
                table_id,
                key: &key,
            });
            return Ok(());
        }
        self.handle_transition(table_id, key, transition, None)
    }

    fn step_consumer(
        &mut self,
        consumer: Consumer<C>,
        answer: StoredAnswer<C::Answer>,
    ) -> Result<(), C::Error> {
        self.stats.resumptions += 1;
        self.observer.observe(Event::ResumeAttempt {
            consumer_id: consumer.id,
            answer_id: answer.id,
            parent_table_id: consumer.parent_table_id,
            subgoal_table_id: consumer.subgoal_table_id,
            parent: &consumer.parent,
            subgoal: &consumer.waiting_on,
            state: &consumer.state,
            rebase: &consumer.rebase,
            answer: &answer.value,
        });
        let provenance = ResumeProvenance {
            consumer: consumer.id,
            answer: Some(answer.id),
        };
        let parent_table_id = consumer.parent_table_id;
        let subgoal_table_id = consumer.subgoal_table_id;
        let parent = consumer.parent.clone();
        let waiting_on = consumer.waiting_on.clone();
        let transition =
            self.context
                .resume(&parent, consumer.state, answer.value, consumer.rebase)?;
        if matches!(transition, Transition::Reject) {
            self.observer.observe(Event::ResumeRejected {
                consumer_id: consumer.id,
                answer_id: answer.id,
                parent_table_id,
                subgoal_table_id,
                parent: &parent,
                subgoal: &waiting_on,
            });
            return Ok(());
        }
        self.handle_transition(parent_table_id, parent, transition, Some(provenance))
    }

    fn step_collector(&mut self, consumer: Consumer<C>) -> Result<(), C::Error> {
        self.stats.collects_resumed += 1;
        let Consumer {
            id,
            parent_table_id,
            subgoal_table_id,
            parent,
            waiting_on,
            state,
            rebase,
        } = consumer;
        let subgoal = &self.table[&waiting_on];
        self.observer.observe(Event::CollectAttempt {
            consumer_id: id,
            parent_table_id,
            subgoal_table_id,
            parent: &parent,
            subgoal: &waiting_on,
            state: &state,
            rebase: &rebase,
            answer_ids: &subgoal.answer_ids,
            answers: &subgoal.answers,
        });
        let transition = self
            .context
            .resume_collected(&parent, state, &subgoal.answers, rebase)?;
        if matches!(transition, Transition::Reject) {
            self.observer.observe(Event::CollectRejected {
                consumer_id: id,
                parent_table_id,
                subgoal_table_id,
                parent: &parent,
                subgoal: &waiting_on,
            });
            return Ok(());
        }
        let provenance = ResumeProvenance {
            consumer: id,
            answer: None,
        };
        self.handle_transition(parent_table_id, parent, transition, Some(provenance))
    }

    fn handle_transition(
        &mut self,
        parent_table_id: TableId,
        parent: C::Key,
        transition: ContextTransition<C>,
        predecessor: Option<ResumeProvenance>,
    ) -> Result<(), C::Error> {
        let collect = matches!(transition, Transition::Collect { .. });
        match transition {
            Transition::Reject => unreachable!("rejections are handled by the producing step"),
            Transition::Answer(answer) => {
                self.produce_answer(parent_table_id, parent, answer, predecessor);
            }
            Transition::FinalAnswer(answer) => {
                self.nodes[parent_table_id.0].completed = true;
                self.produce_answer(parent_table_id, parent, answer, predecessor);
                if self.completion.is_none() {
                    self.seal(vec![parent_table_id]);
                }
            }
            Transition::DeferredAnswer(answer) => {
                self.stats.deferred_answers += 1;
                self.nodes[parent_table_id.0].pending += 1;
                self.held.push_back(HeldAnswer {
                    table_id: parent_table_id,
                    key: parent,
                    answer,
                    produced_by: predecessor,
                });
            }
            Transition::Suspend { goal, state } | Transition::Collect { goal, state } => {
                let (canonical, callback_stop) = self.context.canonicalize(goal)?.into_parts();
                let Canonical { key, rebase } = canonical;
                if let Some(reason) = callback_stop {
                    self.stop(Completion::Adapter(reason));
                    return Ok(());
                }
                let Some(subgoal_table_id) = self.ensure_entry(key.clone())? else {
                    return Ok(());
                };

                let consumer_id = ConsumerId(self.next_consumer_id);
                self.next_consumer_id += 1;
                let consumer = Consumer {
                    id: consumer_id,
                    parent_table_id,
                    subgoal_table_id,
                    parent,
                    waiting_on: key.clone(),
                    state,
                    rebase,
                };
                // A dependency on an open table holds a pending count until
                // that table seals.
                let sealed = self.nodes[subgoal_table_id.0].sealed;
                if !sealed {
                    let node = &mut self.nodes[parent_table_id.0];
                    node.pending += 1;
                    node.children.push((subgoal_table_id, collect));
                    self.nodes[subgoal_table_id.0].parents.push(parent_table_id);
                }
                let answer_count = {
                    let entry = self
                        .table
                        .get_mut(&key)
                        .expect("subgoal entry exists after ensure_entry");
                    if collect {
                        self.stats.collects_registered += 1;
                        entry.collectors.push(parent_table_id);
                    } else {
                        self.stats.consumers_suspended += 1;
                        entry.consumers.push(consumer.clone());
                    }
                    entry.answers.len()
                };
                self.observer.observe(Event::Suspended {
                    consumer_id,
                    predecessor,
                    parent_table_id,
                    subgoal_table_id,
                    parent: &consumer.parent,
                    subgoal: &consumer.waiting_on,
                    state: &consumer.state,
                    rebase: &consumer.rebase,
                    collect,
                });
                if collect {
                    if sealed {
                        self.push(WorkItem::Collect(consumer));
                    } else {
                        self.nodes[subgoal_table_id.0].parked.push(consumer);
                    }
                    return Ok(());
                }
                for index in 0..answer_count {
                    let entry = &self.table[&key];
                    let answer = StoredAnswer {
                        id: entry.answer_ids[index],
                        value: entry.answers[index].clone(),
                    };
                    if !self.push(WorkItem::Resume {
                        consumer: consumer.clone(),
                        answer,
                    }) {
                        break;
                    }
                }
            }
            Transition::Stop(reason) => self.stop(Completion::Adapter(reason)),
        }
        Ok(())
    }

    fn produce_answer(
        &mut self,
        table_id: TableId,
        key: C::Key,
        answer: C::Answer,
        produced_by: Option<ResumeProvenance>,
    ) {
        assert!(
            !self.nodes[table_id.0].sealed,
            "a sealed table received an answer"
        );
        let answer_key = self.context.answer_key(&key, &answer);
        let existing_answer_id = self
            .table
            .get(&key)
            .expect("answers belong to an existing table")
            .answer_keys
            .get(&answer_key)
            .copied();
        if let Some(existing_answer_id) = existing_answer_id {
            self.stats.duplicate_answers += 1;
            self.observer.observe(Event::DuplicateAnswer {
                table_id,
                existing_answer_id,
                produced_by,
                key: &key,
                answer: &answer,
            });
            return;
        }

        let answer_id = AnswerId(self.next_answer_id);
        self.next_answer_id += 1;
        self.observer.observe(Event::AnswerAdded {
            table_id,
            answer_id,
            produced_by,
            key: &key,
            answer: &answer,
        });
        let stored_answer = StoredAnswer {
            id: answer_id,
            value: answer,
        };
        let consumer_count = {
            let entry = self
                .table
                .get_mut(&key)
                .expect("answers belong to an existing table");
            debug_assert_eq!(entry.id, table_id);
            let previous = entry.answer_keys.insert(answer_key, answer_id);
            debug_assert!(
                previous.is_none(),
                "duplicate answer was checked before insertion"
            );
            entry.answer_ids.push(answer_id);
            entry.answers.push(stored_answer.value.clone());
            entry.consumers.len()
        };
        self.stats.answers_added += 1;
        for index in 0..consumer_count {
            let consumer = self.table[&key].consumers[index].clone();
            if !self.push(WorkItem::Resume {
                consumer,
                answer: stored_answer.clone(),
            }) {
                break;
            }
        }

        // A completed root needs none of the work that is left.
        if key == self.root
            && !self.nodes[table_id.0].completed
            && let Some(limit) = self.config.limits.max_root_answers
            && self.table[&self.root].answers.len() >= limit
            && (!self.work.is_empty()
                || !self.held.is_empty()
                || self.stats.collects_registered
                    > self.stats.collects_resumed + self.stats.collects_discarded)
        {
            self.stop(Completion::RootAnswerLimit { limit });
        }
    }

    fn push(&mut self, item: WorkItem<C>) -> bool {
        if !self.reserve_pending_slot() {
            return false;
        }
        self.nodes[item.destination().0].pending += 1;
        self.work.push(item);
        self.update_max_pending();
        true
    }

    fn reserve_pending_slot(&mut self) -> bool {
        if self.completion.is_some() {
            return false;
        }
        if let Some(limit) = self.config.limits.max_pending_work
            && self.work.len() >= limit
        {
            self.stop(Completion::PendingWorkLimit { limit });
            return false;
        }
        true
    }

    fn update_max_pending(&mut self) {
        self.stats.max_pending_work = self.stats.max_pending_work.max(self.work.len());
    }

    fn stop(&mut self, completion: Completion<C::StopReason>) {
        if self.completion.is_none() {
            self.observer.observe(Event::Stopped {
                completion: &completion,
            });
            self.completion = Some(completion);
        }
    }

    fn finish(self, root_rebase: C::Rebase) -> SolveResult<C> {
        let raw_answers = self
            .table
            .get(&self.root)
            .map(|entry| entry.answers.clone())
            .unwrap_or_default();
        let mut answers = Vec::with_capacity(raw_answers.len());
        for answer in &raw_answers {
            answers.push(self.context.rebase_answer(answer, &root_rebase)?);
        }

        let answerless = match self.options.answerless {
            AnswerlessMode::Omit => AnswerlessReport::Omitted,
            AnswerlessMode::DependencyGraph => {
                AnswerlessReport::DependencyGraph(self.answerless_tables())
            }
        };
        let completion = self.completion.unwrap_or(Completion::Saturated);
        Ok(Report {
            root: self.root,
            answers,
            completion,
            stats: self.stats,
            answerless,
        })
    }

    fn answerless_tables(&self) -> Vec<AnswerlessTable<C::Key>> {
        debug_assert_eq!(self.table_order.len(), self.next_table_id);
        let answerless_by_id = self
            .table_order
            .iter()
            .map(|key| self.table[key].answers.is_empty())
            .collect::<Vec<_>>();
        let mut edge_counts = HashMap::<(TableId, TableId), (usize, usize)>::new();
        let mut edge_order = Vec::new();

        for subgoal_key in &self.table_order {
            let entry = &self.table[subgoal_key];
            if !answerless_by_id[entry.id.index()] {
                continue;
            }
            let consumers = entry.consumers.iter().map(|c| (c.parent_table_id, false));
            let collectors = entry.collectors.iter().map(|&parent| (parent, true));
            for (parent, collect) in consumers.chain(collectors) {
                if !answerless_by_id[parent.index()] {
                    continue;
                }
                let counts = edge_counts.entry((parent, entry.id)).or_insert_with(|| {
                    edge_order.push((parent, entry.id));
                    (0, 0)
                });
                if collect {
                    counts.1 += 1;
                } else {
                    counts.0 += 1;
                }
            }
        }

        let mut outgoing = (0..self.next_table_id)
            .map(|_| Vec::new())
            .collect::<Vec<Vec<AnswerlessEdge<C::Key>>>>();
        for (parent, subgoal) in edge_order {
            let (consumer_count, collector_count) = edge_counts[&(parent, subgoal)];
            outgoing[parent.index()].push(AnswerlessEdge {
                subgoal: self.table_order[subgoal.index()].clone(),
                consumer_count,
                collector_count,
            });
        }

        self.table_order
            .iter()
            .enumerate()
            .filter(|(index, _)| answerless_by_id[*index])
            .map(|(index, key)| AnswerlessTable {
                key: key.clone(),
                waiting_on: mem::take(&mut outgoing[index]),
            })
            .collect()
    }
}

// Sealing state of one table, indexed by `TableId`.
struct Node<C>
where
    C: ResolutionContext,
{
    // Queued or executing work items for this table, plus one per
    // registration on a table that was open when it was registered, plus
    // one per held deferred answer.
    pending: usize,
    sealed: bool,
    // Sealed by a final answer, possibly with pending work, which is
    // discarded.
    completed: bool,
    // One entry per registration made on this table while it was open.
    // Cleared when this table seals.
    parents: Vec<TableId>,
    // One entry per registration this table made on an open table, with
    // whether it collects.
    children: Vec<(TableId, bool)>,
    // Collectors waiting for this table to seal.
    parked: Vec<Consumer<C>>,
}

struct TableEntry<C>
where
    C: ResolutionContext,
{
    id: TableId,
    // Admitted answers and their IDs, kept apart so that collectors can
    // borrow the answers as one slice.
    answers: Vec<C::Answer>,
    answer_ids: Vec<AnswerId>,
    answer_keys: HashMap<C::AnswerKey, AnswerId>,
    consumers: Vec<Consumer<C>>,
    // Parent table of each collector registered on this table.
    collectors: Vec<TableId>,
}

impl<C> TableEntry<C>
where
    C: ResolutionContext,
{
    fn new(id: TableId) -> Self {
        Self {
            id,
            answers: Vec::new(),
            answer_ids: Vec::new(),
            answer_keys: HashMap::new(),
            consumers: Vec::new(),
            collectors: Vec::new(),
        }
    }
}

struct StoredAnswer<A> {
    id: AnswerId,
    value: A,
}

impl<A> Clone for StoredAnswer<A>
where
    A: Clone,
{
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            value: self.value.clone(),
        }
    }
}

struct HeldAnswer<C>
where
    C: ResolutionContext,
{
    table_id: TableId,
    key: C::Key,
    answer: C::Answer,
    produced_by: Option<ResumeProvenance>,
}

struct GeneratorNode<C>
where
    C: ResolutionContext,
{
    table_id: TableId,
    key: C::Key,
    clauses: VecDeque<C::Clause>,
}

struct Consumer<C>
where
    C: ResolutionContext,
{
    id: ConsumerId,
    parent_table_id: TableId,
    subgoal_table_id: TableId,
    parent: C::Key,
    waiting_on: C::Key,
    state: C::State,
    rebase: C::Rebase,
}

impl<C> Clone for Consumer<C>
where
    C: ResolutionContext,
{
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            parent_table_id: self.parent_table_id,
            subgoal_table_id: self.subgoal_table_id,
            parent: self.parent.clone(),
            waiting_on: self.waiting_on.clone(),
            state: self.state.clone(),
            rebase: self.rebase.clone(),
        }
    }
}

enum WorkItem<C>
where
    C: ResolutionContext,
{
    Generator(GeneratorNode<C>),
    Collect(Consumer<C>),
    Resume {
        consumer: Consumer<C>,
        answer: StoredAnswer<C::Answer>,
    },
}

impl<C> WorkItem<C>
where
    C: ResolutionContext,
{
    // The table whose pending count holds this item.
    fn destination(&self) -> TableId {
        match self {
            Self::Generator(node) => node.table_id,
            Self::Resume { consumer, .. } | Self::Collect(consumer) => consumer.parent_table_id,
        }
    }
}

enum WorkQueues<C>
where
    C: ResolutionContext,
{
    DepthFirst {
        generators: Vec<GeneratorNode<C>>,
        // Resumptions and collections, never generators.
        resumptions: Vec<WorkItem<C>>,
    },
    Fair(VecDeque<WorkItem<C>>),
}

impl<C> WorkQueues<C>
where
    C: ResolutionContext,
{
    fn new(scheduling: Scheduling) -> Self {
        match scheduling {
            Scheduling::DepthFirst => Self::DepthFirst {
                generators: Vec::new(),
                resumptions: Vec::new(),
            },
            Scheduling::Fair => Self::Fair(VecDeque::new()),
        }
    }

    fn push(&mut self, item: WorkItem<C>) {
        match self {
            Self::DepthFirst {
                generators,
                resumptions,
            } => match item {
                WorkItem::Generator(node) => generators.push(node),
                other => resumptions.push(other),
            },
            Self::Fair(queue) => queue.push_back(item),
        }
    }

    fn pop(&mut self) -> Option<WorkItem<C>> {
        match self {
            Self::DepthFirst {
                generators,
                resumptions,
            } => resumptions
                .pop()
                .or_else(|| generators.pop().map(WorkItem::Generator)),
            Self::Fair(queue) => queue.pop_front(),
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::DepthFirst {
                generators,
                resumptions,
            } => generators.is_empty() && resumptions.is_empty(),
            Self::Fair(queue) => queue.is_empty(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::DepthFirst {
                generators,
                resumptions,
            } => generators.len() + resumptions.len(),
            Self::Fair(queue) => queue.len(),
        }
    }
}
