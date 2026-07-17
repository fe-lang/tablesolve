use std::{
    collections::{HashMap, VecDeque},
    hash::Hash,
};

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
/// For a positive, monotone, finite search satisfying the adapter correctness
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
    /// Maximum generator/resumption work items processed.
    pub max_steps: Option<usize>,
    /// Maximum number of distinct canonical subgoals.
    pub max_tables: Option<usize>,
    /// Stop after this many distinct canonical root answer keys.
    ///
    /// A cutoff such as `Some(2)` is valid for uniqueness-versus-ambiguity only
    /// if canonical answer identity matches final candidate identity, rebasing
    /// preserves it, and no later priority/coherence phase can discard or
    /// prefer answers. It also makes the returned answer subset scheduler-
    /// dependent.
    pub max_root_answers: Option<usize>,
    /// Maximum number of queued generator/resumption work items. This bounds a
    /// single answer's fan-out before the step limit can take effect.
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
    /// All scheduled generators and consumers reached a fixpoint.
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
    /// Number of generator or resumption work items processed.
    pub steps: usize,
    /// Number of candidate clauses passed to the adapter for matching.
    pub clauses_tried: usize,
    /// Number of consumer occurrences registered on subgoal tables.
    pub consumers_suspended: usize,
    /// Number of consumer-answer pairs passed to the adapter for resumption.
    pub resumptions: usize,
    /// Number of distinct canonical answers admitted across all tables.
    pub answers_added: usize,
    /// Number of candidate answers rejected by answer-key deduplication.
    pub duplicate_answers: usize,
    /// Largest number of generator and resumption work items queued at once.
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
/// admitted answers has two different provenance values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResumeProvenance {
    /// Consumer occurrence that was resumed.
    pub consumer: ConsumerId,
    /// Admitted subgoal answer used for the resumption.
    pub answer: AnswerId,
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
}

/// One answerless table and the answerless subgoals on which its consumers are
/// still suspended.
///
/// This is intentionally structural rather than textual. A compiler can map
/// the keys back to predicates and spans, hide inaccessible/private predicates,
/// collapse cycles, or select a single actionable leaf for its diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnswerlessTable<K> {
    /// Canonical key of this answerless table.
    pub key: K,
    /// Deduplicated answerless subgoals with consumers registered by this table.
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
/// correlate a continuation with the exact consumer-answer resume that created
/// it. References to keys, clauses, states, rebasing mappings, and answers are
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
    /// A branch registered a consumer on a canonical subgoal table.
    Suspended {
        /// Identifier assigned to this suspension occurrence.
        consumer_id: ConsumerId,
        /// Consumer-answer pair whose resumption produced this suspension, if any.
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
    /// A candidate answer had a new answer key and was admitted to its table.
    AnswerAdded {
        /// Identifier of the table receiving the answer.
        table_id: TableId,
        /// Identifier assigned to the admitted answer.
        answer_id: AnswerId,
        /// Consumer-answer pair that produced the answer, or `None` for a generator.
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
        /// Consumer-answer pair that produced the duplicate, or `None` for a generator.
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
    work: WorkQueues<C>,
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
            work: WorkQueues::new(config.scheduling),
            completion: None,
            stats: Stats::default(),
            next_table_id: 0,
            next_consumer_id: 0,
            next_answer_id: 0,
        }
    }

    fn run(&mut self) -> Result<(), C::Error> {
        while self.completion.is_none() && !self.work.is_empty() {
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

            let item = self.work.pop().expect("non-empty work queues");
            self.stats.steps += 1;
            match item {
                WorkItem::Generator(node) => self.step_generator(node)?,
                WorkItem::Resume { consumer, answer } => {
                    self.step_consumer(consumer, answer)?;
                }
            }
        }
        if self.completion.is_none()
            && let Some(reason) = self.context.check_stop()
        {
            self.stop(Completion::Adapter(reason));
        }
        Ok(())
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
        if !self.push_generator(GeneratorNode {
            table_id,
            key,
            clauses: clauses.into(),
        }) {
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
            self.push_generator(node);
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
            answer: answer.id,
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
                consumer_id: provenance.consumer,
                answer_id: provenance.answer,
                parent_table_id,
                subgoal_table_id,
                parent: &parent,
                subgoal: &waiting_on,
            });
            return Ok(());
        }
        self.handle_transition(parent_table_id, parent, transition, Some(provenance))
    }

    fn handle_transition(
        &mut self,
        parent_table_id: TableId,
        parent: C::Key,
        transition: ContextTransition<C>,
        predecessor: Option<ResumeProvenance>,
    ) -> Result<(), C::Error> {
        match transition {
            Transition::Reject => unreachable!("rejections are handled by the producing step"),
            Transition::Answer(answer) => {
                self.produce_answer(parent_table_id, parent, answer, predecessor);
            }
            Transition::Suspend { goal, state } => {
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
                self.stats.consumers_suspended += 1;
                let answer_count = {
                    let entry = self
                        .table
                        .get_mut(&key)
                        .expect("subgoal entry exists after ensure_entry");
                    let answer_count = entry.answers.len();
                    entry.consumers.push(consumer.clone());
                    answer_count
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
                });
                for index in 0..answer_count {
                    let answer = self.table[&key].answers[index].clone();
                    if !self.push_resume(consumer.clone(), answer) {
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
            entry.answers.push(stored_answer.clone());
            entry.consumers.len()
        };
        self.stats.answers_added += 1;
        for index in 0..consumer_count {
            let consumer = self.table[&key].consumers[index].clone();
            if !self.push_resume(consumer, stored_answer.clone()) {
                break;
            }
        }

        if key == self.root
            && let Some(limit) = self.config.limits.max_root_answers
            && self.table[&self.root].answers.len() >= limit
            && !self.work.is_empty()
        {
            self.stop(Completion::RootAnswerLimit { limit });
        }
    }

    fn push_generator(&mut self, node: GeneratorNode<C>) -> bool {
        if !self.reserve_pending_slot() {
            return false;
        }
        self.work.push_generator(node);
        self.update_max_pending();
        true
    }

    fn push_resume(&mut self, consumer: Consumer<C>, answer: StoredAnswer<C::Answer>) -> bool {
        if !self.reserve_pending_slot() {
            return false;
        }
        self.work.push_resume(consumer, answer);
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
            answers.push(self.context.rebase_answer(&answer.value, &root_rebase)?);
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
        let mut edge_counts = HashMap::<(TableId, TableId), usize>::new();
        let mut edge_order = Vec::new();

        for subgoal_key in &self.table_order {
            let entry = &self.table[subgoal_key];
            if !answerless_by_id[entry.id.index()] {
                continue;
            }
            for consumer in &entry.consumers {
                if !answerless_by_id[consumer.parent_table_id.index()] {
                    continue;
                }
                let edge = (consumer.parent_table_id, consumer.subgoal_table_id);
                if let Some(count) = edge_counts.get_mut(&edge) {
                    *count += 1;
                } else {
                    edge_counts.insert(edge, 1);
                    edge_order.push(edge);
                }
            }
        }

        let mut outgoing = (0..self.next_table_id)
            .map(|_| Vec::new())
            .collect::<Vec<Vec<AnswerlessEdge<C::Key>>>>();
        for (parent, subgoal) in edge_order {
            outgoing[parent.index()].push(AnswerlessEdge {
                subgoal: self.table_order[subgoal.index()].clone(),
                consumer_count: edge_counts[&(parent, subgoal)],
            });
        }

        self.table_order
            .iter()
            .enumerate()
            .filter(|(index, _)| answerless_by_id[*index])
            .map(|(index, key)| AnswerlessTable {
                key: key.clone(),
                waiting_on: std::mem::take(&mut outgoing[index]),
            })
            .collect()
    }
}

struct TableEntry<C>
where
    C: ResolutionContext,
{
    id: TableId,
    answers: Vec<StoredAnswer<C::Answer>>,
    answer_keys: HashMap<C::AnswerKey, AnswerId>,
    consumers: Vec<Consumer<C>>,
}

impl<C> TableEntry<C>
where
    C: ResolutionContext,
{
    fn new(id: TableId) -> Self {
        Self {
            id,
            answers: Vec::new(),
            answer_keys: HashMap::new(),
            consumers: Vec::new(),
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
    Resume {
        consumer: Consumer<C>,
        answer: StoredAnswer<C::Answer>,
    },
}

enum WorkQueues<C>
where
    C: ResolutionContext,
{
    DepthFirst {
        generators: Vec<GeneratorNode<C>>,
        resumptions: Vec<(Consumer<C>, StoredAnswer<C::Answer>)>,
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

    fn push_generator(&mut self, node: GeneratorNode<C>) {
        match self {
            Self::DepthFirst { generators, .. } => generators.push(node),
            Self::Fair(queue) => queue.push_back(WorkItem::Generator(node)),
        }
    }

    fn push_resume(&mut self, consumer: Consumer<C>, answer: StoredAnswer<C::Answer>) {
        match self {
            Self::DepthFirst { resumptions, .. } => resumptions.push((consumer, answer)),
            Self::Fair(queue) => queue.push_back(WorkItem::Resume { consumer, answer }),
        }
    }

    fn pop(&mut self) -> Option<WorkItem<C>> {
        match self {
            Self::DepthFirst {
                generators,
                resumptions,
            } => resumptions
                .pop()
                .map(|(consumer, answer)| WorkItem::Resume { consumer, answer })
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
