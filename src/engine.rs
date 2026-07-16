use std::{
    collections::{HashMap, HashSet, VecDeque},
    hash::Hash,
};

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
    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> Result<Canonical<Self::Key, Self::Rebase>, Self::Error>;

    /// Return clauses applicable to `key`, in language-defined resolution
    /// order. Indexing, local givens, defaults, and coherence rules belong here.
    fn clauses(&mut self, key: &Self::Key) -> Result<Vec<Self::Clause>, Self::Error>;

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

    /// Cooperatively request an incomplete stop at the next engine boundary.
    ///
    /// Adapters that can return [`Transition::Stop`] directly usually need not
    /// override this. It is useful when cancellation or a bound is noticed by
    /// `canonicalize` or `clauses`, whose return values are not transitions.
    fn check_stop(&mut self) -> Option<Self::StopReason> {
        None
    }
}

/// A canonical table key paired with a mapping back to its caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Canonical<K, R> {
    pub key: K,
    pub rebase: R,
}

impl<K, R> Canonical<K, R> {
    pub fn new(key: K, rebase: R) -> Self {
        Self { key, rebase }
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
    Suspend { goal: G, state: S },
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
    pub scheduling: Scheduling,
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
    RootAnswerLimit { limit: usize },
    /// The work-item budget was exhausted before saturation.
    StepLimit { limit: usize },
    /// A fresh canonical subgoal would have exceeded the table budget.
    TableLimit { limit: usize },
    /// Enqueuing another generator or resumption would exceed the pending-work
    /// budget.
    PendingWorkLimit { limit: usize },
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
    pub tables_created: usize,
    pub steps: usize,
    pub clauses_tried: usize,
    pub consumers_suspended: usize,
    pub resumptions: usize,
    pub answers_added: usize,
    pub duplicate_answers: usize,
    pub max_pending_work: usize,
}

/// One answerless table and the answerless subgoals on which its consumers are
/// still suspended.
///
/// This is intentionally structural rather than textual. A compiler can map
/// the keys back to predicates and spans, hide inaccessible/private predicates,
/// collapse cycles, or select a single actionable leaf for its diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnswerlessTable<K> {
    pub key: K,
    pub waiting_on: Vec<K>,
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
    pub completion: Completion<R>,
    pub stats: Stats,
    /// Answerless portion of the dependency graph in table creation order.
    ///
    /// This is a proven failure graph only when resolution saturated without a
    /// root answer. Otherwise it is a partial snapshot that may include failed
    /// alternatives beside a successful root proof.
    pub answerless: Vec<AnswerlessTable<K>>,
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
    pub fn is_saturated(&self) -> bool {
        self.completion.is_saturated()
    }

    pub fn resource_exhausted(&self) -> bool {
        self.completion.resource_exhausted()
    }
}

/// A zero-copy observation emitted by the engine.
///
/// Observers are the optional high-detail diagnostics boundary. Production
/// callers can use `()` for no overhead beyond the callback dispatch, while a
/// compiler can retain only source-bearing events relevant to an error.
pub enum Event<'a, C>
where
    C: ResolutionContext,
{
    TableCreated {
        key: &'a C::Key,
        clause_count: usize,
    },
    ClauseAttempt {
        key: &'a C::Key,
        clause: &'a C::Clause,
    },
    ClauseRejected {
        key: &'a C::Key,
    },
    Suspended {
        parent: &'a C::Key,
        subgoal: &'a C::Key,
        state: &'a C::State,
    },
    ResumeAttempt {
        parent: &'a C::Key,
        subgoal: &'a C::Key,
        state: &'a C::State,
        answer: &'a C::Answer,
    },
    ResumeRejected {
        parent: &'a C::Key,
        subgoal: &'a C::Key,
    },
    AnswerAdded {
        key: &'a C::Key,
        answer: &'a C::Answer,
    },
    DuplicateAnswer {
        key: &'a C::Key,
        answer: &'a C::Answer,
    },
    Stopped {
        completion: &'a Completion<C::StopReason>,
    },
}

/// Receives optional proof-forest events without coupling the engine to a
/// particular diagnostics or tracing framework.
pub trait Observer<C>
where
    C: ResolutionContext,
{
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
    solve_with_observer(context, goal, config, &mut ())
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
    let Canonical {
        key: root,
        rebase: root_rebase,
    } = context.canonicalize(goal)?;
    let mut engine = Engine::new(context, observer, root.clone(), config);

    if let Some(reason) = engine.context.check_stop() {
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
    table: HashMap<C::Key, TableEntry<C>>,
    table_order: Vec<C::Key>,
    work: WorkQueues<C>,
    completion: Option<Completion<C::StopReason>>,
    stats: Stats,
}

impl<'a, C, O> Engine<'a, C, O>
where
    C: ResolutionContext,
    O: Observer<C>,
{
    fn new(context: &'a mut C, observer: &'a mut O, root: C::Key, config: Config) -> Self {
        Self {
            context,
            observer,
            root,
            config,
            table: HashMap::new(),
            table_order: Vec::new(),
            work: WorkQueues::new(config.scheduling),
            completion: None,
            stats: Stats::default(),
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

    fn ensure_entry(&mut self, key: C::Key) -> Result<(), C::Error> {
        if self.table.contains_key(&key) || self.completion.is_some() {
            return Ok(());
        }
        if let Some(limit) = self.config.limits.max_tables
            && self.table.len() >= limit
        {
            self.stop(Completion::TableLimit { limit });
            return Ok(());
        }

        let clauses = self.context.clauses(&key)?;
        if let Some(reason) = self.context.check_stop() {
            self.stop(Completion::Adapter(reason));
            return Ok(());
        }
        let clause_count = clauses.len();
        self.observer.observe(Event::TableCreated {
            key: &key,
            clause_count,
        });
        self.table.insert(key.clone(), TableEntry::new());
        self.table_order.push(key.clone());
        self.stats.tables_created += 1;
        self.push_generator(GeneratorNode {
            key,
            clauses: clauses.into(),
        });
        Ok(())
    }

    fn step_generator(&mut self, mut node: GeneratorNode<C>) -> Result<(), C::Error> {
        let Some(clause) = node.clauses.pop_front() else {
            return Ok(());
        };
        let key = node.key.clone();
        if !node.clauses.is_empty() {
            self.push_generator(node);
        }

        self.stats.clauses_tried += 1;
        self.observer.observe(Event::ClauseAttempt {
            key: &key,
            clause: &clause,
        });
        let transition = self.context.apply_clause(&key, clause)?;
        if matches!(transition, Transition::Reject) {
            self.observer.observe(Event::ClauseRejected { key: &key });
            return Ok(());
        }
        self.handle_transition(key, transition)
    }

    fn step_consumer(&mut self, consumer: Consumer<C>, answer: C::Answer) -> Result<(), C::Error> {
        self.stats.resumptions += 1;
        self.observer.observe(Event::ResumeAttempt {
            parent: &consumer.parent,
            subgoal: &consumer.waiting_on,
            state: &consumer.state,
            answer: &answer,
        });
        let parent = consumer.parent.clone();
        let waiting_on = consumer.waiting_on.clone();
        let transition = self
            .context
            .resume(&parent, consumer.state, answer, consumer.rebase)?;
        if matches!(transition, Transition::Reject) {
            self.observer.observe(Event::ResumeRejected {
                parent: &parent,
                subgoal: &waiting_on,
            });
            return Ok(());
        }
        self.handle_transition(parent, transition)
    }

    fn handle_transition(
        &mut self,
        parent: C::Key,
        transition: ContextTransition<C>,
    ) -> Result<(), C::Error> {
        match transition {
            Transition::Reject => unreachable!("rejections are handled by the producing step"),
            Transition::Answer(answer) => self.produce_answer(parent, answer),
            Transition::Suspend { goal, state } => {
                let Canonical { key, rebase } = self.context.canonicalize(goal)?;
                if let Some(reason) = self.context.check_stop() {
                    self.stop(Completion::Adapter(reason));
                    return Ok(());
                }
                self.ensure_entry(key.clone())?;
                if self.completion.is_some() {
                    return Ok(());
                }

                let consumer = Consumer {
                    parent,
                    waiting_on: key.clone(),
                    state,
                    rebase,
                };
                let answer_count = {
                    let entry = self
                        .table
                        .get_mut(&key)
                        .expect("subgoal entry exists after ensure_entry");
                    let answer_count = entry.answers.len();
                    entry.consumers.push(consumer.clone());
                    answer_count
                };
                self.stats.consumers_suspended += 1;
                self.observer.observe(Event::Suspended {
                    parent: &consumer.parent,
                    subgoal: &consumer.waiting_on,
                    state: &consumer.state,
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

    fn produce_answer(&mut self, key: C::Key, answer: C::Answer) {
        let answer_key = self.context.answer_key(&key, &answer);
        let duplicate = self
            .table
            .get(&key)
            .expect("answers belong to an existing table")
            .answer_keys
            .contains(&answer_key);
        if duplicate {
            self.stats.duplicate_answers += 1;
            self.observer.observe(Event::DuplicateAnswer {
                key: &key,
                answer: &answer,
            });
            return;
        }

        self.observer.observe(Event::AnswerAdded {
            key: &key,
            answer: &answer,
        });
        let consumer_count = {
            let entry = self
                .table
                .get_mut(&key)
                .expect("answers belong to an existing table");
            let inserted = entry.answer_keys.insert(answer_key);
            debug_assert!(inserted, "duplicate answer was checked before insertion");
            entry.answers.push(answer.clone());
            entry.consumers.len()
        };
        self.stats.answers_added += 1;
        for index in 0..consumer_count {
            let consumer = self.table[&key].consumers[index].clone();
            if !self.push_resume(consumer, answer.clone()) {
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

    fn push_resume(&mut self, consumer: Consumer<C>, answer: C::Answer) -> bool {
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
            answers.push(self.context.rebase_answer(answer, &root_rebase)?);
        }

        let answerless = self.answerless_tables();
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
        let mut outgoing: HashMap<C::Key, Vec<C::Key>> = HashMap::new();
        let mut seen_edges: HashSet<(C::Key, C::Key)> = HashSet::new();
        for subgoal in &self.table_order {
            let entry = &self.table[subgoal];
            if !entry.answers.is_empty() {
                continue;
            }
            for consumer in &entry.consumers {
                if !self.table[&consumer.parent].answers.is_empty() {
                    continue;
                }
                let edge = (consumer.parent.clone(), subgoal.clone());
                if seen_edges.insert(edge) {
                    outgoing
                        .entry(consumer.parent.clone())
                        .or_default()
                        .push(subgoal.clone());
                }
            }
        }

        self.table_order
            .iter()
            .filter(|key| self.table[*key].answers.is_empty())
            .map(|key| AnswerlessTable {
                key: key.clone(),
                waiting_on: outgoing.remove(key).unwrap_or_default(),
            })
            .collect()
    }
}

struct TableEntry<C>
where
    C: ResolutionContext,
{
    answers: Vec<C::Answer>,
    answer_keys: HashSet<C::AnswerKey>,
    consumers: Vec<Consumer<C>>,
}

impl<C> TableEntry<C>
where
    C: ResolutionContext,
{
    fn new() -> Self {
        Self {
            answers: Vec::new(),
            answer_keys: HashSet::new(),
            consumers: Vec::new(),
        }
    }
}

struct GeneratorNode<C>
where
    C: ResolutionContext,
{
    key: C::Key,
    clauses: VecDeque<C::Clause>,
}

struct Consumer<C>
where
    C: ResolutionContext,
{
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
        answer: C::Answer,
    },
}

enum WorkQueues<C>
where
    C: ResolutionContext,
{
    DepthFirst {
        generators: Vec<GeneratorNode<C>>,
        resumptions: Vec<(Consumer<C>, C::Answer)>,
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

    fn push_resume(&mut self, consumer: Consumer<C>, answer: C::Answer) {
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
