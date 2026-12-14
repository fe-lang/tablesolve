use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    convert::Infallible,
};

use tablesolve::{
    AnswerId, AnswerlessMode, AnswerlessReport, CallbackOutcome, Canonical, CanonicalizeOutcome,
    Completion, Config, ConsumerId, ContextTransition, Event, Limits, Observer, ReportOptions,
    ResolutionContext, ResumeProvenance, Scheduling, TableId, Transition, solve,
    solve_with_observer, solve_with_observer_and_options, solve_with_options,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Arg {
    Const(&'static str),
    Var(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Atom {
    relation: &'static str,
    args: Vec<Arg>,
}

fn atom(relation: &'static str) -> Atom {
    Atom {
        relation,
        args: Vec::new(),
    }
}

fn vars(relation: &'static str, ids: &[u32]) -> Atom {
    Atom {
        relation,
        args: ids.iter().copied().map(Arg::Var).collect(),
    }
}

#[derive(Debug, Clone)]
struct Rule {
    id: usize,
    head: Atom,
    body: Vec<Atom>,
}

#[derive(Debug, Clone)]
struct Branch {
    rule: usize,
    body: Vec<Atom>,
    next: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Answer {
    root_rule: usize,
}

#[derive(Default)]
struct Horn {
    rules: HashMap<Atom, Vec<Rule>>,
}

impl Horn {
    fn with_rules(rules: impl IntoIterator<Item = Rule>) -> Self {
        let mut this = Self::default();
        for mut rule in rules {
            rule.head = canonical_atom(rule.head);
            this.rules.entry(rule.head.clone()).or_default().push(rule);
        }
        this
    }
}

impl ResolutionContext for Horn {
    type Goal = Atom;
    type Key = Atom;
    type Clause = Rule;
    type Answer = Answer;
    type AnswerKey = Answer;
    type Output = Answer;
    type State = Branch;
    type Rebase = Vec<u32>;
    type Error = Infallible;
    type StopReason = Infallible;

    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> Result<CanonicalizeOutcome<Self::Key, Self::Rebase, Self::StopReason>, Self::Error> {
        let mut actuals = Vec::new();
        let key = canonical_atom_with(&goal, &mut actuals);
        Ok(CanonicalizeOutcome::Continue(Canonical::new(key, actuals)))
    }

    fn clauses(
        &mut self,
        key: &Self::Key,
    ) -> Result<CallbackOutcome<Vec<Self::Clause>, Self::StopReason>, Self::Error> {
        Ok(CallbackOutcome::Continue(
            self.rules.get(key).cloned().unwrap_or_default(),
        ))
    }

    fn apply_clause(
        &mut self,
        key: &Self::Key,
        clause: Self::Clause,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        if &clause.head != key {
            return Ok(Transition::Reject);
        }
        if clause.body.is_empty() {
            return Ok(Transition::Answer(Answer {
                root_rule: clause.id,
            }));
        }
        Ok(Transition::Suspend {
            goal: clause.body[0].clone(),
            state: Branch {
                rule: clause.id,
                body: clause.body,
                next: 1,
            },
        })
    }

    fn resume(
        &mut self,
        _parent: &Self::Key,
        mut state: Self::State,
        _answer: Self::Answer,
        _rebase: Self::Rebase,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        if state.next == state.body.len() {
            return Ok(Transition::Answer(Answer {
                root_rule: state.rule,
            }));
        }
        let goal = state.body[state.next].clone();
        state.next += 1;
        Ok(Transition::Suspend { goal, state })
    }

    fn rebase_answer(
        &mut self,
        answer: &Self::Answer,
        _rebase: &Self::Rebase,
    ) -> Result<Self::Output, Self::Error> {
        Ok(*answer)
    }

    fn answer_key(&self, _key: &Self::Key, answer: &Self::Answer) -> Self::AnswerKey {
        *answer
    }
}

fn canonical_atom(goal: Atom) -> Atom {
    canonical_atom_with(&goal, &mut Vec::new())
}

fn canonical_atom_with(goal: &Atom, actuals: &mut Vec<u32>) -> Atom {
    let mut renaming = HashMap::new();
    let args = goal
        .args
        .iter()
        .map(|arg| match arg {
            Arg::Const(name) => Arg::Const(name),
            Arg::Var(actual) => {
                let next = renaming.len() as u32;
                let canonical = *renaming.entry(*actual).or_insert_with(|| {
                    actuals.push(*actual);
                    next
                });
                Arg::Var(canonical)
            }
        })
        .collect();
    Atom {
        relation: goal.relation,
        args,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum BindTerm {
    Var(u32),
    Const(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BindGoal {
    relation: &'static str,
    term: BindTerm,
}

#[derive(Debug, Clone)]
enum BindClause {
    Fact {
        id: usize,
        relation: &'static str,
        value: &'static str,
    },
    Copy {
        id: usize,
        relation: &'static str,
        source: &'static str,
        child_var: u32,
    },
}

impl BindClause {
    fn relation(&self) -> &'static str {
        match self {
            Self::Fact { relation, .. } | Self::Copy { relation, .. } => relation,
        }
    }
}

#[derive(Debug, Clone)]
struct BindState {
    origin: usize,
    parent_var: u32,
    child_var: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BindAnswer {
    subst: Vec<(u32, &'static str)>,
    origin: usize,
}

struct BindingContext {
    clauses: Vec<BindClause>,
}

impl ResolutionContext for BindingContext {
    type Goal = BindGoal;
    type Key = BindGoal;
    type Clause = BindClause;
    type Answer = BindAnswer;
    type AnswerKey = BindAnswer;
    type Output = BindAnswer;
    type State = BindState;
    /// Canonical variable -> variable in the goal's caller.
    type Rebase = Vec<(u32, u32)>;
    type Error = Infallible;
    type StopReason = Infallible;

    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> Result<CanonicalizeOutcome<Self::Key, Self::Rebase, Self::StopReason>, Self::Error> {
        let (term, rebase) = match goal.term {
            BindTerm::Var(actual) => (BindTerm::Var(0), vec![(0, actual)]),
            BindTerm::Const(value) => (BindTerm::Const(value), Vec::new()),
        };
        Ok(CanonicalizeOutcome::Continue(Canonical::new(
            BindGoal {
                relation: goal.relation,
                term,
            },
            rebase,
        )))
    }

    fn clauses(
        &mut self,
        key: &Self::Key,
    ) -> Result<CallbackOutcome<Vec<Self::Clause>, Self::StopReason>, Self::Error> {
        Ok(CallbackOutcome::Continue(
            self.clauses
                .iter()
                .filter(|clause| clause.relation() == key.relation)
                .cloned()
                .collect(),
        ))
    }

    fn apply_clause(
        &mut self,
        key: &Self::Key,
        clause: Self::Clause,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        match (clause, &key.term) {
            (
                BindClause::Fact {
                    id,
                    relation: _,
                    value,
                },
                BindTerm::Var(var),
            ) => Ok(Transition::Answer(BindAnswer {
                subst: vec![(*var, value)],
                origin: id,
            })),
            (
                BindClause::Fact {
                    id,
                    relation: _,
                    value,
                },
                BindTerm::Const(expected),
            ) if value == *expected => Ok(Transition::Answer(BindAnswer {
                subst: Vec::new(),
                origin: id,
            })),
            (
                BindClause::Copy {
                    id,
                    relation: _,
                    source,
                    child_var,
                },
                BindTerm::Var(parent_var),
            ) => Ok(Transition::Suspend {
                goal: BindGoal {
                    relation: source,
                    term: BindTerm::Var(child_var),
                },
                state: BindState {
                    origin: id,
                    parent_var: *parent_var,
                    child_var,
                },
            }),
            _ => Ok(Transition::Reject),
        }
    }

    fn resume(
        &mut self,
        _parent: &Self::Key,
        state: Self::State,
        answer: Self::Answer,
        rebase: Self::Rebase,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        let actualized = actualize_bind_subst(&answer.subst, &rebase);
        let Some((_, value)) = actualized.iter().find(|(var, _)| *var == state.child_var) else {
            return Ok(Transition::Reject);
        };
        Ok(Transition::Answer(BindAnswer {
            subst: vec![(state.parent_var, value)],
            origin: state.origin,
        }))
    }

    fn rebase_answer(
        &mut self,
        answer: &Self::Answer,
        rebase: &Self::Rebase,
    ) -> Result<Self::Output, Self::Error> {
        Ok(BindAnswer {
            subst: actualize_bind_subst(&answer.subst, rebase),
            origin: answer.origin,
        })
    }

    fn answer_key(&self, _key: &Self::Key, answer: &Self::Answer) -> Self::AnswerKey {
        answer.clone()
    }
}

fn actualize_bind_subst(
    subst: &[(u32, &'static str)],
    rebase: &[(u32, u32)],
) -> Vec<(u32, &'static str)> {
    subst
        .iter()
        .map(|(var, value)| {
            let actual = rebase
                .iter()
                .find_map(|(canonical, actual)| (canonical == var).then_some(*actual))
                .unwrap_or(*var);
            (actual, *value)
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
enum StopClause {
    Yield(u8),
    Stop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DomainStop {
    TypeDepth,
    Cancelled,
}

struct StoppingContext {
    clauses: Vec<StopClause>,
    latch_on_yield: bool,
    latched: Cell<bool>,
}

impl ResolutionContext for StoppingContext {
    type Goal = &'static str;
    type Key = &'static str;
    type Clause = StopClause;
    type Answer = u8;
    type AnswerKey = u8;
    type Output = u8;
    type State = ();
    type Rebase = ();
    type Error = Infallible;
    type StopReason = DomainStop;

    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> Result<CanonicalizeOutcome<Self::Key, Self::Rebase, Self::StopReason>, Self::Error> {
        Ok(CanonicalizeOutcome::Continue(Canonical::new(goal, ())))
    }

    fn clauses(
        &mut self,
        _key: &Self::Key,
    ) -> Result<CallbackOutcome<Vec<Self::Clause>, Self::StopReason>, Self::Error> {
        Ok(CallbackOutcome::Continue(self.clauses.clone()))
    }

    fn apply_clause(
        &mut self,
        _key: &Self::Key,
        clause: Self::Clause,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        match clause {
            StopClause::Yield(answer) => {
                if self.latch_on_yield {
                    self.latched.set(true);
                }
                Ok(Transition::Answer(answer))
            }
            StopClause::Stop => Ok(Transition::Stop(DomainStop::TypeDepth)),
        }
    }

    fn resume(
        &mut self,
        _parent: &Self::Key,
        _state: Self::State,
        _answer: Self::Answer,
        _rebase: Self::Rebase,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        Ok(Transition::Reject)
    }

    fn rebase_answer(
        &mut self,
        answer: &Self::Answer,
        _rebase: &Self::Rebase,
    ) -> Result<Self::Output, Self::Error> {
        Ok(*answer)
    }

    fn answer_key(&self, _key: &Self::Key, answer: &Self::Answer) -> Self::AnswerKey {
        *answer
    }

    fn check_stop(&mut self) -> Option<Self::StopReason> {
        self.latched.replace(false).then_some(DomainStop::Cancelled)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallbackStopAt {
    RootCanonicalize,
    NestedCanonicalize,
    RootClauses,
    NestedClauses,
}

#[derive(Debug, Clone, Copy)]
enum CallbackClause {
    Answer(u8),
    Suspend(&'static str),
}

struct CallbackStoppingContext {
    stop_at: CallbackStopAt,
    answer_before_nested_stop: bool,
    external_stop: bool,
    canonicalize_calls: Vec<&'static str>,
    clause_calls: Vec<&'static str>,
}

impl CallbackStoppingContext {
    fn new(stop_at: CallbackStopAt) -> Self {
        Self {
            stop_at,
            answer_before_nested_stop: false,
            external_stop: false,
            canonicalize_calls: Vec::new(),
            clause_calls: Vec::new(),
        }
    }
}

impl ResolutionContext for CallbackStoppingContext {
    type Goal = &'static str;
    type Key = &'static str;
    type Clause = CallbackClause;
    type Answer = u8;
    type AnswerKey = u8;
    type Output = u8;
    type State = ();
    type Rebase = ();
    type Error = Infallible;
    type StopReason = DomainStop;

    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> Result<CanonicalizeOutcome<Self::Key, Self::Rebase, Self::StopReason>, Self::Error> {
        self.canonicalize_calls.push(goal);
        let canonical = Canonical::new(goal, ());
        if (self.stop_at == CallbackStopAt::RootCanonicalize && goal == "Root")
            || (self.stop_at == CallbackStopAt::NestedCanonicalize && goal == "Child")
        {
            return Ok(CanonicalizeOutcome::Stop {
                canonical,
                reason: DomainStop::TypeDepth,
            });
        }
        Ok(CanonicalizeOutcome::Continue(canonical))
    }

    fn clauses(
        &mut self,
        key: &Self::Key,
    ) -> Result<CallbackOutcome<Vec<Self::Clause>, Self::StopReason>, Self::Error> {
        self.clause_calls.push(key);
        if (self.stop_at == CallbackStopAt::RootClauses && *key == "Root")
            || (self.stop_at == CallbackStopAt::NestedClauses && *key == "Child")
        {
            return Ok(CallbackOutcome::Stop(DomainStop::TypeDepth));
        }

        let clauses = match *key {
            "Root" if self.answer_before_nested_stop => {
                vec![CallbackClause::Answer(7), CallbackClause::Suspend("Child")]
            }
            "Root" => vec![CallbackClause::Suspend("Child")],
            "Child" => vec![CallbackClause::Answer(9)],
            _ => Vec::new(),
        };
        Ok(CallbackOutcome::Continue(clauses))
    }

    fn apply_clause(
        &mut self,
        _key: &Self::Key,
        clause: Self::Clause,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        Ok(match clause {
            CallbackClause::Answer(answer) => Transition::Answer(answer),
            CallbackClause::Suspend(goal) => Transition::Suspend { goal, state: () },
        })
    }

    fn resume(
        &mut self,
        _parent: &Self::Key,
        _state: Self::State,
        answer: Self::Answer,
        _rebase: Self::Rebase,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        Ok(Transition::Answer(answer))
    }

    fn rebase_answer(
        &mut self,
        answer: &Self::Answer,
        _rebase: &Self::Rebase,
    ) -> Result<Self::Output, Self::Error> {
        Ok(*answer)
    }

    fn answer_key(&self, _key: &Self::Key, answer: &Self::Answer) -> Self::AnswerKey {
        *answer
    }

    fn check_stop(&mut self) -> Option<Self::StopReason> {
        self.external_stop.then_some(DomainStop::Cancelled)
    }
}

#[derive(Debug, Clone, Copy)]
enum RejectClause {
    SuspendChild,
    Answer,
}

struct RejectingContext;

impl ResolutionContext for RejectingContext {
    type Goal = &'static str;
    type Key = &'static str;
    type Clause = RejectClause;
    type Answer = u8;
    type AnswerKey = u8;
    type Output = u8;
    type State = ();
    type Rebase = ();
    type Error = Infallible;
    type StopReason = Infallible;

    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> Result<CanonicalizeOutcome<Self::Key, Self::Rebase, Self::StopReason>, Self::Error> {
        Ok(Canonical::new(goal, ()).into())
    }

    fn clauses(
        &mut self,
        key: &Self::Key,
    ) -> Result<CallbackOutcome<Vec<Self::Clause>, Self::StopReason>, Self::Error> {
        Ok(match *key {
            "Root" => vec![RejectClause::SuspendChild].into(),
            "Child" => vec![RejectClause::Answer].into(),
            _ => Vec::new().into(),
        })
    }

    fn apply_clause(
        &mut self,
        _key: &Self::Key,
        clause: Self::Clause,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        Ok(match clause {
            RejectClause::SuspendChild => Transition::Suspend {
                goal: "Child",
                state: (),
            },
            RejectClause::Answer => Transition::Answer(1),
        })
    }

    fn resume(
        &mut self,
        _parent: &Self::Key,
        _state: Self::State,
        _answer: Self::Answer,
        _rebase: Self::Rebase,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        Ok(Transition::Reject)
    }

    fn rebase_answer(
        &mut self,
        answer: &Self::Answer,
        _rebase: &Self::Rebase,
    ) -> Result<Self::Output, Self::Error> {
        Ok(*answer)
    }

    fn answer_key(&self, _key: &Self::Key, answer: &Self::Answer) -> Self::AnswerKey {
        *answer
    }
}

fn fact(id: usize, head: &str) -> Rule {
    Rule {
        id,
        head: atom(Box::leak(head.to_owned().into_boxed_str())),
        body: Vec::new(),
    }
}

fn rule(id: usize, head: &str, body: &[&str]) -> Rule {
    Rule {
        id,
        head: atom(Box::leak(head.to_owned().into_boxed_str())),
        body: body
            .iter()
            .map(|name| atom(Box::leak((*name).to_owned().into_boxed_str())))
            .collect(),
    }
}

#[test]
fn fact_produces_one_saturated_answer() {
    let mut horn = Horn::with_rules([fact(1, "A")]);
    let report = solve(&mut horn, atom("A"), Config::default()).unwrap();

    assert_eq!(report.answers, vec![Answer { root_rule: 1 }]);
    assert_eq!(report.completion, Completion::Saturated);
    assert!(report.answers_complete());
    assert!(!report.proves_no_answer());
    assert!(report.answerless.as_dependency_graph().unwrap().is_empty());
    assert_eq!(report.stats.tables_created, 1);
}

#[test]
fn default_answerless_collection_matches_explicit_dependency_graph_mode() {
    let rules = [rule(1, "A", &["B"]), rule(2, "B", &["A"])];
    let mut default_context = Horn::with_rules(rules.clone());
    let mut explicit_context = Horn::with_rules(rules);

    let default_report = solve(&mut default_context, atom("A"), Config::unbounded()).unwrap();
    let explicit_report = solve_with_options(
        &mut explicit_context,
        atom("A"),
        Config::unbounded(),
        ReportOptions::new().with_answerless(AnswerlessMode::DependencyGraph),
    )
    .unwrap();

    assert_eq!(default_report, explicit_report);
}

#[test]
fn omitted_answerless_data_is_distinct_from_a_collected_empty_graph() {
    let mut collected_context = Horn::with_rules([fact(1, "A")]);
    let mut omitted_context = Horn::with_rules([fact(1, "A")]);
    let collected = solve(&mut collected_context, atom("A"), Config::unbounded()).unwrap();
    let omitted = solve_with_options(
        &mut omitted_context,
        atom("A"),
        Config::unbounded(),
        ReportOptions::new().with_answerless(AnswerlessMode::Omit),
    )
    .unwrap();

    assert!(matches!(
        &collected.answerless,
        AnswerlessReport::DependencyGraph(graph) if graph.is_empty()
    ));
    assert!(matches!(omitted.answerless, AnswerlessReport::Omitted));
    assert_eq!(collected.root, omitted.root);
    assert_eq!(collected.answers, omitted.answers);
    assert_eq!(collected.completion, omitted.completion);
    assert_eq!(collected.stats, omitted.stats);
}

#[test]
fn answerless_collection_does_not_change_search_or_observer_events() {
    let rules = [
        rule(1, "Root", &["Shared"]),
        rule(2, "Root", &["Shared"]),
        fact(3, "Shared"),
    ];
    let mut collected_context = Horn::with_rules(rules.clone());
    let mut omitted_context = Horn::with_rules(rules);
    let mut collected_trace = ProvenanceTrace::default();
    let mut omitted_trace = ProvenanceTrace::default();

    let collected = solve_with_observer_and_options(
        &mut collected_context,
        atom("Root"),
        Config::unbounded(),
        ReportOptions::new().with_answerless(AnswerlessMode::DependencyGraph),
        &mut collected_trace,
    )
    .unwrap();
    let omitted = solve_with_observer_and_options(
        &mut omitted_context,
        atom("Root"),
        Config::unbounded(),
        ReportOptions::new().with_answerless(AnswerlessMode::Omit),
        &mut omitted_trace,
    )
    .unwrap();

    assert_eq!(collected.answers, omitted.answers);
    assert_eq!(collected.completion, omitted.completion);
    assert_eq!(collected.stats, omitted.stats);
    assert_eq!(collected_trace, omitted_trace);
}

#[test]
fn omitted_graph_can_still_prove_no_answer() {
    let mut horn = Horn::default();
    let report = solve_with_options(
        &mut horn,
        atom("Missing"),
        Config::unbounded(),
        ReportOptions::new().with_answerless(AnswerlessMode::Omit),
    )
    .unwrap();

    assert!(report.answerless.is_omitted());
    assert!(report.answers_complete());
    assert!(report.proves_no_answer());
}

#[test]
fn seedless_cycle_saturates_without_answers() {
    let mut horn = Horn::with_rules([rule(1, "A", &["B"]), rule(2, "B", &["A"])]);
    let report = solve(&mut horn, atom("A"), Config::unbounded()).unwrap();

    assert!(report.answers.is_empty());
    assert_eq!(report.completion, Completion::Saturated);
    assert!(report.answers_complete());
    assert!(report.proves_no_answer());
    assert_eq!(report.stats.tables_created, 2);
    let graph = report.answerless.as_dependency_graph().unwrap();
    assert_eq!(graph.len(), 2);
    assert_eq!(graph[0].key, atom("A"));
    assert_eq!(graph[0].waiting_on[0].subgoal, atom("B"));
    assert_eq!(graph[0].waiting_on[0].consumer_count, 1);
    assert_eq!(graph[1].waiting_on[0].subgoal, atom("A"));
    assert_eq!(graph[1].waiting_on[0].consumer_count, 1);
}

#[test]
fn base_answer_propagates_through_a_cycle() {
    let mut horn = Horn::with_rules([rule(1, "A", &["B"]), rule(2, "B", &["A"]), fact(3, "B")]);
    let report = solve(&mut horn, atom("A"), Config::unbounded()).unwrap();

    assert_eq!(report.answers, vec![Answer { root_rule: 1 }]);
    assert_eq!(report.completion, Completion::Saturated);
    assert!(report.stats.duplicate_answers > 0);
}

#[test]
fn failing_diamond_tower_shares_every_subgoal() {
    let height = 20;
    let mut rules = Vec::new();
    let mut id = 0;
    for level in 1..=height {
        id += 1;
        rules.push(rule(
            id,
            &format!("L{level}"),
            &[&format!("T{}", level - 1)],
        ));
        id += 1;
        rules.push(rule(
            id,
            &format!("R{level}"),
            &[&format!("T{}", level - 1)],
        ));
        id += 1;
        rules.push(rule(id, &format!("T{level}"), &[&format!("L{level}")]));
        id += 1;
        rules.push(rule(id, &format!("T{level}"), &[&format!("R{level}")]));
    }
    let mut horn = Horn::with_rules(rules);
    let report = solve(
        &mut horn,
        atom(Box::leak(format!("T{height}").into_boxed_str())),
        Config::unbounded(),
    )
    .unwrap();

    assert!(report.answers.is_empty());
    // T0 plus L/R/T for each level: linear rather than 2^height.
    assert_eq!(report.stats.tables_created, 1 + 3 * height);
    assert_eq!(report.stats.clauses_tried, 4 * height);
}

#[test]
fn existing_answers_are_replayed_to_late_consumers() {
    let mut horn = Horn::with_rules([
        rule(1, "Root", &["Shared"]),
        rule(2, "Root", &["Shared"]),
        fact(3, "Shared"),
    ]);
    let report = solve(&mut horn, atom("Root"), Config::unbounded()).unwrap();

    assert_eq!(
        report.answers,
        vec![Answer { root_rule: 1 }, Answer { root_rule: 2 }]
    );
    assert_eq!(report.stats.resumptions, 2);
    assert_eq!(report.stats.tables_created, 2);
}

#[test]
fn alpha_equivalent_subgoals_share_a_table() {
    let root = atom("Root");
    let p_xyx = vars("P", &[42, 7, 42]);
    let p_aba = vars("P", &[1, 9, 1]);
    let mut horn = Horn::with_rules([
        Rule {
            id: 1,
            head: root.clone(),
            body: vec![p_xyx],
        },
        Rule {
            id: 2,
            head: root.clone(),
            body: vec![p_aba],
        },
    ]);
    let report = solve(&mut horn, root, Config::unbounded()).unwrap();

    assert!(report.answers.is_empty());
    assert_eq!(report.stats.tables_created, 2);
    let graph = report.answerless.as_dependency_graph().unwrap();
    assert_eq!(graph[0].waiting_on.len(), 1);
    assert_eq!(graph[0].waiting_on[0].subgoal, vars("P", &[0, 1, 0]));
    assert_eq!(graph[0].waiting_on[0].consumer_count, 2);
}

#[test]
fn non_ground_answers_are_rebased_for_each_consumer_and_the_root() {
    let mut context = BindingContext {
        clauses: vec![
            BindClause::Copy {
                id: 1,
                relation: "Result",
                source: "Value",
                child_var: 41,
            },
            BindClause::Copy {
                id: 2,
                relation: "Result",
                source: "Value",
                child_var: 99,
            },
            BindClause::Fact {
                id: 3,
                relation: "Value",
                value: "word",
            },
            BindClause::Fact {
                id: 4,
                relation: "Value",
                value: "bool",
            },
        ],
    };
    let report = solve(
        &mut context,
        BindGoal {
            relation: "Result",
            term: BindTerm::Var(700),
        },
        Config::unbounded(),
    )
    .unwrap();

    let answers = report.answers.into_iter().collect::<HashSet<_>>();
    assert_eq!(
        answers,
        HashSet::from([
            BindAnswer {
                subst: vec![(700, "word")],
                origin: 1,
            },
            BindAnswer {
                subst: vec![(700, "bool")],
                origin: 1,
            },
            BindAnswer {
                subst: vec![(700, "word")],
                origin: 2,
            },
            BindAnswer {
                subst: vec![(700, "bool")],
                origin: 2,
            },
        ])
    );
    // Value(?41) and the late Value(?99) consumer share Value(?0).
    assert_eq!(report.stats.tables_created, 2);
    assert_eq!(report.stats.consumers_suspended, 2);
    assert_eq!(report.stats.resumptions, 4);
    assert_eq!(report.completion, Completion::Saturated);

    let concrete = solve(
        &mut context,
        BindGoal {
            relation: "Value",
            term: BindTerm::Const("word"),
        },
        Config::unbounded(),
    )
    .unwrap();
    assert_eq!(
        concrete.answers,
        vec![BindAnswer {
            subst: Vec::new(),
            origin: 3,
        }]
    );
}

#[test]
fn fair_and_depth_first_scheduling_reach_the_same_fixpoint() {
    let rules = [rule(1, "A", &["B"]), fact(2, "A"), fact(3, "B")];
    let mut depth_first = Horn::with_rules(rules.clone());
    let mut fair = Horn::with_rules(rules);
    let depth_first = solve(&mut depth_first, atom("A"), Config::unbounded()).unwrap();
    let fair = solve(
        &mut fair,
        atom("A"),
        Config {
            scheduling: Scheduling::Fair,
            limits: Limits::UNBOUNDED,
        },
    )
    .unwrap();

    assert_eq!(
        depth_first.answers,
        vec![Answer { root_rule: 1 }, Answer { root_rule: 2 }]
    );
    assert_eq!(
        fair.answers,
        vec![Answer { root_rule: 2 }, Answer { root_rule: 1 }]
    );
    assert_eq!(
        depth_first.answers.iter().copied().collect::<HashSet<_>>(),
        fair.answers.iter().copied().collect::<HashSet<_>>()
    );
    assert_eq!(depth_first.completion, Completion::Saturated);
    assert_eq!(fair.completion, Completion::Saturated);
}

#[test]
fn root_cutoff_makes_the_scheduler_part_of_answer_selection() {
    let rules = [rule(1, "A", &["B"]), fact(2, "A"), fact(3, "B")];
    let limits = Limits {
        max_root_answers: Some(1),
        ..Limits::UNBOUNDED
    };
    let mut depth_first = Horn::with_rules(rules.clone());
    let mut fair = Horn::with_rules(rules);
    let depth_first = solve(
        &mut depth_first,
        atom("A"),
        Config {
            scheduling: Scheduling::DepthFirst,
            limits,
        },
    )
    .unwrap();
    let fair = solve(
        &mut fair,
        atom("A"),
        Config {
            scheduling: Scheduling::Fair,
            limits,
        },
    )
    .unwrap();

    assert_eq!(depth_first.answers, vec![Answer { root_rule: 1 }]);
    assert_eq!(fair.answers, vec![Answer { root_rule: 2 }]);
    assert_eq!(
        depth_first.completion,
        Completion::RootAnswerLimit { limit: 1 }
    );
    assert_eq!(fair.completion, Completion::RootAnswerLimit { limit: 1 });
    assert!(!depth_first.answers_complete());
    assert!(!fair.answers_complete());
}

#[test]
fn root_answer_cutoff_reports_intentional_incompleteness() {
    let mut horn = Horn::with_rules([fact(1, "A"), fact(2, "A"), fact(3, "A")]);
    let report = solve(
        &mut horn,
        atom("A"),
        Config {
            scheduling: Scheduling::DepthFirst,
            limits: Limits {
                max_root_answers: Some(2),
                ..Limits::UNBOUNDED
            },
        },
    )
    .unwrap();

    assert_eq!(report.answers.len(), 2);
    assert_eq!(report.completion, Completion::RootAnswerLimit { limit: 2 });
    assert!(!report.resource_exhausted());
    assert!(!report.answers_complete());
    assert!(!report.proves_no_answer());
}

#[test]
fn root_answer_cutoff_is_saturated_when_no_work_remains() {
    let mut horn = Horn::with_rules([fact(1, "A"), fact(2, "A")]);
    let report = solve(
        &mut horn,
        atom("A"),
        Config {
            scheduling: Scheduling::DepthFirst,
            limits: Limits {
                max_root_answers: Some(2),
                ..Limits::UNBOUNDED
            },
        },
    )
    .unwrap();

    assert_eq!(report.answers.len(), 2);
    assert_eq!(report.completion, Completion::Saturated);
    assert!(report.answers_complete());
    assert!(!report.proves_no_answer());
}

#[test]
fn table_limit_is_not_reported_as_no_solution() {
    let mut horn = Horn::with_rules([rule(1, "A", &["B"])]);
    let report = solve(
        &mut horn,
        atom("A"),
        Config {
            scheduling: Scheduling::DepthFirst,
            limits: Limits {
                max_tables: Some(1),
                ..Limits::UNBOUNDED
            },
        },
    )
    .unwrap();

    assert!(report.answers.is_empty());
    assert_eq!(report.completion, Completion::TableLimit { limit: 1 });
    assert!(report.resource_exhausted());
    assert!(!report.answers_complete());
    assert!(!report.proves_no_answer());
}

#[test]
fn step_limit_preserves_partial_answers_without_claiming_uniqueness() {
    let mut horn = Horn::with_rules([fact(1, "A"), fact(2, "A"), fact(3, "A")]);
    let report = solve(
        &mut horn,
        atom("A"),
        Config {
            scheduling: Scheduling::DepthFirst,
            limits: Limits {
                max_steps: Some(1),
                ..Limits::UNBOUNDED
            },
        },
    )
    .unwrap();

    assert_eq!(report.answers.len(), 1);
    assert_eq!(report.completion, Completion::StepLimit { limit: 1 });
    assert!(report.resource_exhausted());
    assert!(!report.is_saturated());
    assert!(!report.proves_no_answer());
}

#[test]
fn empty_generator_is_charged_as_one_work_item() {
    let mut horn = Horn::default();
    let report = solve(&mut horn, atom("Missing"), Config::unbounded()).unwrap();

    assert!(report.answers.is_empty());
    assert_eq!(report.stats.tables_created, 1);
    assert_eq!(report.stats.steps, 1);
    assert_eq!(report.stats.clauses_tried, 0);
    assert_eq!(report.completion, Completion::Saturated);
    assert!(report.proves_no_answer());
}

#[test]
fn adapter_stop_returns_a_partial_report() {
    let mut context = StoppingContext {
        clauses: vec![StopClause::Yield(7), StopClause::Stop],
        latch_on_yield: false,
        latched: Cell::new(false),
    };
    let report = solve(&mut context, "A", Config::unbounded()).unwrap();

    assert_eq!(report.answers, vec![7]);
    assert_eq!(
        report.completion,
        Completion::Adapter(DomainStop::TypeDepth)
    );
    assert!(!report.is_saturated());
    assert!(!report.proves_no_answer());
}

#[test]
fn root_canonicalization_can_stop_without_losing_the_root_key() {
    let mut context = CallbackStoppingContext::new(CallbackStopAt::RootCanonicalize);
    context.external_stop = true;
    let mut trace = CallbackStopTrace::default();
    let report =
        solve_with_observer(&mut context, "Root", Config::unbounded(), &mut trace).unwrap();

    assert_eq!(report.root, "Root");
    assert!(report.answers.is_empty());
    assert_eq!(
        report.completion,
        Completion::Adapter(DomainStop::TypeDepth)
    );
    assert_eq!(report.stats, Default::default());
    assert_eq!(context.canonicalize_calls, vec!["Root"]);
    assert!(context.clause_calls.is_empty());
    assert_eq!(trace.stopped, 1);
    assert!(!report.answers_complete());
    assert!(!report.proves_no_answer());
}

#[test]
fn nested_canonicalization_stop_does_not_create_a_child_or_consumer() {
    let mut context = CallbackStoppingContext::new(CallbackStopAt::NestedCanonicalize);
    let report = solve(&mut context, "Root", Config::unbounded()).unwrap();

    assert_eq!(report.root, "Root");
    assert_eq!(
        report.completion,
        Completion::Adapter(DomainStop::TypeDepth)
    );
    assert_eq!(context.canonicalize_calls, vec!["Root", "Child"]);
    assert_eq!(context.clause_calls, vec!["Root"]);
    assert_eq!(report.stats.tables_created, 1);
    assert_eq!(report.stats.clauses_tried, 1);
    assert_eq!(report.stats.consumers_suspended, 0);
    assert!(!report.answers_complete());
}

#[test]
fn root_clause_enumeration_can_stop_before_table_creation() {
    let mut context = CallbackStoppingContext::new(CallbackStopAt::RootClauses);
    let report = solve(&mut context, "Root", Config::unbounded()).unwrap();

    assert_eq!(report.root, "Root");
    assert_eq!(
        report.completion,
        Completion::Adapter(DomainStop::TypeDepth)
    );
    assert_eq!(context.canonicalize_calls, vec!["Root"]);
    assert_eq!(context.clause_calls, vec!["Root"]);
    assert_eq!(report.stats, Default::default());
    assert!(!report.answers_complete());
}

#[test]
fn callback_stop_preserves_answers_produced_before_nested_clause_enumeration() {
    let mut context = CallbackStoppingContext::new(CallbackStopAt::NestedClauses);
    context.answer_before_nested_stop = true;
    let report = solve(&mut context, "Root", Config::unbounded()).unwrap();

    assert_eq!(report.answers, vec![7]);
    assert_eq!(
        report.completion,
        Completion::Adapter(DomainStop::TypeDepth)
    );
    assert_eq!(context.canonicalize_calls, vec!["Root", "Child"]);
    assert_eq!(context.clause_calls, vec!["Root", "Child"]);
    assert_eq!(report.stats.tables_created, 1);
    assert_eq!(report.stats.consumers_suspended, 0);
    assert!(!report.answers_complete());
    assert!(!report.proves_no_answer());
}

#[test]
fn final_cooperative_stop_poll_is_not_lost() {
    let mut context = StoppingContext {
        clauses: vec![StopClause::Yield(9)],
        latch_on_yield: true,
        latched: Cell::new(false),
    };
    let report = solve(&mut context, "A", Config::unbounded()).unwrap();

    assert_eq!(report.answers, vec![9]);
    assert_eq!(
        report.completion,
        Completion::Adapter(DomainStop::Cancelled)
    );
    assert!(!report.answers_complete());
    assert!(!report.proves_no_answer());
}

#[test]
fn pending_work_limit_bounds_answer_fanout() {
    let mut horn = Horn::with_rules([
        rule(1, "Root", &["Shared"]),
        rule(2, "Root", &["Shared"]),
        rule(3, "Root", &["Shared"]),
        fact(4, "Shared"),
    ]);
    let mut counts = Counts::default();
    let report = solve_with_observer(
        &mut horn,
        atom("Root"),
        Config {
            scheduling: Scheduling::Fair,
            limits: Limits {
                max_pending_work: Some(2),
                ..Limits::UNBOUNDED
            },
        },
        &mut counts,
    )
    .unwrap();

    assert!(report.answers.is_empty());
    assert_eq!(report.completion, Completion::PendingWorkLimit { limit: 2 });
    assert_eq!(report.stats.max_pending_work, 2);
    assert!(report.resource_exhausted());
    assert_eq!(counts.stopped, 1);
    assert!(!report.answers_complete());
    assert!(!report.proves_no_answer());
}

#[test]
fn pending_work_stop_does_not_register_a_consumer_after_the_stop_event() {
    let mut horn = Horn::with_rules([
        rule(1, "Root", &["Child"]),
        fact(2, "Root"),
        fact(3, "Child"),
    ]);
    let mut counts = Counts::default();
    let report = solve_with_observer(
        &mut horn,
        atom("Root"),
        Config {
            scheduling: Scheduling::DepthFirst,
            limits: Limits {
                max_pending_work: Some(1),
                ..Limits::UNBOUNDED
            },
        },
        &mut counts,
    )
    .unwrap();

    assert_eq!(report.completion, Completion::PendingWorkLimit { limit: 1 });
    assert_eq!(report.stats.tables_created, 2);
    assert_eq!(report.stats.consumers_suspended, 0);
    assert_eq!(counts.suspensions, 0);
    assert_eq!(counts.stopped, 1);
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Counts {
    tables: usize,
    attempts: usize,
    suspensions: usize,
    answers: usize,
    stopped: usize,
}

impl Observer<Horn> for Counts {
    fn observe(&mut self, event: Event<'_, Horn>) {
        match event {
            Event::TableCreated { .. } => self.tables += 1,
            Event::ClauseAttempt { .. } => self.attempts += 1,
            Event::Suspended { .. } => self.suspensions += 1,
            Event::AnswerAdded { .. } => self.answers += 1,
            Event::Stopped { .. } => self.stopped += 1,
            _ => {}
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SuspensionTrace {
    consumer_id: ConsumerId,
    predecessor: Option<ResumeProvenance>,
    parent_table_id: TableId,
    subgoal_table_id: TableId,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ProvenanceTrace {
    suspensions: Vec<SuspensionTrace>,
    resume_attempts: Vec<ResumeProvenance>,
    answer_additions: Vec<(TableId, AnswerId, Option<ResumeProvenance>)>,
}

impl Observer<Horn> for ProvenanceTrace {
    fn observe(&mut self, event: Event<'_, Horn>) {
        match event {
            Event::Suspended {
                consumer_id,
                predecessor,
                parent_table_id,
                subgoal_table_id,
                state,
                rebase,
                ..
            } => {
                let _ = (state, rebase);
                self.suspensions.push(SuspensionTrace {
                    consumer_id,
                    predecessor,
                    parent_table_id,
                    subgoal_table_id,
                });
            }
            Event::ResumeAttempt {
                consumer_id,
                answer_id,
                ..
            } => self.resume_attempts.push(ResumeProvenance {
                consumer: consumer_id,
                answer: Some(answer_id),
            }),
            Event::AnswerAdded {
                table_id,
                answer_id,
                produced_by,
                ..
            } => self
                .answer_additions
                .push((table_id, answer_id, produced_by)),
            _ => {}
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct RejectionTrace {
    attempts: Vec<(ResumeProvenance, TableId, TableId)>,
    rejections: Vec<(ResumeProvenance, TableId, TableId)>,
}

impl Observer<RejectingContext> for RejectionTrace {
    fn observe(&mut self, event: Event<'_, RejectingContext>) {
        match event {
            Event::ResumeAttempt {
                consumer_id,
                answer_id,
                parent_table_id,
                subgoal_table_id,
                ..
            } => self.attempts.push((
                ResumeProvenance {
                    consumer: consumer_id,
                    answer: Some(answer_id),
                },
                parent_table_id,
                subgoal_table_id,
            )),
            Event::ResumeRejected {
                consumer_id,
                answer_id,
                parent_table_id,
                subgoal_table_id,
                ..
            } => self.rejections.push((
                ResumeProvenance {
                    consumer: consumer_id,
                    answer: Some(answer_id),
                },
                parent_table_id,
                subgoal_table_id,
            )),
            _ => {}
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct CallbackStopTrace {
    stopped: usize,
}

impl Observer<CallbackStoppingContext> for CallbackStopTrace {
    fn observe(&mut self, event: Event<'_, CallbackStoppingContext>) {
        if matches!(event, Event::Stopped { .. }) {
            self.stopped += 1;
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct DuplicateTrace {
    admitted: Vec<(TableId, AnswerId)>,
    duplicates: Vec<(TableId, AnswerId)>,
}

impl Observer<StoppingContext> for DuplicateTrace {
    fn observe(&mut self, event: Event<'_, StoppingContext>) {
        match event {
            Event::AnswerAdded {
                table_id,
                answer_id,
                ..
            } => self.admitted.push((table_id, answer_id)),
            Event::DuplicateAnswer {
                table_id,
                existing_answer_id,
                ..
            } => self.duplicates.push((table_id, existing_answer_id)),
            _ => {}
        }
    }
}

#[test]
fn observer_receives_opaque_language_values() {
    let mut horn = Horn::with_rules([rule(1, "A", &["B"]), fact(2, "B")]);
    let mut counts = Counts::default();
    let report =
        solve_with_observer(&mut horn, atom("A"), Config::unbounded(), &mut counts).unwrap();

    assert_eq!(report.answers.len(), 1);
    assert_eq!(counts.tables, 2);
    assert_eq!(counts.attempts, 2);
    assert_eq!(counts.answers, 2);
}

#[test]
fn duplicate_candidates_refer_to_the_already_admitted_answer_id() {
    let mut context = StoppingContext {
        clauses: vec![StopClause::Yield(7), StopClause::Yield(7)],
        latch_on_yield: false,
        latched: Cell::new(false),
    };
    let mut trace = DuplicateTrace::default();
    let report =
        solve_with_observer(&mut context, "Root", Config::unbounded(), &mut trace).unwrap();

    assert_eq!(report.answers, vec![7]);
    assert_eq!(report.stats.duplicate_answers, 1);
    assert_eq!(trace.admitted.len(), 1);
    assert_eq!(trace.duplicates, trace.admitted);
}

#[test]
fn distinct_suspensions_on_the_same_table_edge_receive_distinct_consumer_ids() {
    let mut horn = Horn::with_rules([rule(1, "Root", &["Missing"]), rule(2, "Root", &["Missing"])]);
    let mut trace = ProvenanceTrace::default();
    let report =
        solve_with_observer(&mut horn, atom("Root"), Config::unbounded(), &mut trace).unwrap();

    assert_eq!(trace.suspensions.len(), 2);
    let first = trace.suspensions[0];
    let second = trace.suspensions[1];
    assert_ne!(first.consumer_id, second.consumer_id);
    assert_eq!(first.parent_table_id, second.parent_table_id);
    assert_eq!(first.subgoal_table_id, second.subgoal_table_id);
    assert_eq!(first.predecessor, None);
    assert_eq!(second.predecessor, None);
    let graph = report.answerless.as_dependency_graph().unwrap();
    assert_eq!(graph[0].waiting_on.len(), 1);
    assert_eq!(graph[0].waiting_on[0].consumer_count, 2);
}

#[test]
fn resumed_suspension_points_to_the_consumer_and_answer_that_preceded_it() {
    let mut horn = Horn::with_rules([rule(1, "Root", &["First", "Second"]), fact(2, "First")]);
    let mut trace = ProvenanceTrace::default();
    let report =
        solve_with_observer(&mut horn, atom("Root"), Config::unbounded(), &mut trace).unwrap();

    assert!(report.proves_no_answer());
    assert_eq!(trace.suspensions.len(), 2);
    assert_eq!(trace.resume_attempts.len(), 1);
    let first = trace.suspensions[0];
    let continuation = trace.suspensions[1];
    assert_eq!(first.predecessor, None);
    assert_eq!(continuation.predecessor, Some(trace.resume_attempts[0]));
    assert_eq!(trace.resume_attempts[0].consumer, first.consumer_id);
    assert_ne!(continuation.consumer_id, first.consumer_id);
    assert_eq!(continuation.parent_table_id, first.parent_table_id);
    assert_ne!(continuation.subgoal_table_id, first.subgoal_table_id);
}

#[test]
fn different_subgoal_answers_create_distinguishable_continuation_branches() {
    let mut horn = Horn::with_rules([
        rule(1, "Root", &["First", "Second"]),
        fact(2, "First"),
        fact(3, "First"),
    ]);
    let mut trace = ProvenanceTrace::default();
    let report =
        solve_with_observer(&mut horn, atom("Root"), Config::unbounded(), &mut trace).unwrap();

    assert!(report.proves_no_answer());
    assert_eq!(trace.suspensions.len(), 3);
    assert_eq!(trace.resume_attempts.len(), 2);
    let first = trace.suspensions[0];
    let branch_a = trace.suspensions[1];
    let branch_b = trace.suspensions[2];
    assert_eq!(trace.resume_attempts[0].consumer, first.consumer_id);
    assert_eq!(trace.resume_attempts[1].consumer, first.consumer_id);
    assert_ne!(
        trace.resume_attempts[0].answer,
        trace.resume_attempts[1].answer
    );
    assert_eq!(branch_a.predecessor, Some(trace.resume_attempts[0]));
    assert_eq!(branch_b.predecessor, Some(trace.resume_attempts[1]));
    assert_ne!(branch_a.consumer_id, branch_b.consumer_id);
    assert_eq!(branch_a.parent_table_id, branch_b.parent_table_id);
    assert_eq!(branch_a.subgoal_table_id, branch_b.subgoal_table_id);
}

#[test]
fn rejected_resume_reuses_the_attempts_exact_correlation_ids() {
    let mut context = RejectingContext;
    let mut trace = RejectionTrace::default();
    let report =
        solve_with_observer(&mut context, "Root", Config::unbounded(), &mut trace).unwrap();

    assert!(report.proves_no_answer());
    assert_eq!(trace.attempts.len(), 1);
    assert_eq!(trace.rejections, trace.attempts);
}

#[test]
fn installing_an_observer_does_not_change_the_report_or_stats() {
    let rules = [rule(1, "Root", &["Shared"]), fact(2, "Shared")];
    let mut plain_context = Horn::with_rules(rules.clone());
    let mut observed_context = Horn::with_rules(rules);
    let mut trace = ProvenanceTrace::default();

    let plain = solve(&mut plain_context, atom("Root"), Config::unbounded()).unwrap();
    let observed = solve_with_observer(
        &mut observed_context,
        atom("Root"),
        Config::unbounded(),
        &mut trace,
    )
    .unwrap();

    assert_eq!(plain, observed);
    assert_eq!(trace.suspensions.len(), 1);
    assert_eq!(trace.resume_attempts.len(), 1);
    assert_eq!(trace.answer_additions.len(), 2);
    let suspension = trace.suspensions[0];
    let resume = trace.resume_attempts[0];
    assert_eq!(trace.answer_additions[0].0, suspension.subgoal_table_id);
    assert_eq!(Some(trace.answer_additions[0].1), resume.answer);
    assert_eq!(trace.answer_additions[0].2, None);
    assert_eq!(trace.answer_additions[1].0, suspension.parent_table_id);
    assert_eq!(trace.answer_additions[1].2, Some(resume));
}

#[test]
fn constants_are_not_alpha_renamed() {
    let goal = Atom {
        relation: "P",
        args: vec![Arg::Const("word"), Arg::Var(9), Arg::Const("word")],
    };
    assert_eq!(
        canonical_atom(goal),
        Atom {
            relation: "P",
            args: vec![Arg::Const("word"), Arg::Var(0), Arg::Const("word")],
        }
    );
}
