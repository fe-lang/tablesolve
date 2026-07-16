use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    convert::Infallible,
};

use tablesolve::{
    Canonical, Completion, Config, ContextTransition, Event, Limits, Observer, ResolutionContext,
    Scheduling, Transition, solve, solve_with_observer,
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
    ) -> Result<Canonical<Self::Key, Self::Rebase>, Self::Error> {
        let mut actuals = Vec::new();
        let key = canonical_atom_with(&goal, &mut actuals);
        Ok(Canonical::new(key, actuals))
    }

    fn clauses(&mut self, key: &Self::Key) -> Result<Vec<Self::Clause>, Self::Error> {
        Ok(self.rules.get(key).cloned().unwrap_or_default())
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
    ) -> Result<Canonical<Self::Key, Self::Rebase>, Self::Error> {
        let (term, rebase) = match goal.term {
            BindTerm::Var(actual) => (BindTerm::Var(0), vec![(0, actual)]),
            BindTerm::Const(value) => (BindTerm::Const(value), Vec::new()),
        };
        Ok(Canonical::new(
            BindGoal {
                relation: goal.relation,
                term,
            },
            rebase,
        ))
    }

    fn clauses(&mut self, key: &Self::Key) -> Result<Vec<Self::Clause>, Self::Error> {
        Ok(self
            .clauses
            .iter()
            .filter(|clause| clause.relation() == key.relation)
            .cloned()
            .collect())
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
    ) -> Result<Canonical<Self::Key, Self::Rebase>, Self::Error> {
        Ok(Canonical::new(goal, ()))
    }

    fn clauses(&mut self, _key: &Self::Key) -> Result<Vec<Self::Clause>, Self::Error> {
        Ok(self.clauses.clone())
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
    assert!(report.answerless.is_empty());
    assert_eq!(report.stats.tables_created, 1);
}

#[test]
fn seedless_cycle_saturates_without_answers() {
    let mut horn = Horn::with_rules([rule(1, "A", &["B"]), rule(2, "B", &["A"])]);
    let report = solve(&mut horn, atom("A"), Config::unbounded()).unwrap();

    assert!(report.answers.is_empty());
    assert_eq!(report.completion, Completion::Saturated);
    assert_eq!(report.stats.tables_created, 2);
    assert_eq!(report.answerless.len(), 2);
    assert_eq!(report.answerless[0].key, atom("A"));
    assert_eq!(report.answerless[0].waiting_on, vec![atom("B")]);
    assert_eq!(report.answerless[1].waiting_on, vec![atom("A")]);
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
    assert_eq!(report.answerless[0].waiting_on.len(), 1);
    assert_eq!(report.answerless[0].waiting_on[0], vars("P", &[0, 1, 0]));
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
}

#[derive(Default)]
struct Counts {
    tables: usize,
    attempts: usize,
    answers: usize,
    stopped: usize,
}

impl Observer<Horn> for Counts {
    fn observe(&mut self, event: Event<'_, Horn>) {
        match event {
            Event::TableCreated { .. } => self.tables += 1,
            Event::ClauseAttempt { .. } => self.attempts += 1,
            Event::AnswerAdded { .. } => self.answers += 1,
            Event::Stopped { .. } => self.stopped += 1,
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
