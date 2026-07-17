//! A minimal propositional Horn-clause adapter.
//!
//! This example keeps goals ground and proofs irrelevant so that the tabled
//! control flow is visible without a unifier. See `typeclass.rs` for
//! canonical variables, substitutions, rebasing, and evidence.

use std::{collections::HashMap, convert::Infallible};

use tablesolve::{
    CallbackOutcome, Canonical, CanonicalizeOutcome, Completion, Config, ContextTransition, Report,
    ResolutionContext, Transition, solve,
};

type Atom = &'static str;

#[derive(Debug, Clone)]
struct Rule {
    head: Atom,
    body: Vec<Atom>,
}

impl Rule {
    fn new(head: Atom, body: &[Atom]) -> Self {
        Self {
            head,
            body: body.to_vec(),
        }
    }
}

#[derive(Debug, Clone)]
struct Branch {
    body: Vec<Atom>,
    next: usize,
}

#[derive(Default)]
struct Horn {
    rules: HashMap<Atom, Vec<Rule>>,
}

impl Horn {
    fn new(rules: impl IntoIterator<Item = Rule>) -> Self {
        let mut horn = Self::default();
        for rule in rules {
            horn.rules.entry(rule.head).or_default().push(rule);
        }
        horn
    }
}

impl ResolutionContext for Horn {
    type Goal = Atom;
    type Key = Atom;
    type Clause = Rule;

    // This adapter asks only whether an atom is provable. All proofs of the
    // same table key are therefore equivalent for consumer resumption.
    type Answer = ();
    type AnswerKey = ();
    type Output = ();

    type State = Branch;
    type Rebase = ();
    type Error = Infallible;
    type StopReason = Infallible;

    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> Result<CanonicalizeOutcome<Self::Key, Self::Rebase, Self::StopReason>, Self::Error> {
        // Ground atoms are already canonical and need no caller mapping.
        Ok(CanonicalizeOutcome::Continue(Canonical::new(goal, ())))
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
        if clause.head != *key {
            return Ok(Transition::Reject);
        }

        let Some(goal) = clause.body.first().copied() else {
            return Ok(Transition::Answer(()));
        };

        Ok(Transition::Suspend {
            goal,
            state: Branch {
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
        let Some(goal) = state.body.get(state.next).copied() else {
            return Ok(Transition::Answer(()));
        };

        state.next += 1;
        Ok(Transition::Suspend { goal, state })
    }

    fn rebase_answer(
        &mut self,
        answer: &Self::Answer,
        _rebase: &Self::Rebase,
    ) -> Result<Self::Output, Self::Error> {
        let _: () = *answer;
        Ok(())
    }

    fn answer_key(&self, _key: &Self::Key, _answer: &Self::Answer) -> Self::AnswerKey {}
}

fn print_report(label: &str, report: &Report<Atom, (), Infallible>) {
    println!("{label}:");

    match &report.completion {
        Completion::Saturated if report.answers.is_empty() => {
            println!("  saturated: not proved");
            // `answerless` is a proven failure graph only for this combination:
            // a saturated run with no root answer.
            for table in report.answerless.as_dependency_graph().unwrap() {
                for dependency in &table.waiting_on {
                    println!(
                        "  {} waits on {} ({} consumer(s))",
                        table.key, dependency.subgoal, dependency.consumer_count,
                    );
                }
            }
        }
        Completion::Saturated => println!("  saturated: proved"),
        completion => {
            // Partial answers must not be interpreted as a complete result.
            println!("  incomplete: {completion:?}");
        }
    }

    println!(
        "  {} tables, {} steps, {} duplicate answers",
        report.stats.tables_created, report.stats.steps, report.stats.duplicate_answers,
    );
}

fn main() {
    let mut horn = Horn::new([
        Rule::new("Root", &["Left", "Right"]),
        Rule::new("Left", &["Shared"]),
        Rule::new("Right", &["Shared"]),
        Rule::new("Shared", &["Left"]), // A cycle, seeded by the fact below.
        Rule::new("Shared", &[]),
        Rule::new("DeadA", &["DeadB"]), // A seedless cycle.
        Rule::new("DeadB", &["DeadA"]),
    ]);

    let proved = solve(&mut horn, "Root", Config::default()).unwrap();
    print_report("Root", &proved);

    assert!(proved.is_saturated());
    assert_eq!(proved.answers, vec![()]);
    assert_eq!(proved.stats.tables_created, 4);
    assert!(proved.stats.duplicate_answers > 0);

    let unproved = solve(&mut horn, "DeadA", Config::default()).unwrap();
    print_report("DeadA", &unproved);

    assert!(unproved.is_saturated());
    assert!(unproved.answers.is_empty());
    assert_eq!(unproved.answerless.as_dependency_graph().unwrap().len(), 2);
}
