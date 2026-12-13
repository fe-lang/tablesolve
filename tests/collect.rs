use std::{
    collections::{BTreeSet, HashMap},
    convert::Infallible,
};

use tablesolve::{
    AnswerId, AnswerlessEdge, CallbackOutcome, Canonical, CanonicalizeResult, ClausesResult,
    Completion, Config, ConsumerId, ContextTransition, CycleEdge, Event, Limits, Observer,
    ResolutionContext, ResumeProvenance, Scheduling, SolveReport, TableId, Transition, solve,
    solve_with_observer,
};

const MODES: [Scheduling; 2] = [Scheduling::DepthFirst, Scheduling::Fair];
const MODULUS: usize = 8;

#[derive(Clone, Copy, Debug)]
enum Rule {
    Fact(usize),
    /// Answer with `Transition::FinalAnswer`.
    Final(usize),
    /// Answer with `Transition::DeferredAnswer`.
    Deferred(usize),
    /// Answer each answer of the child.
    Stream(usize),
    /// Answer each answer of the child plus an offset, modulo `MODULUS`.
    Shift(usize, usize),
    /// `Shift`, answering with `Transition::DeferredAnswer`.
    DeferShift(usize, usize),
    /// Answer the size of the child's answer set.
    Count(usize),
    /// Collect the child, then collect it again and answer its size.
    Twice(usize),
    /// Reject if the child has an answer. Otherwise collect the next goal the
    /// same way, or answer 1.
    Unless(usize, Option<usize>),
    /// Collect the first child, then stream the second shifted by the size of
    /// the first.
    CollectThen(usize, usize),
}
use Rule::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cancelled;

#[derive(Default)]
struct Program {
    rules: Vec<Vec<Rule>>,
    reads: Vec<(usize, usize, Vec<usize>)>,
    // Number of `check_stop` polls answered before cancelling.
    cancel_after: Option<usize>,
    polls: usize,
}

impl ResolutionContext for Program {
    type Goal = usize;
    type Key = usize;
    type Clause = Rule;
    type Answer = usize;
    type AnswerKey = usize;
    type Output = usize;
    type State = Rule;
    type Rebase = usize;
    type Error = Infallible;
    type StopReason = Cancelled;

    fn canonicalize(
        &mut self,
        goal: usize,
    ) -> CanonicalizeResult<usize, usize, Cancelled, Infallible> {
        Ok(Canonical::new(goal, goal).into())
    }

    fn clauses(&mut self, key: &usize) -> ClausesResult<Rule, Cancelled, Infallible> {
        Ok(CallbackOutcome::Continue(self.rules[*key].clone()))
    }

    fn apply_clause(
        &mut self,
        _: &usize,
        state: Rule,
    ) -> Result<ContextTransition<Self>, Infallible> {
        Ok(match state {
            Fact(n) => Transition::Answer(n),
            Final(n) => Transition::FinalAnswer(n),
            Deferred(n) => Transition::DeferredAnswer(n),
            Stream(goal) | Shift(goal, _) | DeferShift(goal, _) => {
                Transition::Suspend { goal, state }
            }
            Count(goal) | Twice(goal) | Unless(goal, _) | CollectThen(goal, _) => {
                Transition::Collect { goal, state }
            }
        })
    }

    fn resume(
        &mut self,
        _: &usize,
        state: Rule,
        answer: usize,
        rebase: usize,
    ) -> Result<ContextTransition<Self>, Infallible> {
        Ok(match state {
            Stream(child) => {
                assert_eq!(child, rebase);
                Transition::Answer(answer)
            }
            Shift(child, offset) => {
                assert_eq!(child, rebase);
                Transition::Answer((answer + offset) % MODULUS)
            }
            DeferShift(child, offset) => {
                assert_eq!(child, rebase);
                Transition::DeferredAnswer((answer + offset) % MODULUS)
            }
            _ => unreachable!("only streams suspend"),
        })
    }

    fn resume_collected(
        &mut self,
        parent: &usize,
        state: Rule,
        answers: &[usize],
        rebase: usize,
    ) -> Result<ContextTransition<Self>, Infallible> {
        self.reads.push((*parent, rebase, sorted(answers.to_vec())));
        Ok(match state {
            Count(child) => {
                assert_eq!(child, rebase);
                Transition::Answer(answers.len())
            }
            Twice(goal) => Transition::Collect {
                goal,
                state: Count(goal),
            },
            Unless(..) if !answers.is_empty() => Transition::Reject,
            Unless(_, Some(goal)) => Transition::Collect {
                goal,
                state: Unless(goal, None),
            },
            Unless(_, None) => Transition::Answer(1),
            CollectThen(_, goal) => Transition::Suspend {
                goal,
                state: Shift(goal, answers.len()),
            },
            _ => unreachable!("only collectors collect"),
        })
    }

    fn rebase_answer(&mut self, answer: &usize, _: &usize) -> Result<usize, Infallible> {
        Ok(*answer)
    }

    fn answer_key(&self, _: &usize, answer: &usize) -> usize {
        *answer
    }

    fn check_stop(&mut self) -> Option<Cancelled> {
        self.polls += 1;
        self.cancel_after
            .is_some_and(|limit| self.polls > limit)
            .then_some(Cancelled)
    }
}

/// Collect-related events, with table IDs translated to keys.
#[derive(Default)]
struct Trace {
    keys: Vec<usize>,
    registered: HashMap<ConsumerId, (bool, Option<ResumeProvenance>)>,
    collect_attempts: Vec<(ConsumerId, usize, Vec<AnswerId>)>,
    collect_rejections: Vec<ConsumerId>,
    // Table key, answer ID, answer, and provenance of each admitted answer.
    answers: Vec<(usize, AnswerId, usize, Option<ResumeProvenance>)>,
}

impl Observer<Program> for Trace {
    fn observe(&mut self, event: Event<'_, Program>) {
        match event {
            Event::TableCreated { table_id, key, .. } => {
                assert_eq!(table_id.index(), self.keys.len());
                self.keys.push(*key);
            }
            Event::Suspended {
                consumer_id,
                predecessor,
                collect,
                ..
            } => {
                let previous = self.registered.insert(consumer_id, (collect, predecessor));
                assert!(previous.is_none(), "consumer IDs are unique");
            }
            Event::CollectAttempt {
                consumer_id,
                subgoal,
                answer_ids,
                answers,
                ..
            } => {
                assert_eq!(answer_ids.len(), answers.len());
                assert!(self.registered[&consumer_id].0);
                self.collect_attempts
                    .push((consumer_id, *subgoal, answer_ids.to_vec()));
            }
            Event::CollectRejected { consumer_id, .. } => {
                self.collect_rejections.push(consumer_id);
            }
            Event::AnswerAdded {
                table_id,
                answer_id,
                produced_by,
                answer,
                ..
            } => {
                let key = self.keys[table_id.index()];
                self.answers.push((key, answer_id, *answer, produced_by));
            }
            _ => {}
        }
    }
}

impl Trace {
    fn witness(&self, completion: &Completion<Cancelled>) -> Option<Vec<(usize, usize, bool)>> {
        let Completion::CollectCycle { witness } = completion else {
            return None;
        };
        let key = |id: TableId| self.keys[id.index()];
        Some(
            witness
                .iter()
                .map(|edge| (key(edge.parent), key(edge.subgoal), edge.collect))
                .collect(),
        )
    }
}

struct Run {
    program: Program,
    report: SolveReport<Program>,
    trace: Trace,
}

fn solve_program(
    rules: &[Vec<Rule>],
    scheduling: Scheduling,
    limits: Limits,
    cancel_after: Option<usize>,
) -> Run {
    let mut program = Program {
        rules: rules.to_vec(),
        cancel_after,
        ..Program::default()
    };
    let mut trace = Trace::default();
    let report =
        solve_with_observer(&mut program, 0, Config { scheduling, limits }, &mut trace).unwrap();
    // A collector is resumed at most once, and every one is resumed in a
    // saturated solve.
    let mut resumed = BTreeSet::new();
    for (consumer, _, _) in &trace.collect_attempts {
        assert!(resumed.insert(*consumer));
    }
    let stats = report.stats;
    assert_eq!(resumed.len(), stats.collects_resumed);
    assert!(stats.collects_resumed + stats.collects_discarded <= stats.collects_registered);
    // A completed table can leave collectors parked or queued.
    let completes = rules.iter().flatten().any(|rule| matches!(rule, Final(_)));
    if report.answers_complete() && !completes {
        assert_eq!(stats.collects_registered, stats.collects_resumed);
    }
    if let Completion::CollectCycle { witness } = &report.completion {
        assert_closed(witness);
    }
    Run {
        program,
        report,
        trace,
    }
}

fn run(rules: Vec<Vec<Rule>>, mode: Scheduling) -> Run {
    solve_program(&rules, mode, Limits::default(), None)
}

fn with_limits(rules: &[Vec<Rule>], mode: Scheduling, limits: Limits) -> Run {
    solve_program(rules, mode, limits, None)
}

fn assert_closed(witness: &[CycleEdge]) {
    assert!(witness.iter().any(|edge| edge.collect));
    for (index, edge) in witness.iter().enumerate() {
        assert_eq!(edge.subgoal, witness[(index + 1) % witness.len()].parent);
    }
}

fn sorted(mut answers: Vec<usize>) -> Vec<usize> {
    answers.sort_unstable();
    answers
}

#[test]
fn empty_and_late_collection() {
    for mode in MODES {
        for facts in [vec![], vec![Fact(4), Fact(4), Fact(7)]] {
            let expected = if facts.is_empty() { vec![] } else { vec![4, 7] };
            let Run {
                program, report, ..
            } = run(vec![vec![Twice(1)], facts], mode);
            assert!(report.answers_complete());
            assert_eq!(report.answers, [expected.len()]);
            assert_eq!(program.reads, vec![(0, 1, expected); 2]);
            assert_eq!(report.stats.collects_registered, 2);
            assert_eq!(report.stats.collects_resumed, 2);
            assert_eq!(report.stats.resumptions, 0);
            assert_eq!(report.stats.scc_scans, 0);
        }
    }
}

#[test]
fn sealed_child_replays_stream_late() {
    for mode in MODES {
        let Run { report, .. } = run(vec![vec![CollectThen(1, 1)], vec![Fact(1), Fact(2)]], mode);
        assert_eq!(sorted(report.answers), [3, 4]);
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(report.stats.resumptions, 2);
    }
}

#[test]
fn collect_positive_cycles_with_and_without_seeds() {
    for mode in MODES {
        for seeded in [false, true] {
            let mut body = vec![Stream(1)];
            if seeded {
                body.extend([Fact(7), Fact(5)]);
            }
            let Run {
                program, report, ..
            } = run(vec![vec![Count(1)], vec![Stream(2)], body], mode);
            let values = if seeded { vec![5, 7] } else { vec![] };
            assert!(report.answers_complete());
            assert_eq!(report.answers, [values.len()]);
            assert_eq!(program.reads, [(0, 1, values)]);
            assert_eq!(report.stats.scc_scans, 1);
            assert!(report.stats.scc_visits >= 3);
        }
    }
}

fn strict_cycle(rules: Vec<Vec<Rule>>, expected: &[(usize, usize, bool)]) {
    for mode in MODES {
        let Run {
            program,
            report,
            trace,
        } = run(rules.clone(), mode);
        assert!(program.reads.is_empty());
        assert!(trace.collect_attempts.is_empty());
        assert!(report.answers.is_empty());
        assert!(!report.answers_complete());
        assert!(!report.proves_no_answer());
        assert!(!report.resource_exhausted());
        let witness = trace.witness(&report.completion).expect("a collect cycle");
        assert_eq!(witness.len(), expected.len());
        for edge in &witness {
            assert!(expected.contains(edge), "{edge:?} not in {expected:?}");
        }
    }
}

#[test]
fn strict_self_cycle() {
    strict_cycle(vec![vec![Count(0)]], &[(0, 0, true)]);
}

#[test]
fn strict_edge_with_positive_return_path() {
    strict_cycle(
        vec![vec![Count(1)], vec![Stream(2)], vec![Stream(0)]],
        &[(0, 1, true), (1, 2, false), (2, 0, false)],
    );
}

// p :- not p, not q.  q :- not p.  Guessing p empty derives q, which refutes
// p's second literal: a stable model where well-founded semantics leaves both
// atoms undefined.
#[test]
fn no_speculative_negation_in_either_literal_order() {
    let (p, q) = (0, 1);
    strict_cycle(
        vec![vec![Unless(p, Some(q))], vec![Unless(p, None)]],
        &[(p, p, true)],
    );
    strict_cycle(
        vec![vec![Unless(q, Some(p))], vec![Unless(p, None)]],
        &[(p, q, true), (q, p, true)],
    );
    // The same programs queried from q.
    let (q, p) = (0, 1);
    strict_cycle(
        vec![vec![Unless(p, None)], vec![Unless(p, Some(q))]],
        &[(p, p, true)],
    );
    strict_cycle(
        vec![vec![Unless(p, None)], vec![Unless(q, Some(p))]],
        &[(p, q, true), (q, p, true)],
    );
}

#[test]
fn cutoff_counts_parked_collectors_when_queue_is_empty() {
    for mode in MODES {
        let limits = Limits {
            max_root_answers: Some(1),
            ..Limits::default()
        };
        let Run {
            program, report, ..
        } = with_limits(&[vec![Count(0), Fact(9)]], mode, limits);
        assert_eq!(report.completion, Completion::RootAnswerLimit { limit: 1 });
        assert_eq!(report.answers, [9]);
        assert_eq!(report.stats.collects_registered, 1);
        assert_eq!(report.stats.collects_resumed, 0);
        assert!(program.reads.is_empty());
    }
}

#[test]
fn cutoff_never_seals_a_child() {
    for mode in MODES {
        let limits = Limits {
            max_root_answers: Some(1),
            ..Limits::default()
        };
        let rules = [vec![Fact(9), Count(1)], vec![Stream(1), Fact(5), Fact(6)]];
        let Run {
            program, report, ..
        } = with_limits(&rules, mode, limits);
        assert_eq!(report.completion, Completion::RootAnswerLimit { limit: 1 });
        assert_eq!(report.answers, [9]);
        assert!(program.reads.is_empty());
    }
}

#[test]
fn schedules_agree_on_nested_strata_and_shared_children() {
    for mode in MODES {
        let Run {
            program, report, ..
        } = run(
            vec![
                vec![Stream(1), Count(2), Unless(4, Some(5))],
                vec![Count(3), Count(4)],
                vec![Stream(3), Fact(8)],
                vec![Fact(3), Stream(6)],
                vec![],
                vec![],
                vec![Stream(3), Fact(4)],
            ],
            mode,
        );
        assert!(report.answers_complete());
        assert_eq!(sorted(report.answers), [0, 1, 2, 3]);
        assert_eq!(program.reads.len(), 5);
    }
}

#[test]
fn positive_sink_is_drained_before_independent_strict_cycle_stops() {
    for mode in MODES {
        let Run {
            program,
            report,
            trace,
        } = run(
            vec![vec![Count(1), Count(2)], vec![Count(1)], vec![Stream(2)]],
            mode,
        );
        assert_eq!(trace.witness(&report.completion), Some(vec![(1, 1, true)]));
        assert_eq!(report.answers, [0]);
        assert_eq!(program.reads, [(0, 2, vec![])]);
        assert!(!report.answers_complete());
    }
}

#[test]
fn deep_chain_closes_incrementally_without_scans() {
    let depth = 5000;
    for mode in MODES {
        let mut rules: Vec<_> = (1..=depth).map(|child| vec![Count(child)]).collect();
        rules.push(vec![]);
        let Run { report, .. } = run(rules, mode);
        assert!(report.answers_complete());
        assert_eq!(report.answers, [1]);
        assert_eq!(report.stats.scc_scans, 0);
        assert_eq!(report.stats.steps, 2 * depth + 1);
    }
}

#[test]
fn long_strict_cycle_uses_an_iterative_witness_search() {
    let depth = 5000;
    for mode in MODES {
        let mut rules: Vec<_> = (1..=depth).map(|child| vec![Stream(child)]).collect();
        rules.push(vec![Count(0)]);
        let Run {
            program, report, ..
        } = run(rules, mode);
        assert!(program.reads.is_empty());
        let Completion::CollectCycle { witness } = report.completion else {
            panic!("expected a collect cycle");
        };
        assert_eq!(witness.len(), depth + 1);
        assert_eq!(witness.iter().filter(|edge| edge.collect).count(), 1);
        assert!(report.stats.scc_visits >= 2 * depth);
    }
}

#[test]
fn callback_discovers_new_cycle_after_empty_child_closes() {
    for mode in MODES {
        let Run {
            program,
            report,
            trace,
        } = run(
            vec![vec![Unless(1, Some(2))], vec![], vec![Stream(0)]],
            mode,
        );
        assert_eq!(program.reads, [(0, 1, vec![])]);
        assert!(report.answers.is_empty());
        assert_eq!(report.stats.collects_registered, 2);
        assert_eq!(
            trace.witness(&report.completion),
            Some(vec![(0, 2, true), (2, 0, false)])
        );
    }
}

// Each directed edge is absent, streaming, or collecting. Compare with a
// transitive-closure oracle independent of the engine's component scan.
#[test]
fn all_three_vertex_dependency_graphs() {
    for encoding in 0..3usize.pow(9) {
        let mut digits = encoding;
        let mut rules = vec![vec![], vec![Fact(8)], vec![Fact(9)]];
        let mut reachable = [1u8, 2, 4];
        let mut strict = Vec::new();
        for (parent, body) in rules.iter_mut().enumerate() {
            for child in 0..3 {
                let edge = digits % 3;
                digits /= 3;
                if edge == 0 {
                    continue;
                }
                reachable[parent] |= 1 << child;
                if edge == 1 {
                    body.push(Stream(child));
                } else {
                    strict.push((parent, child));
                    body.push(Count(child));
                }
            }
        }
        for (index, bit) in [1, 2, 4].into_iter().enumerate() {
            let closure = reachable[index];
            for row in &mut reachable {
                if *row & bit != 0 {
                    *row |= closure;
                }
            }
        }
        let cyclic = strict.iter().any(|&(parent, child)| {
            reachable[0] & (1 << parent) != 0 && reachable[child] & (1 << parent) != 0
        });
        let mut results = Vec::new();
        for mode in MODES {
            let Run { report, .. } = run(rules.clone(), mode);
            if cyclic {
                assert!(
                    matches!(report.completion, Completion::CollectCycle { .. }),
                    "{encoding} {mode:?}"
                );
            } else {
                assert!(report.answers_complete(), "{encoding} {mode:?}");
                results.push(sorted(report.answers));
            }
        }
        if !cyclic {
            assert_eq!(results[0], results[1], "{encoding}");
        }
    }
}

fn dependencies(rules: &[Vec<Rule>], table: usize) -> Vec<(usize, bool)> {
    rules[table]
        .iter()
        .flat_map(|rule| match *rule {
            Fact(_) | Final(_) | Deferred(_) => vec![],
            Stream(child) | Shift(child, _) | DeferShift(child, _) => vec![(child, false)],
            Count(child) | Twice(child) | Unless(child, None) => vec![(child, true)],
            CollectThen(first, second) => vec![(first, true), (second, false)],
            Unless(_, Some(_)) => unreachable!("the oracle needs static dependencies"),
        })
        .collect()
}

// Evaluate the tables reachable from `root` bottom-up, one stratum at a time.
// A table's stratum is the largest number of collect edges on a dependency
// path from it. Return `None` when that is unbounded because a collect edge
// lies on a cycle.
fn oracle(rules: &[Vec<Rule>], root: usize) -> Option<Vec<BTreeSet<usize>>> {
    let mut reachable = vec![false; rules.len()];
    let mut stack = vec![root];
    reachable[root] = true;
    while let Some(table) = stack.pop() {
        for (child, _) in dependencies(rules, table) {
            if !reachable[child] {
                reachable[child] = true;
                stack.push(child);
            }
        }
    }
    let tables: Vec<usize> = (0..rules.len()).filter(|&table| reachable[table]).collect();

    let mut stratum = vec![0; rules.len()];
    let mut rounds = 0;
    loop {
        let mut changed = false;
        for &table in &tables {
            for (child, collect) in dependencies(rules, table) {
                let lower = stratum[child] + usize::from(collect);
                if lower > stratum[table] {
                    stratum[table] = lower;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        rounds += 1;
        if rounds > tables.len() {
            return None;
        }
    }

    let mut answers = vec![BTreeSet::new(); rules.len()];
    let top = tables
        .iter()
        .map(|&table| stratum[table])
        .max()
        .unwrap_or(0);
    for level in 0..=top {
        loop {
            let mut changed = false;
            for &table in tables.iter().filter(|&&table| stratum[table] == level) {
                for rule in &rules[table] {
                    let derived: Vec<usize> = match *rule {
                        Fact(value) | Deferred(value) => vec![value],
                        Final(_) => unreachable!("the oracle has no final answers"),
                        Stream(child) => answers[child].iter().copied().collect(),
                        Shift(child, offset) | DeferShift(child, offset) => answers[child]
                            .iter()
                            .map(|answer| (answer + offset) % MODULUS)
                            .collect(),
                        Count(child) | Twice(child) => vec![answers[child].len()],
                        Unless(child, _) if answers[child].is_empty() => vec![1],
                        Unless(..) => vec![],
                        CollectThen(first, second) => answers[second]
                            .iter()
                            .map(|answer| (answer + answers[first].len()) % MODULUS)
                            .collect(),
                    };
                    for value in derived {
                        changed |= answers[table].insert(value);
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    Some(answers)
}

// xorshift64, so the tests need no dependency.
struct Rng(u64);

impl Rng {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound as u64) as usize
    }
}

fn random_program(rng: &mut Rng) -> Vec<Vec<Rule>> {
    let tables = 1 + rng.below(5);
    (0..tables)
        .map(|_| {
            (0..rng.below(4))
                .map(|_| {
                    let child = rng.below(tables);
                    match rng.below(20) {
                        0..=5 => Fact(rng.below(MODULUS)),
                        6..=9 => Stream(child),
                        10..=11 => Shift(child, 1 + rng.below(MODULUS - 1)),
                        12..=14 => Count(child),
                        15 => Twice(child),
                        16..=17 => Unless(child, None),
                        _ => CollectThen(child, rng.below(tables)),
                    }
                })
                .collect()
        })
        .collect()
}

// Every set passed to `resume_collected` is the child's complete answer set,
// and every root answer is a complete root answer.
fn assert_sound(rules: &[Vec<Rule>], run: &Run, expected: Option<&[BTreeSet<usize>]>) {
    for (_, child, values) in &run.program.reads {
        let complete = oracle(rules, *child).expect("a sealed table has no collect cycle");
        let complete: Vec<_> = complete[*child].iter().copied().collect();
        assert_eq!(*values, complete, "{rules:?}");
    }
    if let Some(expected) = expected {
        for answer in &run.report.answers {
            assert!(expected[0].contains(answer), "{rules:?}");
        }
    }
}

#[test]
fn random_programs_match_a_stratified_oracle() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut cyclic = 0;
    for _ in 0..4000 {
        let rules = random_program(&mut rng);
        let expected = oracle(&rules, 0);
        cyclic += usize::from(expected.is_none());
        for mode in MODES {
            let run = run(rules.clone(), mode);
            assert_sound(&rules, &run, expected.as_deref());
            let Some(expected) = &expected else {
                let witness = run.trace.witness(&run.report.completion);
                let witness = witness.unwrap_or_else(|| panic!("{rules:?} {mode:?}"));
                for edge in witness {
                    let (parent, subgoal, collect) = edge;
                    let edges = dependencies(&rules, parent);
                    assert!(edges.contains(&(subgoal, collect)), "{rules:?} {edge:?}");
                }
                continue;
            };
            assert_eq!(run.report.completion, Completion::Saturated, "{rules:?}");
            let answers: BTreeSet<_> = run.report.answers.iter().copied().collect();
            assert_eq!(answers.len(), run.report.answers.len());
            assert_eq!(answers, expected[0], "{rules:?} {mode:?}");
        }
    }
    // The generator exercises both verdicts.
    assert!((400..3600).contains(&cyclic), "{cyclic}");
}

#[test]
fn limits_and_cancellation_never_deliver_partial_sets() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut stopped_while_parked = 0;
    for _ in 0..300 {
        let rules = random_program(&mut rng);
        let expected = oracle(&rules, 0);
        for mode in MODES {
            let full = run(rules.clone(), mode);
            let stats = full.report.stats;
            let default = Limits::default();
            let mut sweeps = Vec::new();
            for limit in 0..=stats.steps {
                let max_steps = Some(limit);
                sweeps.push((
                    Limits {
                        max_steps,
                        ..default
                    },
                    None,
                ));
            }
            for limit in 0..=stats.max_pending_work {
                let max_pending_work = Some(limit);
                sweeps.push((
                    Limits {
                        max_pending_work,
                        ..default
                    },
                    None,
                ));
            }
            for limit in 0..=stats.tables_created {
                let max_tables = Some(limit);
                sweeps.push((
                    Limits {
                        max_tables,
                        ..default
                    },
                    None,
                ));
            }
            for limit in 1..=full.report.answers.len() {
                let max_root_answers = Some(limit);
                sweeps.push((
                    Limits {
                        max_root_answers,
                        ..default
                    },
                    None,
                ));
            }
            for polls in 0..=full.program.polls {
                sweeps.push((default, Some(polls)));
            }
            for (limits, cancel_after) in sweeps {
                let run = solve_program(&rules, mode, limits, cancel_after);
                assert_sound(&rules, &run, expected.as_deref());
                if run.report.completion == full.report.completion {
                    continue;
                }
                assert!(
                    run.report.resource_exhausted()
                        || matches!(
                            run.report.completion,
                            Completion::RootAnswerLimit { .. } | Completion::Adapter(Cancelled)
                        ),
                    "{rules:?} {limits:?} {cancel_after:?}: {:?}",
                    run.report.completion
                );
                let stats = run.report.stats;
                stopped_while_parked +=
                    usize::from(stats.collects_registered > stats.collects_resumed);
            }
        }
    }
    assert!(stopped_while_parked > 1000, "{stopped_while_parked}");
}

// The root collects a positive cycle, so the engine must scan at quiescence.
#[test]
fn limits_and_cancellation_during_a_scan() {
    let rules = [vec![Count(1)], vec![Stream(2), Fact(3)], vec![Stream(1)]];
    for mode in MODES {
        let full = run(rules.to_vec(), mode);
        assert_eq!(full.report.answers, [1]);
        assert_eq!(full.report.stats.scc_scans, 1);
        // Exactly one step limit and one cancellation point stop the solve
        // as the scan starts.
        let at_scan =
            |run: &Run| run.report.stats.scc_scans == 1 && run.report.stats.scc_visits == 0;
        let stops: Vec<_> = (0..full.report.stats.steps)
            .map(|limit| {
                let max_steps = Some(limit);
                with_limits(
                    &rules,
                    mode,
                    Limits {
                        max_steps,
                        ..Limits::default()
                    },
                )
            })
            .chain(
                (0..full.program.polls)
                    .map(|polls| solve_program(&rules, mode, Limits::default(), Some(polls))),
            )
            .filter(at_scan)
            .collect();
        assert_eq!(stops.len(), 2);
        assert!(matches!(
            stops[0].report.completion,
            Completion::StepLimit { .. }
        ));
        assert_eq!(stops[1].report.completion, Completion::Adapter(Cancelled));
        for stop in stops {
            assert_eq!(stop.report.stats.collects_registered, 1);
            assert_eq!(stop.report.stats.collects_resumed, 0);
            assert!(stop.program.reads.is_empty());
            assert!(stop.report.answers.is_empty());
        }
    }
}

#[test]
fn pending_limit_while_collectors_are_parked() {
    for mode in MODES {
        let limits = Limits {
            max_pending_work: Some(2),
            ..Limits::default()
        };
        let rules = [vec![Count(1), Count(1), Count(1)], vec![Stream(1)]];
        let Run {
            program, report, ..
        } = with_limits(&rules, mode, limits);
        assert_eq!(report.completion, Completion::PendingWorkLimit { limit: 2 });
        assert_eq!(report.stats.collects_registered, 3);
        assert_eq!(report.stats.collects_resumed, 0);
        assert!(program.reads.is_empty());
    }
}

#[test]
fn observer_reports_collect_registrations_and_resumptions() {
    for mode in MODES {
        // 0 collects 1, then streams 2 shifted by 1's size. 2 also collects 3
        // and rejects because 3 has an answer.
        let Run { report, trace, .. } = run(
            vec![
                vec![CollectThen(1, 2)],
                vec![Fact(4), Fact(5)],
                vec![Fact(1), Unless(3, None)],
                vec![Fact(0)],
            ],
            mode,
        );
        assert_eq!(report.answers, [3]);
        assert_eq!(trace.collect_attempts.len(), 2);
        let attempt = |subgoal| {
            trace
                .collect_attempts
                .iter()
                .find(|attempt| attempt.1 == subgoal)
                .unwrap()
        };
        let (first, _, ids) = attempt(1);
        let (second, _, _) = attempt(3);
        assert_eq!(trace.registered[first], (true, None));
        assert_eq!(trace.registered[second], (true, None));
        assert_eq!(trace.collect_rejections, [*second]);

        // The answer IDs passed with a set are those its table admitted.
        let admitted: Vec<_> = trace
            .answers
            .iter()
            .filter(|answer| answer.0 == 1)
            .map(|answer| answer.1)
            .collect();
        assert_eq!(*ids, admitted);

        // The only streaming consumer was registered by the first collector.
        let collector = ResumeProvenance {
            consumer: *first,
            answer: None,
        };
        let streams: Vec<_> = trace
            .registered
            .iter()
            .filter(|(_, (collect, _))| !collect)
            .collect();
        assert_eq!(streams.len(), 1);
        let (stream, registration) = streams[0];
        assert_eq!(*registration, (false, Some(collector)));

        // The root answer came from resuming that stream with 2's answer.
        let root_answer = trace.answers.iter().find(|answer| answer.0 == 0).unwrap();
        let produced_by = root_answer.3.expect("produced by a resumption");
        assert_eq!(produced_by.consumer, *stream);
        let source = trace.answers.iter().find(|answer| answer.0 == 2).unwrap();
        assert_eq!(produced_by.answer, Some(source.1));
    }
}

#[test]
fn collector_answers_name_the_collector() {
    for mode in MODES {
        let Run { trace, .. } = run(vec![vec![Count(1)], vec![]], mode);
        let (consumer, _, _) = trace.collect_attempts[0];
        let produced_by = Some(ResumeProvenance {
            consumer,
            answer: None,
        });
        assert_eq!(trace.answers, [(0, trace.answers[0].1, 0, produced_by)]);
    }
}

#[test]
fn answerless_graph_includes_collect_edges() {
    for mode in MODES {
        // 0 collects and then streams the empty 1, and its other branch is
        // rejected because 2 has an answer.
        let Run { report, .. } = run(
            vec![
                vec![CollectThen(1, 1), Unless(2, None)],
                vec![Stream(1)],
                vec![Fact(5)],
            ],
            mode,
        );
        assert!(report.proves_no_answer());
        let graph = report.answerless.as_dependency_graph().unwrap();
        assert_eq!(
            graph[0].waiting_on,
            [AnswerlessEdge {
                subgoal: 1,
                consumer_count: 1,
                collector_count: 1,
            }]
        );

        let Run { report, .. } = run(
            vec![vec![CollectThen(1, 2)], vec![Stream(1)], vec![Stream(1)]],
            mode,
        );
        assert!(report.proves_no_answer());
        let graph = report.answerless.as_dependency_graph().unwrap();
        let mut edges = graph[0].waiting_on.clone();
        edges.sort_by_key(|edge| edge.subgoal);
        assert_eq!(
            edges,
            [
                AnswerlessEdge {
                    subgoal: 1,
                    consumer_count: 0,
                    collector_count: 1,
                },
                AnswerlessEdge {
                    subgoal: 2,
                    consumer_count: 1,
                    collector_count: 0,
                },
            ]
        );
    }
}

/// An adapter that returns `Collect` without implementing `resume_collected`.
struct NoCollector;

impl ResolutionContext for NoCollector {
    type Goal = bool;
    type Key = bool;
    type Clause = ();
    type Answer = ();
    type AnswerKey = ();
    type Output = ();
    type State = ();
    type Rebase = ();
    type Error = Infallible;
    type StopReason = Infallible;

    fn canonicalize(&mut self, goal: bool) -> CanonicalizeResult<bool, (), Infallible, Infallible> {
        Ok(Canonical::new(goal, ()).into())
    }

    fn clauses(&mut self, key: &bool) -> ClausesResult<(), Infallible, Infallible> {
        Ok(CallbackOutcome::Continue(if *key {
            vec![()]
        } else {
            vec![]
        }))
    }

    fn apply_clause(&mut self, _: &bool, _: ()) -> Result<ContextTransition<Self>, Infallible> {
        Ok(Transition::Collect {
            goal: false,
            state: (),
        })
    }

    fn resume(
        &mut self,
        _: &bool,
        _: (),
        _: (),
        _: (),
    ) -> Result<ContextTransition<Self>, Infallible> {
        Ok(Transition::Reject)
    }

    fn rebase_answer(&mut self, _: &(), _: &()) -> Result<(), Infallible> {
        Ok(())
    }

    fn answer_key(&self, _: &bool, _: &()) {}
}

#[test]
#[should_panic(expected = "must implement `resume_collected`")]
fn default_resume_collected_panics() {
    let _ = solve(&mut NoCollector, true, Config::default());
}

// Each table streams from itself and collects the next, so only a scan can
// seal it, and each scan seals one table. The root needs no scan: once its
// collector has run, nothing waits. This is the quadratic worst case.
#[test]
fn self_streaming_collect_chain_scans_once_per_table() {
    let depth = 200;
    for mode in MODES {
        let mut rules: Vec<_> = (0..depth)
            .map(|table| vec![Stream(table), Count(table + 1)])
            .collect();
        rules.push(vec![Stream(depth)]);
        let Run { report, .. } = run(rules, mode);
        assert!(report.answers_complete());
        assert_eq!(report.answers, [1]);
        assert_eq!(report.stats.scc_scans, depth);
        assert!(report.stats.scc_visits > depth * depth);
    }
}

// 0 collects 1, 1 streams 2, and 2 answers at once while its other strand
// collects 0. A final answer makes that strand redundant; an ordinary answer
// leaves a collect cycle.
#[test]
fn final_answer_drops_a_redundant_strand_on_a_collect_cycle() {
    for second in [false, true] {
        let mut strands = vec![Final(5), Count(0)];
        if second {
            strands.reverse();
        }
        let rules = vec![vec![Count(1)], vec![Stream(2)], strands.clone()];
        for mode in MODES {
            let Run {
                program, report, ..
            } = run(rules.clone(), mode);
            assert_eq!(report.completion, Completion::Saturated);
            assert_eq!(report.answers, [1]);
            assert_eq!(program.reads, [(0, 1, vec![5])]);
        }

        let strands = strands
            .into_iter()
            .map(|rule| if let Final(n) = rule { Fact(n) } else { rule })
            .collect();
        strict_cycle(
            vec![vec![Count(1)], vec![Stream(2)], strands],
            &[(0, 1, true), (1, 2, false), (2, 0, true)],
        );
    }
}

// The root's collector parks on 1, which completes and then has a clause left.
// The root then streams 1, registering after completion.
#[test]
fn completed_table_resumes_collectors_and_replays_to_late_consumers() {
    for mode in MODES {
        let Run {
            program, report, ..
        } = run(
            vec![vec![CollectThen(1, 1)], vec![Fact(3), Final(4), Fact(6)]],
            mode,
        );
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(program.reads, [(0, 1, vec![3, 4])]);
        assert_eq!(sorted(report.answers), [5, 6]);
        assert_eq!(report.stats.resumptions, 2);
        assert_eq!(report.stats.clauses_tried, 3);
    }
}

#[test]
fn completed_table_discards_its_queued_work() {
    for mode in MODES {
        let Run { report, trace, .. } = run(
            vec![vec![Stream(1), Fact(7)], vec![Final(1), Fact(2)]],
            mode,
        );
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(sorted(report.answers), [1, 7]);
        assert_eq!(report.stats.clauses_tried, 3);
        let table_answers: Vec<_> = trace.answers.iter().filter(|a| a.0 == 1).collect();
        assert_eq!(table_answers.len(), 1);
    }
}

#[test]
fn duplicate_final_answer_completes_the_table() {
    for mode in MODES {
        let Run {
            program, report, ..
        } = run(vec![vec![Count(1)], vec![Fact(4), Final(4), Fact(6)]], mode);
        assert_eq!(report.answers, [1]);
        assert_eq!(program.reads, [(0, 1, vec![4])]);
        assert_eq!(report.stats.duplicate_answers, 1);
    }
}

// 1 collects 2 and then completes, so it no longer waits for 2. In Fair
// order the collection is queued when 1 completes and is discarded; the root
// streams from itself, so it stays open, and nothing is left to scan.
#[test]
fn discarded_collections_do_not_count_as_waiting() {
    for mode in MODES {
        let Run { report, .. } = run(
            vec![
                vec![Stream(0), Stream(1)],
                vec![Count(2), Final(1)],
                vec![Fact(1)],
            ],
            mode,
        );
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(report.answers, [1]);
        let stats = report.stats;
        assert_eq!(stats.scc_scans, 0);
        assert_eq!(stats.collects_registered, 1);
        assert_eq!(
            stats.collects_resumed + stats.collects_discarded,
            stats.collects_registered
        );
        assert_eq!(
            stats.collects_discarded,
            usize::from(mode == Scheduling::Fair)
        );
    }
}

#[test]
fn root_final_answer_ends_the_solve() {
    for mode in MODES {
        let Run { report, .. } = run(vec![vec![Final(1), Count(0), Fact(2)]], mode);
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(report.answers, [1]);
        assert_eq!(report.stats.clauses_tried, 1);

        // A completed root leaves no answers for the limit to cut off.
        let limits = Limits {
            max_root_answers: Some(1),
            ..Limits::default()
        };
        let Run { report, .. } = with_limits(&[vec![Final(1), Fact(2)]], mode, limits);
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(report.answers, [1]);
    }
}

// 2 collects itself, and only the completed 1 waits on it.
#[test]
fn strict_cycle_behind_a_completed_table_is_ignored() {
    for mode in MODES {
        let Run { report, .. } = run(
            vec![vec![Stream(1)], vec![Count(2), Final(5)], vec![Count(2)]],
            mode,
        );
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(report.answers, [5]);
    }
}

// Two strict self-cycles: `garbage` only behind the completed 1, `needed`
// streamed by the root. The witness is the one the root needs, whichever
// table is created first.
#[test]
fn collect_cycle_witness_lies_in_the_root_region() {
    for (garbage, needed) in [(2, 3), (3, 2)] {
        let mut rules = vec![vec![]; 4];
        rules[0] = vec![Stream(1), Stream(needed)];
        rules[1] = vec![Count(garbage), Final(5)];
        rules[garbage] = vec![Count(garbage)];
        rules[needed] = vec![Count(needed)];
        for mode in MODES {
            let Run { report, trace, .. } = run(rules.clone(), mode);
            assert_eq!(report.answers, [5]);
            assert_eq!(
                trace.witness(&report.completion),
                Some(vec![(needed, needed, true)]),
                "{garbage} {mode:?}"
            );
        }
    }
}

#[test]
fn final_answer_discards_a_deferred_answer_in_either_order() {
    for deferred_first in [false, true] {
        let mut strands = vec![Final(5), Deferred(2)];
        if deferred_first {
            strands.reverse();
        }
        for mode in MODES {
            let Run {
                program,
                report,
                trace,
            } = run(vec![vec![Count(1), Stream(1)], strands.clone()], mode);
            assert_eq!(report.completion, Completion::Saturated);
            assert_eq!(sorted(report.answers), [1, 5]);
            assert_eq!(program.reads, [(0, 1, vec![5])]);
            let table: Vec<_> = trace.answers.iter().filter(|a| a.0 == 1).collect();
            assert_eq!(table.len(), 1);
            assert_eq!(report.stats.deferred_answers, usize::from(deferred_first));
        }
    }
}

// 1 holds 2 and answers 1. Everything 1 enables through 2 and the root is
// admitted before 2.
#[test]
fn deferred_answer_follows_everything_an_ordinary_answer_enables() {
    for mode in MODES {
        let Run { report, trace, .. } = run(
            vec![
                vec![Stream(2)],
                vec![Deferred(2), Fact(1)],
                vec![Shift(1, 4)],
            ],
            mode,
        );
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(report.answers, [5, 6]);
        let admitted: Vec<_> = trace.answers.iter().map(|a| (a.0, a.2)).collect();
        assert_eq!(admitted, [(1, 1), (2, 5), (0, 5), (1, 2), (2, 6), (0, 6)]);
        // The deferred answer keeps its generator provenance.
        assert_eq!(trace.answers[3].3, None);
        assert_eq!(report.stats.deferred_answers, 1);
    }
}

#[test]
fn collector_waits_for_a_held_answer() {
    for mode in MODES {
        let Run {
            program, report, ..
        } = run(vec![vec![Count(1)], vec![Deferred(3), Fact(4)]], mode);
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(program.reads, [(0, 1, vec![3, 4])]);
        assert_eq!(report.answers, [2]);
    }
}

// Each admitted answer of 0 holds the next one, for MODULUS rounds.
#[test]
fn deferred_answers_from_consumers_take_further_rounds() {
    for mode in MODES {
        let Run { report, .. } = run(vec![vec![Deferred(0), DeferShift(0, 1)]], mode);
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(report.answers, (0..MODULUS).collect::<Vec<_>>());
        assert_eq!(report.stats.deferred_answers, MODULUS + 1);
        assert_eq!(report.stats.duplicate_answers, 1);

        let Run { report, .. } = run(vec![vec![DeferShift(1, 1)], vec![Deferred(3)]], mode);
        assert_eq!(report.completion, Completion::Saturated);
        assert_eq!(report.answers, [4]);
    }
}

#[test]
fn stopped_solve_never_admits_held_answers() {
    let rules = [vec![Deferred(3), Fact(4)]];
    for mode in MODES {
        let Run { report, .. } = with_limits(&rules, mode, Limits::default());
        assert_eq!(report.answers, [4, 3]);

        let max_steps = Some(1);
        let limits = Limits {
            max_steps,
            ..Limits::default()
        };
        let Run { report, .. } = with_limits(&rules, mode, limits);
        assert_eq!(report.completion, Completion::StepLimit { limit: 1 });
        assert!(report.answers.is_empty());
        assert_eq!(report.stats.deferred_answers, 1);

        // A held answer is outstanding work for the root answer cutoff.
        let limits = Limits {
            max_root_answers: Some(1),
            ..Limits::default()
        };
        let Run { report, .. } = with_limits(&rules, mode, limits);
        assert_eq!(report.completion, Completion::RootAnswerLimit { limit: 1 });
        assert_eq!(report.answers, [4]);
    }
}
