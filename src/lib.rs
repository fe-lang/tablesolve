#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

mod engine;

pub use engine::{
    AnswerId, AnswerlessEdge, AnswerlessMode, AnswerlessReport, AnswerlessTable, CallbackOutcome,
    Canonical, CanonicalizeOutcome, CanonicalizeResult, ClausesResult, Completion, Config,
    ConsumerId, ContextTransition, CycleEdge, Event, Limits, Observer, Report, ReportOptions,
    ResolutionContext, ResumeProvenance, Scheduling, SolveReport, SolveResult, Stats, TableId,
    Transition, solve, solve_with_observer, solve_with_observer_and_options, solve_with_options,
};
