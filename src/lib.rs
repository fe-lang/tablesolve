#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

mod engine;

pub use engine::{
    AnswerlessTable, Canonical, Completion, Config, ContextTransition, Event, Limits, Observer,
    Report, ResolutionContext, Scheduling, SolveReport, SolveResult, Stats, Transition, solve,
    solve_with_observer,
};
