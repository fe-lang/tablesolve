# `tablesolve`

Reusable proof-forest mechanics for **tabled type-class resolution**.

The crate implements the generator/consumer/tabling algorithm from Selsam,
Ullrich, and de Moura, ["Tabled Typeclass
Resolution"](https://arxiv.org/abs/2001.04301). It deliberately does not impose
a type representation, unifier, instance database, evidence term, coherence
policy, or diagnostics framework.

## Examples

Run the two standalone adapters with:

```sh
cargo run --example horn
cargo run --example typeclass
```

[`horn`](examples/horn.rs) is a minimal ground Horn-clause adapter. It shows
shared subgoals, a seeded cycle, a seedless cycle, duplicate suppression, and
the saturated answerless graph.

[`typeclass`](examples/typeclass.rs) is closer to a compiler integration. It
implements a small cloneable unifier and demonstrates generic instances,
canonical variables, caller rebasing, shared polymorphic subgoals, and evidence
construction. The example is dependency-free, but a production adapter may
store an `ena` table, a persistent unifier, or an existing compiler inference
state in its opaque `State` type.

Always inspect `Report::completion` before classifying the answers. An empty
answer set proves failure only when the run is saturated; a resource or adapter
stop is incomplete.

## Abstraction boundary

`ResolutionContext` is the language adapter. It supplies these hooks:

1. canonicalize a caller-local goal into a hashable table key;
2. enumerate applicable clauses in language-defined order;
3. match a clause and either reject, answer, suspend, or request an incomplete
   stop;
4. resume suspended state with a tabled subgoal answer;
5. map root answers back to caller coordinates; and
6. derive a hashable answer identity for duplicate elimination; and
7. cooperatively poll language-specific bounds or cancellation.

The library owns the reusable nonlinear part: one generator per canonical
subgoal, suspended consumers, replay of old answers to late consumers,
propagation of new answers, duplicate suppression, scheduling, resource bounds,
statistics, and the answerless dependency graph.

This boundary is intentionally above unification. Both `fe` and `solcore-rs`
use persistent but different inference environments and canonicalization rules;
forcing those into one universal term model would couple the library to one
language and erase useful invariants.

## Diagnostics

The engine does not format user-facing errors. `Report` instead exposes:

- an explicit completion reason (saturated, requested answer cutoff, step,
  table, or pending-work limit, or an adapter-defined stop);
- stable counters;
- root answers; and
- an answerless subgoal dependency graph (`answerless`). This is a proven
  failure graph only for a saturated run with no root answer; otherwise it is a
  partial snapshot.

For richer explanations, `solve_with_observer` emits zero-copy structural
events containing the adapter's own keys, clauses, states, and answers. An
adapter can therefore retain source spans and instance origins without the core
depending on either compiler's diagnostics types.

## Scheduling and termination

`Scheduling::DepthFirst` follows the paper's two-stack control policy.
`Scheduling::Fair` provides the single FIFO worklist used by some compiler
implementations. They reach the same saturated set only for a positive,
monotone, finite adapter satisfying the documented correctness contract; answer
order differs, and a root-answer cutoff makes the returned subset scheduler-
dependent. Tabling terminates under the paper's bounded term-size assumption
plus finite continuation/answer-key conditions. The default configuration also
applies generous step, table, and pending-work limits as guards against growing
programs and fan-out. Use `Config::unbounded()` only when the surrounding
language enforces equivalent bounds.

See [the design and migration notes](docs/design.md) for concrete mappings from
the existing `fe` and `solcore-rs` implementations.
