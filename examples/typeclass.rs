//! A small type-class adapter with unification, canonicalization, and evidence.
//!
//! The cloneable `Substitution` below is intentionally small. A production
//! compiler can keep an `ena` table, a persistent unifier, or its existing
//! inference state in `ResolutionContext::State`; `tablesolve` does not require
//! a particular representation.

use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    convert::Infallible,
    fmt,
};

use tablesolve::{
    CallbackOutcome, Canonical, CanonicalizeOutcome, Config, ContextTransition, ResolutionContext,
    Transition, solve,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Variable {
    /// A variable in a canonical table key.
    Canonical(u32),
    /// A variable in a caller or freshly instantiated instance.
    Inference(u32),
}

impl fmt::Display for Variable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Canonical(index) => write!(formatter, "^{index}"),
            Self::Inference(index) => write!(formatter, "?{index}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Type {
    Var(Variable),
    Named(&'static str, Vec<Type>),
}

impl Type {
    fn named(name: &'static str) -> Self {
        Self::Named(name, Vec::new())
    }

    fn apply(name: &'static str, arguments: impl IntoIterator<Item = Type>) -> Self {
        Self::Named(name, arguments.into_iter().collect())
    }
}

impl fmt::Display for Type {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(Variable::Canonical(index)) => write!(formatter, "^{index}"),
            Self::Var(Variable::Inference(index)) => write!(formatter, "?{index}"),
            Self::Named(name, arguments) if arguments.is_empty() => formatter.write_str(name),
            Self::Named(name, arguments) => {
                write!(formatter, "{name}<")?;
                for (index, argument) in arguments.iter().enumerate() {
                    if index > 0 {
                        formatter.write_str(", ")?;
                    }
                    write!(formatter, "{argument}")?;
                }
                formatter.write_str(">")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Goal {
    class: &'static str,
    ty: Type,
}

impl Goal {
    fn new(class: &'static str, ty: Type) -> Self {
        Self { class, ty }
    }
}

#[derive(Debug, Clone)]
enum TemplateType {
    Param(u32),
    Named(&'static str, Vec<TemplateType>),
}

impl TemplateType {
    fn named(name: &'static str) -> Self {
        Self::Named(name, Vec::new())
    }

    fn apply(name: &'static str, arguments: impl IntoIterator<Item = TemplateType>) -> Self {
        Self::Named(name, arguments.into_iter().collect())
    }
}

#[derive(Debug, Clone)]
struct GoalTemplate {
    class: &'static str,
    ty: TemplateType,
}

impl GoalTemplate {
    fn new(class: &'static str, ty: TemplateType) -> Self {
        Self { class, ty }
    }
}

#[derive(Debug, Clone)]
struct Instance {
    name: &'static str,
    head: GoalTemplate,
    conditions: Vec<GoalTemplate>,
}

impl Instance {
    fn new(name: &'static str, head: GoalTemplate, conditions: Vec<GoalTemplate>) -> Self {
        Self {
            name,
            head,
            conditions,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct Substitution(HashMap<Variable, Type>);

impl Substitution {
    fn apply(&self, ty: &Type) -> Type {
        match ty {
            Type::Var(variable) => self
                .0
                .get(variable)
                .map_or_else(|| ty.clone(), |bound| self.apply(bound)),
            Type::Named(name, arguments) => Type::Named(
                name,
                arguments
                    .iter()
                    .map(|argument| self.apply(argument))
                    .collect(),
            ),
        }
    }

    fn unify(&mut self, left: &Type, right: &Type) -> bool {
        let left = self.apply(left);
        let right = self.apply(right);
        if left == right {
            return true;
        }

        match (left, right) {
            (Type::Var(variable), ty) | (ty, Type::Var(variable)) => {
                if self.occurs(variable, &ty) {
                    return false;
                }
                self.0.insert(variable, ty);
                true
            }
            (Type::Named(left_name, left_arguments), Type::Named(right_name, right_arguments)) => {
                left_name == right_name
                    && left_arguments.len() == right_arguments.len()
                    && left_arguments
                        .iter()
                        .zip(&right_arguments)
                        .all(|(left, right)| self.unify(left, right))
            }
        }
    }

    fn occurs(&self, variable: Variable, ty: &Type) -> bool {
        match self.apply(ty) {
            Type::Var(found) => found == variable,
            Type::Named(_, arguments) => arguments
                .iter()
                .any(|argument| self.occurs(variable, argument)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Evidence {
    instance: &'static str,
    conditions: Vec<Evidence>,
}

impl fmt::Display for Evidence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.instance)?;
        if !self.conditions.is_empty() {
            formatter.write_str("(")?;
            for (index, condition) in self.conditions.iter().enumerate() {
                if index > 0 {
                    formatter.write_str(", ")?;
                }
                write!(formatter, "{condition}")?;
            }
            formatter.write_str(")")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CanonicalAnswer {
    /// A substitution for variables occurring in the canonical table key.
    bindings: Vec<(u32, Type)>,
    evidence: Evidence,
}

#[derive(Debug, Clone)]
struct Branch {
    instance: &'static str,
    substitution: Substitution,
    remaining: VecDeque<Goal>,
    evidence: Vec<Evidence>,
}

#[derive(Debug, Clone)]
struct Rebase {
    /// Canonical variable index to the variable used by this caller.
    canonical_to_caller: Vec<Variable>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Solution {
    bindings: Vec<(Variable, Type)>,
    evidence: Evidence,
}

struct TypeClasses {
    instances: Vec<Instance>,
    next_inference: u32,
}

impl TypeClasses {
    fn new(instances: Vec<Instance>) -> Self {
        // Example callers use low IDs such as ?42. Production adapters should
        // use their compiler's real fresh-variable allocator.
        Self {
            instances,
            next_inference: 1_000,
        }
    }

    fn instantiate(&mut self, instance: &Instance) -> (Goal, VecDeque<Goal>) {
        let mut parameters = HashMap::new();
        let head = instantiate_goal(&instance.head, &mut parameters, &mut self.next_inference);
        let conditions = instance
            .conditions
            .iter()
            .map(|condition| instantiate_goal(condition, &mut parameters, &mut self.next_inference))
            .collect();
        (head, conditions)
    }

    fn answer(parent: &Goal, branch: Branch) -> CanonicalAnswer {
        let mut variables = BTreeSet::new();
        collect_canonical_variables(&parent.ty, &mut variables);
        let bindings = variables
            .into_iter()
            .map(|index| {
                let value = branch
                    .substitution
                    .apply(&Type::Var(Variable::Canonical(index)));
                (index, value)
            })
            .collect();
        CanonicalAnswer {
            bindings,
            evidence: Evidence {
                instance: branch.instance,
                conditions: branch.evidence,
            },
        }
    }

    fn actualize_bindings(answer: &CanonicalAnswer, rebase: &Rebase) -> Vec<(Variable, Type)> {
        answer
            .bindings
            .iter()
            .map(|(canonical, value)| {
                let caller = rebase.canonical_to_caller[*canonical as usize];
                (caller, actualize_type(value, rebase))
            })
            .collect()
    }
}

impl ResolutionContext for TypeClasses {
    type Goal = Goal;
    type Key = Goal;
    type Clause = Instance;
    type Answer = CanonicalAnswer;
    type AnswerKey = CanonicalAnswer;
    type Output = Solution;
    type State = Branch;
    type Rebase = Rebase;
    type Error = Infallible;
    type StopReason = Infallible;

    fn canonicalize(
        &mut self,
        goal: Self::Goal,
    ) -> Result<CanonicalizeOutcome<Self::Key, Self::Rebase, Self::StopReason>, Self::Error> {
        let mut renaming = HashMap::new();
        let mut canonical_to_caller = Vec::new();
        let ty = canonicalize_type(&goal.ty, &mut renaming, &mut canonical_to_caller);
        Ok(CanonicalizeOutcome::Continue(Canonical::new(
            Goal::new(goal.class, ty),
            Rebase {
                canonical_to_caller,
            },
        )))
    }

    fn clauses(
        &mut self,
        key: &Self::Key,
    ) -> Result<CallbackOutcome<Vec<Self::Clause>, Self::StopReason>, Self::Error> {
        Ok(CallbackOutcome::Continue(
            self.instances
                .iter()
                .filter(|instance| instance.head.class == key.class)
                .cloned()
                .collect(),
        ))
    }

    fn apply_clause(
        &mut self,
        key: &Self::Key,
        instance: Self::Clause,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        let (head, conditions) = self.instantiate(&instance);
        let mut substitution = Substitution::default();
        if head.class != key.class || !substitution.unify(&head.ty, &key.ty) {
            return Ok(Transition::Reject);
        }

        let mut branch = Branch {
            instance: instance.name,
            substitution,
            remaining: conditions,
            evidence: Vec::new(),
        };
        let Some(goal) = branch.remaining.pop_front() else {
            return Ok(Transition::Answer(Self::answer(key, branch)));
        };
        Ok(Transition::Suspend {
            goal: apply_goal(&branch.substitution, &goal),
            state: branch,
        })
    }

    fn resume(
        &mut self,
        parent: &Self::Key,
        mut branch: Self::State,
        answer: Self::Answer,
        rebase: Self::Rebase,
    ) -> Result<ContextTransition<Self>, Self::Error> {
        for (variable, value) in Self::actualize_bindings(&answer, &rebase) {
            if !branch.substitution.unify(&Type::Var(variable), &value) {
                return Ok(Transition::Reject);
            }
        }
        branch.evidence.push(answer.evidence);

        let Some(goal) = branch.remaining.pop_front() else {
            return Ok(Transition::Answer(Self::answer(parent, branch)));
        };
        Ok(Transition::Suspend {
            goal: apply_goal(&branch.substitution, &goal),
            state: branch,
        })
    }

    fn rebase_answer(
        &mut self,
        answer: &Self::Answer,
        rebase: &Self::Rebase,
    ) -> Result<Self::Output, Self::Error> {
        Ok(Solution {
            bindings: Self::actualize_bindings(answer, rebase),
            evidence: answer.evidence.clone(),
        })
    }

    fn answer_key(&self, _key: &Self::Key, answer: &Self::Answer) -> Self::AnswerKey {
        answer.clone()
    }
}

fn instantiate_goal(
    template: &GoalTemplate,
    parameters: &mut HashMap<u32, Variable>,
    next_inference: &mut u32,
) -> Goal {
    Goal::new(
        template.class,
        instantiate_type(&template.ty, parameters, next_inference),
    )
}

fn instantiate_type(
    template: &TemplateType,
    parameters: &mut HashMap<u32, Variable>,
    next_inference: &mut u32,
) -> Type {
    match template {
        TemplateType::Param(parameter) => {
            let variable = *parameters.entry(*parameter).or_insert_with(|| {
                let variable = Variable::Inference(*next_inference);
                *next_inference += 1;
                variable
            });
            Type::Var(variable)
        }
        TemplateType::Named(name, arguments) => Type::Named(
            name,
            arguments
                .iter()
                .map(|argument| instantiate_type(argument, parameters, next_inference))
                .collect(),
        ),
    }
}

fn canonicalize_type(
    ty: &Type,
    renaming: &mut HashMap<Variable, u32>,
    canonical_to_caller: &mut Vec<Variable>,
) -> Type {
    match ty {
        Type::Var(variable) => {
            let canonical = if let Some(canonical) = renaming.get(variable) {
                *canonical
            } else {
                let canonical = renaming.len() as u32;
                renaming.insert(*variable, canonical);
                canonical_to_caller.push(*variable);
                canonical
            };
            Type::Var(Variable::Canonical(canonical))
        }
        Type::Named(name, arguments) => Type::Named(
            name,
            arguments
                .iter()
                .map(|argument| canonicalize_type(argument, renaming, canonical_to_caller))
                .collect(),
        ),
    }
}

fn actualize_type(ty: &Type, rebase: &Rebase) -> Type {
    match ty {
        Type::Var(Variable::Canonical(index)) => {
            Type::Var(rebase.canonical_to_caller[*index as usize])
        }
        Type::Var(variable @ Variable::Inference(_)) => Type::Var(*variable),
        Type::Named(name, arguments) => Type::Named(
            name,
            arguments
                .iter()
                .map(|argument| actualize_type(argument, rebase))
                .collect(),
        ),
    }
}

fn apply_goal(substitution: &Substitution, goal: &Goal) -> Goal {
    Goal::new(goal.class, substitution.apply(&goal.ty))
}

fn collect_canonical_variables(ty: &Type, variables: &mut BTreeSet<u32>) {
    match ty {
        Type::Var(Variable::Canonical(index)) => {
            variables.insert(*index);
        }
        Type::Var(Variable::Inference(_)) => {}
        Type::Named(_, arguments) => {
            for argument in arguments {
                collect_canonical_variables(argument, variables);
            }
        }
    }
}

fn main() {
    let parameter = TemplateType::Param(0);
    let mut classes = TypeClasses::new(vec![
        Instance::new(
            "show_bool",
            GoalTemplate::new("Show", TemplateType::named("Bool")),
            Vec::new(),
        ),
        Instance::new(
            "show_string",
            GoalTemplate::new("Show", TemplateType::named("String")),
            Vec::new(),
        ),
        Instance::new(
            "pretty_vec",
            GoalTemplate::new("Pretty", TemplateType::apply("Vec", [parameter.clone()])),
            vec![GoalTemplate::new("Show", parameter.clone())],
        ),
        Instance::new(
            "pretty_option",
            GoalTemplate::new("Pretty", TemplateType::apply("Option", [parameter.clone()])),
            vec![GoalTemplate::new("Show", parameter)],
        ),
    ]);

    let report = solve(
        &mut classes,
        Goal::new("Pretty", Type::Var(Variable::Inference(42))),
        Config::default(),
    )
    .unwrap();

    assert!(report.is_saturated());
    assert_eq!(report.stats.tables_created, 2);

    let mut solutions = report.answers;
    solutions.sort();
    for solution in &solutions {
        let (variable, ty) = &solution.bindings[0];
        println!("{variable} = {ty} via {}", solution.evidence);
    }

    let mut resolved_types = solutions
        .iter()
        .map(|solution| {
            assert_eq!(solution.bindings[0].0, Variable::Inference(42));
            solution.bindings[0].1.clone()
        })
        .collect::<Vec<_>>();
    resolved_types.sort();
    assert_eq!(
        resolved_types,
        vec![
            Type::apply("Option", [Type::named("Bool")]),
            Type::apply("Option", [Type::named("String")]),
            Type::apply("Vec", [Type::named("Bool")]),
            Type::apply("Vec", [Type::named("String")]),
        ]
    );
}
