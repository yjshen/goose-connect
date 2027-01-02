//! Bind one SELECT at a time. The binder's output remains the input scope
//! until every grouped expression and private aggregate has been resolved.
use super::*;
use super::higher_order::Checks;

#[derive(Default, PartialEq)]
enum Clause {
    #[default]
    Select,
    Having,
    Order,
}

#[derive(Default)]
pub(super) struct Grouping {
    pub(super) keys: Vec<(E, Attr)>,
    key_aliases: Vec<(String, Attr)>,
    /// Spark `InsertMapSortExpression`: maps each raw GROUP BY key expression whose type
    /// contains `MAP` to its pre-projected `Func::MapSort` reference, applied to all
    /// aggregate arguments and FILTER predicates.
    map_sort_replacements: Vec<(Expr, Expr)>,
    calls: Vec<(Id, AggCall)>,
    tuple: Option<TupleCount>,
    distinct_extrema: Vec<Id>,
    pub(super) output: Vec<Attr>,
    clause: Clause,
    plan_id: Option<i64>,
    key_inputs: std::collections::HashSet<Id>,
    from_group_by_all: bool,
    /// The first aggregate with a nondeterministic argument. CheckAnalysis reports it
    /// (`assertValidAggregation`) after every expression error of the aggregate's operator.
    nondeterministic: Option<String>,
}

// Tuple arguments exist only while binding this SELECT. Each filter can
// select a different subset of rows within the same tuple.
struct TupleCount {
    args: Vec<Expr>,
    counts: Vec<(Id, Option<Expr>)>,
}

impl Grouping {
    /// The output of the aggregate, in the clauses Spark plans as operators above it.
    pub(super) fn above(&self) -> Option<&[Attr]> {
        (self.clause != Clause::Select).then_some(&self.output)
    }

    // ORDER BY resolves output names even inside a larger key expression.
    // Duplicate aliases do not mask an unambiguous grouping key.
    fn order_alias(&self, e: &E) -> Option<&Attr> {
        let E::Column { name, plan_id } = e else { return None };
        if self.clause != Clause::Order || plan_id.is_some() && *plan_id != self.plan_id {
            return None;
        }
        let mut matches = self.output.iter().filter(|a| matches_column(a, name));
        let first = matches.next()?;
        matches.all(|a| a.id == first.id).then_some(first)
    }
}

fn function(name: &str) -> Option<AggFunc> {
    Some(match name.to_ascii_lowercase().as_str() {
        "count" => AggFunc::Count,
        "min" => AggFunc::Min,
        "max" => AggFunc::Max,
        "sum" => AggFunc::Sum,
        "avg" | "mean" => AggFunc::Avg,
        "try_sum" => AggFunc::TrySum,
        "try_avg" => AggFunc::TryAvg,
        "first" | "first_value" | "any_value" => AggFunc::First { ignore_nulls: false },
        "last" | "last_value" => AggFunc::Last { ignore_nulls: false },
        _ => return None,
    })
}

// An aggregate name applied to a lambda function is an invalid lambda call instead.
fn is_call(e: &E) -> bool {
    matches!(e, E::Function { name, args, .. }
        if function(name).is_some() && !args.iter().any(|a| matches!(a, E::Lambda { .. })))
}

fn first(e: &E) -> Option<&E> {
    match e {
        E::Function { .. } if is_call(e) => Some(e),
        E::Function { args, filter, .. } => args.iter().chain(filter.as_deref()).find_map(first),
        E::Alias { expr, .. } | E::MultiAlias { expr, .. } | E::Cast { expr, .. } => first(expr),
        E::Window { function, spec, .. } => {
            let inner = match function.as_ref() {
                E::Function { args, filter, .. } => {
                    args.iter().chain(filter.as_deref()).find_map(first)
                }
                _ => None,
            };
            inner
                .or_else(|| spec.partition.iter().find_map(first))
                .or_else(|| spec.order.iter().find_map(|o| first(&o.expr)))
        }
        // Do not descend across subquery boundaries.
        E::InSubquery { expr, .. } | E::NamedArg { value: expr, .. } => first(expr),
        _ => None,
    }
}

fn contains_window(e: &E) -> bool {
    match e {
        E::Window { .. } => true,
        E::Function { args, filter, .. } => args.iter().chain(filter.as_deref()).any(contains_window),
        E::Alias { expr, .. } | E::MultiAlias { expr, .. } | E::Cast { expr, .. } => contains_window(expr),
        _ => false,
    }
}

// Spark `GROUP BY ALL` excludes SELECT items containing ANY aggregate function —
// including aggregate window functions such as `sum(x) OVER (...)`, `count(*) OVER ()`,
// or `sum(sum(v)) OVER ()`. Non-aggregate windows like `row_number() OVER (...)` are NOT
// excluded and fail `CheckAnalysis` with `UNSUPPORTED_EXPR_FOR_OPERATOR`.
fn contains_agg_for_group_by_all(e: &E) -> bool {
    match e {
        E::Function { name, args, filter, .. } => {
            function(name).is_some()
                || args.iter().chain(filter.as_deref()).any(contains_agg_for_group_by_all)
        }
        E::Window { function: wf, spec, .. } => {
            contains_agg_for_group_by_all(wf)
                || spec.partition.iter().any(contains_agg_for_group_by_all)
                || spec.order.iter().any(|o| contains_agg_for_group_by_all(&o.expr))
        }
        E::Alias { expr, .. }
        | E::MultiAlias { expr, .. }
        | E::Cast { expr, .. }
        | E::InSubquery { expr, .. }
        | E::NamedArg { value: expr, .. } => contains_agg_for_group_by_all(expr),
        _ => false,
    }
}

// Spark `ResolveReferencesInAggregate.containsAttribute` (lines 179-187):
// checks whether an expression references any input column outside of aggregate functions
// (including aggregate window functions like `sum(x) OVER ()`, into which it does NOT recurse).
fn contains_column_outside_agg(e: &E) -> bool {
    match e {
        E::Column { .. } => true,
        E::Function { name, .. } if function(name).is_some() => false,
        E::Function { args, filter, .. } => {
            args.iter().chain(filter.as_deref()).any(contains_column_outside_agg)
        }
        E::Window { function: wf, spec, .. } => {
            contains_column_outside_agg(wf)
                || spec.partition.iter().any(contains_column_outside_agg)
                || spec.order.iter().any(|o| contains_column_outside_agg(&o.expr))
        }
        E::Alias { expr, .. }
        | E::MultiAlias { expr, .. }
        | E::Cast { expr, .. }
        | E::InSubquery { expr, .. }
        | E::NamedArg { value: expr, .. } => contains_column_outside_agg(expr),
        _ => false,
    }
}

pub(super) fn is_aggregate(name: &str) -> bool {
    function(name).is_some()
}

pub(super) fn contains(e: &E) -> bool {
    first(e).is_some()
}

pub(super) fn key_type(t: &T) -> bool {
    types::is_integral(t)
        || types::is_fractional(t)
        || matches!(
            t,
            T::Boolean
                | T::String
                // Native Utf8 equality, order and hashing are exactly UTF8_BINARY.
                | T::CollatedString(crate::ir::Collation::Utf8Binary)
                | T::Date
                | T::Timestamp
                | T::YearMonthInterval(..)
                | T::DayTimeInterval(..)
                | T::Time(..)
        )
        || matches!(t, T::Decimal(p @ 1..=38, s) if *s >= 0 && *s <= *p as i8)
}

pub(super) fn orderable_key_type(t: &T) -> bool {
    key_type(t) || (types::is_complex(t) && types::is_orderable_type(t))
}

pub(super) fn groupable_key_type(t: &T) -> bool {
    key_type(t) || (types::is_complex(t) && types::is_groupable_type(t))
}

impl AggFunc {
    pub(super) fn signature(self, arg: Option<&Expr>) -> Option<(T, bool)> {
        match (self, arg) {
            (Self::CountStar, None) | (Self::Count, Some(_)) => Some((T::Long, false)),
            (Self::Min | Self::Max, Some(x)) if orderable_key_type(&x.ty) => Some((x.ty.clone(), true)),
            (Self::First { .. }, Some(x)) => Some((x.ty.clone(), true)),
            // O(1) fixed-width `spark.last@1`; variable-width / complex `LAST` would require
            // unbounded O(n) buffering and fails closed as unsupported.
            (Self::Last { .. }, Some(x))
                if !matches!(
                    x.ty,
                    T::String | T::Binary | T::Array(..) | T::Struct(_) | T::Map(..)
                ) =>
            {
                Some((x.ty.clone(), true))
            }
            (Self::Sum | Self::TrySum, Some(x)) if types::is_integral(&x.ty) => Some((T::Long, true)),
            (Self::Avg | Self::TryAvg, Some(x)) if types::is_integral(&x.ty) => Some((T::Double, true)),
            (Self::Sum | Self::Avg | Self::TrySum | Self::TryAvg, Some(x)) if types::is_fractional(&x.ty) => {
                Some((T::Double, true))
            }
            (Self::Sum | Self::Avg | Self::TrySum | Self::TryAvg, Some(Expr { ty: T::Null, .. })) => {
                Some((T::Double, true))
            }
            (Self::Sum | Self::TrySum, Some(Expr { ty: T::Decimal(p, s), .. }))
                if (1..=38).contains(p) && *s >= 0 && *s <= *p as i8 =>
            {
                Some((T::Decimal((p + 10).min(38), *s), true))
            }
            (Self::Avg | Self::TryAvg, Some(Expr { ty: T::Decimal(p, s), .. }))
                if (1..=38).contains(p) && *s >= 0 && *s <= *p as i8 =>
            {
                Some((T::Decimal((p + 4).min(38), (*s + 4).min(38)), true))
            }
            (Self::Sum | Self::TrySum, Some(x))
                if matches!(x.ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) =>
            {
                Some((x.ty.clone(), true))
            }
            (Self::Avg | Self::TryAvg, Some(Expr { ty: T::YearMonthInterval(..), .. })) => Some((
                T::YearMonthInterval(
                    crate::ir::YearMonthField::Year,
                    crate::ir::YearMonthField::Month,
                ),
                true,
            )),
            (Self::Avg | Self::TryAvg, Some(Expr { ty: T::DayTimeInterval(..), .. })) => Some((
                T::DayTimeInterval(
                    crate::ir::DayTimeField::Day,
                    crate::ir::DayTimeField::Second,
                ),
                true,
            )),
            _ => None,
        }
    }
}

impl AggCall {
    fn new(
        func: AggFunc,
        arg: Option<Expr>,
        distinct: bool,
        filter: Option<Expr>,
        ansi: bool,
    ) -> Result<Self> {
        // Only counting is proven for a complex value that holds TIME or an ANSI interval.
        if let Some(x) = &arg
            && types::is_complex(&x.ty)
            && types::contains_temporal_foundation(&x.ty)
            && !matches!(func, AggFunc::Count)
        {
            return Err(unsupported("type", "interval/time inside complex types in aggregate"));
        }
        // The 16-byte carrier of a calendar interval is proven in no aggregate.
        if arg.as_ref().is_some_and(|x| types::contains_calendar_interval(&x.ty)) {
            return Err(unsupported("type", "INTERVAL in an aggregate"));
        }
        // Only counting is audited over the nanosecond timestamp carrier.
        if let Some(x) = &arg
            && types::contains_timestamp_nanos(&x.ty)
            && !matches!(func, AggFunc::Count)
        {
            return Err(unsupported("type", "nanosecond timestamp aggregate argument"));
        }
        let (ty, nullable) = func
            .signature(arg.as_ref())
            .ok_or_else(|| unsupported("aggregate-call", format!("unsupported {func:?} input")))?;
        let distinct = distinct && !matches!(func, AggFunc::Min | AggFunc::Max);
        Ok(Self { func, arg, distinct, filter, ty, nullable, ansi })
    }

    fn result(&self, id: Id) -> Expr {
        Expr { kind: Kind::Ref(id), ty: self.ty.clone(), nullable: self.nullable }
    }
}

fn simple_name(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

fn unalias(e: &E) -> &E {
    if let E::Alias { expr, .. } = e { expr } else { e }
}

// Replace every subexpression matching a pre-projected GROUP BY `MapSort` key with
// its sorted slot reference (matching Spark `InsertMapSortExpression.scala:89-108`).
fn replace_map_sort_expr(e: Expr, repls: &[(Expr, Expr)]) -> Result<Expr> {
    if repls.is_empty() {
        return Ok(e);
    }
    if let Some((_, target)) = repls.iter().find(|(raw, _)| raw == &e) {
        return Ok(target.clone());
    }
    match e.kind {
        Kind::Call(b, args) => {
            let mut changed = false;
            let mut out = Vec::with_capacity(args.len());
            for a in args {
                let r = replace_map_sort_expr(a.clone(), repls)?;
                if r != a {
                    changed = true;
                }
                out.push(r);
            }
            if changed {
                b.rebind(out)
            } else {
                Ok(Expr { kind: Kind::Call(b, out), ..e })
            }
        }
        Kind::With(id, value, body) => {
            let v = replace_map_sort_expr(*value, repls)?;
            let b = replace_map_sort_expr(*body, repls)?;
            Ok(Expr { kind: Kind::With(id, Box::new(v), Box::new(b)), ..e })
        }
        Kind::Guard(id, test, body) => {
            let b = replace_map_sort_expr(*body, repls)?;
            Ok(Expr { kind: Kind::Guard(id, test, Box::new(b)), ..e })
        }
        Kind::InSubquery { expr, subquery, negated, outer_refs, body_fallible } => {
            let expr = replace_map_sort_expr(*expr, repls)?;
            Ok(Expr {
                kind: Kind::InSubquery {
                    expr: Box::new(expr),
                    subquery,
                    negated,
                    outer_refs,
                    body_fallible,
                },
                ..e
            })
        }
        _ => Ok(e),
    }
}

// A separate COUNT DISTINCT must be determined by the deduplication keys.
// A direct floating key is valid for COUNT DISTINCT. Do not substitute its
// normalized zero into a scalar expression that could observe the sign.
// Likewise, never reconstruct a nested expression (e.g. `map_keys(m)`) from
// a normalized MAP tuple DISTINCT key (`idx >= n_group_keys`).
fn from_keys(x: &Expr, keys: &Items, n_group_keys: usize, nested: bool) -> Result<Expr> {
    if let Some((idx, (id, _))) = keys.iter().enumerate().find(|(_, (_, key))| key == x)
        && !(nested
            && (types::is_fractional(&x.ty)
                || (idx >= n_group_keys && types::contains_map(&x.ty))))
    {
        return Ok(Expr { kind: Kind::Ref(*id), ..x.clone() });
    }
    match &x.kind {
        Kind::Lit(_) => Ok(x.clone()),
        Kind::Call(b, args) => b.rebind(
            args.iter()
                .map(|a| from_keys(a, keys, n_group_keys, true))
                .collect::<Result<_>>()?,
        ),
        _ => Err(unsupported("distinct-call", "aggregate input is not determined by tuple keys")),
    }
}

fn present(args: &[Expr], ctx: &Ctx) -> Result<Expr> {
    if let [x] = args {
        return Func::IsNotNull.bind(vec![x.clone()], ctx);
    }
    let (l, r) = args.split_at(args.len() / 2);
    Func::And.bind(vec![present(l, ctx)?, present(r, ctx)?], ctx)
}

fn check_deterministic(g: &mut Grouping) -> Result<()> {
    match g.nondeterministic.take() {
        Some(label) => Err(analysis("AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION", [format!("\"{label}\"")])),
        None => Ok(()),
    }
}

/// An error the analyzer's `FunctionResolution` raises (arity, named arguments, aggregate
/// FILTER, a builder's foldability check), before CheckAnalysis. An unknown function name is
/// refused at that point too: Spark may fail to resolve it (`UNRESOLVED_ROUTINE`), so no held
/// error hides it.
pub(super) fn resolution_error(e: &Status) -> bool {
    [
        "[WRONG_NUM_ARGS",
        "[NAMED_PARAMETERS_NOT_SUPPORTED]",
        "[UNEXPECTED_POSITIONAL_ARGUMENT]",
        "[DUPLICATE_ROUTINE_PARAMETER_ASSIGNMENT.",
        "[REQUIRED_PARAMETER_NOT_FOUND]",
        "[UNRECOGNIZED_PARAMETER_NAME]",
        "[INVALID_AGGREGATE_FILTER.",
        "[NON_FOLDABLE_ARGUMENT]",
        "UNIMPLEMENTED [U-function-name]",
        // An arity Connect cannot report as Spark's `WRONG_NUM_ARGS` (`abs(1, 2)`).
        "UNIMPLEMENTED [U-argument-count]",
    ]
    .iter()
    .any(|p| e.message().starts_with(p))
}

/// An error a constant argument raises while Spark evaluates it to resolve its call
/// (`RandStr.checkInputDataTypes` casts its length): after `FunctionResolution`, but before
/// every CheckAnalysis error.
fn eval_error(e: &Status) -> bool {
    ["[CAST_INVALID_INPUT]", "[CAST_OVERFLOW]", "[DIVIDE_BY_ZERO]", "[ARITHMETIC_OVERFLOW]"]
        .iter()
        .any(|p| e.message().starts_with(p))
}

/// An error `ResolveLambdaVariables` or `ResolveHigherOrderFunctions` raises: after
/// `FunctionResolution` has resolved every call of the operator, but before any constant
/// argument is evaluated (`randstr('bad')`).
fn lambda_error(e: &Status) -> bool {
    e.metadata().contains_key(LAMBDA_STAGE)
        || [
            "[INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH]",
            "[INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES]",
            "[INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION]",
        ]
        .iter()
        .any(|p| e.message().starts_with(p))
}

const LAMBDA_STAGE: &str = "goose-lambda-stage";

/// Marks a lambda parameter's field error (`x -> x.g`), which `ResolveLambdaVariables` raises:
/// its message is the same as a later phase's (`named_struct('a', 1).b`, `x -> x['g']`).
pub(super) fn lambda_stage(mut e: Status) -> Status {
    e.metadata_mut().insert(LAMBDA_STAGE, tonic::metadata::MetadataValue::from_static("1"));
    e
}

/// Spark's phase of an analysis error: `FunctionResolution` or a Connect refusal (4), lambda
/// resolution (3), a resolution-time evaluation (2), a missing struct field (1), CheckAnalysis
/// (0). A missing field wins over every CheckAnalysis error, in any item order.
fn rank(e: &Status) -> u8 {
    if resolution_error(e) || e.message().starts_with("UNIMPLEMENTED [U-") {
        4
    } else if lambda_error(e) {
        3
    } else if eval_error(e) {
        2
    } else {
        u8::from(e.message().starts_with("[FIELD_NOT_FOUND]"))
    }
}

/// The error Spark reports of two, `first` being the earlier one: a later phase's loses.
pub(super) fn pick(first: Status, second: Status) -> Status {
    if rank(&second) > rank(&first) { second } else { first }
}

/// Records `e` in a deferral slot unless the slot's error comes first.
pub(super) fn hold(slot: &mut Option<Status>, e: Status) {
    *slot = Some(match slot.take() {
        Some(h) => pick(h, e),
        None => e,
    });
}

/// The error of a SELECT item after an earlier item's held error (`hold_check_error`): only an
/// error of an earlier phase comes before the held one. A later item's refusal does not: Spark
/// reports the earlier item's error unless the refused item fails in `FunctionResolution`.
pub(super) fn after_held(held: Option<Status>, e: Status) -> Status {
    match held {
        Some(h) if !resolution_error(&e) && e.message().starts_with("UNIMPLEMENTED [U-") => h,
        Some(h) => pick(h, e),
        None => e,
    }
}

/// `FunctionResolution`'s aggregate FILTER checks, for window aggregates too: a
/// nondeterministic filter first, then a non-BOOLEAN one, both plain `AnalysisException`s.
pub(super) fn check_filter(x: &Expr, text: &str) -> Result<()> {
    if x.produces_draw() {
        return Err(plain_analysis("INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC", [format!("\"{text}\"")]));
    }
    if x.ty != T::Boolean {
        return Err(plain_analysis("INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", [format!("\"{text}\"")]));
    }
    Ok(())
}

impl Binder<'_> {
    /// Binds with `rand` / `randn` seed errors deferred (`random::bind`), returning the first
    /// one. Spark raises those in CheckAnalysis, after `FunctionResolution` has checked an
    /// aggregate's FILTER.
    pub(super) fn defer_random<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> (Result<R>, Option<Status>) {
        let outer = self.random_errors.replace(None);
        let result = f(self);
        let deferred = std::mem::replace(&mut self.random_errors, outer).flatten();
        (result, deferred)
    }

    /// Runs `f` with `rand` / `randn` seed errors deferred. The first one is handed to an
    /// enclosing scope, together with the result of `f`, so a later item's resolution error
    /// still wins there; without one it is returned. An error of `f` itself comes first only
    /// if `FunctionResolution` or lambda resolution raises it (`rank`), or if it is a Connect
    /// refusal, which no Spark error of an unproved query may hide; CheckAnalysis would report the
    /// earlier seed error before any other.
    pub(super) fn deferring<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        match self.defer_random(f) {
            (Err(e), _) if rank(&e) >= 3 => Err(e),
            (result, Some(d)) if let Some(slot) = &mut self.random_errors => {
                hold(slot, d);
                result
            }
            (Err(e), Some(d)) => Err(pick(d, e)),
            (_, Some(d)) => Err(d),
            (result, None) => result,
        }
    }

    /// Binds `items` in order, the order in which CheckAnalysis checks them: a seed error is
    /// deferred as by `deferring` only while no earlier item has failed, and otherwise comes
    /// after that item's error (`lag(randstr(-1), rand(id))`).
    pub(super) fn bind_in_order<I, R>(
        &mut self,
        items: impl IntoIterator<Item = I>,
        mut f: impl FnMut(&mut Self, I) -> Result<R>,
    ) -> Result<Vec<R>> {
        self.deferring(|this| {
            let mut error = None;
            let mut out = Vec::new();
            for item in items {
                let (result, seed) = this.defer_random(|t| f(t, item));
                if let Some(s) = seed {
                    match (&error, &mut this.random_errors) {
                        (None, Some(slot)) => hold(slot, s),
                        _ => hold(&mut error, s),
                    }
                }
                match result {
                    Ok(v) => out.push(v),
                    Err(e) => hold(&mut error, e),
                }
            }
            error.map_or(Ok(out), Err)
        })
    }

    /// Holds a SELECT item's `checkInputDataTypes` error (`randstr(-1)`), lambda error or
    /// resolution-time evaluation error (`randstr('bad')`) in the enclosing `deferring` scope, as
    /// a seed error is: Spark raises the first in CheckAnalysis, and the others after
    /// `FunctionResolution` has resolved every item (`rand(1, 2)` in a later item wins). So is an
    /// unresolved column, which CheckAnalysis reports in item order (`missing, rand(1, 2)` gives
    /// `WRONG_NUM_ARGS`, `randstr(-1), missing` the range error), and a missing struct field
    /// (`missing, named_struct('a', 1).b, rand(1, 2)`). Returns whether it is held.
    /// `stop` keeps the higher-order checks as they were at the first unresolved column
    /// (`stop_at_unresolved`).
    pub(super) fn hold_check_error(&mut self, e: &Status, stop: &mut Option<Checks>) -> bool {
        let m = e.message();
        let column = m.starts_with("[UNRESOLVED_COLUMN.");
        let held = column || rank(e) == 1 || m.starts_with("[DATATYPE_MISMATCH.") || eval_error(e) || lambda_error(e);
        match &mut self.random_errors {
            Some(slot) if held => {
                hold(slot, e.clone());
                if column && stop.is_none() {
                    *stop = Some(self.hof.clone());
                }
                true
            }
            _ => false,
        }
    }

    /// Binding goes on past an unresolved column only for a later item's error of an earlier
    /// phase. A SELECT list that fails with `e`, of no earlier phase, fails as if binding had
    /// stopped at the column: the higher-order checks are restored to `stop`, so a call reached
    /// since cannot make the order unproven (`nosuch, (SELECT transform(1, x -> x))` gives
    /// `UNRESOLVED_COLUMN`).
    pub(super) fn stop_at_unresolved(&mut self, stop: Option<Checks>, e: &Status) {
        if let Some(checks) = stop
            && rank(e) == 0
        {
            self.hof = checks;
        }
    }

    /// Whether an enclosing `deferring` scope holds a seed error, so the query fails anyway.
    fn seed_error_pending(&self) -> bool {
        self.random_errors.as_ref().is_some_and(Option::is_some)
    }

    fn push_aggregate(
        &mut self,
        keys: Items,
        calls: Vec<(Id, AggCall)>,
        output: Vec<Attr>,
        stage: AggregateStage,
    ) {
        self.aggregates.push(AggregateStage { bound_keys: keys.len(), ..stage });
        self.ops.push(Op::Aggregate { keys, calls });
        self.output = output;
        self.order_input.clear();
        self.hidden.clear();
        self.using_hidden.clear();
    }

    // The inner grouping keeps even the constant and null keys. In particular
    // an empty input never generates a synthetic tuple. MAX(p) means that at
    // least one duplicate passed p, including when other copies had NULL p.
    fn expand_tuple(
        &mut self,
        keys: &mut Items,
        calls: &mut Vec<(Id, AggCall)>,
        tuple: TupleCount,
    ) -> Result<()> {
        let mut inner = vec![];
        let mut partials = vec![];
        for (_, x) in keys {
            let id = self.budget.id()?;
            let slot = Expr { kind: Kind::Ref(id), ty: x.ty.clone(), nullable: x.nullable };
            inner.push((id, std::mem::replace(x, slot)));
        }
        let n_group_keys = inner.len();
        let mut refs = vec![];
        for x in tuple.args {
            let id = self.budget.id()?;
            refs.push(Expr { kind: Kind::Ref(id), ty: x.ty.clone(), nullable: x.nullable });
            inner.push((id, x));
        }
        let mut partial = |call: AggCall| -> Result<Expr> {
            let id = self.budget.id()?;
            let result = call.result(id);
            partials.push((id, call));
            Ok(result)
        };
        for (_, c) in calls.iter_mut() {
            match c.func {
                AggFunc::Count if c.distinct => {
                    c.arg = Some(from_keys(c.arg.as_ref().unwrap(), &inner, n_group_keys, false)?);
                    if let Some(pred) = c.filter.take() {
                        c.filter =
                            Some(partial(AggCall::new(AggFunc::Max, Some(pred), false, None, false)?)?);
                    }
                }
                AggFunc::Min | AggFunc::Max => {
                    // Reduce the raw input within each tuple, then combine
                    // those extrema. Only the partial result crosses stages.
                    c.arg = Some(partial(c.clone())?);
                    c.filter = None;
                }
                _ => {
                    return Err(unsupported(
                        "distinct-call",
                        "duplicate-sensitive aggregate alongside tuple",
                    ));
                }
            }
        }
        for (id, pred) in tuple.counts {
            let mut test = present(&refs, &self.rules.ctx)?;
            if let Some(pred) = pred {
                let hit = partial(AggCall::new(AggFunc::Max, Some(pred), false, None, false)?)?;
                test = Func::And.bind(vec![test, hit], &self.rules.ctx)?;
            }
            calls.push((id, AggCall::new(AggFunc::CountStar, None, false, Some(test), false)?));
        }
        self.push_aggregate(
            inner,
            partials,
            vec![],
            AggregateStage { tuple_keys: refs.len(), ..Default::default() },
        );
        Ok(())
    }

    pub(super) fn distinct(&mut self) -> Result<()> {
        if self.output.is_empty() {
            return Err(unsupported("empty-project", "zero-column DISTINCT"));
        }
        let mut keys = vec![];
        let mut output = self.output.clone();
        for a in &mut output {
            if types::contains_map(&a.ty) {
                return Err(analysis(
                    "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE",
                    [format!("`{}`", a.name), format!("\"{}\"", types::spark_sql_type(&a.ty))],
                ));
            }
            if types::contains_calendar_interval(&a.ty) {
                return Err(unsupported("type", "INTERVAL in GROUP BY or DISTINCT"));
            }
            super::collation::check_key(&a.ty, "DISTINCT")?;
            if !orderable_key_type(&a.ty) {
                return Err(unsupported("aggregate-call", "DISTINCT key type"));
            }
            let x = a.reference();
            a.id = self.budget.id()?;
            keys.push((a.id, x));
        }
        let using_hidden = std::mem::take(&mut self.using_hidden);
        self.push_aggregate(keys, vec![], output, AggregateStage::default());
        self.hidden.extend(using_hidden);
        Ok(())
    }

    // Compare the entire key before considering aliases or its subexpressions.
    // Column identity is resolved, literal identity is bit-exact. Commute
    // only simple integral/boolean operands, never reassociate subtrees.
    fn same_key(&self, a: &E, b: &E, g: &Grouping) -> Result<bool> {
        self.same_key_in(a, b, g, &mut vec![])
    }

    // `scopes` pairs the parameter lists of the lambdas enclosing `a` and `b` (innermost
    // last): two lambdas are the same key whatever their parameters are called.
    fn same_key_in<'a>(
        &self,
        a: &'a E,
        b: &'a E,
        g: &Grouping,
        scopes: &mut Vec<(&'a [String], &'a [String])>,
    ) -> Result<bool> {
        // The innermost parameter a name refers to, as (scope, position), if any.
        let param = |name: &[String], left: bool, scopes: &[(&[String], &[String])]| {
            let first = name.first()?;
            scopes.iter().enumerate().rev().find_map(|(depth, (l, r))| {
                let params = if left { l } else { r };
                Some((depth, params.iter().position(|p| p.eq_ignore_ascii_case(first))?))
            })
        };
        Ok(match (a, b) {
            (E::Lambda { params, body, .. }, E::Lambda { params: p, body: other, .. }) if params.len() == p.len() => {
                scopes.push((params, p));
                let same = self.same_key_in(body, other, g, scopes);
                scopes.pop();
                same?
            }
            (E::LambdaVar(name), E::LambdaVar(n)) => match (param(name, true, scopes), param(n, false, scopes)) {
                (Some(l), Some(r)) => {
                    // A field of a map parameter is a string key, so letter case counts.
                    l == r && name[1..] == n[1..]
                }
                // Outside every parameter list both are columns of the enclosing scope.
                (None, None) => {
                    let column = |name: &[String]| E::Column { name: name.to_vec(), plan_id: None };
                    self.same_key(&column(name), &column(n), g)?
                }
                _ => false,
            },
            (E::Column { name, plan_id }, E::Column { name: n, plan_id: p }) => {
                if g.order_alias(a).is_some() || self.having_output(a, g) {
                    return Ok(false);
                }
                let Some(input) = self.column(name, *plan_id)? else { return Ok(false) };
                self.column(n, *p)?.is_some_and(|key| key.id == input.id)
            }
            (
                E::Function { name, args, distinct: false, filter: None },
                E::Function { name: n, args: other, distinct: false, filter: None },
            ) if name.eq_ignore_ascii_case(n) && args.len() == other.len() => {
                if let [l, r] = args.as_slice()
                    && matches!(name.to_ascii_lowercase().as_str(), "+" | "*" | "=" | "==" | "and" | "or")
                    && self.commutable_atom(l, g)?
                    && self.commutable_atom(r, g)?
                    && self.same_key_in(l, &other[1], g, scopes)?
                    && self.same_key_in(r, &other[0], g, scopes)?
                {
                    return Ok(true);
                }
                for (x, y) in args.iter().zip(other) {
                    if !self.same_key_in(x, y, g, scopes)? {
                        return Ok(false);
                    }
                }
                true
            }
            (E::Cast { expr, to, mode, .. }, E::Cast { expr: x, to: t, mode: m, .. }) => {
                to == t && mode == m && self.same_key_in(expr, x, g, scopes)?
            }
            (E::Literal(l), E::Literal(r)) => l == r,
            _ => false,
        })
    }

    // resolveColWithAgg leaves a HAVING name that is ambiguous in the
    // aggregate input unresolved; it then binds to the aggregate output.
    fn having_output(&self, e: &E, g: &Grouping) -> bool {
        let E::Column { name, plan_id: None } = e else { return false };
        if g.clause != Clause::Having {
            return false;
        }
        let ambiguous = |attrs: &[Attr]| {
            let mut inputs = attrs.iter().filter(|a| matches_column(a, name));
            inputs.next().is_some_and(|f| inputs.any(|a| a.id != f.id))
        };
        ambiguous(&self.output)
            || (name.len() > 1
                && !self.output.iter().any(|a| matches_column(a, name))
                && ambiguous(&self.using_hidden))
    }

    fn commutable_atom(&self, e: &E, g: &Grouping) -> Result<bool> {
        Ok(match e {
            // A reference to this aggregate's output cannot match an input key.
            E::Column { name, plan_id } if g.order_alias(e).is_none() && !self.having_output(e, g) => {
                self.column(name, *plan_id)?.is_some_and(|a| types::is_integral(&a.ty) || a.ty == T::Boolean)
            }
            E::Literal(l) => facts::integer(l).is_some() || matches!(l, L::Boolean(_)),
            _ => false,
        })
    }

    fn aggregate_slot(&mut self, e: &E, g: &mut Grouping) -> Result<(String, Expr)> {
        let E::Function { name, args, distinct, filter } = e else { unreachable!() };
        let name = name.to_ascii_lowercase();
        let mut func = function(&name).expect("ordinary aggregate");
        let is_first_last = matches!(func, AggFunc::First { .. } | AggFunc::Last { .. });
        let tuple = *distinct && func == AggFunc::Count && args.len() > 1;
        if is_first_last {
            if args.is_empty() || args.len() > 2 {
                return Err(unsupported("aggregate-call", "expected one or two first/last arguments"));
            }
            if args.len() == 2 {
                match &args[1] {
                    E::Literal(L::Boolean(b)) => {
                        func = match func {
                            AggFunc::First { .. } => AggFunc::First { ignore_nulls: *b },
                            AggFunc::Last { .. } => AggFunc::Last { ignore_nulls: *b },
                            other => other,
                        };
                    }
                    _ => {
                        return Err(plain_analysis("_LEGACY_ERROR_TEMP_1210", [name.clone()]));
                    }
                }
            }
        } else if !tuple && args.len() != 1 {
            return Err(unsupported("aggregate-call", "expected one aggregate argument"));
        }
        let value_args = if is_first_last { &args[..1] } else { args.as_slice() };
        if value_args.iter().any(contains) {
            return Err(analysis("NESTED_AGGREGATE_FUNCTION", []));
        }
        let (func, labels, mut inputs, filter) = self.deferring(|this| {
            let mut labels = vec![];
            let mut inputs = vec![];
            if func == AggFunc::Count && matches!(value_args, [E::Star { target: None, plan_id: None }]) {
                if *distinct {
                    return Err(unsupported("distinct-call", "COUNT(DISTINCT *)"));
                }
                func = AggFunc::CountStar;
                labels.push("1".into());
            } else {
                for arg in value_args {
                    let (label, mut x) = match this.bind_expr(arg, None) {
                        Ok(v) => v,
                        // The aggregate stays unresolved, so `FunctionResolution` skips its FILTER
                        // checks, but it has resolved the functions inside the FILTER first.
                        Err(e) => {
                            if rank(&e) < 4
                                && let Some(pred) = filter
                                && !contains(pred)
                                && !contains_window(pred)
                                && let (Err(f), _) = this.defer_random(|t| t.expr(pred))
                            {
                                return Err(pick(e, f));
                            }
                            return Err(e);
                        }
                    };
                    labels.push(label);
                    // Use the scalar Spark parser, including its ANSI and hex-float
                    // handling. Implicit casts never enter the display name.
                    if matches!(func, AggFunc::Sum | AggFunc::Avg | AggFunc::TrySum | AggFunc::TryAvg)
                        && x.ty == T::String
                    {
                        x = types::implicit_cast(x, &T::Double, &this.rules.ctx)?;
                    }
                    if is_first_last && x.fallible() {
                        return Err(unsupported("first-last", "fallible first/last input"));
                    }
                    if matches!(func, AggFunc::Min | AggFunc::Max) && types::contains_map(&x.ty) {
                        return Err(analysis(
                            "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
                            [
                                format!("\"{name}({})\"", labels.last().cloned().unwrap_or_default()),
                                format!("`{name}`"),
                                format!("\"{}\"", types::spark_sql_type(&x.ty)),
                            ],
                        ));
                    }
                    if types::contains_calendar_interval(&x.ty) {
                        return Err(unsupported("type", "INTERVAL in an aggregate"));
                    }
                    if *distinct && !groupable_key_type(&x.ty) && x.ty != T::Null {
                        return Err(unsupported("distinct-call", "unsupported DISTINCT key type"));
                    }
                    if !g.map_sort_replacements.is_empty() {
                        x = replace_map_sort_expr(x, &g.map_sort_replacements)?;
                    }
                    inputs.push(x);
                }
            }
            let filter = match filter {
                Some(pred) if contains(pred) || contains_window(pred) => {
                    return Err(unsupported("agg-filter", "aggregate or window in FILTER"));
                }
                Some(pred) => {
                    let (text, x) = this.expr(pred)?;
                    check_filter(&x, &text)?;
                    Some((text, x))
                }
                None => None,
            };
            Ok((func, labels, inputs, filter))
        })?;
        let prefix = if *distinct { "DISTINCT " } else { "" };
        let mut label = format!("{name}({prefix}{})", labels.join(", "));
        let filter = if let Some((text, mut x)) = filter {
            if !g.map_sort_replacements.is_empty() {
                x = replace_map_sort_expr(x, &g.map_sort_replacements)?;
            }
            label.push_str(&format!(" FILTER (WHERE {text})"));
            Some(x)
        } else {
            None
        };
        // A deferred seed error leaves an unseeded stand-in draw, which is no error of its own.
        if !self.seed_error_pending() && inputs.iter().any(Expr::produces_draw) {
            g.nondeterministic.get_or_insert_with(|| label.clone());
        }
        if tuple {
            let tuple = match &mut g.tuple {
                None => g.tuple.insert(TupleCount { args: inputs, counts: vec![] }),
                Some(t) if t.args == inputs => t,
                Some(_) => return Err(unsupported("distinct-call", "multiple DISTINCT tuples")),
            };
            let id = if let Some((id, _)) = tuple.counts.iter().find(|(_, p)| *p == filter) {
                *id
            } else {
                let id = self.budget.id()?;
                tuple.counts.push((id, filter));
                id
            };
            return Ok((label, Expr { kind: Kind::Ref(id), ty: T::Long, nullable: false }));
        }
        let call = AggCall::new(
            func,
            inputs.pop(),
            *distinct,
            filter,
            self.rules.ctx.mode == crate::analyze::Mode::Ansi,
        )?;
        let (id, result) = if let Some((id, _)) = g.calls.iter().find(|(_, c)| *c == call) {
            (*id, call.result(*id))
        } else {
            let id = self.budget.id()?;
            let result = call.result(id);
            g.calls.push((id, call));
            (id, result)
        };
        if *distinct && matches!(func, AggFunc::Min | AggFunc::Max) {
            g.distinct_extrema.push(id);
        }
        Ok((label, result))
    }

    // Catalyst distinguishes a display label from Expression.sql (qualified
    // attributes and implicit casts). Refuse unverified diagnostic shapes.
    fn diagnostic_call(&mut self, e: &E) -> Result<(String, String)> {
        let unknown = || unsupported("aggregate-call", "unproved aggregate diagnostic");
        let E::Function { name, args, distinct: false, filter: None } = e else { return Err(unknown()) };
        if function(name).is_none() {
            return Err(unknown());
        }
        let mut g = Grouping::default();
        let (label, _) = self.aggregate_slot(e, &mut g)?;
        check_deterministic(&mut g)?;
        let sql = match &args[0] {
            E::Column { name: parts, plan_id } => {
                let column = self.column(parts, *plan_id)?.ok_or_else(unknown)?;
                let qualifier = column.qualifier.as_deref();
                if !simple_name(&column.name) || qualifier.is_some_and(|q| !simple_name(q)) {
                    return Err(unknown());
                }
                let prefix = qualifier.map(|q| format!("{q}.")).unwrap_or_default();
                format!("{}({prefix}{})", name.to_ascii_lowercase(), column.name)
            }
            E::Star { .. } | E::Literal(L::Int(_)) => label.clone(),
            _ => return Err(unknown()),
        };
        Ok((label, sql))
    }

    fn invalid_expression(&mut self, e: &E, calls: &mut Vec<(String, String)>) -> Result<String> {
        match e {
            E::Function { name, .. } if function(name).is_some() => {
                let call = self.diagnostic_call(e)?;
                let label = call.0.clone();
                calls.push(call);
                Ok(label)
            }
            E::Literal(l) if facts::integer(l).is_some() => Ok(types::literal(l)?.name),
            E::Function { name, args, distinct: false, filter: None }
                if args.len() == 2
                    && matches!(
                        name.to_ascii_lowercase().as_str(),
                        "+" | "-" | "*" | "=" | "==" | ">" | ">=" | "<" | "<=" | "and" | "or"
                    ) =>
            {
                let l = self.invalid_expression(&args[0], calls)?;
                let r = self.invalid_expression(&args[1], calls)?;
                let op = if name == "==" { "=" } else { name };
                Ok(format!("({l} {} {r})", op.to_ascii_uppercase()))
            }
            _ => Err(unsupported("aggregate-call", "unproved operator diagnostic")),
        }
    }

    pub(super) fn invalid_aggregate(&mut self, operator: &str, e: &E) -> Result<Status> {
        let mut calls = vec![];
        let label = self.invalid_expression(e, &mut calls)?;
        if operator == "Filter" {
            if !matches!(e, E::Function { name, .. } if matches!(name.to_ascii_lowercase().as_str(),
                "=" | "==" | ">" | ">=" | "<" | "<=" | "and" | "or"))
            {
                return Err(unsupported("aggregate-call", "unproved WHERE predicate type"));
            }
            let list = calls.into_iter().map(|(_, sql)| sql).collect::<Vec<_>>().join(", ");
            return Ok(analysis("INVALID_WHERE_CONDITION", [format!("\"{label}\""), list]));
        }
        let list = calls.into_iter().map(|(label, _)| format!("\"{label}\"")).collect::<Vec<_>>().join(", ");
        Ok(analysis("UNSUPPORTED_EXPR_FOR_OPERATOR", [operator.into(), list]))
    }

    pub(super) fn group_slot(&mut self, e: &E, g: &mut Grouping) -> Result<Option<(String, Expr)>> {
        if is_call(e) {
            return self.aggregate_slot(e, g).map(Some);
        }
        if let Some(a) = g.order_alias(e) {
            return Ok(Some((a.name.clone(), a.reference())));
        }
        if let E::Column { name, .. } = e
            && self.having_output(e, g)
        {
            let a = lookup(&g.output, name)?.ok_or_else(|| self.unresolved(name, &g.output, !g.output.is_empty()))?;
            return Ok(Some((a.name.clone(), a.reference())));
        }
        for (key, a) in &g.keys {
            if self.same_key(e, key, g)? {
                // The key was bound in place of this expression.
                self.hof.reach(e);
                // A commuted projection keeps its own Catalyst label.
                let label = if e == key { a.name.clone() } else { self.expr(e)?.0 };
                return Ok(Some((label, a.reference())));
            }
        }
        if g.clause == Clause::Select
            && let E::Column { name, plan_id: None } = e
            && let [col] = name.as_slice()
            && self.lateral.iter().any(|l| l.eq_ignore_ascii_case(col))
            && let Some((_, a)) = g.key_aliases.iter().find(|(k, _)| k.eq_ignore_ascii_case(col))
        {
            return Ok(Some((col.clone(), a.reference())));
        }
        if let E::Column { name, plan_id } = e {
            let input = self.column(name, *plan_id)?;
            if input.is_some_and(|a| g.key_inputs.contains(&a.id)) {
                // An enclosing expression may be semantically equal to a
                // key. Do not diagnose it or rebind a child to a HAVING alias.
                return Err(unsupported("aggregate-call", "unproved grouping expression"));
            }
            if g.clause != Clause::Select
                && plan_id.is_none()
                && let Some(a) = lookup(&g.output, name)?
            {
                return Ok(Some((a.name.clone(), a.reference())));
            }
            if let Some(col) = input {
                if g.clause != Clause::Select {
                    return Err(unsupported("aggregate-call", "ungrouped column outside SELECT"));
                }
                if g.from_group_by_all && g.keys.is_empty() {
                    return Err(plain_analysis("UNRESOLVED_ALL_IN_GROUP_BY", []));
                }
                if g.keys.is_empty() {
                    return Err(analysis("MISSING_GROUP_BY", []));
                }
                let n = &col.name;
                return Err(analysis(
                    "MISSING_AGGREGATION",
                    [format!("\"{n}\""), format!("\"any_value({n})\"")],
                ));
            }
        }
        Ok(None)
    }

    fn group_key<'a>(&mut self, key: &'a E, select: &'a [E], retained: &'a [E]) -> Result<&'a E> {
        let mut e = unalias(key);
        if let E::Literal(L::Int(n)) = e {
            // Connect retains the grouping columns ahead of the measures.
            if select.iter().any(|x| matches!(x, E::Star { .. })) {
                return Err(unsupported("aggregate-call", "ordinal requires star expansion"));
            }
            let item = retained.iter().chain(select).nth((i64::from(*n) - 1) as usize).ok_or_else(|| {
                plain_analysis(
                    "GROUP_BY_POS_OUT_OF_RANGE",
                    [n.to_string(), (retained.len() + select.len()).to_string()],
                )
            })?;
            if contains(item) {
                let (label, sql) = self.diagnostic_call(unalias(item))?;
                let alias = if let E::Alias { name, .. } = item { name } else { &label };
                let alias = if simple_name(alias) {
                    alias.clone()
                } else {
                    format!("`{}`", alias.replace('`', "``"))
                };
                return Err(plain_analysis(
                    "GROUP_BY_POS_AGGREGATE",
                    [n.to_string(), format!("{sql} AS {alias}")],
                ));
            }
            e = unalias(item);
        } else if let E::Column { name, plan_id: None } = e
            && name.len() == 1
            && self.column(name, None)?.is_none()
        {
            let mut found = false;
            for item in select {
                let matches = match item {
                    E::Alias { name: alias, .. } => alias.eq_ignore_ascii_case(&name[0]),
                    E::Literal(_) => self.expr(item)?.0.eq_ignore_ascii_case(&name[0]),
                    _ => false,
                };
                if matches {
                    if found {
                        return Err(unsupported("aggregate-call", "duplicate GROUP BY alias"));
                    }
                    e = unalias(item);
                    found = true;
                }
            }
        }
        if contains(e) {
            let (_, sql) = self.diagnostic_call(e)?;
            return Err(analysis("GROUP_BY_AGGREGATE", [sql]));
        }
        Ok(e)
    }

    pub(super) fn aggregate(
        &mut self,
        mut group: Vec<E>,
        mut select: Vec<E>,
        keep: bool,
        having: Option<E>,
        mut group_by_all: bool,
        sort: Option<(Vec<ir::SortOrder>, bool)>,
        plan_id: Option<i64>,
    ) -> Result<()> {
        let mut expanded_group_by_all = false;
        // Per key of an expanded GROUP BY ALL: no other SELECT item comes before it.
        let mut key_first = vec![];
        if select.iter().any(expr_contains_generator) {
            return Err(scalar::FuncKind::Generator.reject("generator"));
        }
        if group_by_all {
            let all_name = vec!["all".to_string()];
            let has_select_alias_all = select.iter().any(|item| match item {
                E::Alias { name, .. } => name.eq_ignore_ascii_case("all"),
                _ => false,
            });
            // Spark ResolveReferencesInAggregate.scala:74-83:
            // Resolve `all` as an input column OR a SELECT alias BEFORE expanding GROUP BY ALL.
            if self.column(&all_name, None)?.is_some() || has_select_alias_all {
                group = vec![E::Column { name: all_name, plan_id: None }];
                group_by_all = false;
            } else {
                expanded_group_by_all = true;
                let mut expanded_keys = Vec::new();
                // A key is ahead of the SELECT list only with no other item before it.
                let mut leading = true;
                let mut expanded_select = Vec::with_capacity(select.len());
                for item in select {
                    match item {
                        E::Star { target: None, plan_id: None } => {
                            for col in &self.output {
                                let col_expr = E::Column {
                                    name: vec![col.name.clone()],
                                    plan_id: None,
                                };
                                expanded_keys.push(col_expr.clone());
                                key_first.push(leading);
                                expanded_select.push(col_expr);
                            }
                        }
                        E::Star { .. } => {
                            return Err(unsupported("group-all", "GROUP BY ALL with qualified star"));
                        }
                        other => {
                            let inner = unalias(&other);
                            if !contains_agg_for_group_by_all(inner) {
                                if contains_window(inner) {
                                    return Err(analysis(
                                        "UNSUPPORTED_EXPR_FOR_OPERATOR",
                                        ["Aggregate".into(), "window expression".into()],
                                    ));
                                }
                                let key = inner.clone();
                                self.hof.copied(inner, &key);
                                expanded_keys.push(key);
                                key_first.push(leading);
                            } else {
                                leading = false;
                            }
                            expanded_select.push(other);
                        }
                    }
                }
                select = expanded_select;
                group = expanded_keys;
            }
        }
        let unresolved_all_in_group_by = expanded_group_by_all
            && group.is_empty()
            && select.iter().any(contains_column_outside_agg);
        let mut g = Grouping {
            plan_id,
            from_group_by_all: unresolved_all_in_group_by,
            ..Default::default()
        };
        let mut keys = vec![];
        let mut pre_map_sorts: Vec<(Id, Expr)> = vec![];
        let mut items = vec![];
        // Nested references to SELECT aliases in a key require a separate
        // lateral-alias pass. Direct aliases are handled by group_key.
        self.lateral.extend(select.iter().filter_map(|e| match e {
            E::Alias { name, .. } => Some(name.clone()),
            _ => None,
        }));
        // Spark checks the SELECT list first; see `higher_order::Checks`.
        let prev_keys = std::mem::replace(&mut self.hof.keys, true);
        for (i, original) in group.iter().enumerate() {
            let key = if group_by_all {
                original
            } else {
                self.group_key(original, &select, if keep { &group } else { &[] })
                    .map_err(|e| self.hof.key_error(e, false))?
            };
            // The keys of GROUP BY ALL are SELECT items, bound in their order.
            let first = if group_by_all { key_first[i] } else { select.first().map(unalias) == Some(key) };
            let (mut name, x) = self.expr(key).map_err(|e| self.hof.key_error(e, first))?;
            if keep && let E::Alias { name: alias, .. } = original {
                check_names([alias])?;
                name = alias.clone();
            }
            if types::contains_calendar_interval(&x.ty) {
                return Err(unsupported("type", "INTERVAL in GROUP BY or DISTINCT"));
            }
            super::collation::check_key(&x.ty, "GROUP BY")?;
            if !groupable_key_type(&x.ty) || x.produces_draw() {
                return Err(unsupported("aggregate-call", "unsupported grouping key"));
            }
            let mut a = self.attr(name, x.ty.clone(), x.nullable)?;
            if let E::Column { name, plan_id } = key {
                a.qualifier = self.column(name, *plan_id)?.and_then(|c| c.qualifier.clone());
            }
            x.refs(&mut g.key_inputs);
            // Spark `InsertMapSortExpression.scala:89-108`: pre-project `MapSort` on any
            // GROUP BY key containing `MAP` and propagate its alias into all aggregate
            // arguments and FILTER predicates.
            let key_expr = if types::contains_map(&x.ty) {
                if let Some((_, existing)) =
                    g.map_sort_replacements.iter().find(|(raw, _)| raw == &x)
                {
                    existing.clone()
                } else {
                    let raw = x.clone();
                    let sorted = Func::MapSort.bind(vec![x], &self.rules.ctx)?;
                    let sorted_id = self.budget.id()?;
                    let sorted_ref = Expr {
                        kind: Kind::Ref(sorted_id),
                        ty: sorted.ty.clone(),
                        nullable: sorted.nullable,
                    };
                    pre_map_sorts.push((sorted_id, sorted));
                    g.map_sort_replacements.push((raw, sorted_ref.clone()));
                    sorted_ref
                }
            } else {
                x
            };
            keys.push((a.id, key_expr));
            if keep && matches!(unalias(original), E::Literal(L::Int(_))) {
                // An ordinal changes the GROUP BY key, never the retained SELECT literal.
                let (label, literal) = self.expr(original)?;
                let output = self.attr(label, literal.ty.clone(), literal.nullable)?;
                items.push((output.id, literal));
                g.output.push(output);
            } else if keep {
                g.output.push(a.clone());
            }
            if !group_by_all
                && let E::Column { name: alias_parts, plan_id: None } = unalias(original)
                && let [alias_name] = alias_parts.as_slice()
                && unalias(original) != key
            {
                g.key_aliases.push((alias_name.clone(), a.clone()));
            }
            g.keys.push((key.clone(), a));
        }
        self.hof.keys = prev_keys;
        self.lateral.clear();
        let prev_allow_window = self.allow_window;
        let prev_pending_windows = std::mem::take(&mut self.pending_windows);
        self.allow_window = select.iter().any(window::contains);
        let (mut held, mut stop) = (None, None);
        for e in &select {
            let res = self.scoped_expr(e, Some(&mut g));
            let (label, x) = match res {
                Ok(v) => v,
                Err(err) if self.hold_check_error(&err, &mut stop) => {
                    hold(&mut held, err);
                    continue;
                }
                Err(err) => {
                    self.allow_window = prev_allow_window;
                    self.pending_windows = prev_pending_windows;
                    let err = after_held(held, err);
                    self.stop_at_unresolved(stop, &err);
                    return Err(err);
                }
            };
            let name = project_name(e, label);
            if matches!(e, E::Alias { .. }) {
                check_names([&name])?;
                self.lateral.push(name.clone());
            }
            let a = if let Some(id) = x.id()
                && !matches!(e, E::Alias { .. })
            {
                let qualifier =
                    g.keys.iter().find(|(_, a)| a.id == id).and_then(|(_, a)| a.qualifier.clone());
                Attr { id, name, ty: x.ty, nullable: x.nullable, qualifier }
            } else {
                let a = self.attr(name, x.ty.clone(), x.nullable)?;
                items.push((a.id, x));
                a
            };
            g.output.push(a);
        }
        self.allow_window = prev_allow_window;
        if let Some(err) = held {
            self.pending_windows = prev_pending_windows;
            self.stop_at_unresolved(stop, &err);
            return Err(err);
        }
        let extracted_windows = std::mem::replace(&mut self.pending_windows, prev_pending_windows);
        check_deterministic(&mut g)?;
        if g.output.is_empty() {
            return Err(unsupported("empty-project", "empty aggregate output"));
        }
        self.lateral.clear();
        // Spark `Analyzer.scala:3758-3763`: HAVING executes BEFORE Window, so HAVING
        // cannot contain window functions or reference window-dependent SELECT aliases.
        if let Some(h) = &having
            && window::contains(h)
        {
            return Err(analysis("WINDOW_FUNCTION_NOT_ALLOWED_IN_CLAUSE", ["HAVING".into()]));
        }
        let win_ids: std::collections::HashSet<Id> =
            extracted_windows.iter().map(|w| w.id).collect();
        let mut window_item_ids: std::collections::HashSet<Id> = std::collections::HashSet::new();
        if !win_ids.is_empty() {
            for (id, x) in &items {
                let mut refs = std::collections::HashSet::new();
                x.refs(&mut refs);
                if refs.iter().any(|r| win_ids.contains(r)) {
                    window_item_ids.insert(*id);
                }
            }
        }
        let full_output = std::mem::take(&mut g.output);
        g.output = full_output
            .iter()
            .filter(|a| !win_ids.contains(&a.id) && !window_item_ids.contains(&a.id))
            .cloned()
            .collect();
        // Spark checks HAVING and ORDER BY as operators above the aggregate.
        self.hof.begin(&having);
        g.clause = Clause::Having;
        let predicate = having.as_ref().map(|e| self.scoped_expr(e, Some(&mut g))).transpose()?;
        g.output = full_output;
        self.hof.begin(sort.iter().flat_map(|(order, _)| order).map(|k| &k.expr));
        g.clause = Clause::Order;
        let mut order = vec![];
        let mut post_window_sort: Option<(Vec<ir::SortOrder>, bool)> = None;
        if let Some((sort_order, sql_ordinals)) = sort {
            if !extracted_windows.is_empty() {
                if sort_order.iter().any(|k| contains(&k.expr)) {
                    return Err(unsupported(
                        "window-call",
                        "aggregate in ORDER BY with window function",
                    ));
                }
                post_window_sort = Some((sort_order, sql_ordinals));
            } else {
                let prev_forbid = self.forbid_subquery;
                self.forbid_subquery = true;
                for k in sort_order {
                    let id = if let E::Literal(L::Int(n)) = k.expr {
                        let a = g.output.get((i64::from(n) - 1) as usize).ok_or_else(|| {
                            analysis("ORDER_BY_POS_OUT_OF_RANGE", [n.to_string(), g.output.len().to_string()])
                        })?;
                        if types::contains_timestamp_nanos(&a.ty) {
                            return Err(unsupported("type", "nanosecond timestamp sort key"));
                        }
                        a.id
                    } else {
                        let res = self.scoped_expr(&k.expr, Some(&mut g));
                        let (_, x) = match res {
                            Ok(v) => v,
                            Err(err) => {
                                self.forbid_subquery = prev_forbid;
                                return Err(err);
                            }
                        };
                        // Sorting would order the DECIMAL carrier; ordering is not audited.
                        if types::contains_timestamp_nanos(&x.ty) {
                            self.forbid_subquery = prev_forbid;
                            return Err(unsupported("type", "nanosecond timestamp sort key"));
                        }
                        if let Some(id) = x.id() {
                            id
                        } else {
                            let id = self.budget.id()?;
                            items.push((id, x));
                            id
                        }
                    };
                    order.push(SortKey { id, desc: k.desc, first: k.nulls_first.unwrap_or(!k.desc) });
                }
                self.forbid_subquery = prev_forbid;
            }
        }
        check_deterministic(&mut g)?;
        if !pre_map_sorts.is_empty() {
            self.ops.push(Op::Let(Binding::Project(pre_map_sorts)));
        }
        if let Some(tuple) = g.tuple {
            self.expand_tuple(&mut keys, &mut g.calls, tuple)?;
        }
        let key_names: Vec<String> = g.keys.iter().map(|(_, a)| a.name.clone()).collect();
        let dropped_inputs: Vec<String> = self
            .output
            .iter()
            .filter(|a| !key_names.iter().any(|k| k.eq_ignore_ascii_case(&a.name)))
            .map(|a| a.name.clone())
            .collect();
        self.push_aggregate(
            keys,
            g.calls,
            g.output,
            AggregateStage { distinct_extrema: g.distinct_extrema, ..Default::default() },
        );
        // Preserve grouping keys as hidden post-aggregate columns for QUALIFY / ORDER BY,
        // and record dropped pre-aggregate inputs so QUALIFY cannot silently fall back to
        // a SELECT alias of the same name when referencing an ungrouped column.
        for (_, a) in &g.keys {
            self.order_input.push(a.clone());
        }
        self.dropped_agg_inputs = dropped_inputs;
        self.last_had_window = !extracted_windows.is_empty();
        self.last_window_refs = collect_window_refs(&extracted_windows, &items);
        // Spark `Analyzer.scala:3758-3763`: Aggregate -> HAVING Filter -> Window -> Project.
        // Only non-window aliases referenced by HAVING are defined before the filter;
        // remaining SELECT items (including all window expressions) stay after Window.
        let mut having_refs = std::collections::HashSet::new();
        if let Some((_, x)) = &predicate {
            x.refs(&mut having_refs);
        }
        let (pre_having_items, post_window_items): (Vec<_>, Vec<_>) =
            items.into_iter().partition(|(id, _)| having_refs.contains(id));
        if !pre_having_items.is_empty() {
            self.ops.push(Op::Let(Binding::Project(pre_having_items)));
        }
        if let Some((label, x)) = predicate {
            let x = types::implicit_cast(x, &T::Boolean, &self.rules.ctx)?;
            self.filter(label, x)?;
        }
        if !extracted_windows.is_empty() {
            self.emit_window_stages(extracted_windows);
        }
        if !post_window_items.is_empty() {
            self.ops.push(Op::Let(Binding::Project(post_window_items)));
        }
        if let Some((sort_order, sql_ordinals)) = post_window_sort {
            self.sort(sort_order, sql_ordinals, true)?;
        } else if !order.is_empty() {
            self.ops.push(Op::Sort(order));
        }
        Ok(())
    }
}
