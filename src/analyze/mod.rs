//! Bind read plans bottom up without querying the engine or probing expressions.
mod aggregate;
mod collation;
mod facts;
mod higher_order;
pub mod place;
mod random;
mod simplify;
mod window;
use crate::errors::{analysis, plain_analysis};
use crate::scalar::{Func, Params, SparkFold, StateKind};
use crate::sources::{EvidenceMap, SOURCES, ScanKey};
use crate::{
    ir::{self, DataType as T, Expr as E, Literal as L, Node},
    logical::*,
    scalar, types, unsupported,
};
use arrow_ipc::reader::StreamReader;
use std::{collections::HashMap, sync::Arc};
use tonic::Status;

impl Rules {
    pub fn new(conf: &HashMap<String, String>, now: i64) -> Result<Self> {
        let defaults = crate::default_conf();
        let get = |k: &str| conf.get(k).or_else(|| defaults.get(k)).map(String::as_str);
        let flag = |k: &str, default: bool| match get(k) {
            None => Ok(default),
            Some(v) if v.eq_ignore_ascii_case("true") => Ok(true),
            Some(v) if v.eq_ignore_ascii_case("false") => Ok(false),
            _ => Err(unsupported("configuration", k)),
        };
        for (k, v) in conf {
            if Some(v) == defaults.get(k) {
                continue;
            }
            match k.as_str() {
                "spark.sql.ansi.enabled"
                | "spark.sql.legacy.sizeOfNull"
                | "spark.sql.session.timeZone"
                | "spark.sql.mapKeyDedupPolicy"
                | "spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled"
                | "spark.sql.legacy.negativeIndexInArrayInsert"
                | "spark.sql.timeType.enabled"
                | "spark.sql.timestampNanosTypes.enabled" => {}
                "spark.sql.legacy.interval.enabled" if v.eq_ignore_ascii_case("false") => {}
                "spark.sql.legacy.interval.enabled" => {
                    return Err(unsupported("configuration", "spark.sql.legacy.interval.enabled"));
                }
                // Accepted for Spark clients. None change logical demand.
                "spark.sql.optimizer.collapseProjectAlwaysInline"
                | "spark.sql.optimizer.avoidDoubleFilterEval"
                | "spark.sql.codegen.maxFields"
                | "spark.sql.codegen.wholeStage"
                | "spark.sql.codegen.factoryMode"
                | "spark.sql.subexpressionElimination.enabled" => {}
                "spark.sql.optimizer.maxIterations" if v == "100" => {}
                "spark.sql.optimizer.maxIterations" => return Err(unsupported("max-iterations", k)),
                "spark.sql.sources.default" => {}
                // Validate reader settings at the file leaf with the same session snapshot.
                "spark.sql.caseSensitive" => {}
                k if SOURCES.owns_conf(k) => {}
                "spark.sql.execution.arrow.pyspark.enabled"
                | "spark.sql.execution.arrow.pyspark.fallback.enabled" => {}
                _ => return Err(unsupported("configuration", k)),
            }
        }
        let tz = get("spark.sql.session.timeZone").unwrap_or("UTC");
        // JDK 17.0.12 rejects `America/Coyhaique` and resolves `SystemV/*`, which chrono-tz lacks.
        if crate::spark_kernels::is_unverified_zone_id(crate::spark_kernels::java_trim(tz)) {
            return Err(unsupported("literal-zone", "session time zone ID unverified against the JDK"));
        }
        let mode = if flag("spark.sql.ansi.enabled", true)? { Mode::Ansi } else { Mode::Legacy };
        let map_key_dedup_last_win = match get("spark.sql.mapKeyDedupPolicy") {
            None => false,
            Some(v) if v.eq_ignore_ascii_case("EXCEPTION") => false,
            Some(v) if v.eq_ignore_ascii_case("LAST_WIN") => true,
            _ => return Err(unsupported("configuration", "spark.sql.mapKeyDedupPolicy")),
        };
        Ok(Self {
            ctx: Ctx {
                mode,
                tz: Arc::from(tz),
                now,
                legacy_size_of_null: flag("spark.sql.legacy.sizeOfNull", true)? && mode != Mode::Ansi,
                map_key_dedup_last_win,
                insert_map_sort_in_distinct_aggregates: flag(
                    "spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled",
                    true,
                )?,
                legacy_negative_index_in_array_insert: flag(
                    "spark.sql.legacy.negativeIndexInArrayInsert",
                    false,
                )?,
                time_type_enabled: flag("spark.sql.timeType.enabled", true)?,
                timestamp_nanos_enabled: flag("spark.sql.timestampNanosTypes.enabled", false)?,
            },
        })
    }
}

/// The plan-level boundary of Spark's `CalendarIntervalType`. Its value is a 16-byte binary
/// carrier (`spark_kernels::CalendarInterval`), so every operator that would compare, hash,
/// order or aggregate the bytes is refused here; scalar calls are judged where they bind.
mod calendar_interval {
    use super::*;
    use std::collections::HashSet;

    fn refuse(what: &str) -> Status {
        unsupported("type", format!("INTERVAL in {what}"))
    }

    fn holds(ty: &T) -> bool {
        types::contains_calendar_interval(ty)
    }

    fn check_expr(e: &Expr) -> Result<()> {
        match &e.kind {
            Kind::Call(_, args) => args.iter().try_for_each(check_expr),
            Kind::With(_, value, body) => {
                check_expr(value)?;
                check_expr(body)
            }
            Kind::Guard(_, _, body) => check_expr(body),
            Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => check_plan(subquery),
            Kind::InSubquery { expr, subquery, .. } => {
                if holds(&expr.ty) || subquery.output.iter().any(|a| holds(&a.ty)) {
                    return Err(refuse("an IN subquery"));
                }
                check_expr(expr)?;
                check_plan(subquery)
            }
            Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => Ok(()),
        }
    }

    /// Admits a calendar interval only in projections, filters, VALUES rows, limits and the
    /// pass-through columns of joins, CTEs and subqueries.
    pub(super) fn check_plan(stage: &Stage) -> Result<()> {
        // The ids of this stage's columns that hold a calendar interval.
        let mut ids: HashSet<Id> = HashSet::new();
        let note = |attrs: &[Attr], ids: &mut HashSet<Id>| {
            ids.extend(attrs.iter().filter(|a| holds(&a.ty)).map(|a| a.id));
        };
        match &stage.input {
            Input::Leaf(Leaf::Values { columns, rows, .. }) => {
                for row in rows {
                    for (id, e) in columns.iter().zip(row) {
                        check_expr(e)?;
                        if holds(&e.ty) {
                            ids.insert(*id);
                        }
                    }
                }
            }
            Input::Leaf(Leaf::Empty(columns)) => {
                ids.extend(columns.iter().filter(|(_, ty)| holds(ty)).map(|(id, _)| *id));
            }
            Input::Leaf(Leaf::CteRef { columns, .. }) => note(columns, &mut ids),
            // No scan or import produces a calendar interval: `types::from_arrow` and the
            // LocalRelation schema check refuse it.
            Input::Leaf(Leaf::Range { .. } | Leaf::One | Leaf::Scan(_) | Leaf::Local { .. }) => {}
            Input::Set { left, right, columns, .. } => {
                check_plan(left)?;
                check_plan(right)?;
                if columns.iter().any(|a| holds(&a.ty)) {
                    return Err(refuse("a set operation"));
                }
            }
            Input::Join { left, right, on, filter, columns, .. } => {
                check_plan(left)?;
                check_plan(right)?;
                if on.iter().any(|c| holds(&c.ty)) {
                    return Err(refuse("a join key"));
                }
                if let Some(filter) = filter {
                    check_expr(filter)?;
                }
                note(columns, &mut ids);
            }
            Input::WithCtes { ctes, body, columns, .. } => {
                for cte in ctes {
                    check_plan(&cte.plan)?;
                }
                check_plan(body)?;
                note(columns, &mut ids);
            }
        }
        let sorted = |keys: &[SortKey], ids: &HashSet<Id>| {
            if keys.iter().any(|k| ids.contains(&k.id)) { Err(refuse("ORDER BY")) } else { Ok(()) }
        };
        for op in &stage.ops {
            op.exprs().into_iter().try_for_each(check_expr)?;
            match op {
                Op::Let(Binding::Project(items)) => {
                    ids.extend(items.iter().filter(|(_, e)| holds(&e.ty)).map(|(id, _)| *id));
                }
                Op::Let(Binding::Slot { id, expr, .. }) => {
                    if holds(&expr.ty) {
                        ids.insert(*id);
                    }
                }
                Op::Aggregate { keys, calls } => {
                    if keys.iter().any(|(_, e)| holds(&e.ty)) {
                        return Err(refuse("GROUP BY or DISTINCT"));
                    }
                    if calls.iter().any(|(_, c)| holds(&c.ty) || c.arg.as_ref().is_some_and(|x| holds(&x.ty))) {
                        return Err(refuse("an aggregate"));
                    }
                }
                Op::Window { partition, order, calls } => {
                    if partition.iter().chain(order.iter().map(|k| &k.expr)).any(|e| holds(&e.ty))
                        || calls.iter().any(|(_, c)| holds(&c.ty) || c.args.iter().any(|x| holds(&x.ty)))
                    {
                        return Err(refuse("a window"));
                    }
                }
                Op::Filter(_) => {}
                Op::Sort(keys) => sorted(keys, &ids)?,
                Op::Limit { order, .. } => sorted(order, &ids)?,
            }
        }
        sorted(&stage.order, &ids)
    }

    /// Arrow `Interval(MonthDayNano)` holds at most `Long.MaxValue / 1000` microseconds, where
    /// Spark Connect raises `DATETIME_OVERFLOW` while Spark SQL itself still prints the value.
    /// A top-level output that is statically known to be past that range is refused at plan
    /// time; any other value reports Spark's error when its batch is converted.
    pub(super) fn check_arrow_output(stage: &Stage) -> Result<()> {
        let outputs: HashSet<Id> =
            stage.output.iter().filter(|a| a.ty == T::CalendarInterval).map(|a| a.id).collect();
        if outputs.is_empty() {
            return Ok(());
        }
        let mut defined: Vec<(Id, &Expr)> = vec![];
        if let Input::Leaf(Leaf::Values { columns, rows, .. }) = &stage.input {
            for row in rows {
                defined.extend(columns.iter().copied().zip(row));
            }
        }
        for op in &stage.ops {
            match op {
                Op::Let(Binding::Project(items)) => defined.extend(items.iter().map(|(id, e)| (*id, e))),
                Op::Let(Binding::Slot { id, expr, .. }) => defined.push((*id, expr)),
                _ => {}
            }
        }
        for (id, e) in defined {
            if outputs.contains(&id)
                && scalar::static_calendar_interval(e).is_some_and(|v| v.arrow_nanos().is_none())
            {
                return Err(unsupported(
                    "type",
                    "INTERVAL microseconds beyond the Arrow MonthDayNano range",
                ));
            }
        }
        Ok(())
    }
}

pub fn analyze(p: ir::Plan, conf: &Snapshot, evidence: &EvidenceMap) -> Result<Read> {
    let mut b = Binder {
        conf: Arc::new(conf.settings.clone()),
        evidence,
        input: None,
        ops: vec![],
        output: vec![],
        aggregates: vec![],
        imports: vec![],
        plan_ids: Default::default(),
        rules: Rules::new(&conf.settings, conf.now)?,
        budget: Budget::default(),
        hidden: vec![],
        using_hidden: vec![],
        order_input: vec![],
        qualify_fallback: vec![],
        dropped_agg_inputs: vec![],
        sql_order: false,
        plans: HashMap::new(),
        lateral: vec![],
        generator_aliases: vec![],
        ctes: vec![],
        cte_risk: HashMap::new(),
        outer_scopes: vec![],
        cte_outer_boundary: 0,
        stage_depth: 1,
        allow_window: false,
        pending_windows: vec![],
        last_had_window: false,
        last_window_refs: std::collections::HashSet::new(),
        forbid_subquery: false,
        lambda_frames: vec![],
        hof_pending: false,
        hof: Default::default(),
        random_errors: None,
        inline_names: vec![],
    };
    b.hof.register(&p);
    let staged = b.analyze_stage(p, 1);
    let analyzed = *b.hof.finish(staged)?;
    if !b.rules.ctx.time_type_enabled
        && analyzed.stage.output.iter().any(|a| types::contains_time(&a.ty))
    {
        return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
    }
    calendar_interval::check_plan(&analyzed.stage)?;
    collation::check_plan(&analyzed.stage)?;
    calendar_interval::check_arrow_output(&analyzed.stage)?;
    if b.hof_pending {
        return Err(unsupported("hof-eval", "higher-order function evaluation"));
    }
    // The nanosecond carrier is an internal DECIMAL(22, 0); no result encoding (Arrow or
    // Connect schema) is proven yet, so a nanos result column is refused, never leaked.
    if analyzed.stage.output.iter().any(|a| types::contains_timestamp_nanos(&a.ty)) {
        return Err(unsupported("type", "nanosecond timestamp result column"));
    }
    Ok(Read { plan: analyzed.stage, imports: b.imports, rules: b.rules, budget: b.budget })
}

#[derive(Clone)]
struct CteEntry {
    id: CteId,
    output: Vec<Attr>,
}

struct OuterScope {
    output: Vec<Attr>,
    using_hidden: Vec<Attr>,
    plans: Plans,
    captured: Vec<(Id, String)>,
}

struct SavedStage {
    input: Option<Input>,
    ops: Vec<Op>,
    output: Vec<Attr>,
    aggregates: Vec<AggregateStage>,
    plan_ids: std::collections::HashSet<i64>,
    hidden: Vec<Attr>,
    using_hidden: Vec<Attr>,
    order_input: Vec<Attr>,
    qualify_fallback: Vec<Attr>,
    dropped_agg_inputs: Vec<String>,
    sql_order: bool,
    plans: Plans,
    lateral: Vec<String>,
    generator_aliases: Vec<String>,
    allow_window: bool,
    pending_windows: Vec<window::ExtractedWindow>,
    last_had_window: bool,
    last_window_refs: std::collections::HashSet<Id>,
    forbid_subquery: bool,
    hof_keys: bool,
}

struct Binder<'a> {
    conf: Arc<HashMap<String, String>>,
    evidence: &'a EvidenceMap,
    input: Option<Input>,
    ops: Vec<Op>,
    output: Vec<Attr>,
    aggregates: Vec<AggregateStage>,
    imports: Vec<Import>,
    plan_ids: std::collections::HashSet<i64>,
    rules: Rules,
    budget: Budget,
    hidden: Vec<Attr>,
    // Spark's USING/NATURAL hidden output: live join columns excluded from
    // `SELECT *`, still reachable via qualifier, `t.*`, or Connect plan_id.
    using_hidden: Vec<Attr>,
    order_input: Vec<Attr>,
    qualify_fallback: Vec<Attr>,
    dropped_agg_inputs: Vec<String>,
    sql_order: bool,
    plans: Plans,
    lateral: Vec<String>,
    generator_aliases: Vec<String>,
    // Lexical stack of CTE scopes (innermost last).
    ctes: Vec<HashMap<String, CteEntry>>,
    // Transitive (has_draw, has_fallible) risk per analyzed CTE definition.
    cte_risk: HashMap<CteId, (bool, bool)>,
    // Enclosing query scopes for correlated subqueries (innermost last).
    outer_scopes: Vec<OuterScope>,
    // Minimum outer_scopes index accessible from inside a CTE definition.
    cte_outer_boundary: usize,
    // Current stage recursion depth (preserved across subquery entry).
    stage_depth: usize,
    allow_window: bool,
    pending_windows: Vec<window::ExtractedWindow>,
    last_had_window: bool,
    last_window_refs: std::collections::HashSet<Id>,
    forbid_subquery: bool,
    // Parameters of the enclosing lambda functions (innermost last).
    lambda_frames: Vec<Vec<Attr>>,
    // A higher-order call passed analysis; see `higher_order`.
    hof_pending: bool,
    // The checks higher-order calls failed, and where; see `higher_order`.
    hof: higher_order::Checks,
    /// While a SELECT list or an aggregate binds: the first deferred `rand` / `randn` seed
    /// error (see `Binder::deferring`).
    random_errors: Option<Option<Status>>,
    // The column aliases of the inline table being bound; see `collation::inline_table_type`.
    inline_names: Vec<String>,
}

struct Analyzed {
    stage: Stage,
    plans: Plans,
    using_hidden: Vec<Attr>,
}

pub(crate) use crate::spark_kernels::{float32_name, float_name};
pub(crate) use collation::{TYPED_LITERAL, check_routine};

fn unresolved_frame(name: &[String]) -> Status {
    analysis("CANNOT_RESOLVE_DATAFRAME_COLUMN", [format!("\"{}\"", name.join("."))])
}

fn unresolved_column(name: &[String], scope: &[Attr]) -> Status {
    let object = format!("`{}`", name.join("`.`"));
    if scope.is_empty() {
        analysis("UNRESOLVED_COLUMN.WITHOUT_SUGGESTION", [object])
    } else {
        let suggestions =
            scope.iter().take(5).map(|a| format!("`{}`", a.name)).collect::<Vec<_>>().join(", ");
        analysis("UNRESOLVED_COLUMN.WITH_SUGGESTION", [object, suggestions])
    }
}

/// The `proposal` of `UNRESOLVED_COLUMN.WITH_SUGGESTION` for an operator whose input attributes
/// are `scope`: `AttributeSet.toSeq` order, `StringUtils.orderSuggestedIdentifiersBySimilarity`,
/// then the five-candidate cut of `QueryCompilationErrors.unresolvedAttributeError`.
/// `None` when Catalyst's order cannot be reproduced from `scope` alone.
fn similar_columns(name: &[String], scope: &[Attr]) -> Option<String> {
    let ascii = |a: &&Attr| a.name.is_ascii() && a.qualifier.as_ref().is_none_or(|q| q.is_ascii());
    let mut attrs: Vec<&Attr> = scope.iter().collect();
    // `AttributeSet.toSeq` sorts by (name, exprId); equal names would need Catalyst's ids.
    attrs.sort_by(|a, b| a.name.cmp(&b.name));
    if attrs.is_empty()
        || attrs.windows(2).any(|w| w[0].name == w[1].name)
        || !attrs.iter().all(ascii)
        || !name.iter().all(|p| p.is_ascii())
    {
        return None;
    }
    let quote = |p: &str| format!("`{}`", p.replace('`', "``"));
    let plain = |p: &str| {
        p.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    };
    // `UnresolvedAttribute.sql` quotes a part only when it needs it.
    let base = name.iter().map(|p| if plain(p) { p.clone() } else { quote(p) }).collect::<Vec<_>>().join(".");
    let distance = |candidate: &str| {
        let (a, b) = (candidate.as_bytes(), base.as_bytes());
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.iter().enumerate() {
            let mut diagonal = row[0];
            row[0] = i + 1;
            for (j, y) in b.iter().enumerate() {
                let next = (diagonal + usize::from(x != y)).min(row[j] + 1).min(row[j + 1] + 1);
                diagonal = std::mem::replace(&mut row[j + 1], next);
            }
        }
        row[b.len()]
    };
    // A shared qualifier is dropped for a single-part name.
    let strip = name.len() == 1 && attrs.windows(2).all(|w| w[0].qualifier == w[1].qualifier);
    let mut candidates: Vec<(usize, String)> = attrs
        .iter()
        .map(|a| {
            let qualifier = a.qualifier.as_ref().filter(|_| !strip).map(|q| quote(q) + ".");
            let text = qualifier.unwrap_or_default() + &quote(&a.name);
            (distance(&text), text)
        })
        .collect();
    candidates.sort_by_key(|(d, _)| *d);
    Some(candidates.into_iter().take(5).map(|(_, text)| text).collect::<Vec<_>>().join(", "))
}

fn ambiguous_frame(name: &[String]) -> Status {
    plain_analysis("AMBIGUOUS_COLUMN_REFERENCE", [format!("\"{}\"", name.join("."))])
}

fn number(e: &E) -> Result<i64> {
    match e {
        E::Literal(L::Int(v)) => Ok((*v).into()),
        E::Literal(L::Long(v)) => Ok(*v),
        E::ScalarSubquery(_) | E::Exists { .. } | E::InSubquery { .. } => {
            Err(unsupported("subquery", "subquery in Range argument"))
        }
        _ => Err(unsupported("range-arg", "non-literal Range argument")),
    }
}

fn plan_has_filter_aggregate(plan: &ir::Plan) -> bool {
    match &plan.node {
        Node::Filter { input, cond } | Node::Qualify { input, cond } => {
            aggregate::contains(cond) || plan_has_filter_aggregate(input)
        }
        Node::Project { input, .. } => input.as_deref().is_some_and(plan_has_filter_aggregate),
        Node::WithColumns { input, .. }
        | Node::Alias { input, .. }
        | Node::ToDf { input, .. }
        | Node::Drop { input, .. }
        | Node::Rename { input, .. }
        | Node::Limit { input, .. }
        | Node::Sort { input, .. }
        | Node::Distinct { input, .. }
        | Node::LateralView { input, .. }
        | Node::RepartitionByColumn { input, .. } => plan_has_filter_aggregate(input),
        Node::Aggregate { input, having, .. } => {
            having.as_ref().is_some_and(expr_has_subquery_filter_agg)
                || plan_has_filter_aggregate(input)
        }
        Node::Join { left, right, .. } | Node::SetOp { left, right, .. } => {
            plan_has_filter_aggregate(left) || plan_has_filter_aggregate(right)
        }
        Node::WithCtes { input, ctes } => {
            plan_has_filter_aggregate(input)
                || ctes.iter().any(|(_, p)| plan_has_filter_aggregate(p))
        }
        _ => false,
    }
}

fn expr_has_subquery_filter_agg(e: &E) -> bool {
    match e {
        E::ScalarSubquery(p) | E::Exists { subquery: p, .. } => plan_has_filter_aggregate(p),
        E::InSubquery { expr, subquery, .. } => {
            expr_has_subquery_filter_agg(expr) || plan_has_filter_aggregate(subquery)
        }
        E::Function { args, filter, .. } => {
            args.iter().chain(filter.as_deref()).any(expr_has_subquery_filter_agg)
        }
        E::Alias { expr, .. } | E::MultiAlias { expr, .. } | E::Cast { expr, .. } => {
            expr_has_subquery_filter_agg(expr)
        }
        _ => false,
    }
}

fn expr_contains_generator(e: &E) -> bool {
    match e {
        E::Function { name, args, filter, .. } => {
            scalar::is_generator(name)
                || args.iter().chain(filter.as_deref()).any(expr_contains_generator)
        }
        E::Alias { expr, .. } | E::MultiAlias { expr, .. } | E::Cast { expr, .. } => {
            expr_contains_generator(expr)
        }
        _ => false,
    }
}

// Java equalsIgnoreCase can equate non-ASCII names with ASCII ones. Keep
// generated expression labels intact until they participate in resolution.
fn check_names<'a>(names: impl IntoIterator<Item = &'a String>) -> Result<()> {
    if names.into_iter().any(|n| !n.is_ascii()) {
        return Err(unsupported("case-collision", "non-ASCII identifier in case-insensitive resolution"));
    }
    Ok(())
}

// AliasResolution keeps a direct named child's name only at the root.
fn project_name(e: &E, label: String) -> String {
    if let E::Cast { expr, .. } = e
        && let E::Column { name, .. } = &**expr
        && let Some(last) = name.last()
    {
        return last.clone();
    }
    label
}

fn matches_column(c: &Attr, name: &[String]) -> bool {
    match name {
        [n] => c.name.eq_ignore_ascii_case(n),
        [q, n] => {
            c.name.eq_ignore_ascii_case(n) && c.qualifier.as_ref().is_some_and(|v| v.eq_ignore_ascii_case(q))
        }
        _ => false,
    }
}

fn lookup<'a>(scope: &'a [Attr], name: &[String]) -> Result<Option<&'a Attr>> {
    check_names(scope.iter().map(|a| &a.name))?;
    let mut it = scope.iter().filter(|c| matches_column(c, name));

    let first = it.next();
    if let Some(f) = first
        && it.any(|a| a.id != f.id)
    {
        // Spark lists each distinct candidate with its qualifier.
        let quote = |parts: &mut dyn Iterator<Item = &String>| {
            parts.map(|p| format!("`{p}`")).collect::<Vec<_>>().join(".")
        };
        let mut ids = std::collections::HashSet::new();
        let mut candidates = scope
            .iter()
            .filter(|a| matches_column(a, name) && ids.insert(a.id))
            .map(|a| quote(&mut a.qualifier.iter().chain([&a.name])))
            .collect::<Vec<_>>();
        // ambiguousReferenceError sorts the quoted names.
        candidates.sort();
        return Err(plain_analysis(
            "AMBIGUOUS_REFERENCE",
            [quote(&mut name.iter()), format!("[{}]", candidates.join(", "))],
        ));
    }
    Ok(first)
}

// Bound successful values across every batch in the existing cardinality
// pass. Unknown is sticky: a later all-null batch cannot restore evidence.
fn local_bounds(column: &dyn arrow_array::Array, ty: &arrow_schema::DataType, range: &mut LocalBounds) {
    use LocalBounds::*;
    use arrow_array::{cast::AsArray, types::*};
    use arrow_schema::DataType as A;
    if column.data_type() != ty || *range == Unknown {
        *range = Unknown;
        return;
    }
    let add = |range, v: i64| match range {
        AllNull => Values(v, v),
        Values(l, h) => Values(l.min(v), h.max(v)),
        _ => Unknown,
    };
    *range = match ty {
        A::Int8 => {
            column.as_primitive_opt::<Int8Type>().map(|a| a.iter().flatten().map(i64::from).fold(*range, add))
        }
        A::Int16 => column
            .as_primitive_opt::<Int16Type>()
            .map(|a| a.iter().flatten().map(i64::from).fold(*range, add)),
        A::Int32 => column
            .as_primitive_opt::<Int32Type>()
            .map(|a| a.iter().flatten().map(i64::from).fold(*range, add)),
        A::Int64 => column.as_primitive_opt::<Int64Type>().map(|a| a.iter().flatten().fold(*range, add)),
        A::Decimal128(..) => column.as_primitive_opt::<Decimal128Type>().map(|a| {
            let prev = match *range {
                AllNull => 0,
                DecimalMagnitude(n) => n,
                _ => return Unknown,
            };
            DecimalMagnitude(a.iter().flatten().fold(prev, |m, v| m.max(v.unsigned_abs())))
        }),
        _ => None,
    }
    .unwrap_or(Unknown);
}

type Sort = (Vec<ir::SortOrder>, bool);
// Each visible occurrence of a Connect plan_id. Only a self-join (the same
// DataFrame in both join branches) has more than one.
type Plans = HashMap<i64, Vec<Occurrence>>;

// `direct` marks a join branch root while that join binds its condition:
// ColumnResolutionHelper prefers one depth-0 candidate over deeper ones.
// `metadata` holds live USING/NATURAL hidden columns at this node (used for
// qualified lookup like `j["b.k"]`, never for DataFrame star `j["*"]`).
// `was_hidden` remembers ids that passed through a USING/NATURAL hide
// boundary so normal candidates beat historically hidden ones even after
// re-projection (Spark ColumnResolutionHelper.scala).
#[derive(Clone, Debug)]
struct Occurrence {
    attrs: Vec<Attr>,
    metadata: Vec<Attr>,
    was_hidden: std::collections::HashSet<Id>,
    direct: bool,
    dropped_by_join: bool,
    ambiguous_star: bool,
}

// Split a bound conjunction into hash-joinable (left key, right key, null-safe)
// triples plus residual theta conjuncts.
fn split_on(
    x: Expr,
    origin: &[HashMap<Id, Id>; 2],
    keys: &mut Vec<(Expr, Expr, bool)>,
    residual: &mut Vec<Expr>,
) {
    let side = |e: &Expr| {
        let mut refs = std::collections::HashSet::new();
        e.refs(&mut refs);
        (0..2).find(|&s| !refs.is_empty() && refs.iter().all(|id| origin[s].contains_key(id)))
    };
    if let Kind::Call(ref b, ref args) = x.kind {
        if b.def.id == Func::And {
            let Kind::Call(_, args) = x.kind else { unreachable!() };
            for term in args {
                split_on(term, origin, keys, residual);
            }
            return;
        }
        if matches!(b.def.id, Func::Eq | Func::NullSafe)
            && args.len() == 2
            && place::join_key_type(&args[0].ty)
        {
            match (side(&args[0]), side(&args[1])) {
                (Some(0), Some(1)) => {
                    let null_safe = b.def.id == Func::NullSafe;
                    let Kind::Call(_, mut args) = x.kind else { unreachable!() };
                    let r = args.pop().unwrap();
                    let l = args.pop().unwrap();
                    keys.push((l, r, null_safe));
                    return;
                }
                (Some(1), Some(0)) => {
                    let null_safe = b.def.id == Func::NullSafe;
                    let Kind::Call(_, mut args) = x.kind else { unreachable!() };
                    let l = args.pop().unwrap();
                    let r = args.pop().unwrap();
                    keys.push((l, r, null_safe));
                    return;
                }
                _ => {}
            }
        }
    }
    residual.push(x);
}

// Build a balanced AND tree so flattening and rebuilding residual join terms
// cannot turn a balanced input into linear recursion depth.
fn balance_and(mut terms: Vec<Expr>, ctx: &Ctx) -> Result<Expr> {
    if terms.len() == 1 {
        return Ok(terms.pop().unwrap());
    }
    let right = terms.split_off(terms.len() / 2);
    Func::And.bind(vec![balance_and(terms, ctx)?, balance_and(right, ctx)?], ctx)
}

fn rebase_outer_in_stage(stage: &mut Stage, target_depth: u32, origin: &HashMap<Id, Id>) {
    fn walk_expr(e: &mut Expr, target_depth: u32, origin: &HashMap<Id, Id>) {
        match &mut e.kind {
            Kind::OuterRef { depth, id } if *depth == target_depth => {
                if let Some(&mapped) = origin.get(id) {
                    *id = mapped;
                }
            }
            Kind::Call(_, args) => {
                for a in args {
                    walk_expr(a, target_depth, origin);
                }
            }
            Kind::With(_, v, b) => {
                walk_expr(v, target_depth, origin);
                walk_expr(b, target_depth, origin);
            }
            Kind::Guard(_, _, b) => walk_expr(b, target_depth, origin),
            Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
                rebase_outer_in_stage(subquery, target_depth + 1, origin);
            }
            Kind::InSubquery { expr, subquery, .. } => {
                walk_expr(expr, target_depth, origin);
                rebase_outer_in_stage(subquery, target_depth + 1, origin);
            }
            Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => {}
        }
    }
    match &mut stage.input {
        Input::Leaf(Leaf::Values { rows, .. }) => {
            for r in rows {
                for e in r {
                    walk_expr(e, target_depth, origin);
                }
            }
        }
        Input::Leaf(_) => {}
        Input::Set { left, right, .. } => {
            rebase_outer_in_stage(left, target_depth, origin);
            rebase_outer_in_stage(right, target_depth, origin);
        }
        Input::Join { left, right, filter, .. } => {
            rebase_outer_in_stage(left, target_depth, origin);
            rebase_outer_in_stage(right, target_depth, origin);
            if let Some(f) = filter {
                walk_expr(f, target_depth, origin);
            }
        }
        Input::WithCtes { ctes, body, .. } => {
            for cte in ctes {
                rebase_outer_in_stage(&mut cte.plan, target_depth, origin);
            }
            rebase_outer_in_stage(body, target_depth, origin);
        }
    }
    for op in &mut stage.ops {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (_, e) in items {
                    walk_expr(e, target_depth, origin);
                }
            }
            Op::Let(Binding::Slot { expr, .. }) | Op::Filter(expr) => {
                walk_expr(expr, target_depth, origin);
            }
            Op::Aggregate { keys, calls } => {
                for (_, e) in keys {
                    walk_expr(e, target_depth, origin);
                }
                for (_, c) in calls {
                    if let Some(a) = &mut c.arg {
                        walk_expr(a, target_depth, origin);
                    }
                    if let Some(f) = &mut c.filter {
                        walk_expr(f, target_depth, origin);
                    }
                }
            }
            Op::Window { partition, order, calls } => {
                for e in partition {
                    walk_expr(e, target_depth, origin);
                }
                for k in order {
                    walk_expr(&mut k.expr, target_depth, origin);
                }
                for (_, c) in calls {
                    for a in &mut c.args {
                        walk_expr(a, target_depth, origin);
                    }
                    if let Some(f) = &mut c.filter {
                        walk_expr(f, target_depth, origin);
                    }
                }
            }
            Op::Sort(_) | Op::Limit { .. } => {}
        }
    }
}

// Move a key expression from join columns into its child's domain.
fn rebase(x: Expr, origin: &HashMap<Id, Id>) -> Expr {
    let kind = match x.kind {
        Kind::Ref(id) => Kind::Ref(origin.get(&id).copied().unwrap_or(id)),
        Kind::OuterRef { depth, id } => Kind::OuterRef { depth, id },
        Kind::Call(b, args) => Kind::Call(b, args.into_iter().map(|a| rebase(a, origin)).collect()),
        Kind::With(id, v, body) => {
            Kind::With(id, Box::new(rebase(*v, origin)), Box::new(rebase(*body, origin)))
        }
        Kind::Guard(id, t, body) => Kind::Guard(id, t, Box::new(rebase(*body, origin))),
        Kind::ScalarSubquery { mut subquery, outer_refs, body_fallible } => {
            rebase_outer_in_stage(&mut subquery, 1, origin);
            let outer_refs = outer_refs.into_iter().map(|id| origin.get(&id).copied().unwrap_or(id)).collect();
            Kind::ScalarSubquery { subquery, outer_refs, body_fallible }
        }
        Kind::Exists { mut subquery, negated, outer_refs, body_fallible } => {
            rebase_outer_in_stage(&mut subquery, 1, origin);
            let outer_refs = outer_refs.into_iter().map(|id| origin.get(&id).copied().unwrap_or(id)).collect();
            Kind::Exists { subquery, negated, outer_refs, body_fallible }
        }
        Kind::InSubquery { expr, mut subquery, negated, outer_refs, body_fallible } => {
            rebase_outer_in_stage(&mut subquery, 1, origin);
            let outer_refs = outer_refs.into_iter().map(|id| origin.get(&id).copied().unwrap_or(id)).collect();
            Kind::InSubquery {
                expr: Box::new(rebase(*expr, origin)),
                subquery,
                negated,
                outer_refs,
                body_fallible,
            }
        }
        lit @ Kind::Lit(_) => lit,
    };
    Expr { kind, ..x }
}

fn count_cte_refs_in_expr(e: &Expr, counts: &mut HashMap<CteId, usize>) {
    match &e.kind {
        Kind::Call(_, args) => {
            for a in args {
                count_cte_refs_in_expr(a, counts);
            }
        }
        Kind::With(_, v, b) => {
            count_cte_refs_in_expr(v, counts);
            count_cte_refs_in_expr(b, counts);
        }
        Kind::Guard(_, _, b) => count_cte_refs_in_expr(b, counts),
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            count_cte_refs(subquery, counts);
        }
        Kind::InSubquery { expr, subquery, .. } => {
            count_cte_refs_in_expr(expr, counts);
            count_cte_refs(subquery, counts);
        }
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => {}
    }
}

fn add_saturated_cte_refs(dst: &mut HashMap<CteId, usize>, id: CteId, delta: usize) {
    if delta == 0 {
        return;
    }
    let entry = dst.entry(id).or_default();
    *entry = entry.saturating_add(delta).min(2);
}

fn count_cte_refs(stage: &Stage, counts: &mut HashMap<CteId, usize>) {
    match &stage.input {
        Input::Leaf(Leaf::CteRef { id, .. }) => {
            add_saturated_cte_refs(counts, *id, 1);
        }
        Input::Leaf(Leaf::Values { rows, .. }) => {
            for r in rows {
                for e in r {
                    count_cte_refs_in_expr(e, counts);
                }
            }
        }
        Input::Leaf(_) => {}
        Input::Set { left, right, .. } => {
            count_cte_refs(left, counts);
            count_cte_refs(right, counts);
        }
        Input::Join { left, right, filter, .. } => {
            count_cte_refs(left, counts);
            count_cte_refs(right, counts);
            if let Some(f) = filter {
                count_cte_refs_in_expr(f, counts);
            }
        }
        Input::WithCtes { ctes, body, .. } => {
            let mut local_counts: HashMap<CteId, usize> = HashMap::new();
            count_cte_refs(body, &mut local_counts);
            let mut inner_ids = std::collections::HashSet::with_capacity(ctes.len());
            for cte in ctes {
                inner_ids.insert(cte.id);
            }
            for cte in ctes.iter().rev() {
                let parent_refs = local_counts.get(&cte.id).copied().unwrap_or(0);
                if parent_refs > 0 {
                    let mut dep_counts = HashMap::new();
                    count_cte_refs(&cte.plan, &mut dep_counts);
                    for (dep_id, dep_n) in dep_counts {
                        add_saturated_cte_refs(
                            &mut local_counts,
                            dep_id,
                            parent_refs.saturating_mul(dep_n),
                        );
                    }
                }
            }
            for (id, n) in local_counts {
                if !inner_ids.contains(&id) {
                    add_saturated_cte_refs(counts, id, n);
                }
            }
        }
    }
    for op in &stage.ops {
        for e in op.exprs() {
            count_cte_refs_in_expr(e, counts);
        }
    }
}

fn expr_has_draw(e: &Expr, cte_risk: &HashMap<CteId, (bool, bool)>) -> bool {
    if e.produces_draw() || place::seeded(e) {
        return true;
    }
    match &e.kind {
        Kind::Call(_, args) => args.iter().any(|a| expr_has_draw(a, cte_risk)),
        Kind::With(_, v, b) => expr_has_draw(v, cte_risk) || expr_has_draw(b, cte_risk),
        Kind::Guard(_, _, b) => expr_has_draw(b, cte_risk),
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            stage_has_draw(subquery, cte_risk)
        }
        Kind::InSubquery { expr, subquery, .. } => {
            expr_has_draw(expr, cte_risk) || stage_has_draw(subquery, cte_risk)
        }
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => false,
    }
}

fn stage_has_draw(stage: &Stage, cte_risk: &HashMap<CteId, (bool, bool)>) -> bool {
    if stage.ops.iter().flat_map(Op::exprs).any(|e| expr_has_draw(e, cte_risk)) {
        return true;
    }
    match &stage.input {
        Input::Leaf(Leaf::CteRef { id, .. }) => cte_risk.get(id).is_some_and(|r| r.0),
        Input::Leaf(Leaf::Values { rows, .. }) => {
            rows.iter().flatten().any(|e| expr_has_draw(e, cte_risk))
        }
        Input::Leaf(_) => false,
        Input::Set { left, right, .. } => {
            stage_has_draw(left, cte_risk) || stage_has_draw(right, cte_risk)
        }
        Input::Join { left, right, filter, .. } => {
            stage_has_draw(left, cte_risk)
                || stage_has_draw(right, cte_risk)
                || filter.as_ref().is_some_and(|e| expr_has_draw(e, cte_risk))
        }
        Input::WithCtes { ctes, body, .. } => {
            ctes.iter().any(|c| stage_has_draw(&c.plan, cte_risk)) || stage_has_draw(body, cte_risk)
        }
    }
}

fn expr_has_fallible(e: &Expr, cte_risk: &HashMap<CteId, (bool, bool)>) -> bool {
    if e.fallible() {
        return true;
    }
    match &e.kind {
        Kind::Call(_, args) => args.iter().any(|a| expr_has_fallible(a, cte_risk)),
        Kind::With(_, v, b) => expr_has_fallible(v, cte_risk) || expr_has_fallible(b, cte_risk),
        Kind::Guard(_, _, b) => expr_has_fallible(b, cte_risk),
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            stage_has_fallible(subquery, cte_risk)
        }
        Kind::InSubquery { expr, subquery, .. } => {
            expr_has_fallible(expr, cte_risk) || stage_has_fallible(subquery, cte_risk)
        }
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => false,
    }
}

fn stage_has_fallible(stage: &Stage, cte_risk: &HashMap<CteId, (bool, bool)>) -> bool {
    if stage.ops.iter().flat_map(Op::exprs).any(|e| expr_has_fallible(e, cte_risk)) {
        return true;
    }
    match &stage.input {
        Input::Leaf(Leaf::CteRef { id, .. }) => cte_risk.get(id).is_some_and(|r| r.1),
        Input::Leaf(Leaf::Values { rows, .. }) => {
            rows.iter().flatten().any(|e| expr_has_fallible(e, cte_risk))
        }
        Input::Leaf(_) => false,
        Input::Set { left, right, .. } => {
            stage_has_fallible(left, cte_risk) || stage_has_fallible(right, cte_risk)
        }
        Input::Join { left, right, filter, .. } => {
            stage_has_fallible(left, cte_risk)
                || stage_has_fallible(right, cte_risk)
                || filter.as_ref().is_some_and(|e| expr_has_fallible(e, cte_risk))
        }
        Input::WithCtes { ctes, body, .. } => {
            ctes.iter().any(|c| stage_has_fallible(&c.plan, cte_risk))
                || stage_has_fallible(body, cte_risk)
        }
    }
}

fn expr_has_correlated_scalar_subquery(e: &Expr) -> bool {
    match &e.kind {
        Kind::ScalarSubquery { outer_refs, .. } => !outer_refs.is_empty(),
        Kind::Call(_, args) => args.iter().any(expr_has_correlated_scalar_subquery),
        Kind::With(_, v, b) => {
            expr_has_correlated_scalar_subquery(v) || expr_has_correlated_scalar_subquery(b)
        }
        Kind::Guard(_, _, b) => expr_has_correlated_scalar_subquery(b),
        Kind::InSubquery { expr, .. } => expr_has_correlated_scalar_subquery(expr),
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) | Kind::Exists { .. } => false,
    }
}

fn contains_in_subquery(e: &Expr) -> bool {
    match &e.kind {
        Kind::InSubquery { .. } => true,
        Kind::Call(b, args) if matches!(b.def.id, Func::Not | Func::And | Func::Or) => {
            args.iter().any(contains_in_subquery)
        }
        _ => false,
    }
}

/// Pushes `NOT` down through `NOT`/`AND`/`OR` subtrees containing `InSubquery`
/// via De Morgan's laws to match Spark 4.3.0's `BooleanSimplification` +
/// `RewritePredicateSubquery` (`ExistenceJoin`) null semantics.
fn push_not_in_subquery(e: Expr, ctx: &Ctx) -> Result<Expr> {
    let nullable = e.nullable;
    match e.kind {
        Kind::InSubquery { expr, subquery, negated, outer_refs, body_fallible } => Ok(Expr {
            kind: Kind::InSubquery { expr, subquery, negated: !negated, outer_refs, body_fallible },
            ty: T::Boolean,
            nullable,
        }),
        Kind::Call(b, mut args) if b.def.id == Func::Not && contains_in_subquery(&args[0]) => {
            Ok(args.remove(0))
        }
        Kind::Call(b, mut args)
            if b.def.id == Func::And
                && (contains_in_subquery(&args[0]) || contains_in_subquery(&args[1])) =>
        {
            let r = push_not_in_subquery(args.pop().unwrap(), ctx)?;
            let l = push_not_in_subquery(args.pop().unwrap(), ctx)?;
            Func::Or.bind(vec![l, r], ctx)
        }
        Kind::Call(b, mut args)
            if b.def.id == Func::Or
                && (contains_in_subquery(&args[0]) || contains_in_subquery(&args[1])) =>
        {
            let r = push_not_in_subquery(args.pop().unwrap(), ctx)?;
            let l = push_not_in_subquery(args.pop().unwrap(), ctx)?;
            Func::And.bind(vec![l, r], ctx)
        }
        _ => Func::Not.bind(vec![e], ctx),
    }
}

// A stage is a spine of unary nodes above one input. Strip the spine
// iteratively so unary chains do not consume the stage recursion budget.
enum Unary {
    Project(Vec<E>),
    WithColumns(Vec<E>),
    Alias(String, Vec<String>),
    ToDf(Vec<String>),
    Filter(E),
    Qualify(E),
    Limit(Option<i64>, Option<i64>),
    Aggregate(Vec<E>, Vec<E>, bool, Option<E>, bool),
    Distinct,
    Pass,
}

impl Unary {
    // HAVING is an operator of its own, above the aggregate.
    fn exprs(&self) -> Box<dyn Iterator<Item = &E> + '_> {
        match self {
            Unary::Project(exprs) | Unary::WithColumns(exprs) => Box::new(exprs.iter()),
            Unary::Filter(e) | Unary::Qualify(e) => Box::new(std::iter::once(e)),
            Unary::Aggregate(keys, items, ..) => Box::new(keys.iter().chain(items)),
            _ => Box::new(std::iter::empty()),
        }
    }
}

struct Spine {
    root: ir::Plan,
    sort: Option<Sort>,
    ops: Vec<(Option<i64>, Unary, Option<Sort>)>,
}

// Spark's ANSI widening of BIGINT and STRING is covered by c_pd_union_keys
// only for strings produced by an integral cast. Arbitrary text can fail.
fn integral_text(stage: &Stage, id: Id) -> bool {
    stage.ops.iter().any(|op| {
        matches!(op, Op::Let(Binding::Project(items))
        if items.iter().any(|(i, x)| *i == id && x.ty == T::String &&
            matches!(x.call(Func::Cast), Some([n]) if types::is_integral(&n.ty))))
    })
}

// `fields` of `base`, one inside the other; `sql` is the Spark SQL of `base`.
fn extract_fields(mut base: Expr, mut sql: String, fields: &[String], ctx: &Ctx) -> Result<Expr> {
    for field in fields {
        let map = matches!(base.ty, T::Map(..));
        base = extract_field(base, &sql, field, ctx)?;
        sql = if map { format!("{sql}[{field}]") } else { format!("{sql}.{field}") };
    }
    Ok(base)
}

fn extract_field(base: Expr, sql: &str, field_name: &str, ctx: &Ctx) -> Result<Expr> {
    match &base.ty {
        T::Struct(fields) => {
            let ord = scalar::resolve_struct_field(fields, field_name)?;
            Func::StructExtract.definition().bind_with(
                vec![base],
                Params {
                    options: vec![
                        ("ord".into(), ord.to_string()),
                        ("name".into(), field_name.to_string()),
                    ],
                    ..Params::default()
                },
                ctx,
            )
        }
        T::Array(elem, _) if matches!(elem.as_ref(), T::Struct(_)) => {
            let T::Struct(fields) = elem.as_ref() else { unreachable!() };
            let ord = scalar::resolve_struct_field(fields, field_name)?;
            Func::ArrayStructExtract.definition().bind_with(
                vec![base],
                Params {
                    options: vec![
                        ("ord".into(), ord.to_string()),
                        ("name".into(), field_name.to_string()),
                    ],
                    ..Params::default()
                },
                ctx,
            )
        }
        T::Map(..) => Func::Subscript
            .definition()
            .bind(vec![base, Expr::lit(L::String(field_name.to_string()))?], ctx),
        // Spark turns a field of any other array into `GetArrayItem` with a string index.
        T::Array(..) => Err(unsupported("field-extract", "field of an array that holds no struct")),
        other => Err(plain_analysis(
            "INVALID_EXTRACT_BASE_FIELD_TYPE",
            [format!("\"{sql}\""), format!("\"{}\"", types::spark_sql_type(other))],
        )),
    }
}

fn set_scalar(ty: &T) -> bool {
    // A collated string is a set column only between equal types; see `collation`.
    aggregate::groupable_key_type(ty) || matches!(ty, T::Null | T::Binary | T::CollatedString(_))
}

fn set_ordinal(idx: usize) -> String {
    match idx + 1 {
        1 => "first".into(),
        2 => "second".into(),
        3 => "third".into(),
        n => format!("{n}th"),
    }
}

fn incompatible_set_col(op: &str, idx: usize, l: &T, r: &T) -> Status {
    analysis(
        "INCOMPATIBLE_COLUMN_TYPE",
        [
            op.into(),
            set_ordinal(idx),
            "second".into(),
            format!("\"{}\"", types::spark_sql_type(r)),
            format!("\"{}\"", types::spark_sql_type(l)),
            String::new(),
        ],
    )
}

fn set_column_type(
    left: &Stage,
    right: &Stage,
    i: usize,
    op: &str,
    allow_ignore_struct_names: bool,
    mode: Mode,
) -> Result<T> {
    let (l, r) = (&left.output[i], &right.output[i]);
    if let Some(t) = collation::set_column_type(op, i, &l.ty, &r.ty)? {
        return Ok(t);
    }
    if types::contains_calendar_interval(&l.ty) || types::contains_calendar_interval(&r.ty) {
        return Err(unsupported("type", "INTERVAL in a set operation"));
    }
    let unproved = || unsupported("multi", "unproved set operation column types");
    let ansi = mode == Mode::Ansi;
    if types::is_complex(&l.ty) || types::is_complex(&r.ty) {
        if l.ty == T::Null {
            return Ok(r.ty.clone());
        }
        if r.ty == T::Null {
            return Ok(l.ty.clone());
        }
        if allow_ignore_struct_names && types::same_type_ignore_names(&l.ty, &r.ty) {
            return Ok(types::merge_same_type_nullability(&l.ty, &r.ty).unwrap());
        }
        if !allow_ignore_struct_names && types::same_type_ignore_nullability(&l.ty, &r.ty) {
            return Ok(types::merge_same_type_nullability(&l.ty, &r.ty).unwrap());
        }
        let ty = match types::common_type(&l.ty, &r.ty, ansi) {
            Some(t) => t,
            None => {
                if types::spark_would_coerce_with_string(&l.ty, &r.ty, ansi) {
                    return Err(unsupported(
                        "cast-pair",
                        format!("string coercion between {:?} and {:?} in {op}", l.ty, r.ty),
                    ));
                }
                return Err(incompatible_set_col(op, i, &l.ty, &r.ty));
            }
        };
        if types::complex_widen_node(&l.ty, &ty, false).is_none()
            || types::complex_widen_node(&r.ty, &ty, false).is_none()
        {
            return Err(unsupported("cast-pair", format!("widen {:?} and {:?} in {op}", l.ty, r.ty)));
        }
        return Ok(ty);
    }
    if (types::is_temporal_foundation(&l.ty) || types::is_temporal_foundation(&r.ty))
        && types::common_type(&l.ty, &r.ty, ansi).is_none()
    {
        if matches!((&l.ty, &r.ty), (T::String, _) | (_, T::String)) {
            return Err(unsupported("type", "temporal vs string set operation"));
        }
        return Err(incompatible_set_col(op, i, &l.ty, &r.ty));
    }
    if !set_scalar(&l.ty) || !set_scalar(&r.ty) {
        return Err(unproved());
    }
    if matches!((&l.ty, &r.ty), (T::Long, T::String)) && integral_text(right, r.id)
        || matches!((&l.ty, &r.ty), (T::String, T::Long)) && integral_text(left, l.id)
    {
        return Ok(if mode == Mode::Ansi { T::Long } else { T::String });
    }
    let ty = match types::common_type(&l.ty, &r.ty, ansi) {
        Some(t) => t,
        None if types::is_temporal_foundation(&l.ty) || types::is_temporal_foundation(&r.ty) => {
            if matches!((&l.ty, &r.ty), (T::String, _) | (_, T::String)) {
                return Err(unsupported("type", "temporal vs string set operation"));
            }
            return Err(incompatible_set_col(op, i, &l.ty, &r.ty));
        }
        None => return Err(unproved()),
    };
    if l.ty != r.ty && l.ty != T::Null && r.ty != T::Null {
        match &ty {
            // Only exact decimal widening; never reduce scale at precision 38.
            T::Decimal(..) if types::can_upcast(&l.ty, &ty) && types::can_upcast(&r.ty, &ty) => {}
            _ if types::temporal_widens_to(&l.ty, &ty) && types::temporal_widens_to(&r.ty, &ty) => {}
            _ if types::is_numeric(&ty)
                && !matches!(l.ty, T::Decimal(..))
                && !matches!(r.ty, T::Decimal(..)) => {}
            _ => return Err(unproved()),
        }
    }
    Ok(ty)
}

fn union_type(left: &Stage, right: &Stage, i: usize, mode: Mode) -> Result<T> {
    set_column_type(left, right, i, "UNION", true, mode)
}

impl Binder<'_> {
    #[inline(never)]
    fn spine(&mut self, mut p: ir::Plan) -> Result<Box<Spine>> {
        let mut ops = vec![];
        let mut sort = None;
        loop {
            self.budget.charge(1)?;
            let id = p.plan_id;
            let (child, op) = match std::mem::replace(&mut p.node, Node::Empty { one_row: false }) {
                Node::Project { input: Some(input), exprs } => (input, Unary::Project(exprs)),
                Node::WithColumns { input, exprs } => (input, Unary::WithColumns(exprs)),
                Node::Alias { input, name, columns } => (input, Unary::Alias(name, columns)),
                Node::ToDf { input, names } => (input, Unary::ToDf(names)),
                Node::Filter { mut input, cond } => {
                    if aggregate::contains(&cond)
                        && let Node::Aggregate { keep_group: true, having, .. } = &mut input.node
                        && having.is_none()
                    {
                        // A Connect filter directly above groupBy can request private measures.
                        *having = Some(cond);
                        (input, Unary::Pass)
                    } else {
                        (input, Unary::Filter(cond))
                    }
                }
                Node::Sort { input, order, global, sql_ordinals } => {
                    if !global {
                        return Err(unsupported("partition-sort", "partition-local sort"));
                    }
                    // Only the directly adjacent SELECT can introduce private grouping slots.
                    ops.push((id, Unary::Pass, sort));
                    sort = Some((order, sql_ordinals));
                    p = *input;
                    continue;
                }
                Node::Qualify { input, cond } => (input, Unary::Qualify(cond)),
                Node::Limit { input, limit, offset } => (input, Unary::Limit(limit, offset)),
                Node::Aggregate { input, group, aggs, keep_group, having, group_by_all } => {
                    (input, Unary::Aggregate(group, aggs, keep_group, having, group_by_all))
                }
                Node::Distinct { input, columns } if columns.is_empty() => (input, Unary::Distinct),
                node => {
                    p.node = node;
                    return Ok(Box::new(Spine { root: p, sort, ops }));
                }
            };
            ops.push((id, op, sort.take()));
            p = *child;
        }
    }

    // Also return the stage's plan_id scopes. Only a join exposes them to
    // its parent; a set keeps them private (cross-Set plan_id refusal).
    // Deep trees must fail closed on a 256 KiB stack, so this recursive
    // frame stays small: every heavy step is a separate, non-inlined call.
    fn analyze_stage(&mut self, p: ir::Plan, depth: usize) -> Result<Box<Analyzed>> {
        check_stage_depth(depth)?;
        let prev_depth = self.stage_depth;
        self.stage_depth = depth;
        let outer = self.hof.enter_stage();
        let res = (|| {
            let mut spine = self.spine(p)?;
            let plan_id = spine.root.plan_id;
            match std::mem::replace(&mut spine.root.node, Node::Empty { one_row: false }) {
                Node::SetOp { op: ir::SetOpKind::Union, all, by_name, allow_missing, left, right }
                    if !allow_missing || by_name =>
                {
                    let children = self.children(left, right, depth, false)?;
                    self.set_node(children, all, by_name, allow_missing, plan_id, spine.sort.take())?;
                }
                Node::SetOp { op: op @ (ir::SetOpKind::Intersect | ir::SetOpKind::Except), all, left, right, .. } => {
                    let is_intersect = op == ir::SetOpKind::Intersect;
                    let children = self.children(left, right, depth, false)?;
                    self.intersect_except(is_intersect, all, children, plan_id, spine.sort.take())?;
                }
                Node::Join { left, right, kind, on, using, natural } => {
                    let children = self.children(left, right, depth, true)?;
                    self.join(children, kind, on, &using, natural)?;
                    self.finish_node(plan_id, spine.sort.take(), false)?;
                }
                Node::WithCtes { input, ctes } => {
                    self.with_ctes(*input, ctes, depth, plan_id, spine.sort.take())?;
                }
                Node::View { input, name, schema, conf } => {
                    self.view(*input, name, schema, conf, depth, plan_id, spine.sort.take())?;
                }
                node => {
                    self.note_inline_names(&node, &spine);
                    self.source(node, plan_id, spine.sort.take())?
                }
            }
            self.finish_stage(spine)
        })();
        self.stage_depth = prev_depth;
        self.hof.leave_stage(res, outer)
    }

    // Spark names an inline table's columns before it types them.
    #[inline(never)]
    fn note_inline_names(&mut self, node: &Node, spine: &Spine) {
        self.inline_names = match (node, spine.ops.last()) {
            (Node::Values(_), Some((_, Unary::Alias(_, columns), _))) => columns.clone(),
            _ => vec![],
        };
    }

    fn save_stage(&mut self) -> SavedStage {
        SavedStage {
            input: self.input.take(),
            ops: std::mem::take(&mut self.ops),
            output: std::mem::take(&mut self.output),
            aggregates: std::mem::take(&mut self.aggregates),
            plan_ids: std::mem::take(&mut self.plan_ids),
            hidden: std::mem::take(&mut self.hidden),
            using_hidden: std::mem::take(&mut self.using_hidden),
            order_input: std::mem::take(&mut self.order_input),
            qualify_fallback: std::mem::take(&mut self.qualify_fallback),
            dropped_agg_inputs: std::mem::take(&mut self.dropped_agg_inputs),
            sql_order: std::mem::replace(&mut self.sql_order, false),
            plans: std::mem::take(&mut self.plans),
            lateral: std::mem::take(&mut self.lateral),
            generator_aliases: std::mem::take(&mut self.generator_aliases),
            allow_window: std::mem::replace(&mut self.allow_window, false),
            pending_windows: std::mem::take(&mut self.pending_windows),
            last_had_window: std::mem::replace(&mut self.last_had_window, false),
            last_window_refs: std::mem::take(&mut self.last_window_refs),
            forbid_subquery: std::mem::replace(&mut self.forbid_subquery, false),
            // A subquery in a grouping key is not itself a key of the outer aggregate.
            hof_keys: std::mem::replace(&mut self.hof.keys, false),
        }
    }

    fn restore_stage(&mut self, saved: SavedStage) {
        self.input = saved.input;
        self.ops = saved.ops;
        self.output = saved.output;
        self.aggregates = saved.aggregates;
        self.plan_ids = saved.plan_ids;
        self.hidden = saved.hidden;
        self.using_hidden = saved.using_hidden;
        self.order_input = saved.order_input;
        self.qualify_fallback = saved.qualify_fallback;
        self.dropped_agg_inputs = saved.dropped_agg_inputs;
        self.sql_order = saved.sql_order;
        self.plans = saved.plans;
        self.lateral = saved.lateral;
        self.generator_aliases = saved.generator_aliases;
        self.allow_window = saved.allow_window;
        self.pending_windows = saved.pending_windows;
        self.last_had_window = saved.last_had_window;
        self.last_window_refs = saved.last_window_refs;
        self.forbid_subquery = saved.forbid_subquery;
        self.hof.keys = saved.hof_keys;
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn view(
        &mut self,
        input: ir::Plan,
        name: String,
        schema: Option<Vec<ir::Field>>,
        conf: Arc<HashMap<String, String>>,
        depth: usize,
        plan_id: Option<i64>,
        sort: Option<Sort>,
    ) -> Result<()> {
        check_names([&name])?;
        let view_rules = Rules::new(&conf, self.rules.ctx.now)?;
        let outer_plan_ids = std::mem::take(&mut self.plan_ids);
        let outer_ctes = std::mem::take(&mut self.ctes);
        let outer_scopes = std::mem::take(&mut self.outer_scopes);
        let outer_cte_boundary = std::mem::replace(&mut self.cte_outer_boundary, 0);
        let outer_conf = std::mem::replace(&mut self.conf, conf);
        let outer_rules = std::mem::replace(&mut self.rules, view_rules);

        let body_res: Result<()> = (|| {
            let mut child = *self.analyze_stage(input, depth + 1)?;
            self.input = Some(std::mem::replace(&mut child.stage.input, Input::Leaf(Leaf::One)));
            self.ops = std::mem::take(&mut child.stage.ops);
            self.output = std::mem::take(&mut child.stage.output);
            self.aggregates = std::mem::take(&mut child.stage.aggregates);
            self.plans.clear();
            self.order_input.clear();
            self.dropped_agg_inputs.clear();
            self.using_hidden.clear();
            if let Some(expected_fields) = schema {
                let mut project_items: Vec<(Id, Expr)> = Vec::new();
                let mut new_output: Vec<Attr> = Vec::with_capacity(expected_fields.len());
                for exp in expected_fields {
                    let matches: Vec<&Attr> = self
                        .output
                        .iter()
                        .filter(|a| a.name.eq_ignore_ascii_case(&exp.name))
                        .collect();
                    if matches.len() != 1 {
                        let actual_cols = format!(
                            "[{}]",
                            matches.iter().map(|a| a.name.as_str()).collect::<Vec<_>>().join(", ")
                        );
                        return Err(analysis(
                            "INCOMPATIBLE_VIEW_SCHEMA_CHANGE",
                            [
                                format!("`{name}`"),
                                exp.name,
                                "1".into(),
                                actual_cols,
                                "CREATE OR REPLACE TEMPORARY VIEW".into(),
                            ],
                        ));
                    }
                    let act = matches[0];
                    if act.ty == exp.ty {
                        new_output.push(Attr {
                            id: act.id,
                            name: exp.name,
                            ty: act.ty.clone(),
                            nullable: act.nullable,
                            qualifier: Some(name.clone()),
                        });
                    } else if types::can_upcast(&act.ty, &exp.ty) {
                        let cast_expr = Func::Cast.definition().bind_with(
                            vec![Expr { kind: Kind::Ref(act.id), ty: act.ty.clone(), nullable: act.nullable }],
                            Params::target(exp.ty.clone()),
                            &self.rules.ctx,
                        )?;
                        let id = self.budget.id()?;
                        let nullable = cast_expr.nullable;
                        project_items.push((id, cast_expr));
                        new_output.push(Attr {
                            id,
                            name: exp.name,
                            ty: exp.ty,
                            nullable,
                            qualifier: Some(name.clone()),
                        });
                    } else {
                        let expr_name = match &act.qualifier {
                            Some(q) => format!("{q}.{}", act.name),
                            None => act.name.clone(),
                        };
                        return Err(analysis(
                            "CANNOT_UP_CAST_DATATYPE",
                            [
                                expr_name,
                                format!("\"{}\"", types::spark_sql_type(&act.ty)),
                                format!("\"{}\"", types::spark_sql_type(&exp.ty)),
                                "The type path of the target object is:\n\nYou can either add an explicit cast to the input data or choose a higher precision type of the field in the target object".into(),
                            ],
                        ));
                    }
                }
                if !project_items.is_empty() {
                    self.ops.push(Op::Let(Binding::Project(project_items)));
                }
                self.output = new_output;
            } else {
                for a in &mut self.output {
                    a.qualifier = Some(name.clone());
                }
            }
            Ok(())
        })();

        self.plan_ids = outer_plan_ids;
        self.ctes = outer_ctes;
        self.outer_scopes = outer_scopes;
        self.cte_outer_boundary = outer_cte_boundary;
        self.conf = outer_conf;
        self.rules = outer_rules;
        body_res?;
        if !self.rules.ctx.time_type_enabled
            && self.output.iter().any(|a| types::contains_time(&a.ty))
        {
            return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
        }
        self.finish_node(plan_id, sort, false)
    }

    #[inline(never)]
    fn with_ctes(
        &mut self,
        body_plan: ir::Plan,
        ctes: Vec<(String, ir::Plan)>,
        depth: usize,
        plan_id: Option<i64>,
        sort: Option<Sort>,
    ) -> Result<()> {
        self.ctes.push(HashMap::new());
        let mut analyzed_defs: Vec<(CteId, Stage)> = Vec::with_capacity(ctes.len());
        let outer_plan_ids = std::mem::take(&mut self.plan_ids);
        let prev_boundary = self.cte_outer_boundary;
        self.cte_outer_boundary = self.outer_scopes.len();

        let def_result: Result<()> = (|| {
            for (name, cte_plan) in ctes {
                check_names([&name])?;
                let cte_analyzed = *self.analyze_stage(cte_plan, depth + 1)?;
                self.plan_ids.clear();
                let cte_id = self.budget.cte_id()?;
                let risk = (
                    stage_has_draw(&cte_analyzed.stage, &self.cte_risk),
                    stage_has_fallible(&cte_analyzed.stage, &self.cte_risk),
                );
                self.cte_risk.insert(cte_id, risk);
                let entry = CteEntry { id: cte_id, output: cte_analyzed.stage.output.clone() };
                analyzed_defs.push((cte_id, cte_analyzed.stage));
                self.ctes.last_mut().expect("cte frame").insert(name.to_ascii_lowercase(), entry);
            }
            Ok(())
        })();

        self.cte_outer_boundary = prev_boundary;
        if let Err(err) = def_result {
            self.ctes.pop();
            self.plan_ids = outer_plan_ids;
            return Err(err);
        }

        self.plan_ids = outer_plan_ids;
        let body_res = self.analyze_stage(body_plan, depth + 1);
        self.ctes.pop();
        let mut body_analyzed = *body_res?;

        // Count transitive effective references starting from the body (saturated
        // at 2) so unused CTEs (already validated above) are dropped and any
        // directly or transitively multi-referenced volatile CTE is rejected here
        // (multi-referenced fallible CTEs are checked with placed facts in `place.rs`).
        let mut ref_counts: HashMap<CteId, usize> = HashMap::new();
        count_cte_refs(&body_analyzed.stage, &mut ref_counts);
        for (cte_id, cte_stage) in analyzed_defs.iter().rev() {
            let parent_refs = ref_counts.get(cte_id).copied().unwrap_or(0);
            if parent_refs > 0 {
                let mut dep_counts: HashMap<CteId, usize> = HashMap::new();
                count_cte_refs(cte_stage, &mut dep_counts);
                for (dep_id, dep_n) in dep_counts {
                    add_saturated_cte_refs(
                        &mut ref_counts,
                        dep_id,
                        parent_refs.saturating_mul(dep_n),
                    );
                }
            }
        }

        let mut live_defs = Vec::new();
        for (cte_id, cte_stage) in analyzed_defs {
            let refs = ref_counts.get(&cte_id).copied().unwrap_or(0);
            if refs == 0 {
                continue;
            }
            let (has_draw, _) = self.cte_risk.get(&cte_id).copied().unwrap_or((false, false));
            if refs > 1 && has_draw {
                return Err(unsupported("multi", "volatile multi-referenced CTE"));
            }
            live_defs.push(CteDef { id: cte_id, plan: cte_stage, materialized: false });
        }

        if live_defs.is_empty() {
            self.input = Some(std::mem::replace(
                &mut body_analyzed.stage.input,
                Input::Leaf(Leaf::One),
            ));
            self.ops = std::mem::take(&mut body_analyzed.stage.ops);
            self.output = std::mem::take(&mut body_analyzed.stage.output);
            self.aggregates = std::mem::take(&mut body_analyzed.stage.aggregates);
            self.plans = body_analyzed.plans;
            self.using_hidden = body_analyzed.using_hidden;
            return self.finish_node(plan_id, sort, false);
        }

        let mut columns = Vec::with_capacity(body_analyzed.stage.output.len());
        let mut remap: HashMap<Id, Id> = HashMap::new();
        for a in &body_analyzed.stage.output {
            let id = match remap.get(&a.id) {
                Some(&existing) => existing,
                None => {
                    let fresh = self.budget.id()?;
                    remap.insert(a.id, fresh);
                    fresh
                }
            };
            columns.push(Attr { id, ..a.clone() });
        }
        self.output = columns.clone();
        self.input = Some(Input::WithCtes {
            ctes: live_defs,
            body: Box::new(body_analyzed.stage),
            columns,
            rows: None,
        });
        for (pid, occs) in body_analyzed.plans {
            for occ in occs {
                let remap_attr = |a: Attr| match remap.get(&a.id) {
                    Some(&id) => Attr { id, ..a },
                    None => a,
                };
                self.plans.entry(pid).or_default().push(Occurrence {
                    attrs: occ.attrs.into_iter().map(remap_attr).collect(),
                    metadata: occ.metadata.into_iter().map(remap_attr).collect(),
                    was_hidden: occ.was_hidden.into_iter().map(|id| remap.get(&id).copied().unwrap_or(id)).collect(),
                    ..occ
                });
            }
        }
        self.finish_node(plan_id, sort, false)
    }

    fn lookup_cte(&self, name: &str) -> Option<&CteEntry> {
        let lower = name.to_ascii_lowercase();
        self.ctes.iter().rev().find_map(|frame| frame.get(&lower))
    }

    #[inline(never)]
    fn bind_subquery_plan(
        &mut self,
        plan: &ir::Plan,
        group: Option<&aggregate::Grouping>,
    ) -> Result<(Stage, Vec<Id>, Vec<String>)> {
        if self.forbid_subquery {
            return Err(unsupported("subquery", "subquery in ORDER BY"));
        }
        if group.is_some() && plan_has_filter_aggregate(plan) {
            return Err(unsupported("subquery", "outer aggregate inside HAVING subquery WHERE"));
        }
        if self.outer_scopes.len() >= 16 {
            return Err(unsupported("subquery", "subquery nesting depth exceeded"));
        }
        let scope = if let Some(g) = group {
            let mut out = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for (_, a) in &g.keys {
                if seen.insert(a.id) {
                    out.push(a.clone());
                }
            }
            for a in &g.output {
                if seen.insert(a.id) {
                    out.push(a.clone());
                }
            }
            OuterScope { output: out, using_hidden: vec![], plans: HashMap::new(), captured: vec![] }
        } else {
            OuterScope {
                output: self.output.clone(),
                using_hidden: self.using_hidden.clone(),
                plans: self.plans.clone(),
                captured: vec![],
            }
        };
        self.outer_scopes.push(scope);
        let saved = self.save_stage();
        let sub_depth = self.stage_depth + 1;
        let copy = plan.clone();
        let copies = self.hof.copied_plan(plan, &copy);
        let res = self.analyze_stage(copy, sub_depth);
        self.hof.forget(copies);
        self.restore_stage(saved);
        let popped = self.outer_scopes.pop().expect("outer scope");
        let sub = res?.stage;
        if stage_has_draw(&sub, &self.cte_risk) {
            return Err(unsupported("subquery", "volatile subquery"));
        }
        let mut seen = std::collections::HashSet::new();
        let mut outer_refs = Vec::new();
        let mut outer_names = Vec::new();
        for (id, name) in popped.captured {
            if seen.insert(id) {
                outer_refs.push(id);
                outer_names.push(name);
            }
        }
        Ok((sub, outer_refs, outer_names))
    }

    fn resolve_outer_in_scope(
        scope: &OuterScope,
        name: &[String],
        plan_id: Option<i64>,
    ) -> Result<Option<Attr>> {
        if let Some(pid) = plan_id {
            if let Some(occs) = scope.plans.get(&pid) {
                let mut found_vis: Vec<(&Attr, bool)> = vec![];
                let mut found_hid: Vec<(&Attr, bool)> = vec![];
                let mut pruned = false;
                for occ in occs {
                    let (attr, from_meta) = match lookup(&occ.attrs, name)? {
                        Some(a) => (a, false),
                        None if name.len() > 1 => match lookup(&occ.metadata, name)? {
                            Some(a) => (a, true),
                            None => continue,
                        },
                        None => continue,
                    };
                    let in_output = scope.output.iter().any(|a| a.id == attr.id);
                    let in_hidden = scope.using_hidden.iter().any(|a| a.id == attr.id);
                    if !in_output && !in_hidden {
                        if !occ.dropped_by_join {
                            pruned = true;
                        }
                    } else if in_output && !from_meta && !occ.was_hidden.contains(&attr.id) {
                        if !found_vis.iter().any(|(f, _)| f.id == attr.id) {
                            found_vis.push((attr, occ.direct));
                        }
                    } else if !found_hid.iter().any(|(f, _)| f.id == attr.id) {
                        found_hid.push((attr, occ.direct));
                    }
                }
                let found_slice = if !found_vis.is_empty() { &found_vis } else { &found_hid };
                let mut direct = found_slice.iter().filter(|(_, d)| *d);
                match (found_slice.as_slice(), direct.next(), direct.next()) {
                    ([(attr, _)], ..) | ([_, _, ..], Some((attr, _)), None) => Ok(Some((*attr).clone())),
                    ([], ..) if pruned => {
                        Err(unsupported("missing-reference", "pruned DataFrame column"))
                    }
                    ([], ..) => Ok(None),
                    _ => Err(ambiguous_frame(name)),
                }
            } else {
                Ok(None)
            }
        } else if let Some(a) = lookup(&scope.output, name)? {
            Ok(Some(a.clone()))
        } else if name.len() > 1 {
            Ok(lookup(&scope.using_hidden, name)?.cloned())
        } else {
            Ok(None)
        }
    }

    fn resolve_outer_column(&mut self, name: &[String], plan_id: Option<i64>) -> Result<Option<(String, Expr)>> {
        check_names(name)?;
        let len = self.outer_scopes.len();
        for rev_idx in 0..len {
            let scope_idx = len - 1 - rev_idx;
            let direct = Self::resolve_outer_in_scope(&self.outer_scopes[scope_idx], name, plan_id)?;
            if let Some(attr) = direct {
                if scope_idx < self.cte_outer_boundary {
                    return Err(unsupported("multi", "correlated CTE inside subquery"));
                }
                self.outer_scopes[scope_idx].captured.push((attr.id, attr.name.clone()));
                let depth = (rev_idx + 1) as u32;
                let label = name.last().cloned().unwrap_or_else(|| attr.name.clone());
                return Ok(Some((
                    label,
                    Expr {
                        kind: Kind::OuterRef { depth, id: attr.id },
                        ty: attr.ty,
                        nullable: attr.nullable,
                    },
                )));
            }
            if name.len() >= 2 {
                let prefix_split = if name.len() >= 3
                    && let Some(a) =
                        Self::resolve_outer_in_scope(&self.outer_scopes[scope_idx], &name[..2], plan_id)?
                {
                    Some((a, &name[2..]))
                } else if let Some(a) =
                    Self::resolve_outer_in_scope(&self.outer_scopes[scope_idx], &name[..1], plan_id)?
                {
                    Some((a, &name[1..]))
                } else {
                    None
                };
                if let Some((attr, fields)) = prefix_split {
                    if attr.ty == T::Null {
                        return Err(unsupported("field-extract", "nested field access"));
                    }
                    if scope_idx < self.cte_outer_boundary {
                        return Err(unsupported("multi", "correlated CTE inside subquery"));
                    }
                    let base_name = attr.name.clone();
                    let base_ty = attr.ty.clone();
                    if !matches!(base_ty, T::Struct(_) | T::Map(..) | T::Array(..)) {
                        return Err(plain_analysis(
                            "INVALID_EXTRACT_BASE_FIELD_TYPE",
                            [
                                format!("\"{base_name}\""),
                                format!("\"{}\"", types::spark_sql_type(&base_ty)),
                            ],
                        ));
                    }
                    self.outer_scopes[scope_idx].captured.push((attr.id, attr.name.clone()));
                    let depth = (rev_idx + 1) as u32;
                    let expr = Expr {
                        kind: Kind::OuterRef { depth, id: attr.id },
                        ty: attr.ty,
                        nullable: attr.nullable,
                    };
                    let expr = extract_fields(expr, base_name, fields, &self.rules.ctx)?;
                    return Ok(Some((fields.last().cloned().unwrap_or_default(), expr)));
                }
            }
        }
        Ok(None)
    }

    // A join plan_id may recur only as the same DataFrame in both branches;
    // anywhere else (a chain, a set, an outer scope) it is a duplicate.
    #[inline(never)]
    fn children(
        &mut self,
        left: Box<ir::Plan>,
        right: Box<ir::Plan>,
        depth: usize,
        join: bool,
    ) -> Result<Box<[Analyzed; 2]>> {
        if !join {
            let left = self.analyze_stage(*left, depth + 1)?;
            let right = self.analyze_stage(*right, depth + 1)?;
            return Ok(Box::new([*left, *right]));
        }
        let roots = [left.plan_id, right.plan_id];
        let outer = std::mem::take(&mut self.plan_ids);
        let left = self.analyze_stage(*left, depth + 1);
        let left_ids = std::mem::take(&mut self.plan_ids);
        let pair = left.and_then(|l| Ok(Box::new([*l, *self.analyze_stage(*right, depth + 1)?])));
        let right_ids = std::mem::replace(&mut self.plan_ids, outer);
        if left_ids.iter().chain(&right_ids).any(|id| self.plan_ids.contains(id)) {
            return Err(unsupported("multi", "duplicate plan_id"));
        }
        let mut pair = pair?;
        // A set hides its plan_ids, so a shared id must be visible in both
        // branches. Occurrences, not this registry, keep the multiplicity.
        let [l, r] = &*pair;
        if left_ids
            .iter()
            .any(|id| right_ids.contains(id) && !(l.plans.contains_key(id) && r.plans.contains_key(id)))
        {
            return Err(unsupported("multi", "duplicate plan_id"));
        }
        self.plan_ids.extend(left_ids.into_iter().chain(right_ids));
        for (child, root) in pair.iter_mut().zip(roots) {
            // A root id is unique in its branch: a repeat would be a duplicate.
            for o in root.and_then(|id| child.plans.get_mut(&id)).into_iter().flatten() {
                o.direct = true;
            }
        }
        Ok(pair)
    }

    fn check_set_map_compat(&self, op: &str, left: &[Attr], right: &[Attr]) -> Result<()> {
        if left.len() != right.len() {
            return Err(analysis(
                "NUM_COLUMNS_MISMATCH",
                [op.into(), left.len().to_string(), "second".into(), right.len().to_string()],
            ));
        }
        let ansi = self.rules.ctx.mode == Mode::Ansi;
        for (idx, (l, r)) in left.iter().zip(right).enumerate() {
            let allow_ignore = op == "UNION" && types::same_type_ignore_names(&l.ty, &r.ty);
            if (types::contains_map(&l.ty) || types::contains_map(&r.ty))
                && !allow_ignore
                && scalar::collection_common_type(&l.ty, &r.ty, ansi).is_none()
            {
                return Err(incompatible_set_col(op, idx, &l.ty, &r.ty));
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn intersect_except(
        &mut self,
        is_intersect: bool,
        all: bool,
        children: Box<[Analyzed; 2]>,
        plan_id: Option<i64>,
        sort: Option<Sort>,
    ) -> Result<()> {
        let op = if is_intersect { "INTERSECT" } else { "EXCEPT" };
        let [left_a, right_a] = *children;
        let (mut left, mut right) = (Box::new(left_a.stage), Box::new(right_a.stage));
        if left.output.len() != right.output.len() {
            return Err(analysis(
                "NUM_COLUMNS_MISMATCH",
                [op.into(), left.output.len().to_string(), "second".into(), right.output.len().to_string()],
            ));
        }
        if left.output.is_empty() {
            return Err(unsupported("empty-project", "zero-width set operation"));
        }
        self.check_set_map_compat(op, &left.output, &right.output)?;
        for a in left.output.iter().chain(&right.output) {
            if types::contains_map(&a.ty) {
                return Err(analysis(
                    "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE",
                    [format!("`{}`", a.name), format!("\"{}\"", types::spark_sql_type(&a.ty))],
                ));
            }
        }
        let types = (0..left.output.len())
            .map(|i| set_column_type(&left, &right, i, op, false, self.rules.ctx.mode))
            .collect::<Result<Vec<_>>>()?;
        types.iter().try_for_each(|t| collation::check_key(t, op))?;
        if types.iter().any(|t| !place::join_key_type(t)) {
            return Err(unsupported("multi", "set or CTE"));
        }
        let vis_len = left.output.len();
        // Spark `Intersect.output` sets `nullable = left.nullable && right.nullable` (for any
        // non-nullable right column, left NULLs can never match under `<=>`). Filter left with
        // `IS NOT NULL` and refine `left.output[i].nullable = false` before the LeftSemi join.
        if is_intersect {
            for i in 0..vis_len {
                if left.output[i].nullable && !right.output[i].nullable {
                    let pred = Func::IsNotNull
                        .bind(vec![left.output[i].reference()], &self.rules.ctx)?;
                    left.ops.push(Op::Filter(pred));
                    left.output[i].nullable = false;
                }
            }
        }
        // Separate internal comparison widening from visible result schema when left and right
        // only differ in nested nullability (e.g. `array(1,2) EXCEPT array(1,NULL)` preserves
        // left's `containsNull = false`). When true widening occurs (e.g. `INT -> BIGINT`),
        // cast the visible column itself to match Spark.
        let mut left_key_ids = Vec::with_capacity(vis_len);
        let mut left_casts = vec![];
        let mut left_suffix_keys = vec![];
        for (i, ty) in types.iter().enumerate() {
            let attr = &mut left.output[i];
            if attr.ty == *ty {
                left_key_ids.push(attr.id);
            } else if types::same_type_ignore_nullability(&attr.ty, ty) {
                let cast = types::implicit_cast(attr.reference(), ty, &self.rules.ctx)?;
                let key_id = self.budget.id()?;
                left_casts.push((key_id, cast));
                left_suffix_keys.push(Attr {
                    id: key_id,
                    name: format!("_setop_lk{i}"),
                    ty: ty.clone(),
                    nullable: attr.nullable,
                    qualifier: None,
                });
                left_key_ids.push(key_id);
            } else {
                let cast = types::implicit_cast(attr.reference(), ty, &self.rules.ctx)?;
                attr.id = self.budget.id()?;
                attr.ty = ty.clone();
                attr.nullable = cast.nullable;
                attr.qualifier = None;
                left_casts.push((attr.id, cast));
                left_key_ids.push(attr.id);
            }
        }
        if !left_casts.is_empty() {
            left.ops.push(Op::Let(Binding::Project(left_casts)));
            left.output.extend(left_suffix_keys);
        }
        let mut right_casts = vec![];
        for (attr, ty) in right.output.iter_mut().zip(&types) {
            if attr.ty != *ty {
                let cast = types::implicit_cast(attr.reference(), ty, &self.rules.ctx)?;
                attr.id = self.budget.id()?;
                attr.ty = ty.clone();
                attr.nullable = cast.nullable;
                attr.qualifier = None;
                right_casts.push((attr.id, cast));
            }
        }
        if !right_casts.is_empty() {
            right.ops.push(Op::Let(Binding::Project(right_casts)));
        }
        let mut on = Vec::with_capacity(vis_len + usize::from(all));
        for i in 0..vis_len {
            on.push(JoinCond {
                left: left_key_ids[i],
                right: right.output[i].id,
                null_safe: true,
                ty: types[i].clone(),
            });
        }
        if all {
            let mut rn_ids = [0; 2];
            for (side, child) in [&mut left, &mut right].into_iter().enumerate() {
                let part: Vec<Expr> = if side == 0 {
                    left_key_ids
                        .iter()
                        .zip(&types)
                        .enumerate()
                        .map(|(i, (&id, ty))| Expr {
                            kind: Kind::Ref(id),
                            ty: ty.clone(),
                            nullable: child.output[i].nullable,
                        })
                        .collect()
                } else {
                    child.output[..vis_len].iter().map(Attr::reference).collect()
                };
                let rn_id = self.budget.id()?;
                child.ops.push(Op::Window {
                    partition: part,
                    order: vec![],
                    calls: vec![(
                        rn_id,
                        WindowCall {
                            func: WindowFunc::RowNumber,
                            args: vec![],
                            frame: None,
                            filter: None,
                            ignore_nulls: false,
                            ty: T::Long,
                            nullable: false,
                        },
                    )],
                });
                child.output.push(Attr {
                    id: rn_id,
                    name: "_setop_rn".into(),
                    ty: T::Long,
                    nullable: false,
                    qualifier: None,
                });
                rn_ids[side] = rn_id;
            }
            on.push(JoinCond {
                left: rn_ids[0],
                right: rn_ids[1],
                null_safe: false,
                ty: T::Long,
            });
        }
        let mut remapped: HashMap<Id, Id> = HashMap::new();
        let mut columns = Vec::with_capacity(vis_len);
        for a in &left.output[..vis_len] {
            let id = match remapped.get(&a.id) {
                Some(&id) => id,
                None => {
                    let id = self.budget.id()?;
                    remapped.insert(a.id, id);
                    id
                }
            };
            columns.push(Attr { id, ..a.clone() });
        }
        let kind = if is_intersect { JoinKind::LeftSemi } else { JoinKind::LeftAnti };
        self.output = columns.clone();
        self.input = Some(Input::Join {
            kind,
            left,
            right,
            on,
            filter: None,
            columns,
            split: vis_len,
            rows: None,
        });
        if !all {
            self.distinct()?;
        }
        self.finish_node(plan_id, sort, false)
    }

    fn set_node(
        &mut self,
        children: Box<[Analyzed; 2]>,
        all: bool,
        by_name: bool,
        allow_missing: bool,
        plan_id: Option<i64>,
        sort: Option<Sort>,
    ) -> Result<()> {
        let [left, right] = *children;
        let (mut left, mut right) = (Box::new(left.stage), Box::new(right.stage));
        if by_name {
            self.align_by_name(&mut left, &mut right, allow_missing)?;
        }
        self.check_set_map_compat("UNION", &left.output, &right.output)?;
        if !all {
            for a in left.output.iter().chain(&right.output) {
                if types::contains_map(&a.ty) {
                    return Err(analysis(
                        "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE",
                        [format!("`{}`", a.name), format!("\"{}\"", types::spark_sql_type(&a.ty))],
                    ));
                }
            }
        }
        self.union(left, right)?;
        // UNION DISTINCT is Distinct(Union), with the same output attributes.
        if !all {
            self.distinct()?;
        }
        self.finish_node(plan_id, sort, false)
    }

    #[inline(never)]
    fn finish_stage(&mut self, spine: Box<Spine>) -> Result<Box<Analyzed>> {
        for (id, op, sort) in spine.ops.into_iter().rev() {
            self.unary(op, id, sort)?;
        }
        // Only query-wide resources and the duplicate-ID registry survive.
        let plans = std::mem::take(&mut self.plans);
        let using_hidden = std::mem::take(&mut self.using_hidden);
        self.hidden.clear();
        self.order_input.clear();
        self.sql_order = false;
        self.lateral.clear();
        self.generator_aliases.clear();
        let stage = Stage {
            input: self.input.take().ok_or_else(|| Status::internal("missing stage input"))?,
            ops: std::mem::take(&mut self.ops),
            output: std::mem::take(&mut self.output),
            aggregates: std::mem::take(&mut self.aggregates),
            order: vec![],
        };
        Ok(Box::new(Analyzed { stage, plans, using_hidden }))
    }

    // B1-B3: INNER, CROSS, and LEFT/RIGHT/FULL OUTER joins with conjunctive
    // equi/null-safe keys, USING, and NATURAL. Fable #16: never emit USING or
    // NATURAL; expand them into explicit keys, output projection (COALESCE for
    // FULL), and hidden original key columns still accessible by qualifier,
    // qualified star, or Connect plan_id.
    #[inline(never)]
    fn join(
        &mut self,
        children: Box<[Analyzed; 2]>,
        kind: ir::JoinKind,
        on: Option<E>,
        using: &[String],
        natural: bool,
    ) -> Result<()> {
        let [left_analyzed, right_analyzed] = *children;
        let (mut left, left_plans, left_hidden) =
            (left_analyzed.stage, left_analyzed.plans, left_analyzed.using_hidden);
        let (mut right, right_plans, right_hidden) =
            (right_analyzed.stage, right_analyzed.plans, right_analyzed.using_hidden);
        let base_kind = match kind {
            ir::JoinKind::Inner => JoinKind::Inner,
            ir::JoinKind::Cross => JoinKind::Cross,
            ir::JoinKind::LeftOuter => JoinKind::LeftOuter,
            ir::JoinKind::RightOuter => JoinKind::RightOuter,
            ir::JoinKind::FullOuter => JoinKind::FullOuter,
            ir::JoinKind::LeftSemi => JoinKind::LeftSemi,
            ir::JoinKind::LeftAnti => JoinKind::LeftAnti,
        };
        if natural && base_kind == JoinKind::Cross {
            return Err(crate::errors::frontend(
                crate::errors::SparkExceptionKind::Parse,
                "INCOMPATIBLE_JOIN_TYPES",
                ["NATURAL".into(), "CROSS".into()],
            ));
        }
        if natural && base_kind.drops_right() {
            return Err(unsupported("join", "natural semi or anti join"));
        }
        // Carry each child's live USING/NATURAL hidden columns across the
        // join boundary by appending them to the child's exported prefix.
        let vis_lens = [left.output.len(), right.output.len()];
        left.output.extend(left_hidden);
        right.output.extend(right_hidden);

        let mut columns = vec![];
        let mut visible_cols = [vec![], vec![]];
        let mut carried_hidden = [vec![], vec![]];
        // Record plan_ids that have live DataFrame stars in BOTH child outputs
        // at this join so Spark's subtree-local ambiguity persists even if an
        // outer Project later prunes the ambiguous columns, without shadowing
        // outer live copies when only one branch had a live star.
        let both_live_stars: std::collections::HashSet<i64> = {
            let live_stars = |stage: &Stage, plans: &Plans| -> std::collections::HashSet<i64> {
                let ids: std::collections::HashSet<Id> = stage.output.iter().map(|a| a.id).collect();
                plans
                    .iter()
                    .filter(|(_, occs)| {
                        occs.iter().any(|o| o.attrs.iter().all(|a| ids.contains(&a.id)))
                    })
                    .map(|(&pid, _)| pid)
                    .collect()
            };
            let ls = live_stars(&left, &left_plans);
            let rs = live_stars(&right, &right_plans);
            ls.intersection(&rs).copied().collect()
        };
        // Per side: join id -> child id, and child id -> first join column.
        let mut origin = [HashMap::new(), HashMap::new()];
        for (side, (stage, plans)) in [(&left, left_plans), (&right, right_plans)].into_iter().enumerate() {
            let padded = if side == 0 { base_kind.pads_left() } else { base_kind.pads_right() };
            let dropped = side == 1 && base_kind.drops_right();
            let mut first: HashMap<Id, Attr> = HashMap::new();
            let mut remapped: HashMap<Id, Id> = HashMap::new();
            for (pos, a) in stage.output.iter().enumerate() {
                // One child expression id keeps one join id even when case or
                // qualifier differs (e.g. `SELECT id, ID`), preserving Spark's
                // AttributeSet identity for USING removal and ON resolution.
                let nullable = a.nullable || padded;
                let id = match remapped.get(&a.id) {
                    Some(&id) => id,
                    None => {
                        let id = self.budget.id()?;
                        remapped.insert(a.id, id);
                        origin[side].insert(id, a.id);
                        id
                    }
                };
                let attr = Attr { id, nullable, ..a.clone() };
                first.entry(a.id).or_insert_with(|| attr.clone());
                if !dropped {
                    columns.push(attr.clone());
                }
                if pos < vis_lens[side] {
                    visible_cols[side].push(attr);
                } else {
                    carried_hidden[side].push(attr);
                }
            }
            for (plan, occurrences) in plans {
                let mark_star_ambiguous = both_live_stars.contains(&plan);
                for Occurrence {
                    attrs,
                    metadata,
                    was_hidden,
                    direct,
                    dropped_by_join,
                    ambiguous_star,
                } in occurrences
                {
                    self.budget.charge(attrs.len() + metadata.len())?;
                    let remap = |a: Attr| match first.get(&a.id) {
                        Some(to) => Attr { id: to.id, nullable: to.nullable, ..a },
                        // A pruned child column stays unreachable from here.
                        None => a,
                    };
                    let attrs = attrs.into_iter().map(remap).collect();
                    let metadata = metadata.into_iter().map(remap).collect();
                    let was_hidden = was_hidden
                        .into_iter()
                        .map(|id| first.get(&id).map_or(id, |to| to.id))
                        .collect();
                    self.plans.entry(plan).or_default().push(Occurrence {
                        attrs,
                        metadata,
                        was_hidden,
                        direct,
                        dropped_by_join: dropped_by_join || dropped,
                        ambiguous_star: ambiguous_star || mark_star_ambiguous,
                    });
                }
            }
        }
        let split = left.output.len();
        let mut keys = vec![];
        let mut residual = vec![];
        let mut coalesce_items = vec![];
        if !natural && using.is_empty() {
            self.output = visible_cols[0].iter().chain(&visible_cols[1]).cloned().collect();
            self.using_hidden = carried_hidden[0].iter().chain(&carried_hidden[1]).cloned().collect();
            if let Some(on) = on {
                // After both children: Spark checks them before the join.
                self.hof.begin([&on]);
                if aggregate::contains(&on) {
                    return Err(unsupported("join", "aggregate in a join condition"));
                }
                let (name, x) = self.expr(&on)?;
                if x.ty != T::Boolean {
                    let ty = format!(r#""{}""#, types::spark_sql_type(&x.ty));
                    return Err(analysis("JOIN_CONDITION_IS_NOT_BOOLEAN_TYPE", [format!(r#""{name}""#), ty]));
                }
                if x.produces_draw() || place::seeded(&x) {
                    return Err(unsupported("join", "volatile expression in a join read"));
                }
                if expr_has_correlated_scalar_subquery(&x) {
                    return Err(analysis(
                        "UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.UNSUPPORTED_CORRELATED_SCALAR_SUBQUERY",
                        ["Join".into()],
                    ));
                }
                split_on(x, &origin, &mut keys, &mut residual);
            }
            if base_kind.drops_right() {
                self.output = visible_cols[0].clone();
                self.using_hidden = carried_hidden[0].clone();
            }
            // Above the join, every branch occurrence is at depth one or more.
            for o in self.plans.values_mut().flatten() {
                o.direct = false;
            }
        } else {
            for o in self.plans.values_mut().flatten() {
                o.direct = false;
            }
            check_names(using)?;
            check_names(visible_cols[0].iter().map(|a| &a.name))?;
            check_names(visible_cols[1].iter().map(|a| &a.name))?;
            let join_names: Vec<String> = if natural {
                // Spark ResolveNaturalAndUsingJoin: multiset intersection
                // preserving left column order.
                let mut right_counts: HashMap<String, usize> = HashMap::new();
                for a in &visible_cols[1] {
                    *right_counts.entry(a.name.to_ascii_lowercase()).or_default() += 1;
                }
                let mut names = vec![];
                for a in &visible_cols[0] {
                    if let Some(n) = right_counts.get_mut(&a.name.to_ascii_lowercase())
                        && *n > 0
                    {
                        *n -= 1;
                        names.push(a.name.clone());
                    }
                }
                names
            } else {
                using.to_vec()
            };
            let missing = |name: &str, side: &str, attrs: &[Attr]| -> Status {
                if name.contains('`') || attrs.iter().any(|a| a.name.contains('`')) {
                    return unsupported("multi", "backticked USING column name");
                }
                let mut names: Vec<_> = attrs.iter().map(|a| a.name.as_str()).collect();
                names.sort();
                let cols = names.into_iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
                plain_analysis(
                    "UNRESOLVED_USING_COLUMN_FOR_JOIN",
                    [format!("`{name}`"), side.into(), cols],
                )
            };
            // Spark NaturalAndUsingJoinResolution validates all left USING
            // keys first, then all right keys, with sorted suggestions.
            let mut left_indices = Vec::with_capacity(join_names.len());
            for name in &join_names {
                let li = match visible_cols[0].iter().position(|a| a.name.eq_ignore_ascii_case(name)) {
                    Some(i) => i,
                    None => return Err(missing(name, "left", &visible_cols[0])),
                };
                left_indices.push(li);
            }
            let mut matched_pairs = Vec::with_capacity(join_names.len());
            let mut left_used_ids = std::collections::HashSet::new();
            let mut right_used_ids = std::collections::HashSet::new();
            for (name, li) in join_names.iter().zip(left_indices) {
                let ri = match visible_cols[1].iter().position(|a| a.name.eq_ignore_ascii_case(name)) {
                    Some(i) => i,
                    None => return Err(missing(name, "right", &visible_cols[1])),
                };
                left_used_ids.insert(visible_cols[0][li].id);
                right_used_ids.insert(visible_cols[1][ri].id);
                matched_pairs.push((li, ri));
            }
            // Bind one equality condition per distinct matched (left, right) pair.
            let mut seen_pairs = std::collections::HashSet::new();
            for &(li, ri) in &matched_pairs {
                if !seen_pairs.insert((li, ri)) {
                    continue;
                }
                let eq = Func::Eq.bind(
                    vec![visible_cols[0][li].reference(), visible_cols[1][ri].reference()],
                    &self.rules.ctx,
                )?;
                let Kind::Call(_, mut args) = eq.kind else {
                    return Err(Status::internal("unexpected USING equality expression"));
                };
                let r = args.pop().unwrap();
                let l = args.pop().unwrap();
                keys.push((l, r, false));
            }
            let mut merged_keys = Vec::with_capacity(matched_pairs.len());
            let mut new_hidden = [vec![], vec![]];
            let mut newly_hidden_ids = std::collections::HashSet::new();
            for &(li, ri) in &matched_pairs {
                let l = &visible_cols[0][li];
                let r = &visible_cols[1][ri];
                match base_kind {
                    JoinKind::Inner | JoinKind::Cross | JoinKind::LeftOuter => {
                        merged_keys.push(l.clone());
                        newly_hidden_ids.insert(r.id);
                        new_hidden[1].push(r.clone());
                    }
                    JoinKind::LeftSemi | JoinKind::LeftAnti => {
                        merged_keys.push(l.clone());
                    }
                    JoinKind::RightOuter => {
                        merged_keys.push(r.clone());
                        newly_hidden_ids.insert(l.id);
                        new_hidden[0].push(l.clone());
                    }
                    JoinKind::FullOuter => {
                        // Each USING entry in FULL OUTER gets a fresh COALESCE id
                        // so duplicate `USING (id, id)` stays ambiguous on `SELECT id`.
                        let coal = Func::Coalesce
                            .bind(vec![l.reference(), r.reference()], &self.rules.ctx)?;
                        let attr = self.attr(l.name.clone(), coal.ty.clone(), coal.nullable)?;
                        coalesce_items.push((attr.id, coal));
                        merged_keys.push(attr);
                        newly_hidden_ids.insert(l.id);
                        newly_hidden_ids.insert(r.id);
                        new_hidden[0].push(l.clone());
                        new_hidden[1].push(r.clone());
                    }
                }
            }
            // Mark every Connect occurrence attribute hidden by this join so
            // historical hidden identity survives later re-projections.
            for o in self.plans.values_mut().flatten() {
                for a in o.attrs.iter().chain(&o.metadata) {
                    if newly_hidden_ids.contains(&a.id) {
                        o.was_hidden.insert(a.id);
                    }
                }
            }
            // Spark removes matched keys by AttributeSet (definition id), not position.
            let mut output = merged_keys;
            for a in &visible_cols[0] {
                if !left_used_ids.contains(&a.id) {
                    output.push(a.clone());
                }
            }
            if !base_kind.drops_right() {
                for a in &visible_cols[1] {
                    if !right_used_ids.contains(&a.id) {
                        output.push(a.clone());
                    }
                }
            }
            self.output = output;
            // Spark Analyzer appends this join's hidden keys before carried
            // child metadata so qualified `t.*` follows the exact Spark order.
            // SEMI/ANTI drops all right-side columns and metadata, preserving left's.
            let [nh0, nh1] = new_hidden;
            let [ch0, ch1] = carried_hidden;
            self.using_hidden = if base_kind.drops_right() {
                ch0
            } else {
                nh0.into_iter().chain(nh1).chain(ch0).chain(ch1).collect()
            };
        }
        let filter = if residual.is_empty() {
            None
        } else {
            let mut origin_both = origin[0].clone();
            origin_both.extend(origin[1].iter().map(|(&k, &v)| (k, v)));
            let terms: Vec<_> = residual.into_iter().map(|e| rebase(e, &origin_both)).collect();
            Some(balance_and(terms, &self.rules.ctx)?)
        };
        let mut on = vec![];
        for (l, r, null_safe) in keys {
            let ty = l.ty.clone();
            if !place::join_key_type(&ty) {
                return Err(unsupported("join", "join key type"));
            }
            let mut ids = [0; 2];
            for ((side, stage), x) in [&mut left, &mut right].into_iter().enumerate().zip([l, r]) {
                if x.produces_draw() || place::seeded(&x) {
                    return Err(unsupported("join", "volatile expression in a join read"));
                }
                let x = rebase(x, &origin[side]);
                ids[side] = match x.id() {
                    Some(id) => id,
                    None => {
                        let key = self.attr(format!("_key{}", on.len()), x.ty.clone(), x.nullable)?;
                        stage.ops.push(Op::Let(Binding::Project(vec![(key.id, x)])));
                        stage.output.push(key.clone());
                        key.id
                    }
                };
            }
            on.push(JoinCond { left: ids[0], right: ids[1], null_safe, ty });
        }
        let has_cond = !on.is_empty() || filter.is_some();
        let kind = match base_kind {
            JoinKind::Inner | JoinKind::Cross => {
                if !has_cond { JoinKind::Cross } else { JoinKind::Inner }
            }
            other => other,
        };
        let (left, right) = (Box::new(left), Box::new(right));
        self.input = Some(Input::Join { kind, left, right, on, filter, columns, split, rows: None });
        if !coalesce_items.is_empty() {
            self.ops.push(Op::Let(Binding::Project(coalesce_items)));
        }
        Ok(())
    }

    fn occurrences(&self, id: i64, name: &[String]) -> Result<&[Occurrence]> {
        self.plans.get(&id).map(Vec::as_slice).ok_or_else(|| {
            if self.plan_ids.contains(&id) {
                unsupported("multi", "cross-Set plan_id")
            } else {
                unresolved_frame(name)
            }
        })
    }

    fn is_live(&self, id: Id) -> bool {
        self.output.iter().chain(&self.using_hidden).any(|a| a.id == id)
    }

    // resolveDataFrameStarByPlanId (ColumnResolutionHelper.scala:730-756):
    // Any subtree that already detected a star ambiguity propagates it even
    // across a later Project pruning; otherwise filter to live occurrences so
    // pruned/dropped single copies do not shadow outer live copies.
    fn original(&self, id: i64, name: &[String]) -> Result<&[Attr]> {
        let occurrences = self.occurrences(id, name)?;
        if occurrences.iter().any(|o| o.ambiguous_star) {
            return Err(ambiguous_frame(name));
        }
        let live = |o: &&Occurrence| o.attrs.iter().all(|a| self.is_live(a.id));
        let mut it = occurrences.iter().filter(live);
        match (it.next(), it.next()) {
            (Some(one), None) => Ok(&one.attrs),
            (None, _) => Err(unresolved_frame(name)),
            (Some(_), Some(_)) => Err(ambiguous_frame(name)),
        }
    }

    // ResolveUnion rewrites a by-name union into a positional one: the right
    // side follows the left names, then its unmatched columns. With missing
    // columns allowed, each side pads the other's columns with typed NULLs.
    fn align_by_name(&mut self, left: &mut Stage, right: &mut Stage, allow_missing: bool) -> Result<()> {
        for side in [&*left, &*right] {
            check_names(side.output.iter().map(|a| &a.name))?;
            // SchemaUtils reports the least duplicated lower-case name.
            let mut names: Vec<_> = side.output.iter().map(|a| a.name.to_ascii_lowercase()).collect();
            names.sort_unstable();
            if let Some([name, _]) = names.windows(2).find(|w| w[0] == w[1]) {
                if name.contains('`') {
                    return Err(unsupported("multi", "duplicate backticked name in unionByName"));
                }
                let formatted = name.split('.').map(|p| format!("`{p}`")).collect::<Vec<_>>().join(".");
                return Err(plain_analysis("COLUMN_ALREADY_EXISTS", [formatted]));
            }
        }
        // Spark merges nested fields by name; only flat scalars are aligned here.
        if left
            .output
            .iter()
            .chain(&right.output)
            .any(|a| types::is_complex(&a.ty) || !set_scalar(&a.ty))
        {
            return Err(unsupported("multi", "unionByName with a non-scalar column"));
        }
        let mut matched = vec![false; right.output.len()];
        let mut output = Vec::with_capacity(right.output.len().max(left.output.len()));
        let mut pads = vec![];
        for l in &left.output {
            if let Some(i) = right.output.iter().position(|r| r.name.eq_ignore_ascii_case(&l.name)) {
                matched[i] = true;
                output.push(right.output[i].clone());
            } else if allow_missing {
                let attr = self.attr(l.name.clone(), l.ty.clone(), true)?;
                pads.push((attr.id, Expr::null(l.ty.clone())));
                output.push(attr);
            } else {
                let names = right.output.iter().map(|a| a.name.as_str()).collect::<Vec<_>>().join(", ");
                return Err(plain_analysis("UNRESOLVED_COLUMN_AMONG_FIELD_NAMES", [l.name.clone(), names]));
            }
        }
        let extra: Vec<_> =
            right.output.iter().zip(&matched).filter(|(_, m)| !**m).map(|(a, _)| a.clone()).collect();
        output.extend(extra.iter().cloned());
        right.output = output;
        if !pads.is_empty() {
            right.ops.push(Op::Let(Binding::Project(pads)));
        }
        // Without allow_missing, extra right columns fail the positional arity check.
        if allow_missing && !extra.is_empty() {
            let mut pads = vec![];
            for r in extra {
                let attr = self.attr(r.name, r.ty.clone(), true)?;
                pads.push((attr.id, Expr::null(r.ty)));
                left.output.push(attr);
            }
            left.ops.push(Op::Let(Binding::Project(pads)));
        }
        Ok(())
    }

    fn union(&mut self, mut left: Box<Stage>, mut right: Box<Stage>) -> Result<()> {
        if left.output.len() != right.output.len() {
            return Err(analysis(
                "NUM_COLUMNS_MISMATCH",
                [
                    "UNION".into(),
                    left.output.len().to_string(),
                    "second".into(),
                    right.output.len().to_string(),
                ],
            ));
        }
        if left.output.is_empty() {
            return Err(unsupported("empty-project", "zero-width UNION"));
        }
        let types = (0..left.output.len())
            .map(|i| union_type(&left, &right, i, self.rules.ctx.mode))
            .collect::<Result<Vec<_>>>()?;
        for child in [&mut left, &mut right] {
            let mut casts = vec![];
            for (attr, ty) in child.output.iter_mut().zip(&types) {
                if attr.ty != *ty {
                    let cast = types::implicit_cast(attr.reference(), ty, &self.rules.ctx)?;
                    attr.id = self.budget.id()?;
                    attr.ty = ty.clone();
                    attr.nullable = cast.nullable;
                    attr.qualifier = None;
                    casts.push((attr.id, cast));
                }
            }
            if !casts.is_empty() {
                child.ops.push(Op::Let(Binding::Project(casts)));
            }
        }
        let columns = left
            .output
            .iter()
            .zip(&right.output)
            .map(|(l, r)| {
                // Union.output keeps the left child's name and qualifier.
                let attr = self.attr(l.name.clone(), l.ty.clone(), l.nullable || r.nullable)?;
                Ok(Attr { qualifier: l.qualifier.clone(), ..attr })
            })
            .collect::<Result<Vec<_>>>()?;
        self.output = columns.clone();
        self.input = Some(Input::Set { op: SetOp::UnionAll, left, right, columns, rows: None, order: None });
        Ok(())
    }

    /// Like `column(name, Some(id))`, but returns `Ok(None)` instead of `unresolved_frame` when
    /// no attribute matches, so callers can try nested field prefix fallback on `df["s.f"]`.
    fn column_in_plan_opt(&self, name: &[String], id: i64) -> Result<Option<&Attr>> {
        check_names(name)?;
        let occurrences = self.occurrences(id, name)?;
        let mut found_vis: Vec<(&Attr, bool)> = vec![];
        let mut found_hid: Vec<(&Attr, bool)> = vec![];
        let mut pruned = false;
        for occurrence in occurrences {
            let (attr, from_meta) = match lookup(&occurrence.attrs, name)? {
                Some(a) => (a, false),
                None if name.len() > 1 => match lookup(&occurrence.metadata, name)? {
                    Some(a) => (a, true),
                    None => continue,
                },
                None => continue,
            };
            let in_output = self.output.iter().any(|a| a.id == attr.id);
            let in_hidden = self.using_hidden.iter().any(|a| a.id == attr.id);
            if !in_output && !in_hidden {
                if !occurrence.dropped_by_join {
                    pruned = true;
                }
            } else if in_output && !from_meta && !occurrence.was_hidden.contains(&attr.id) {
                if !found_vis.iter().any(|(f, _)| f.id == attr.id) {
                    found_vis.push((attr, occurrence.direct));
                }
            } else if !found_hid.iter().any(|(f, _)| f.id == attr.id) {
                found_hid.push((attr, occurrence.direct));
            }
        }
        let found = if !found_vis.is_empty() { &found_vis } else { &found_hid };
        let mut direct = found.iter().filter(|(_, d)| *d);
        match (found.as_slice(), direct.next(), direct.next()) {
            ([(attr, _)], ..) | ([_, _, ..], Some((attr, _)), None) => Ok(Some(attr)),
            ([], ..) if pruned => Err(unsupported("missing-reference", "pruned DataFrame column")),
            ([], ..) => Ok(None),
            _ => Err(ambiguous_frame(name)),
        }
    }

    /// Outcome of searching a single scope for a direct column or nested field prefix.
    /// `AmbiguousStop` stops ORDER BY fallback (matching original `order_input` behavior).
    fn resolve_in_slice_or_field(
        &self,
        scope: &[Attr],
        name: &[String],
        order_scope: bool,
        stop_on_ambiguous: bool,
        allow_scalar_fallback: bool,
    ) -> Result<(Option<(String, Expr)>, bool)> {
        enum Found<'a> {
            One(&'a Attr),
            None,
            Ambiguous,
        }
        let find = |target: &[String]| -> Result<Found<'_>> {
            if order_scope {
                check_names(scope.iter().map(|a| &a.name))?;
                let mut matches = scope.iter().filter(|a| matches_column(a, target));
                if let Some(first) = matches.next() {
                    if matches.all(|a| a.id == first.id) {
                        return Ok(Found::One(first));
                    }
                    return Ok(Found::Ambiguous);
                }
                Ok(Found::None)
            } else {
                Ok(match lookup(scope, target)? {
                    Some(a) => Found::One(a),
                    None => Found::None,
                })
            }
        };
        match find(name)? {
            Found::One(a) => {
                return Ok((
                    Some((name.last().cloned().unwrap_or_else(|| a.name.clone()), a.reference())),
                    false,
                ));
            }
            Found::Ambiguous if stop_on_ambiguous => return Ok((None, true)),
            Found::Ambiguous | Found::None => {}
        }
        if name.len() >= 2 {
            let split = if name.len() >= 3 {
                match find(&name[..2])? {
                    Found::One(a) => Some((a, &name[2..])),
                    Found::Ambiguous if stop_on_ambiguous => return Ok((None, true)),
                    _ => match find(&name[..1])? {
                        Found::One(a) => Some((a, &name[1..])),
                        Found::Ambiguous if stop_on_ambiguous => return Ok((None, true)),
                        _ => None,
                    },
                }
            } else {
                match find(&name[..1])? {
                    Found::One(a) => Some((a, &name[1..])),
                    Found::Ambiguous if stop_on_ambiguous => return Ok((None, true)),
                    _ => None,
                }
            };
            if let Some((base, fields)) = split {
                if base.ty == T::Null {
                    return Err(unsupported("field-extract", "nested field access"));
                }
                if !matches!(base.ty, T::Struct(_) | T::Map(..) | T::Array(..)) {
                    if allow_scalar_fallback {
                        return Ok((None, false));
                    }
                    return Err(plain_analysis(
                        "INVALID_EXTRACT_BASE_FIELD_TYPE",
                        [
                            format!("\"{}\"", base.name),
                            format!("\"{}\"", types::spark_sql_type(&base.ty)),
                        ],
                    ));
                }
                let expr = extract_fields(base.reference(), base.name.clone(), fields, &self.rules.ctx)?;
                return Ok((Some((fields.last().cloned().unwrap_or_default(), expr)), false));
            }
        }
        Ok((None, false))
    }

    // Resolve names against the node named by Connect. Unary ancestors can
    // remove an id but cannot recreate it, even with the same alias.
    fn column(&self, name: &[String], plan: Option<i64>) -> Result<Option<&Attr>> {
        check_names(name)?;
        let Some(id) = plan else {
            if self.sql_order {
                // ResolveReferencesInSort tries the output first. A duplicate
                // alias cannot bind there, so retry on this SELECT's input,
                // then (for qualified names only) its live USING/NATURAL metadata.
                let mut scopes: Vec<&[Attr]> = vec![&self.output, &self.order_input];
                if name.len() > 1 {
                    scopes.push(&self.using_hidden);
                }
                for scope in scopes {
                    check_names(scope.iter().map(|a| &a.name))?;
                    let mut matches = scope.iter().filter(|a| matches_column(a, name));
                    if let Some(first) = matches.next() {
                        if matches.all(|a| a.id == first.id) {
                            return Ok(Some(first));
                        }
                        if !std::ptr::eq(scope, self.output.as_slice()) {
                            return Ok(None);
                        }
                    }
                }
                return Ok(None);
            }
            if let Some(found) = lookup(&self.output, name)? {
                return Ok(Some(found));
            }
            if !self.qualify_fallback.is_empty()
                && let Some(found) = lookup(&self.qualify_fallback, name)?
            {
                return Ok(Some(found));
            }
            // Spark marks USING/NATURAL hidden columns qualifiedAccessOnly:
            // unqualified names never resolve against hidden metadata.
            if name.len() > 1 {
                return lookup(&self.using_hidden, name);
            }
            return Ok(None);
        };
        // ColumnResolutionHelper: resolve in every occurrence of the plan,
        // preferring normal candidates over ones that are currently hidden or
        // passed through a USING/NATURAL hide boundary. Metadata entries are
        // qualifiedAccessOnly (e.g. `j["b.k"]`), while an original DataFrame's
        // own `attrs` remain reachable by unqualified name (`b["k"]`).
        let occurrences = self.occurrences(id, name)?;
        let mut found_vis: Vec<(&Attr, bool)> = vec![];
        let mut found_hid: Vec<(&Attr, bool)> = vec![];
        let mut pruned = false;
        for occurrence in occurrences {
            let (attr, from_meta) = match lookup(&occurrence.attrs, name)? {
                Some(a) => (a, false),
                None if name.len() > 1 => match lookup(&occurrence.metadata, name)? {
                    Some(a) => (a, true),
                    None => continue,
                },
                None => continue,
            };
            let in_output = self.output.iter().any(|a| a.id == attr.id);
            let in_hidden = self.using_hidden.iter().any(|a| a.id == attr.id);
            if !in_output && !in_hidden {
                if !occurrence.dropped_by_join {
                    pruned = true;
                }
            } else if in_output && !from_meta && !occurrence.was_hidden.contains(&attr.id) {
                if !found_vis.iter().any(|(f, _)| f.id == attr.id) {
                    found_vis.push((attr, occurrence.direct));
                }
            } else if !found_hid.iter().any(|(f, _)| f.id == attr.id) {
                found_hid.push((attr, occurrence.direct));
            }
        }
        let found = if !found_vis.is_empty() { &found_vis } else { &found_hid };
        let mut direct = found.iter().filter(|(_, d)| *d);
        match (found.as_slice(), direct.next(), direct.next()) {
            ([(attr, _)], ..) | ([_, _, ..], Some((attr, _)), None) => Ok(Some(attr)),
            ([], ..) if pruned => Err(unsupported("missing-reference", "pruned DataFrame column")),
            ([], ..) => Err(unresolved_frame(name)),
            _ => Err(ambiguous_frame(name)),
        }
    }

    fn attr(&mut self, name: String, ty: T, nullable: bool) -> Result<Attr> {
        Ok(Attr { id: self.budget.id()?, name, ty, nullable, qualifier: None })
    }
    fn leaf(&mut self, leaf: Leaf, fields: Vec<Attr>) -> Result<()> {
        if self.input.is_some() {
            return Err(Status::internal("duplicate stage input"));
        }
        self.input = Some(Input::Leaf(leaf));
        self.output = fields;
        Ok(())
    }
    fn range(&mut self, start: i64, end: i64, step: i64, partitions: Option<i32>) -> Result<()> {
        if step == 0 {
            return Err(crate::errors::zero_range_step());
        }
        if partitions.is_some_and(|n| n <= 0) {
            return Err(unsupported("range-arity", "invalid partition count"));
        }
        let count = place::range_rows(start, end, step);
        if (count.min(1000) as i64).checked_mul(step).is_none()
            || count > i64::MAX as u64
            || i64::try_from(start as i128 + count as i128 * step as i128).is_err()
        {
            return Err(unsupported("range-overflow", "range endpoint or stride exceeds signed long"));
        }
        let id = self.attr("id".into(), T::Long, false)?;
        self.leaf(Leaf::Range { id: id.id, start, end, step, partitions }, vec![id])
    }
    fn local(&mut self, data: Option<bytes::Bytes>, schema: Option<Vec<ir::Field>>) -> Result<()> {
        let mut rows = 0;
        let mut ranges = Vec::new();
        let physical = data
            .as_deref()
            .map(|d| {
                StreamReader::try_new(d, None).and_then(|mut r| {
                    let schema = r.schema();
                    // The IPC stream is already in memory. Accumulate exact bounds
                    // across all batches in the existing schema/cardinality pass.
                    ranges.resize(schema.fields().len(), LocalBounds::AllNull);
                    for batch in &mut r {
                        let batch = batch?;
                        rows += batch.num_rows() as u64;
                        for ((range, column), field) in
                            ranges.iter_mut().zip(batch.columns()).zip(schema.fields())
                        {
                            local_bounds(column.as_ref(), field.data_type(), range);
                        }
                    }
                    Ok(schema)
                })
            })
            .transpose()
            .map_err(crate::err)?;
        let mut fields = schema.unwrap_or_default();
        if let Some(s) = physical {
            let inferred = s
                .fields()
                .iter()
                .map(|f| {
                    if let arrow_schema::DataType::Timestamp(unit, _) = f.data_type()
                        && *unit != arrow_schema::TimeUnit::Microsecond
                    {
                        return Err(unsupported("local", "timestamp precision requires microseconds"));
                    }
                    Ok(ir::Field {
                        name: f.name().clone(),
                        ty: types::from_arrow(f.data_type())?,
                        nullable: f.is_nullable(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if fields.is_empty() {
                fields = inferred
            } else if !fields.iter().map(|f| &f.ty).eq(inferred.iter().map(|f| &f.ty)) {
                return Err(unsupported("local", "declared schema needs conversion"));
            }
        }
        if fields.is_empty() {
            if rows == 0 {
                // Empty 0-column LocalRelation returned by SQL DDL commands (CREATE TEMP VIEW / DROP VIEW).
                return self.leaf(Leaf::Empty(vec![]), vec![]);
            }
            return Err(unsupported("local", "empty local schema"));
        }
        let mut attrs = vec![];
        for f in &fields {
            if !self.rules.ctx.time_type_enabled && types::contains_time(&f.ty) {
                return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
            }
            if types::contains_temporal_foundation(&f.ty) || types::contains_calendar_interval(&f.ty) {
                return Err(unsupported("type", "interval/time in LocalRelation"));
            }
            if !matches!(
                f.ty,
                T::Boolean
                    | T::Byte
                    | T::Short
                    | T::Int
                    | T::Long
                    | T::Float
                    | T::Double
                    | T::String
                    | T::Date
                    | T::Timestamp
            ) && !(matches!(f.ty, T::Decimal(..)) && aggregate::key_type(&f.ty))
                && !matches!(&f.ty,T::Array(t,_) if matches!(**t,T::Double|T::Float|T::Int|T::Long))
            {
                return Err(unsupported("local", "unproved import type"));
            }
            attrs.push(self.attr(f.name.clone(), f.ty.clone(), f.nullable)?);
        }
        let ord = self.budget.id()?;
        ranges.resize(fields.len(), LocalBounds::Unknown);
        let ranges = ranges
            .into_iter()
            .zip(&fields)
            .map(|(range, field)| match range {
                LocalBounds::AllNull if types::is_integral(&field.ty) => LocalBounds::Values(0, 0),
                _ => range,
            })
            .collect();
        let import = ImportId(self.imports.len());
        self.leaf(
            Leaf::Local { import, rows, ranges, columns: attrs.iter().map(|a| a.id).collect(), ord },
            attrs,
        )?;
        self.imports.push(Import { data: data.map(|b| b.to_vec()), fields });
        Ok(())
    }
    fn values(&mut self, rows: Vec<Vec<E>>) -> Result<()> {
        // Taken before the cells bind: a subquery in one names its own inline tables.
        let inline_names = std::mem::take(&mut self.inline_names);
        self.hof.begin(rows.iter().flatten());
        let mut rows = rows
            .iter()
            .map(|r| {
                r.iter()
                    .map(|e| {
                        // A cell's label is never a column name, so a TIMESTAMP literal needs
                        // no session-zone wall clock (which the IANA horizon bounds).
                        if let E::Literal(l @ L::Timestamp(_)) = e {
                            return Expr::lit(l.clone());
                        }
                        let (label, x) = self.expr(e)?;
                        // Spark evaluates literal DIV in inline tables before pruning.
                        if self.rules.ctx.mode == Mode::Ansi
                            && let E::Function { name, args, .. } = e
                            && name.eq_ignore_ascii_case("div")
                            && matches!(args.as_slice(), [E::Literal(L::Int(_)), E::Literal(L::Int(0))])
                        {
                            return Err(plain_analysis(
                                "INVALID_INLINE_TABLE.FAILED_SQL_EXPRESSION_EVALUATION",
                                [format!("\"{label}\"")],
                            ));
                        }
                        Ok(x)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let width = rows.first().map_or(0, Vec::len);
        if width == 0
            || rows.iter().any(|r| r.len() != width || r.iter().any(|e| !e.foldable() || e.fallible()))
        {
            return Err(unsupported("local", "non-literal VALUES"));
        }
        let mut attrs = vec![];
        for i in 0..width {
            let cells: Vec<&T> = rows.iter().map(|r| &r[i].ty).collect();
            let column = inline_names.get(i).cloned().unwrap_or_else(|| format!("col{}", i + 1));
            let t = match collation::inline_table_type(&cells, &column)? {
                Some(t) => t,
                None => rows.iter().try_fold(T::Null, |t, r| {
                    scalar::collection_common_type(&t, &r[i].ty, false)
                        .ok_or_else(|| unsupported("local", "VALUES types"))
                })?,
            };
            for row in &mut rows {
                if row[i].ty == T::Null {
                    row[i] = Expr::null(t.clone())
                }
                if row[i].ty != t {
                    let decimal = matches!(t, T::Decimal(..)) && types::can_upcast(&row[i].ty, &t);
                    let complex_compat = matches!(
                        (&row[i].ty, &t),
                        (T::Array(..), T::Array(..))
                            | (T::Map(..), T::Map(..))
                            | (T::Struct(_), T::Struct(_))
                    );
                    let temporal_compat = types::temporal_widens_to(&row[i].ty, &t);
                    if !decimal
                        && !complex_compat
                        && !temporal_compat
                        && !(types::is_integral(&row[i].ty) && matches!(t, T::Long | T::Float | T::Double))
                    {
                        return Err(unsupported("local", "mixed VALUES types"));
                    }
                    row[i] = types::implicit_cast(row[i].clone(), &t, &self.rules.ctx)?;
                }
            }
            attrs.push(self.attr(format!("col{}", i + 1), t, rows.iter().any(|r| r[i].nullable))?);
        }
        let ord = self.budget.id()?;
        self.leaf(Leaf::Values { columns: attrs.iter().map(|a| a.id).collect(), ord, rows }, attrs)
    }
    #[inline(never)]
    fn source(&mut self, node: Node, id: Option<i64>, sort: Option<Sort>) -> Result<()> {
        match node {
            // Check at the leaf, before any expression binds. Providers report
            // their own reader-specific configuration errors.
            Node::Range { .. }
            | Node::TableFunction { .. }
            | Node::LocalRelation { .. }
            | Node::Values(_)
            | Node::Table { .. }
            | Node::Empty { .. }
            | Node::Project { input: None, .. }
                if self
                    .conf
                    .get("spark.sql.caseSensitive")
                    .is_some_and(|v| !v.eq_ignore_ascii_case("false")) =>
            {
                return Err(unsupported("configuration", "spark.sql.caseSensitive"));
            }
            Node::Range { start, end, step, partitions } => self.range(start, end, step, partitions)?,
            Node::TableFunction { name, args } if name.eq_ignore_ascii_case("range") => {
                let v = args.iter().map(number).collect::<Result<Vec<_>>>()?;
                match v.as_slice() {
                    [_, _, 0, ..] => return Err(plain_analysis("FAILED_FUNCTION_CALL", ["`range`".into()])),
                    [end] => self.range(0, *end, 1, None)?,
                    [start, end] => self.range(*start, *end, 1, None)?,
                    [start, end, step] => self.range(*start, *end, *step, None)?,
                    [start, end, step, n] => self.range(
                        *start,
                        *end,
                        *step,
                        Some(
                            i32::try_from(*n)
                                .map_err(|_| unsupported("range-arity", "invalid partition count"))?,
                        ),
                    )?,
                    _ => return Err(unsupported("range-arity", "range arguments")),
                }
            }
            Node::LocalRelation { data, schema } => self.local(data, schema)?,
            Node::Values(rows) => self.values(rows)?,
            Node::Project { input: None, exprs } => {
                self.leaf(Leaf::One, vec![])?;
                return self.unary(Unary::Project(exprs), id, sort);
            }
            Node::Distinct { .. } => return Err(unsupported("multi", "subset deduplication requires FIRST")),
            Node::SetOp { .. } | Node::WithCtes { .. } => {
                return Err(unsupported("multi", "set or CTE"));
            }
            Node::Files(raw) => self.scan(ScanKey::Files(raw))?,
            Node::Table { name } => {
                if let [single] = name.as_slice()
                    && let Some(entry) = self.lookup_cte(single).cloned()
                {
                    let mut id_map: HashMap<Id, Id> = HashMap::new();
                    let mut attrs = Vec::with_capacity(entry.output.len());
                    for a in &entry.output {
                        let id = match id_map.entry(a.id) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                *e.insert(self.budget.id()?)
                            }
                        };
                        attrs.push(Attr {
                            id,
                            name: a.name.clone(),
                            ty: a.ty.clone(),
                            nullable: a.nullable,
                            qualifier: Some(single.clone()),
                        });
                    }
                    self.leaf(Leaf::CteRef { id: entry.id, columns: attrs.clone() }, attrs)?;
                } else {
                    self.scan(ScanKey::Table(name))?;
                }
            }
            Node::Drop { .. } => return Err(unsupported("drop-column", "DataFrame.drop")),
            Node::Rename { .. } => return Err(unsupported("rename-column", "withColumnsRenamed")),
            Node::LateralView { .. } => return Err(unsupported("lateral-view", "lateral view")),
            Node::RepartitionByColumn { .. } => {
                return Err(unsupported("partition-columns", "repartition by columns"));
            }
            Node::TableFunction { name, .. } => return Err(unsupported("table-function", name)),
            Node::Empty { one_row: true } => self.leaf(Leaf::One, vec![])?,
            Node::Empty { one_row: false } => self.leaf(Leaf::Empty(vec![]), vec![])?,
            _ => return Err(Status::internal("unstripped unary operator")),
        }
        self.finish_node(id, sort, false)
    }

    fn unary(&mut self, op: Unary, id: Option<i64>, mut sort: Option<Sort>) -> Result<()> {
        let direct = matches!(op, Unary::Project(_) | Unary::Qualify(_));
        self.hof.begin(op.exprs());
        if !matches!(op, Unary::Qualify(_)) {
            self.last_had_window = false;
            self.last_window_refs.clear();
        }
        match op {
            Unary::Project(exprs) => {
                if exprs.iter().any(aggregate::contains) {
                    let order = sort.take();
                    self.deferring(|this| this.aggregate(vec![], exprs, false, None, false, order, id))?;
                } else {
                    self.deferring(|this| this.project(exprs, false))?;
                }
            }
            Unary::WithColumns(exprs) => {
                self.project(exprs, true)?;
            }
            Unary::Alias(name, columns) => {
                check_names([&name])?;
                self.order_input.clear();
                self.dropped_agg_inputs.clear();
                // Aliasing a relation replaces its qualifier scope and drops
                // any inner USING/NATURAL hidden columns.
                self.using_hidden.clear();
                if !columns.is_empty() {
                    self.rename(columns)?;
                    // Spark lowers an explicit table column alias list `t(c1, c2)`
                    // into distinct column definitions. Allocate fresh ids for any
                    // repeated definition so `(SELECT id, id) l(id, x)` has
                    // pairwise-distinct ids without adding empty projects on VALUES.
                    let mut seen = std::collections::HashSet::with_capacity(self.output.len());
                    let mut items = vec![];
                    for attr in &mut self.output {
                        if !seen.insert(attr.id) {
                            let id = self.budget.id()?;
                            items.push((id, attr.reference()));
                            attr.id = id;
                        }
                    }
                    if !items.is_empty() {
                        self.ops.push(Op::Let(Binding::Project(items)));
                    }
                }
                for c in &mut self.output {
                    c.qualifier = Some(name.clone())
                }
            }
            Unary::ToDf(names) => {
                self.hidden.extend(self.output.iter().cloned());
                // Spark ToDf lowers to Project, which inherits child metadataOutput.
                self.rename(names)?;
                let mut items = vec![];
                for attr in &mut self.output {
                    let id = self.budget.id()?;
                    items.push((id, attr.reference()));
                    attr.id = id;
                    attr.qualifier = None;
                }
                self.ops.push(Op::Let(Binding::Project(items)));
            }
            Unary::Filter(cond) => {
                if aggregate::contains(&cond) {
                    return Err(self.invalid_aggregate("Filter", &cond)?);
                }
                if window::contains(&cond) {
                    return Err(scalar::FuncKind::Window.reject("expression"));
                }
                let (name, x) = self.expr(&cond)?;
                self.filter(name, x)?;
            }
            Unary::Qualify(cond) => {
                if aggregate::contains(&cond) {
                    return Err(self.invalid_aggregate("Qualify", &cond)?);
                }
                let select_had_window = std::mem::replace(&mut self.last_had_window, false);
                let window_refs = std::mem::take(&mut self.last_window_refs);
                let saved_output = self.output.clone();
                // Spark Analyzer.scala:4375-4453:
                // - When SELECT contains a window (`select_had_window == true`), ExtractWindowExpressions
                //   inserts `Project -> Window -> Child` where Window retains ONLY the input/grouping
                //   columns referenced by window expressions (plus SELECT outputs). Distinct ids with
                //   the same name among those retained columns and SELECT outputs trigger
                //   `AMBIGUOUS_REFERENCE`, while unreferenced input columns are NOT retained by Window
                //   (only non-shadowed input columns remain reachable as fallback).
                // - When SELECT has no window, QUALIFY resolves `order_input` (and rejects dropped
                //   pre-agg inputs with `UNRESOLVED_COLUMN`), falling back to non-shadowed SELECT aliases.
                let mut qualify_scope = Vec::new();
                let mut qualify_fallback = Vec::new();
                if select_had_window {
                    for inp in &self.order_input {
                        if window_refs.contains(&inp.id) {
                            qualify_scope.push(inp.clone());
                        }
                    }
                    for sel in &saved_output {
                        if !qualify_scope.iter().any(|a| a.id == sel.id) {
                            qualify_scope.push(sel.clone());
                        }
                    }
                    // Fallback: `self.order_input` is searched ONLY when `qualify_scope` has no
                    // match — so unqualified SELECT aliases shadow bare input names, while
                    // qualified input refs (`t.x`) and duplicate unshadowed input columns
                    // (`t(x, x, y)`) still resolve / report `AMBIGUOUS_REFERENCE`.
                    qualify_fallback.extend(self.order_input.iter().cloned());
                } else {
                    qualify_scope.extend(self.order_input.iter().cloned());
                    for sel in &saved_output {
                        if !self.order_input.iter().any(|a| a.name.eq_ignore_ascii_case(&sel.name))
                            && !self
                                .dropped_agg_inputs
                                .iter()
                                .any(|n| n.eq_ignore_ascii_case(&sel.name))
                        {
                            qualify_scope.push(sel.clone());
                        }
                    }
                }
                self.output = qualify_scope;
                let prev_qualify_fallback = std::mem::replace(&mut self.qualify_fallback, qualify_fallback);
                let prev_allow = self.allow_window;
                let prev_pending = std::mem::take(&mut self.pending_windows);
                self.allow_window = true;
                let res = self.expr(&cond);
                self.allow_window = prev_allow;
                let extracted_windows = std::mem::replace(&mut self.pending_windows, prev_pending);
                self.qualify_fallback = prev_qualify_fallback;
                self.output = saved_output;
                let (name, x) = res?;
                if !select_had_window && extracted_windows.is_empty() {
                    return Err(plain_analysis("QUALIFY_REQUIRES_WINDOW_FUNCTION", []));
                }
                if !extracted_windows.is_empty() {
                    self.emit_window_stages(extracted_windows);
                }
                self.filter(name, x)?;
            }
            Unary::Limit(limit, offset) => {
                let count =
                    limit.map(u64::try_from).transpose().map_err(|_| negative("LIMIT", limit.unwrap()))?;
                let offset =
                    u64::try_from(offset.unwrap_or(0)).map_err(|_| negative("OFFSET", offset.unwrap()))?;
                let skip = match self.ops.last() {
                    Some(Op::Limit { count: None, offset: skip, .. }) if offset == 0 => *skip,
                    _ => offset,
                };
                if count.is_some_and(|n| n.saturating_add(skip) > i32::MAX as u64) {
                    return Err(analysis(
                        "SUM_OF_LIMIT_AND_OFFSET_EXCEEDS_MAX_INT",
                        [count.unwrap().to_string(), skip.to_string()],
                    ));
                }
                self.ops.push(Op::Limit { count, offset, order: vec![] });
            }
            Unary::Aggregate(group, aggs, keep_group, having, group_by_all) => {
                let defer_window_agg_sort = !group_by_all
                    && !group.is_empty()
                    && aggs.iter().any(window::contains)
                    && sort.as_ref().is_some_and(|(o, _)| {
                        o.iter().any(|k| aggregate::contains(&k.expr))
                            && !o.iter().any(|k| window::contains(&k.expr))
                    });
                let post_sort = if defer_window_agg_sort { sort.take() } else { None };
                // The deferred sort keys also resolve below the SQL SELECT list.
                let select = (post_sort.is_some() && !keep_group)
                    .then(|| (self.output.clone(), group.clone(), aggs.clone()));
                let order = sort.take();
                self.deferring(|this| this.aggregate(group, aggs, keep_group, having, group_by_all, order, id))?;
                if let Some((order, sql_ordinals)) = post_sort {
                    self.validate_post_window_order(&order, sql_ordinals, select)?;
                }
            }
            Unary::Distinct => self.distinct()?,
            Unary::Pass => {}
        }
        self.finish_node(id, sort, direct)
    }

    fn finish_node(&mut self, id: Option<i64>, sort: Option<Sort>, direct: bool) -> Result<()> {
        if let Some(id) = id {
            self.budget.charge(self.output.len() + self.using_hidden.len())?;
            if !self.plan_ids.insert(id) {
                return Err(unsupported("multi", "duplicate plan_id"));
            }
            self.plans.insert(
                id,
                vec![Occurrence {
                    attrs: self.output.clone(),
                    metadata: self.using_hidden.clone(),
                    was_hidden: self.using_hidden.iter().map(|a| a.id).collect(),
                    direct: false,
                    dropped_by_join: false,
                    ambiguous_star: false,
                }],
            );
        }
        if let Some((order, sql_ordinals)) = sort {
            self.sort(order, sql_ordinals, direct)?;
        }
        Ok(())
    }

    /// Validates ORDER BY containing aggregate functions on top of an Aggregate+Window query.
    ///
    /// In Spark, `ExtractWindowExpressions` runs before `ResolveAggregateFunctions` can push
    /// ORDER BY aggregates into `Aggregate`, yielding `Sort(Project(Window(Aggregate)))`.
    /// Consequently:
    /// 1. An ORDER BY position outside the SELECT list raises `ORDER_BY_POS_OUT_OF_RANGE`.
    /// 2. Column references in ORDER BY resolve against the SELECT outputs, then the attributes
    ///    `Window` receives, then grouping attributes of the relation
    ///    (`ColumnResolutionHelper.resolveExprsAndAddMissingAttrs`); the first column left
    ///    unresolved raises `UNRESOLVED_COLUMN.WITH_SUGGESTION`.
    /// 3. If all column references resolve, every aggregate expression across all ORDER BY keys
    ///    is reported via `UNSUPPORTED_EXPR_FOR_OPERATOR` (`operator = "Sort"`).
    ///
    /// `select` is the relation output, GROUP BY list and SELECT list of a SQL aggregate.
    fn validate_post_window_order(
        &mut self,
        order: &[ir::SortOrder],
        sql_ordinals: bool,
        select: Option<(Vec<Attr>, Vec<E>, Vec<E>)>,
    ) -> Result<()> {
        let unproved = || unsupported("window-call", "aggregate in ORDER BY with window function");
        if !self.last_had_window {
            return Err(unproved());
        }
        if sql_ordinals {
            let size = self.output.len();
            for k in order {
                if let E::Literal(L::Int(n)) = &k.expr
                    && !usize::try_from(*n).is_ok_and(|n| (1..=size).contains(&n))
                {
                    return Err(plain_analysis("ORDER_BY_POS_OUT_OF_RANGE", [n.to_string(), size.to_string()]));
                }
            }
        }
        let Some((input, group, items)) = select else { return Err(unproved()) };
        // The columns of a lambda body are not collected below.
        fn has_lambda(e: &E) -> bool {
            match e {
                E::Lambda { .. } => true,
                E::Alias { expr, .. }
                | E::MultiAlias { expr, .. }
                | E::Cast { expr, .. }
                | E::InSubquery { expr, .. }
                | E::NamedArg { value: expr, .. } => has_lambda(expr),
                E::Function { args, filter, .. } => args.iter().chain(filter.as_deref()).any(has_lambda),
                E::Window { function, spec, .. } => {
                    has_lambda(function)
                        || spec.partition.iter().chain(spec.order.iter().map(|o| &o.expr)).any(has_lambda)
                }
                _ => false,
            }
        }
        if order.iter().any(|k| has_lambda(&k.expr)) {
            return Err(unproved());
        }

        fn collect_columns<'a>(e: &'a E, out: &mut Vec<(&'a [String], Option<i64>)>) {
            match e {
                E::Column { name, plan_id } => out.push((name.as_slice(), *plan_id)),
                E::Alias { expr, .. }
                | E::MultiAlias { expr, .. }
                | E::Cast { expr, .. }
                | E::InSubquery { expr, .. } => collect_columns(expr, out),
                E::NamedArg { value, .. } => collect_columns(value, out),
                E::Function { args, filter, .. } => {
                    for a in args {
                        collect_columns(a, out);
                    }
                    if let Some(f) = filter {
                        collect_columns(f, out);
                    }
                }
                _ => {}
            }
        }
        // Columns `ExtractWindowExpressions` hands to `Window` as plain attributes: a bare
        // window argument, partition or order key, and any column outside the window
        // expressions and aggregate calls of a SELECT item that has a window function.
        fn exposed<'a>(e: &'a E, out: &mut Vec<&'a [String]>) {
            match e {
                E::Column { name, plan_id: None } => out.push(name),
                E::Alias { expr, .. } | E::Cast { expr, .. } => exposed(expr, out),
                E::Function { args, .. }
                    if !aggregate::contains(e) || args.iter().any(aggregate::contains) =>
                {
                    args.iter().for_each(|a| exposed(a, out));
                }
                E::Window { function, spec, .. } => {
                    let call = match &**function {
                        E::Function { args, filter, .. } => Some(args.iter().chain(filter.as_deref())),
                        _ => None,
                    };
                    let spec = spec.partition.iter().chain(spec.order.iter().map(|o| &o.expr));
                    for a in call.into_iter().flatten().chain(spec) {
                        if matches!(a, E::Column { .. }) {
                            exposed(a, out);
                        }
                    }
                }
                _ => {}
            }
        }
        // One candidate by name; several candidates and struct field paths are not modeled.
        let find = |scope: &[Attr], name: &[String]| -> Result<Option<Attr>> {
            check_names(name)?;
            let mut matches = scope.iter().filter(|a| matches_column(a, name));
            let first = matches.next().cloned();
            if name.len() > 2
                || matches.next().is_some()
                || name.len() == 2 && scope.iter().any(|a| a.name.eq_ignore_ascii_case(&name[0]))
            {
                return Err(unproved());
            }
            Ok(first)
        };

        let mut cols = Vec::new();
        for k in order {
            collect_columns(&k.expr, &mut cols);
        }
        let mut window_inputs = Vec::new();
        for item in items.iter().filter(|e| window::contains(e)) {
            exposed(item, &mut window_inputs);
        }
        // `None`: a grouping expression that is not an attribute. An ordinal or alias key
        // would need the SELECT item it names.
        let grouping: Option<Vec<Option<Id>>> = group
            .iter()
            .map(|g| match g {
                E::Column { name, plan_id: None } => {
                    find(&input, name).ok().flatten().map(|a| Some(a.id))
                }
                E::Column { .. } | E::Literal(_) | E::Alias { .. } => None,
                _ => Some(None),
            })
            .collect();

        // The Sort input: SELECT outputs plus every attribute Spark adds for a sort key.
        let mut scope = self.output.clone();
        let mut pending: Vec<(usize, Attr, bool)> = Vec::new();
        let mut missing = None;
        for (i, (name, plan_id)) in cols.iter().enumerate() {
            if plan_id.is_some() {
                return Err(unproved());
            }
            if find(&scope, name)?.is_some() {
                continue;
            }
            let Some(attr) = find(&input, name)? else {
                missing.get_or_insert(i);
                continue;
            };
            // Catalyst renames a resolved attribute to the written spelling; only identical
            // spellings are proven.
            let mut below_window = false;
            for written in &window_inputs {
                if find(&input, written)?.is_some_and(|a| a.id == attr.id) {
                    if written.last() != Some(&attr.name) {
                        return Err(unproved());
                    }
                    below_window = true;
                }
            }
            let exact = name.last() == Some(&attr.name);
            if !below_window {
                pending.push((i, attr, exact));
            } else if exact {
                scope.push(attr);
            } else {
                return Err(unproved());
            }
        }
        // `Aggregate` accepts the columns found only in its child when all of them are
        // grouping attributes, and none of them otherwise.
        if let Some((first, ..)) = pending.first() {
            let keys = grouping.ok_or_else(unproved)?;
            if !pending.iter().all(|(_, a, _)| keys.contains(&Some(a.id))) {
                missing = Some(missing.map_or(*first, |i: usize| i.min(*first)));
            } else if pending.iter().all(|(.., exact)| *exact) {
                for (_, attr, _) in pending {
                    if !scope.iter().any(|a| a.id == attr.id) {
                        scope.push(attr);
                    }
                }
            } else {
                return Err(unproved());
            }
        }
        if let Some(i) = missing {
            // `Attr` does not tell an unaliased subquery, whose hidden qualifier takes part in
            // the ordering, from a relation without any qualifier.
            if input.iter().any(|a| a.qualifier.as_deref().is_none_or(|q| q == "__auto_generated_subquery_name")) {
                return Err(unproved());
            }
            let name = cols[i].0;
            let proposal = similar_columns(name, &scope).ok_or_else(unproved)?;
            return Err(analysis(
                "UNRESOLVED_COLUMN.WITH_SUGGESTION",
                [format!("`{}`", name.join("`.`")), proposal],
            ));
        }

        let prev_sql_order = self.sql_order;
        self.sql_order = true;

        let saved_output = std::mem::replace(&mut self.output, scope);
        let mut proved = Some(vec![]);
        for k in order {
            if let Some(list) = &mut proved
                && self.sort_key_aggregates(&k.expr, false, list).is_none()
            {
                proved = None;
            }
        }
        self.output = saved_output;
        if let Some(list) = proved.filter(|list| !list.is_empty()) {
            self.sql_order = prev_sql_order;
            return Err(analysis("UNSUPPORTED_EXPR_FOR_OPERATOR", ["Sort".into(), list.join(", ")]));
        }

        // Phase 2: collect all aggregate expressions across all sort keys.
        let agg_keys: Vec<E> = order
            .iter()
            .filter(|k| aggregate::contains(&k.expr))
            .map(|k| k.expr.clone())
            .collect();
        if agg_keys.is_empty() {
            self.sql_order = prev_sql_order;
            return Err(unsupported(
                "window-call",
                "aggregate in ORDER BY with window function",
            ));
        }
        // ponytail: `invalid_aggregate("Sort", ...)` discards the synthetic `and` label and
        // collects every aggregate call across all operands into `invalidExprSqls`.
        let folded = agg_keys
            .into_iter()
            .reduce(|acc, next| E::Function {
                name: "and".into(),
                args: vec![acc, next],
                distinct: false,
                filter: None,
            })
            .unwrap();
        let saved_output = self.output.clone();
        for a in &self.order_input {
            if !self.output.iter().any(|o| o.id == a.id) {
                self.output.push(a.clone());
            }
        }
        let diag = self.invalid_aggregate("Sort", &folded);
        self.output = saved_output;
        self.sql_order = prev_sql_order;
        match diag {
            Ok(status) => Err(status),
            Err(_) => Err(unsupported(
                "window-call",
                "aggregate in ORDER BY with window function",
            )),
        }
    }

    /// Appends `toSQLExpr` of every aggregate call in one sort key, in Catalyst `collect`
    /// order. `None` unless the key is proven to pass Spark's type checks.
    fn sort_key_aggregates(&mut self, e: &E, operand: bool, out: &mut Vec<String>) -> Option<()> {
        match e {
            E::Function { name, args, distinct, filter }
                if aggregate::contains(e)
                    && !args.iter().chain(filter.as_deref()).any(aggregate::contains) =>
            {
                let name = name.to_ascii_lowercase();
                let [arg] = args.as_slice() else { return None };
                let label = if name == "count"
                    && !*distinct
                    && matches!(arg, E::Star { target: None, plan_id: None })
                {
                    "1".to_string()
                } else {
                    let (label, x) = self.bind_expr(arg, None).ok()?;
                    let typed = match name.as_str() {
                        "count" => !*distinct || aggregate::groupable_key_type(&x.ty),
                        "sum" | "avg" | "min" | "max" => types::is_numeric(&x.ty),
                        _ => false,
                    };
                    if !typed || x.produces_draw() {
                        return None;
                    }
                    label
                };
                let mut sql = format!("{name}({}{label})", if *distinct { "DISTINCT " } else { "" });
                if let Some(pred) = filter {
                    let (text, x) = self.expr(pred).ok()?;
                    if window::contains(pred) || x.ty != T::Boolean || x.produces_draw() {
                        return None;
                    }
                    sql.push_str(&format!(" FILTER (WHERE {text})"));
                }
                out.push(format!("\"{sql}\""));
                Some(())
            }
            E::Function { name, args, distinct: false, filter: None }
                if matches!(name.as_str(), "+" | "-" | "*") && args.len() == 2 =>
            {
                args.iter().try_for_each(|a| self.sort_key_aggregates(a, true, out))
            }
            E::Column { .. } => {
                let (_, x) = self.bind_expr(e, None).ok()?;
                let typed =
                    if operand { types::is_numeric(&x.ty) } else { aggregate::orderable_key_type(&x.ty) };
                typed.then_some(())
            }
            E::Literal(L::Int(_)) => Some(()),
            _ => None,
        }
    }
    fn sort(&mut self, order: Vec<ir::SortOrder>, sql_ordinals: bool, direct: bool) -> Result<()> {
        self.hof.begin(order.iter().map(|k| &k.expr));
        if !direct && sql_ordinals {
            self.order_input.clear();
        }
        self.sql_order = sql_ordinals;
        let prev_forbid = self.forbid_subquery;
        self.forbid_subquery = true;
        let mut keys = vec![];
        let mut lets = vec![];
        let mut needed = std::collections::HashSet::new();
        let ordinal_error =
            |i: i64, size: usize| analysis("ORDER_BY_POS_OUT_OF_RANGE", [i.to_string(), size.to_string()]);
        let loop_res: Result<()> = (|| {
        for k in order {
            if aggregate::contains(&k.expr) {
                return Err(self.invalid_aggregate("Sort", &k.expr)?);
            }
            let ordinal = match k.expr {
                E::Literal(L::Int(n)) => Some(
                    usize::try_from(i64::from(n) - 1)
                        .map_err(|_| ordinal_error(n.into(), self.output.len()))?,
                ),
                _ => None,
            };
            let (id, key_ty, key_label) = if let Some(i) = ordinal {
                let a = self.output.get(i).ok_or_else(|| ordinal_error(i as i64 + 1, self.output.len()))?;
                (a.id, a.ty.clone(), a.name.clone())
            } else {
                if let E::Column { name, plan_id: None } = &k.expr {
                    if name.iter().any(|part| !part.is_ascii()) {
                        return Err(unsupported("case-collision", "non-ASCII column name"));
                    }
                    let has_match = |parts: &[String]| {
                        self.output
                            .iter()
                            .chain(&self.order_input)
                            .chain(self.using_hidden.iter().filter(|_| parts.len() > 1))
                            .any(|a| matches_column(a, parts))
                            || self.hidden.iter().any(|a| matches_column(a, parts))
                    };
                    let resolved = has_match(name)
                        || (name.len() >= 2 && has_match(&name[..1]))
                        || (name.len() >= 3 && has_match(&name[..2]));
                    if !resolved {
                        return Err(unsupported("sort-key", "unresolved sort key"));
                    }
                }
                // Connect can also order by an unselected input of
                // the immediately preceding Project.
                let (label, x) = if !sql_ordinals
                    && direct
                    && let E::Column { name, plan_id: None } = &k.expr
                    && self.column(name, None)?.is_none()
                    && let Some(attr) = lookup(&self.order_input, name)?
                {
                    (attr.name.clone(), attr.reference())
                } else {
                    self.expr(&k.expr)?
                };
                let x_ty = x.ty.clone();
                x.refs(&mut needed);
                let id = if let Some(id) = x.id() {
                    id
                } else {
                    let id = self.budget.id()?;
                    lets.push(Op::slot(id, x));
                    id
                };
                (id, x_ty, label)
            };
            let id = if types::contains_collation(&key_ty) {
                let key = Expr { kind: Kind::Ref(id), ty: key_ty.clone(), nullable: true };
                match collation::sort_key(key, &self.rules.ctx)? {
                    Some(key) => {
                        let id = self.budget.id()?;
                        lets.push(Op::slot(id, key));
                        id
                    }
                    None => id,
                }
            } else {
                id
            };
            // Here rather than only in `check_plan`: an unused CTE or a `typeof` argument is
            // dropped from the plan before the final walk sees its sort.
            if types::contains_calendar_interval(&key_ty) {
                return Err(unsupported("type", "INTERVAL in ORDER BY"));
            }
            // Sorting would order the DECIMAL carrier; ordering is not audited.
            if types::contains_timestamp_nanos(&key_ty) {
                return Err(unsupported("type", "nanosecond timestamp sort key"));
            }
            if types::contains_map(&key_ty) {
                let dir = if k.desc { "DESC" } else { "ASC" };
                let nulls = if k.nulls_first.unwrap_or(!k.desc) { "NULLS FIRST" } else { "NULLS LAST" };
                return Err(analysis(
                    "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
                    [
                        format!("\"{key_label} {dir} {nulls}\""),
                        "`sortorder`".into(),
                        format!("\"{}\"", types::spark_sql_type(&key_ty)),
                    ],
                ));
            }
            keys.push(SortKey { id, desc: k.desc, first: k.nulls_first.unwrap_or(!k.desc) });
        }
        Ok(())
        })();
        self.forbid_subquery = prev_forbid;
        self.sql_order = false;
        loop_res?;
        // Add missing attributes to the child once, before any
        // private keys. Stage.output remains the SELECT list.
        if let Some(Op::Let(Binding::Project(items))) = self.ops.last_mut() {
            for c in self.order_input.iter().chain(&self.using_hidden) {
                if needed.contains(&c.id) && !items.iter().any(|(id, _)| *id == c.id) {
                    items.push((c.id, c.reference()));
                }
            }
        }
        self.ops.extend(lets);
        self.ops.push(Op::Sort(keys));
        Ok(())
    }
    fn scan(&mut self, key: ScanKey) -> Result<()> {
        let bound = key.bind(self.conf.as_ref(), self.evidence, &mut self.budget)?;
        let (leaf, attrs) = bound.into_leaf();
        self.leaf(leaf, attrs)
    }
    fn rename(&mut self, names: Vec<String>) -> Result<()> {
        check_names(&names)?;
        if names.len() != self.output.len() {
            return Err(unsupported("rename-arity", "rename arity"));
        }
        for (a, n) in self.output.iter_mut().zip(names) {
            a.name = n
        }
        Ok(())
    }
    fn project(&mut self, exprs: Vec<E>, extend: bool) -> Result<()> {
        // Generator output aliases can be visible even to earlier siblings.
        // Keep normal input-column precedence and reject only unresolved uses.
        for e in &exprs {
            let (expr, names) = match e {
                E::Alias { expr, name } => (expr, std::slice::from_ref(name)),
                E::MultiAlias { expr, names } => (expr, names.as_slice()),
                _ => continue,
            };
            check_names(names)?;
            if let E::Function { name, .. } = expr.as_ref()
                && scalar::is_generator(name)
            {
                self.generator_aliases.extend_from_slice(names);
            }
        }
        let mut out = if extend { self.output.clone() } else { vec![] };
        let mut items = vec![];
        if extend {
            check_names(out.iter().map(|a| &a.name))?;
            let mut names = std::collections::HashSet::new();
            for e in &exprs {
                if let E::Alias { name, .. } = e
                    && !names.insert(name.to_lowercase())
                {
                    return Err(analysis("COLUMN_ALREADY_EXISTS", [format!("`{name}`")]));
                }
            }
        }
        let prev_allow_window = self.allow_window;
        let prev_pending_windows = std::mem::take(&mut self.pending_windows);
        self.allow_window = exprs.iter().any(window::contains);
        if self.allow_window && exprs.iter().any(expr_contains_generator) {
            self.allow_window = prev_allow_window;
            self.pending_windows = prev_pending_windows;
            return Err(unsupported("window-call", "generator alongside window function"));
        }
        let (mut held, mut stop) = (None, None);
        let loop_res: Result<()> = (|| {
        for e in exprs {
            if let E::Star { target, plan_id } = e {
                check_names(target.iter().flatten())?;
                if let Some(plan) = plan_id {
                    // A DataFrame star denotes the complete original output,
                    // in its original order, even through a later projection.
                    // Spark names the unresolved star by its expression SQL.
                    let star = ["unresolveddataframestar()".to_string()];
                    let original = self.original(plan, &star)?;
                    for attr in original {
                        if !self.is_live(attr.id) {
                            return Err(unresolved_frame(&star));
                        }
                        out.push(attr.clone());
                    }
                    continue;
                }
                let mut found = false;
                if let Some(t) = &target {
                    // Qualified `t.*` expands hidden USING/NATURAL keys of `t`
                    // before its remaining visible columns (Spark 4.3.0).
                    for c in self.using_hidden.iter().chain(&self.output) {
                        if matches!(t.as_slice(), [q] if c.qualifier.as_ref().is_some_and(|n| n.eq_ignore_ascii_case(q))) {
                            found = true;
                            out.push(c.clone());
                        }
                    }
                    // Struct star expansion (`struct_col.*`): expand fields in declaration order.
                    if !found
                        && let Some(col_attr) = self.column(t, plan_id)?.cloned()
                        && let T::Struct(fields) = col_attr.ty.clone()
                    {
                        found = true;
                        for (ord, f) in fields.iter().enumerate() {
                            let extracted = Func::StructExtract.definition().bind_with(
                                vec![col_attr.reference()],
                                Params {
                                    options: vec![("ord".into(), ord.to_string())],
                                    ..Params::default()
                                },
                                &self.rules.ctx,
                            )?;
                            let a = self.attr(f.name.clone(), extracted.ty.clone(), extracted.nullable)?;
                            items.push((a.id, extracted));
                            out.push(a);
                        }
                    }
                } else {
                    for c in &self.output {
                        found = true;
                        out.push(c.clone());
                    }
                }
                if !found {
                    if target.is_some() {
                        return Err(analysis(
                            "CANNOT_RESOLVE_STAR_EXPAND",
                            [
                                target.unwrap().join("."),
                                self.output.iter().map(|a| a.name.clone()).collect::<Vec<_>>().join(", "),
                            ],
                        ));
                    }
                    return Err(unsupported("star", "unresolved star"));
                }
                continue;
            }
            let (label, x) = match self.expr(&e) {
                Ok(v) => v,
                Err(err) if self.hold_check_error(&err, &mut stop) => {
                    aggregate::hold(&mut held, err);
                    continue;
                }
                Err(err) => return Err(err),
            };
            let name = project_name(&e, label);
            let direct_col = if let E::Column { name: parts, plan_id } = &e
                && matches!(x.kind, Kind::Ref(_))
            {
                match plan_id {
                    Some(pid) if self.plans.contains_key(pid) => {
                        self.column_in_plan_opt(parts, *pid)?.cloned()
                    }
                    Some(_) => None,
                    None => self.column(parts, None)?.cloned(),
                }
            } else {
                None
            };
            let is_field_extract = matches!(&e, E::Column { name: parts, .. } if parts.len() >= 2)
                && direct_col.is_none()
                && !matches!(x.kind, Kind::OuterRef { .. });
            if matches!(e, E::Alias { .. }) || is_field_extract {
                self.lateral.push(name.clone());
            }
            let attr = if let Some(mut attr) = direct_col {
                // A plan-qualified reference carries the original node's qualifier.
                attr.name = name;
                attr
            } else {
                let a = self.attr(name, x.ty.clone(), x.nullable)?;
                items.push((a.id, x));
                a
            };
            let mut replaced = false;
            if extend {
                for c in out.iter_mut().filter(|a| a.name.eq_ignore_ascii_case(&attr.name)) {
                    *c = attr.clone();
                    if replaced {
                        c.id = self.budget.id()?;
                        items.push((c.id, attr.reference()));
                    }
                    replaced = true;
                }
            }
            if !replaced {
                out.push(attr)
            }
        }
        held.clone().map_or(Ok(()), Err)
        })()
        .map_err(|e| aggregate::after_held(held, e));
        if let Err(e) = &loop_res {
            self.stop_at_unresolved(stop, e);
        }
        self.allow_window = prev_allow_window;
        let extracted_windows = std::mem::replace(&mut self.pending_windows, prev_pending_windows);
        loop_res?;
        self.last_had_window = !extracted_windows.is_empty();
        self.last_window_refs = collect_window_refs(&extracted_windows, &items);
        if !extracted_windows.is_empty() {
            self.emit_window_stages(extracted_windows);
        }
        for c in &out {
            if !items.iter().any(|(i, _)| *i == c.id) {
                items.push((c.id, c.reference()))
            }
        }
        if out.is_empty() {
            return Err(unsupported("empty-project", "zero-width projection"));
        }
        self.lateral.clear();
        self.generator_aliases.clear();
        let previous = std::mem::replace(&mut self.output, out);
        // Spark Project inherits child metadataOutput minus any column now in
        // this Project's output (SQL subqueries wrap in Alias, which clears it).
        self.using_hidden.retain(|a| !self.output.iter().any(|o| o.id == a.id));
        self.hidden.extend(previous.iter().filter(|a| !self.output.iter().any(|o| o.id == a.id)).cloned());
        self.order_input = previous;
        self.dropped_agg_inputs.clear();
        self.ops.push(Op::Let(Binding::Project(items)));
        Ok(())
    }

    fn filter(&mut self, name: String, x: Expr) -> Result<()> {
        if x.ty != T::Boolean {
            let expr = format!(r#""{name}""#);
            let ty = format!(r#""{}""#, types::spark_sql_type(&x.ty));
            return Err(analysis("DATATYPE_MISMATCH.FILTER_NOT_BOOLEAN", [expr.clone(), expr, ty]));
        }
        self.ops.push(Op::Filter(x));
        Ok(())
    }

    fn expr(&mut self, e: &E) -> Result<(String, Expr)> {
        self.scoped_expr(e, None)
    }

    #[inline(never)]
    fn scoped_to_char_call(
        &mut self,
        name: &str,
        args: &[E],
        mut group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        if args.len() != 2 {
            return Err(plain_analysis(
                "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                [
                    format!("`{name}`"),
                    "2".into(),
                    args.len().to_string(),
                    "https://spark.apache.org/docs/latest".into(),
                ],
            ));
        }
        let (n0, x0) = self.scoped_expr(&args[0], group.as_deref_mut())?;
        if matches!(x0.ty, T::Date | T::Timestamp | T::TimestampNtz | T::Time(..)) {
            let (n1, x1) = self.scoped_expr(&args[1], group.as_deref_mut())?;
            let (fa, fp) = Func::DateFormat.definition().extract(vec![x0, x1])?;
            let expr = Func::DateFormat.definition().bind_with(fa, fp, &self.rules.ctx)?;
            return Ok((format!("date_format({n0}, {n1})"), expr));
        }
        if matches!(x0.ty, T::Null | T::Byte | T::Short | T::Int | T::Long | T::Decimal(..)) {
            let (n1, x1) = self.scoped_expr(&args[1], group.as_deref_mut())?;
            let (fa, fp) = Func::ToCharNum.definition().extract(vec![x0, x1])?;
            let expr = Func::ToCharNum.definition().bind_with(fa, fp, &self.rules.ctx)?;
            return Ok((format!("to_char({n0}, {n1})"), expr));
        }
        Err(unsupported("function-name", format!("unbound Scalar {name}")))
    }

    fn scoped_expr(&mut self, e: &E, group: Option<&mut aggregate::Grouping>) -> Result<(String, Expr)> {
        self.bind_expr(e, group)
    }

    #[inline(never)]
    fn bind_struct_call(
        &mut self,
        args: &[E],
        mut group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        let mut bound_args = Vec::with_capacity(args.len());
        let mut field_specs = Vec::with_capacity(args.len());
        let mut arg_labels = Vec::with_capacity(args.len());
        for (i, arg_ir) in args.iter().enumerate() {
            match arg_ir {
                E::Alias { name: alias_name, expr: inner } => {
                    let (inner_label, x) = self.scoped_expr(inner, group.as_deref_mut())?;
                    field_specs.push(crate::ir::Field {
                        name: alias_name.clone(),
                        ty: x.ty.clone(),
                        nullable: x.nullable,
                    });
                    arg_labels.push(format!("{inner_label} AS {alias_name}"));
                    bound_args.push(x);
                }
                E::Column { name: parts, .. } | E::LambdaVar(parts) => {
                    let (col_label, x) = self.scoped_expr(arg_ir, group.as_deref_mut())?;
                    let fname = parts
                        .last()
                        .cloned()
                        .unwrap_or_else(|| format!("col{}", i + 1));
                    field_specs.push(crate::ir::Field {
                        name: fname,
                        ty: x.ty.clone(),
                        nullable: x.nullable,
                    });
                    arg_labels.push(col_label);
                    bound_args.push(x);
                }
                other => {
                    let (expr_label, x) = self.scoped_expr(other, group.as_deref_mut())?;
                    // Spark `CreateStruct` derives field name from ExtractValue:
                    // - `GetStructField` / `GetArrayStructFields` -> requested field name (case-preserving)
                    // - `GetMapValue` with literal string key -> key string
                    let derived_name = match &x.kind {
                        Kind::Call(bc, inner_args)
                            if matches!(
                                bc.def.id,
                                Func::StructExtract | Func::ArrayStructExtract
                            ) =>
                        {
                            bc.params
                                .options
                                .iter()
                                .find(|(k, _)| k == "name")
                                .map(|(_, v)| v.clone())
                                .or_else(|| {
                                    let base = inner_args.first()?;
                                    let ord = bc
                                        .params
                                        .options
                                        .iter()
                                        .find(|(k, _)| k == "ord")
                                        .and_then(|(_, v)| v.parse::<usize>().ok())?;
                                    match &base.ty {
                                        T::Struct(fields) => fields.get(ord).map(|f| f.name.clone()),
                                        T::Array(elem, _) => match elem.as_ref() {
                                            T::Struct(fields) => {
                                                fields.get(ord).map(|f| f.name.clone())
                                            }
                                            _ => None,
                                        },
                                        _ => None,
                                    }
                                })
                                .unwrap_or_else(|| format!("col{}", i + 1))
                        }
                        Kind::Call(bc, inner_args)
                            if bc.def.id == Func::Subscript
                                && inner_args.len() == 2
                                && matches!(inner_args[0].ty, T::Map(..)) =>
                        {
                            if let Some((_, raw_k)) =
                                bc.params.options.iter().find(|(k, _)| k == "key_name")
                            {
                                raw_k.clone()
                            } else if let Kind::Lit(L::String(k)) = &inner_args[1].kind {
                                k.clone()
                            } else {
                                format!("col{}", i + 1)
                            }
                        }
                        _ => format!("col{}", i + 1),
                    };
                    field_specs.push(crate::ir::Field {
                        name: derived_name,
                        ty: x.ty.clone(),
                        nullable: x.nullable,
                    });
                    arg_labels.push(expr_label);
                    bound_args.push(x);
                }
            }
        }
        let label = format!("struct({})", arg_labels.join(", "));
        let options = field_specs.into_iter().map(|f| ("field".into(), f.name)).collect();
        let expr = Func::Struct.definition().bind_with(
            bound_args,
            Params { options, ..Params::default() },
            &self.rules.ctx,
        )?;
        Ok((label, expr))
    }

    #[inline(never)]
    fn bind_named_struct_call(
        &mut self,
        args: &[E],
        mut group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        if args.len() % 2 != 0 {
            return Err(plain_analysis(
                "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                [
                    "`named_struct`".into(),
                    "2n (n > 0)".into(),
                    args.len().to_string(),
                    "https://spark.apache.org/docs/latest".into(),
                ],
            ));
        }
        let mut all_labels = Vec::with_capacity(args.len());
        let mut all_exprs = Vec::with_capacity(args.len());
        for arg_ir in args {
            let (l, x) = self.scoped_expr(arg_ir, group.as_deref_mut())?;
            all_labels.push(l);
            all_exprs.push(x);
        }
        let label = format!("named_struct({})", all_labels.join(", "));
        let mut bad = Vec::new();
        let mut null_key: Option<String> = None;
        let mut field_specs = Vec::with_capacity(args.len() / 2);
        let mut val_exprs = Vec::with_capacity(args.len() / 2);
        for i in (0..all_exprs.len()).step_by(2) {
            let k = &all_exprs[i];
            // Spark takes any foldable string as a field name; one under a collation is not
            // evaluated here.
            if matches!(k.ty, T::CollatedString(_)) {
                return Err(unsupported("collation", "collated string in a named_struct field name"));
            }
            if !k.foldable() || k.ty != T::String {
                bad.push(format!("\"{}\"", all_labels[i]));
            } else if matches!(k.kind, Kind::Lit(L::Null(_))) && null_key.is_none() {
                null_key = Some(all_labels[i].clone());
            }
        }
        if !bad.is_empty() {
            return Err(analysis(
                "DATATYPE_MISMATCH.CREATE_NAMED_STRUCT_WITHOUT_FOLDABLE_STRING",
                [format!("\"{label}\""), format!("[{}]", bad.join(", "))],
            ));
        }
        if let Some(null_lbl) = null_key {
            return Err(analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_NULL",
                [format!("\"{label}\""), format!("\"{null_lbl}\"")],
            ));
        }
        for i in (0..all_exprs.len()).step_by(2) {
            let k = &all_exprs[i];
            let v = &all_exprs[i + 1];
            let fname = match &k.kind {
                Kind::Lit(L::String(s)) => s.clone(),
                _ => {
                    return Err(unsupported(
                        "constant-argument",
                        "non-literal foldable named_struct field name",
                    ));
                }
            };
            field_specs.push(crate::ir::Field {
                name: fname,
                ty: v.ty.clone(),
                nullable: v.nullable,
            });
            val_exprs.push(v.clone());
        }
        let options = field_specs.into_iter().map(|f| ("field".into(), f.name)).collect();
        let expr = Func::Struct.definition().bind_with(
            val_exprs,
            Params { options, ..Params::default() },
            &self.rules.ctx,
        )?;
        Ok((label, expr))
    }

    #[inline(never)]
    fn bind_arrays_zip_marked(
        &mut self,
        args: &[E],
        group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        let (label, x) = self.bind_arrays_zip_call(args, group)?;
        let fold = spark_fold("arrays_zip", 0, false, &x.ty);
        Ok((label, apply_spark_fold(x, fold, &self.rules.ctx)?))
    }

    fn bind_arrays_zip_call(
        &mut self,
        args: &[E],
        mut group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        let mut bound_args = Vec::with_capacity(args.len());
        let mut arg_labels = Vec::with_capacity(args.len());
        let mut options = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let (expr_label, x) = self.scoped_expr(arg, group.as_deref_mut())?;
            let derived = match arg {
                E::Column { name, .. } | E::LambdaVar(name) => {
                    name.last().cloned().unwrap_or_else(|| i.to_string())
                }
                E::Alias { name, .. } => name.clone(),
                E::Function { name, args: fargs, .. } if name == "$dot" && fargs.len() == 2 => {
                    match &fargs[1] {
                        E::Literal(L::String(f)) => f.clone(),
                        _ => i.to_string(),
                    }
                }
                _ => match &x.kind {
                    Kind::Call(b, _)
                        if matches!(b.def.id, Func::StructExtract | Func::ArrayStructExtract) =>
                    {
                        b.params
                            .options
                            .iter()
                            .find(|(k, _)| k == "name")
                            .map(|(_, v)| v.clone())
                            .unwrap_or_else(|| i.to_string())
                    }
                    Kind::Call(b, cargs)
                        if b.def.id == Func::Subscript
                            && cargs.len() == 2
                            && matches!(cargs[0].ty, T::Map(..)) =>
                    {
                        match &cargs[1].kind {
                            Kind::Lit(L::String(k)) => k.clone(),
                            _ => i.to_string(),
                        }
                    }
                    _ => i.to_string(),
                },
            };
            options.push(("field".into(), derived));
            arg_labels.push(expr_label);
            bound_args.push(x);
        }
        let label = format!("arrays_zip({})", arg_labels.join(", "));
        let expr = Func::ArraysZip.definition().bind_with(
            bound_args,
            Params { options, ..Params::default() },
            &self.rules.ctx,
        )?;
        Ok((label, expr))
    }

    #[inline(never)]
    fn bind_time_extract(
        &mut self,
        args: &[E],
        group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        let E::Literal(L::String(field)) = &args[0] else {
            return Err(unsupported("sql-expr", "extract field"));
        };
        let (src_name, src_expr) = self.scoped_expr(&args[1], group)?;
        if !matches!(src_expr.ty, T::Time(..)) {
            return Err(unsupported("sql-expr", "extract on non-TIME expression"));
        }
        if !self.rules.ctx.time_type_enabled {
            return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
        }
        let canonical = match field.to_ascii_uppercase().as_str() {
            "HOUR" | "H" | "HOURS" | "HR" | "HRS" => "HOUR",
            "MINUTE" | "M" | "MIN" | "MINS" | "MINUTES" => "MINUTE",
            "SECOND" | "S" | "SEC" | "SECONDS" | "SECS" => "SECOND",
            _ => {
                return Err(analysis(
                    "INVALID_EXTRACT_FIELD",
                    [format!("`{field}`"), format!("\"{src_name}\"")],
                ));
            }
        };
        let out = Func::TimeExtract.definition().bind_with(
            vec![src_expr],
            Params {
                options: vec![("field".into(), canonical.into())],
                ..Params::default()
            },
            &self.rules.ctx,
        )?;
        // Spark rewrites the TIME form to the same replaced function as `hour(time)`.
        let fold = spark_fold(&canonical.to_ascii_lowercase(), 1, true, &out.ty);
        let out = apply_spark_fold(out, fold, &self.rules.ctx)?;
        Ok((format!("extract({} FROM {src_name})", field.to_ascii_uppercase()), out))
    }

    /// Bind a typed literal with 7-9 fractional digits. With the feature off Spark floors it
    /// to the microsecond type; with it on an LTZ literal resolves through the session zone.
    fn bind_timestamp_nanos_literal(&mut self, l: &L, group: Option<&mut aggregate::Grouping>) -> Result<(String, Expr)> {
        use crate::spark_kernels::{SparkZone, ZoneConvError, days_from_civil, resolve_spark_zone};
        let (nanos, precision) = match l {
            L::TimestampNanos { nanos, precision, .. } | L::LocalTimestampNanos { nanos, precision } => {
                (*nanos, *precision)
            }
            _ => return Err(Status::internal("not a nanosecond timestamp literal")),
        };
        let micros = i64::try_from(nanos.div_euclid(1000))
            .map_err(|_| Status::internal("nanosecond timestamp literal outside the micros range"))?;
        let sub = nanos.rem_euclid(1000);
        if !self.rules.ctx.timestamp_nanos_enabled {
            let micro = match l {
                L::TimestampNanos { ntz: true, .. } => L::TimestampNtz(micros),
                L::TimestampNanos { .. } => L::Timestamp(micros),
                _ => L::LocalTimestamp(micros),
            };
            return self.bind_expr(&E::Literal(micro), group);
        }
        let zone = resolve_spark_zone(&self.rules.ctx.tz)
            .ok_or_else(|| unsupported("literal-zone", "unknown session zone for timestamp literal"))?;
        let zone_err = |e: ZoneConvError| {
            unsupported(
                "literal-zone",
                match e {
                    ZoneConvError::UnsupportedIanaRange => "timestamp outside the zone transition horizon",
                    ZoneConvError::Overflow => "timestamp outside timezone range",
                },
            )
        };
        let (instant, wall, ntz) = match l {
            L::TimestampNanos { ntz: true, .. } => (nanos, nanos, true),
            L::TimestampNanos { .. } => {
                let (y, m, d, h, min, sec, micro) = zone.utc_micros_to_local_checked(micros).map_err(zone_err)?;
                // The local wall clock of an extreme instant may not fit i64 micros.
                let wall_us = i128::from(days_from_civil(y, m, d)) * 86_400_000_000
                    + i128::from((h * 60 + min) * 60 + sec) * 1_000_000
                    + i128::from(micro);
                (nanos, wall_us * 1000 + sub, false)
            }
            _ => {
                let (y, m, d, h, min, sec, micro) = SparkZone::Fixed(0).utc_micros_to_local(micros);
                let instant = zone.local_to_utc_micros_checked(y, m, d, h, min, sec, micro).map_err(zone_err)?;
                if zone.utc_micros_to_local_checked(instant).ok() != Some((y, m, d, h, min, sec, micro)) {
                    return Err(unsupported("literal-zone", "timestamp in a daylight saving gap"));
                }
                (instant as i128 * 1000 + sub, nanos, false)
            }
        };
        let family = if ntz { "NTZ" } else { "LTZ" };
        let label = format!("TIMESTAMP_{family} '{}'", types::civil_ts_nanos(wall, precision));
        Ok((label, Expr::lit(L::TimestampNanos { nanos: instant, precision, ntz })?))
    }

    /// The error of a column `name` that is in none of `scope`, the input of its operator.
    /// A query with a higher-order call is refused unless the suggestions are Spark's
    /// (`proven` is whether `scope` is known to be all Spark searches).
    fn unresolved(&self, name: &[String], scope: &[Attr], proven: bool) -> Status {
        if !self.hof.any() || proven && scope.is_empty() {
            return unresolved_column(name, scope);
        }
        // See `sort`: a missing qualifier may be the hidden one of an unaliased subquery,
        // which Spark prints unless every candidate shares it.
        let hidden =
            |a: &Attr| a.qualifier.as_deref().is_none_or(|q| q == "__auto_generated_subquery_name");
        let unqualified = scope.len() == 1 && name.len() == 1 || !scope.iter().any(hidden);
        // Spark lists an attribute once, whatever names it is projected under: candidates
        // that differ only in case may be one attribute.
        // Quadratic, only on this error path; sort lowered names if scopes grow.
        let twice = |a: &Attr| scope.iter().filter(|b| b.name.eq_ignore_ascii_case(&a.name)).count() > 1;
        let proven = proven && unqualified && !scope.iter().any(twice);
        match similar_columns(name, scope).filter(|_| proven) {
            Some(proposal) => {
                analysis("UNRESOLVED_COLUMN.WITH_SUGGESTION", [format!("`{}`", name.join("`.`")), proposal])
            }
            None => unsupported("hof-eval", "column suggestions next to a higher-order function"),
        }
    }

    fn bind_expr(&mut self, e: &E, group: Option<&mut aggregate::Grouping>) -> Result<(String, Expr)> {
        self.hof.enter(&self.output);
        let bound = self.bind_expr_inner(e, group);
        self.hof.leave(bound.as_ref().err());
        bound
    }

    fn bind_expr_inner(&mut self, e: &E, mut group: Option<&mut aggregate::Grouping>) -> Result<(String, Expr)> {
        self.budget.charge(1)?;
        if let Some(g) = group.as_deref_mut()
            && let Some(slot) = self.group_slot(e, g)?
        {
            return Ok(slot);
        }
        match e {
            E::Column { name, plan_id } => {
                check_names(name)?;
                // Scope-first resolution: within each scope (innermost to outermost), try direct
                // column resolution AND nested struct/map/array field extraction before moving to
                // outer scopes (`ORDER BY` output before input; local subquery before outer).
                if let Some(pid) = *plan_id {
                    if self.plans.contains_key(&pid) || self.outer_scopes.is_empty() {
                        if let Some(a) = self.column_in_plan_opt(name, pid)?.cloned() {
                            return Ok((
                                name.last().cloned().unwrap_or_else(|| a.name.clone()),
                                a.reference(),
                            ));
                        }
                        if name.len() >= 2 {
                            let split = if name.len() >= 3
                                && let Some(a) = self.column_in_plan_opt(&name[..2], pid)?.cloned()
                            {
                                Some((a, &name[2..]))
                            } else if let Some(a) =
                                self.column_in_plan_opt(&name[..1], pid)?.cloned()
                            {
                                Some((a, &name[1..]))
                            } else {
                                None
                            };
                            if let Some((base, fields)) = split {
                                if base.ty == T::Null {
                                    return Err(unsupported("field-extract", "nested field access"));
                                }
                                if !matches!(base.ty, T::Struct(_) | T::Map(..) | T::Array(..)) {
                                    return Err(plain_analysis(
                                        "INVALID_EXTRACT_BASE_FIELD_TYPE",
                                        [
                                            format!("\"{}\"", base.name),
                                            format!("\"{}\"", types::spark_sql_type(&base.ty)),
                                        ],
                                    ));
                                }
                                let expr =
                                    extract_fields(base.reference(), base.name.clone(), fields, &self.rules.ctx)?;
                                return Ok((fields.last().cloned().unwrap_or_default(), expr));
                            }
                        }
                    }
                } else if self.sql_order {
                    if let (Some(res), _) =
                        self.resolve_in_slice_or_field(&self.output, name, true, false, true)?
                    {
                        return Ok(res);
                    }
                    let (res, stop) =
                        self.resolve_in_slice_or_field(&self.order_input, name, true, true, false)?;
                    if let Some(res) = res {
                        return Ok(res);
                    }
                    if !stop
                        && name.len() > 1
                        && let (Some(res), _) = self.resolve_in_slice_or_field(
                            &self.using_hidden,
                            name,
                            true,
                            true,
                            false,
                        )?
                    {
                        return Ok(res);
                    }
                } else {
                    if let (Some(res), _) =
                        self.resolve_in_slice_or_field(&self.output, name, false, false, false)?
                    {
                        return Ok(res);
                    }
                    if !self.qualify_fallback.is_empty()
                        && let (Some(res), _) = self.resolve_in_slice_or_field(
                            &self.qualify_fallback,
                            name,
                            false,
                            false,
                            false,
                        )?
                    {
                        return Ok(res);
                    }
                    if name.len() > 1
                        && let (Some(res), _) = self.resolve_in_slice_or_field(
                            &self.using_hidden,
                            name,
                            false,
                            false,
                            false,
                        )?
                    {
                        return Ok(res);
                    }
                }
                if !self.outer_scopes.is_empty()
                    && let Some(outer) = self.resolve_outer_column(name, *plan_id)?
                {
                    return Ok(outer);
                }
                if plan_id.is_some() {
                    // Re-run self.column to emit the exact Spark DataFrame error.
                    let _ = self.column(name, *plan_id)?;
                }
                if !self.sql_order && self.hidden.iter().any(|a| matches_column(a, name)) {
                    return Err(unsupported(
                        "missing-reference",
                        "expression needs a pruned input column",
                    ));
                }
                if let [n] = name.as_slice()
                    && self.generator_aliases.iter().any(|s| s.eq_ignore_ascii_case(n))
                {
                    return Err(scalar::FuncKind::Generator.reject(n));
                }
                if matches!(name.as_slice(), [n] if self.lateral.iter().any(|s| s.eq_ignore_ascii_case(n)))
                {
                    return Err(unsupported(
                        "lateral-alias",
                        "reference to an earlier select-list alias",
                    ));
                }
                // HAVING and ORDER BY are operators above the aggregate: they see its output.
                let above = group.as_deref().filter(|_| self.hof.any()).and_then(|g| g.above());
                let scope = above.unwrap_or(&self.output);
                // A query without FROM has nothing to suggest.
                let proven = if scope.is_empty() {
                    above.is_none()
                } else {
                    self.outer_scopes.is_empty() && !self.sql_order
                };
                Err(self.unresolved(name, scope, proven))
            }
            E::Alias { name, expr } => Ok((name.clone(), self.bind_expr(expr, group)?.1)),
            E::Literal(L::LocalTimestamp(us)) => {
                use crate::spark_kernels::{SparkZone, ZoneConvError, resolve_spark_zone};
                let zone = resolve_spark_zone(&self.rules.ctx.tz).ok_or_else(|| {
                    unsupported("literal-zone", "unknown session zone for timestamp literal")
                })?;
                // A local time needs the zone rules: refuse what they cannot prove (an IANA
                // zone past its transition horizon) rather than guess an offset.
                let (y, m, d, h, min, sec, micro) = SparkZone::Fixed(0).utc_micros_to_local(*us);
                let instant = zone.local_to_utc_micros_checked(y, m, d, h, min, sec, micro).map_err(|e| {
                    unsupported(
                        "literal-zone",
                        match e {
                            ZoneConvError::UnsupportedIanaRange => "timestamp outside the zone transition horizon",
                            ZoneConvError::Overflow => "timestamp outside timezone range",
                        },
                    )
                })?;
                if zone.utc_micros_to_local_checked(instant).ok() != Some((y, m, d, h, min, sec, micro)) {
                    return Err(unsupported("literal-zone", "timestamp in a daylight saving gap"));
                }
                let wall = types::civil_ts(*us);
                let label = wall.trim_end_matches('0').trim_end_matches('.');
                Ok((format!("TIMESTAMP '{label}'"), Expr::lit(L::Timestamp(instant))?))
            }
            E::Literal(l @ (L::TimestampNanos { .. } | L::LocalTimestampNanos { .. })) => {
                self.bind_timestamp_nanos_literal(l, group)
            }
            E::Literal(L::Null(ty)) if !self.rules.ctx.time_type_enabled && types::contains_time(ty) => {
                return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
            }
            // A Connect typed NULL reaches the output without passing a scalar binder, and
            // the complex output converter has no calendar interval child.
            E::Literal(L::Null(ty)) if types::is_complex(ty) && types::contains_calendar_interval(ty) => {
                return Err(unsupported("type", "INTERVAL inside complex types"));
            }
            E::Literal(l) => {
                let name = match l {
                    L::Timestamp(us) => {
                        // Only the column label depends on the zone here; the instant is exact.
                        let zone = crate::spark_kernels::resolve_spark_zone(&self.rules.ctx.tz)
                            .ok_or_else(|| unsupported("literal-zone", "unknown timestamp zone"))?;
                        let (y, m, d, h, min, sec, micro) = zone.utc_micros_to_local_checked(*us).map_err(|_| {
                            unsupported("literal-zone", "timestamp label outside the zone transition horizon")
                        })?;
                        let days = crate::spark_kernels::days_from_civil(y, m, d);
                        let wall = format!("{} {h:02}:{min:02}:{sec:02}.{micro:06}", types::civil_date(days));
                        format!("TIMESTAMP '{}'", wall.trim_end_matches('0').trim_end_matches('.'))
                    }
                    L::TimestampNtz(us) => {
                        let wall = types::civil_ts(*us);
                        format!("TIMESTAMP_NTZ '{}'", wall.trim_end_matches('0').trim_end_matches('.'))
                    }
                    _ => scalar::literal_sql(l)?,
                };
                Ok((name, Expr::lit(l.clone())?))
            }
            E::Interval(_) => Err(unsupported("type", "standalone interval")),
            E::Cast { expr, to, mode, .. } => {
                if !self.rules.ctx.time_type_enabled && types::contains_time(to) {
                    return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
                }
                if !self.rules.ctx.timestamp_nanos_enabled && types::contains_timestamp_nanos(to) {
                    return Err(ir::timestamp_nanos_not_enabled());
                }
                let (label, x) = self.scoped_expr(expr, group)?;
                let ctx = &self.rules.ctx;
                let mut params = Params::target(to.clone());
                params.eval_mode = match mode {
                    ir::EvalMode::Ansi => Some(Mode::Ansi),
                    ir::EvalMode::Legacy => Some(Mode::Legacy),
                    ir::EvalMode::Try => Some(Mode::Try),
                    ir::EvalMode::Unspecified => None,
                };
                let op = if params.mode(ctx) == Mode::Try { "TRY_CAST" } else { "CAST" };
                let _names = scalar::ArgSqlScope::enter("cast", std::slice::from_ref(&x), std::slice::from_ref(&label));
                let name = if matches!(to, T::Array(..) | T::Map(..) | T::Struct(_)) {
                    label
                } else {
                    format!("{op}({label} AS {})", types::spark_sql_type(to))
                };
                Ok((name, Func::Cast.definition().bind_with(vec![x], params, ctx)?))
            }
            E::Function { name, args, distinct: false, filter: None } => {
                let id = higher_order::call_id(name);
                let name = name.to_ascii_lowercase();
                if higher_order::is_higher_order(&name) || args.iter().any(|a| matches!(a, E::Lambda { .. })) {
                    return self.bind_higher_order(id, &name, args, group);
                }
                // An operand the DATE fast path below bound without using it: the general
                // path takes it from here, since binding it again doubles the work per level
                // of a chained `x + interval + interval ...`.
                let mut prebound: Option<(usize, String, Expr)> = None;
                if matches!(name.as_str(), "+" | "-")
                    && args.len() == 2
                    && (matches!(
                        args[0],
                        E::Interval(_)
                            | E::Literal(L::YearMonthInterval { .. } | L::DayTimeInterval { .. })
                    ) || matches!(
                        args[1],
                        E::Interval(_)
                            | E::Literal(L::YearMonthInterval { .. } | L::DayTimeInterval { .. })
                    ))
                {
                    let is_iv_lit = |e: &E| {
                        matches!(
                            e,
                            E::Interval(_)
                                | E::Literal(
                                    L::YearMonthInterval { .. } | L::DayTimeInterval { .. }
                                )
                        )
                    };
                    let extract_date_iv = |e: &E| -> Option<ir::IntervalKind> {
                        match e {
                            E::Interval(iv) => Some(*iv),
                            E::Literal(L::YearMonthInterval { months, start, end }) => {
                                let unit = match (start, end) {
                                    (ir::YearMonthField::Year, ir::YearMonthField::Year) => {
                                        ir::YearMonthUnit::Year
                                    }
                                    (ir::YearMonthField::Month, ir::YearMonthField::Month) => {
                                        ir::YearMonthUnit::Month
                                    }
                                    _ => ir::YearMonthUnit::YearToMonth,
                                };
                                Some(ir::IntervalKind::YearMonth { months: *months, unit })
                            }
                            E::Literal(L::DayTimeInterval {
                                micros,
                                start: ir::DayTimeField::Day,
                                end: ir::DayTimeField::Day,
                            }) => {
                                let days = *micros / 86_400_000_000;
                                i32::try_from(days).ok().map(ir::IntervalKind::Days)
                            }
                            _ => None,
                        }
                    };
                    let fmt_ym = |months: i32, unit: ir::YearMonthUnit| match unit {
                        ir::YearMonthUnit::Year => format!("INTERVAL '{}' YEAR", months / 12),
                        ir::YearMonthUnit::Month => format!("INTERVAL '{months}' MONTH"),
                        ir::YearMonthUnit::YearToMonth => {
                            let sign = if months < 0 { "-" } else { "" };
                            let abs = months.unsigned_abs();
                            format!("INTERVAL '{sign}{}-{}' YEAR TO MONTH", abs / 12, abs % 12)
                        }
                    };
                    let date_iv_pair = match (name.as_str(), &args[0], &args[1]) {
                        ("+", date_ir, iv_ir) | ("+", iv_ir, date_ir)
                            if !is_iv_lit(date_ir) && is_iv_lit(iv_ir) =>
                        {
                            Some((false, date_ir, iv_ir))
                        }
                        ("-", date_ir, iv_ir) if !is_iv_lit(date_ir) && is_iv_lit(iv_ir) => {
                            Some((true, date_ir, iv_ir))
                        }
                        _ => None,
                    };
                    if let Some((is_sub, date_ir, iv_ir)) = date_iv_pair
                        && let Some(iv) = extract_date_iv(iv_ir)
                    {
                        let (date_name, date_expr) = self.scoped_expr(date_ir, group.as_deref_mut())?;
                        if date_expr.ty == T::Date {
                            let ctx = &self.rules.ctx;
                            return match iv {
                                ir::IntervalKind::Days(d) => {
                                    let (label, func) = if is_sub {
                                        (
                                            format!(
                                                "date_add({date_name}, (- extractansiintervaldays(INTERVAL '{d}' DAY)))"
                                            ),
                                            Func::DateSub,
                                        )
                                    } else {
                                        (
                                            format!(
                                                "date_add({date_name}, extractansiintervaldays(INTERVAL '{d}' DAY))"
                                            ),
                                            Func::DateAdd,
                                        )
                                    };
                                    let expr = func.definition().bind_with(
                                        vec![date_expr, Expr::lit(L::Int(d))?],
                                        Params::default(),
                                        ctx,
                                    )?;
                                    Ok((label, expr))
                                }
                                ir::IntervalKind::YearMonth { months, unit } => {
                                    let op_ch = if is_sub { "-" } else { "+" };
                                    let label = format!("{date_name} {op_ch} {}", fmt_ym(months, unit));
                                    let months_expr = if is_sub {
                                        if let Some(neg) = months.checked_neg() {
                                            Expr::lit(L::Int(neg))?
                                        } else {
                                            let (start, end) = match unit {
                                                ir::YearMonthUnit::Year => (ir::YearMonthField::Year, ir::YearMonthField::Year),
                                                ir::YearMonthUnit::Month => (ir::YearMonthField::Month, ir::YearMonthField::Month),
                                                ir::YearMonthUnit::YearToMonth => (ir::YearMonthField::Year, ir::YearMonthField::Month),
                                            };
                                            let ym_lit = Expr::lit(L::YearMonthInterval { months, start, end })?;
                                            Func::Negative.definition().bind_with(
                                                vec![ym_lit],
                                                Params::default(),
                                                ctx,
                                            )?
                                        }
                                    } else {
                                        Expr::lit(L::Int(months))?
                                    };
                                    date_add_months(date_expr, months_expr, is_sub, ctx)
                                        .map(|expr| (label, expr))
                                }
                            };
                        }
                        let index = usize::from(!std::ptr::eq(date_ir, &args[0]));
                        prebound = Some((index, date_name, date_expr));
                    }
                }
                // Named function arguments (`param => expr`) rearrange into positional order
                // before evaluating arguments, matching Spark `NamedParametersSupport`.
                let rearranged_storage;
                let args: &[E] = if args.iter().any(|a| matches!(a, E::NamedArg { .. })) {
                    rearranged_storage = rearrange_named_args(&name, args)?;
                    &rearranged_storage
                } else {
                    args
                };
                if name == "$extract" && args.len() == 2 {
                    return self.bind_time_extract(args, group);
                }
                if name == "$dot" && args.len() == 2 {
                    let (base_label, base_expr) = self.scoped_expr(&args[0], group.as_deref_mut())?;
                    let E::Literal(L::String(field_name)) = &args[1] else {
                        return Err(Status::internal("$dot expects string literal field name"));
                    };
                    let out = extract_field(base_expr, &base_label, field_name, &self.rules.ctx)?;
                    return Ok((format!("{base_label}.{field_name}"), out));
                }
                if name == "struct" {
                    return self.bind_struct_call(args, group);
                }
                if name == "named_struct" {
                    return self.bind_named_struct_call(args, group);
                }
                if name == "arrays_zip" {
                    return self.bind_arrays_zip_marked(args, group);
                }
                if name == "format_string" && args.is_empty() {
                    return Err(plain_analysis(
                        "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                        [
                            "`format_string`".into(),
                            "> 0".into(),
                            "0".into(),
                            "https://spark.apache.org/docs/latest".into(),
                        ],
                    ));
                }
                // UUID has no scalar implementation yet, but its projection
                // would require the same materialization as an unseeded draw.
                if name == "uuid" && args.is_empty() && matches!(self.input, Some(Input::Leaf(Leaf::Scan(_))))
                {
                    return Err(unsupported("draw-scan", "uuid on a file scan"));
                }
                // DATEADD / DATE_ADD(3-arg) / TIMESTAMPADD and DATEDIFF / DATE_DIFF(3-arg) / TIMESTAMPDIFF / TIMEDIFF
                // take a bare unquoted datetime unit keyword as their first argument.
                if args.len() == 3
                    && matches!(
                        name.as_str(),
                        "date_add"
                            | "dateadd"
                            | "timestampadd"
                            | "date_diff"
                            | "datediff"
                            | "timestampdiff"
                            | "timediff"
                    )
                {
                    let is_add = matches!(name.as_str(), "date_add" | "dateadd" | "timestampadd");
                    let unit_opt = match &args[0] {
                        E::Column { name: parts, plan_id: None } | E::LambdaVar(parts) if parts.len() == 1 => {
                            let up = parts[0].to_ascii_uppercase();
                            let valid = match up.as_str() {
                                "YEAR" | "QUARTER" | "MONTH" | "WEEK" | "DAY" | "HOUR"
                                | "MINUTE" | "SECOND" | "MILLISECOND" | "MICROSECOND" => true,
                                "DAYOFYEAR" if is_add => true,
                                _ => false,
                            };
                            valid.then_some(up)
                        }
                        _ => None,
                    };
                    let Some(unit) = unit_opt else {
                        let invalid_val = match &args[0] {
                            E::Literal(L::String(s)) => format!("'{s}'"),
                            E::Column { name: parts, .. } | E::LambdaVar(parts) => parts.join("."),
                            _ => "invalid".into(),
                        };
                        return Err(crate::errors::frontend(
                            crate::errors::SparkExceptionKind::Parse,
                            "INVALID_PARAMETER_VALUE.DATETIME_UNIT",
                            [format!("`{name}`"), invalid_val, "`unit`".into()],
                        ));
                    };
                    let (n1, x1) = self.scoped_expr(&args[1], group.as_deref_mut())?;
                    let (n2, x2) = self.scoped_expr(&args[2], group.as_deref_mut())?;
                    let func = if is_add { Func::TimestampAdd } else { Func::TimestampDiff };
                    let canonical_fn = if is_add { "timestampadd" } else { "timestampdiff" };
                    let expr = func.definition().bind_with(
                        vec![x1, x2],
                        Params { literals: vec![(0, L::String(unit.clone()))], ..Params::default() },
                        &self.rules.ctx,
                    )?;
                    return Ok((format!("{canonical_fn}({unit}, {n1}, {n2})"), expr));
                }
                // to_char / to_varchar dispatch:
                // - Date/Timestamp/TimestampNtz -> date_format(x, fmt)
                // - Integral/Decimal/Null -> ToCharacter (to_char(x, fmt))
                if matches!(name.as_str(), "to_char" | "to_varchar") {
                    return self.scoped_to_char_call(&name, args, group);
                }
                // An unsupported aggregate or generator owns its argument
                // scope. Do not diagnose its inputs as ungrouped scalars.
                if group.is_some() && !expanded(&name) && !collation::unlisted(&name) {
                    let def = scalar::lookup(canonical_name(&name))?;
                    if def.kind != scalar::FuncKind::Scalar {
                        return Err(def.kind.reject(def.name));
                    }
                }
                let mut names = vec![];
                let ir_args = args;
                let mut args = args
                    .iter()
                    .enumerate()
                    .map(|(i, e)| {
                        let (n, x) = match prebound.take_if(|p| p.0 == i) {
                            Some((_, n, x)) => (n, x),
                            None => self.scoped_expr(e, group.as_deref_mut())?,
                        };
                        names.push(n);
                        Ok(x)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let ctx = &self.rules.ctx;
                if let Some((pos, value)) = scalar::decimal_threshold(&name, &args)? {
                    names[pos] = value.to_string();
                    args[pos] = Expr::lit(L::Long(value))?;
                }
                let mut coerced = collation::Coerced::Unchanged;
                if let Some(done) = collation::prepare(&name, ir_args, &mut args, &mut names, &mut coerced, ctx) {
                    return collation::finished(done);
                }
                let label = match (name.as_str(), names.as_slice()) {
                    ("!=" | "<>", [l, r]) => format!("(NOT ({l} = {r}))"),
                    ("and" | "or", [l, r]) => format!("({l} {} {r})", name.to_uppercase()),
                    ("in", [x, rest @ ..]) => format!("({x} IN ({}))", rest.join(", ")),
                    ("not", [x]) => format!("(NOT {x})"),
                    ("isnull", [x]) => format!("({x} IS NULL)"),
                    ("isnotnull", [x]) => format!("({x} IS NOT NULL)"),
                    ("if", _) => format!("(IF({}))", names.join(", ")),
                    ("when", _) => {
                        crate::types::case_name(&names.iter().map(String::as_str).collect::<Vec<_>>())
                    }
                    ("random", _) => format!("rand({})", names.join(", ")),
                    ("div", [l, r]) => format!("({l} div {r})"),
                    ("==" | "=", [l, r]) => format!("({l} = {r})"),
                    // Spark names the node each datetime form is rewritten to: `DateAdd`,
                    // `TimestampAddInterval` / `DateAddYMInterval` / `TimeAddInterval`
                    // (datetime first, no parentheses) and `DatetimeSub`.
                    ("+", [l, r]) => {
                        use ir::DayTimeField::Day;
                        let iv = |t: &T| matches!(t, T::YearMonthInterval(..) | T::DayTimeInterval(..));
                        let dt = |t: &T| matches!(t, T::Date | T::Timestamp | T::TimestampNtz | T::Time(..));
                        match (&args[0].ty, &args[1].ty) {
                            (T::Date, T::Byte | T::Short | T::Int) => format!("date_add({l}, {r})"),
                            (T::Byte | T::Short | T::Int, T::Date) => format!("date_add({r}, {l})"),
                            (T::Date, T::DayTimeInterval(Day, Day)) => {
                                format!("date_add({l}, extractansiintervaldays({r}))")
                            }
                            (T::DayTimeInterval(Day, Day), T::Date) => {
                                format!("date_add({r}, extractansiintervaldays({l}))")
                            }
                            (a, T::Null) if dt(a) => format!("{l} + {r}"),
                            (T::Null, b) if dt(b) => format!("{r} + {l}"),
                            (a, b) if !iv(a) && *a != T::Null && iv(b) => format!("{l} + {r}"),
                            (a, b) if iv(a) && !iv(b) && *b != T::Null => format!("{r} + {l}"),
                            _ => format!("({l} + {r})"),
                        }
                    }
                    ("-", [l, r]) if matches!((&args[0].ty, &args[1].ty), (T::Date, T::Byte | T::Short | T::Int)) => {
                        format!("date_sub({l}, {r})")
                    }
                    ("-", [l, r])
                        if matches!(
                            (&args[0].ty, &args[1].ty),
                            (T::Date, T::DayTimeInterval(ir::DayTimeField::Day, ir::DayTimeField::Day))
                        ) =>
                    {
                        format!("date_add({l}, (- extractansiintervaldays({r})))")
                    }
                    ("-", [l, r])
                        if !matches!(args[0].ty, T::YearMonthInterval(..) | T::DayTimeInterval(..) | T::Null)
                            && matches!(args[1].ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) =>
                    {
                        format!("{l} - {r}")
                    }
                    ("-", [l, r])
                        if matches!(
                            (&args[0].ty, &args[1].ty),
                            (T::Time(..), T::Time(..))
                                | (T::Time(..), T::Null)
                                | (T::Null, T::Time(..))
                                | (T::Time(..), T::String)
                                | (T::String, T::Time(..))
                        ) =>
                    {
                        format!("{l} - {r}")
                    }
                    ("*", [l, r])
                        if !matches!(args[0].ty, T::YearMonthInterval(..) | T::DayTimeInterval(..))
                            && matches!(args[1].ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) =>
                    {
                        format!("({r} * {l})")
                    }
                    ("-" | "*" | "/" | "%" | ">" | ">=" | "<" | "<=" | "<=>" | "<<" | ">>" | ">>>" | "&" | "|" | "^", [l, r]) => {
                        format!("({l} {name} {r})")
                    }
                    ("~", [a]) => format!("(~{a})"),
                    ("unary_plus" | "positive", [a]) => format!("(+ {a})"),
                    ("ceil", [a]) => format!("CEIL({a})"),
                    ("floor", [a]) => format!("FLOOR({a})"),
                    ("sec" | "csc" | "cot" | "signum", [a]) => format!("{}({a})", name.to_uppercase()),
                    ("bround", [a]) => format!("bround({a}, 0)"),
                    ("mask" | "to_json" | "from_json" | "schema_of_json", [_, ..]) => {
                        json_mask_label(&name, &names, &args)
                    }
                    ("lpad" | "rpad", [s, len]) => {
                        if args.first().is_some_and(|x| x.ty == T::Binary) {
                            format!("{name}({s}, {len}, X'00')")
                        } else {
                            format!("{name}({s}, {len},  )")
                        }
                    }
                    ("replace", [s, search]) => format!("replace({s}, {search}, )"),
                    ("like", [s, p]) => format!("{s} LIKE {p}"),
                    ("like", [s, p, e]) => {
                        if e == "\\" {
                            format!("{s} LIKE {p}")
                        } else {
                            format!("{s} LIKE {p} ESCAPE '{e}'")
                        }
                    }
                    ("ilike", [s, p, ..]) => format!("ilike({s}, {p})"),
                    ("regexp_extract", [s, p]) => format!("regexp_extract({s}, {p}, 1)"),
                    ("regexp_extract_all", [s, p]) => format!("regexp_extract_all({s}, {p}, 1)"),
                    ("split", [s, p]) => format!("split({s}, {p}, -1)"),
                    ("vector_norm" | "vector_normalize", [v]) => format!("{name}({v}, 2.0)"),
                    ("regexp_replace", [s, p, r]) => format!("regexp_replace({s}, {p}, {r}, 1)"),
                    ("regexp_instr", [s, p]) => format!("regexp_instr({s}, {p}, 0)"),
                    ("regexp_like" | "regexp" | "rlike", [s, p]) => {
                        format!("{}({s}, {p})", name.to_uppercase())
                    }
                    ("locate" | "position", [sub, s]) => format!("{name}({sub}, {s}, 1)"),
                    ("$isunknown", [a]) => format!("({a} IS NULL)"),
                    ("$isnotunknown", [a]) => format!("({a} IS NOT NULL)"),
                    ("assert_true", [c]) => format!("assert_true({c}, '{c}' is not true!)"),
                    (
                        "boolean" | "tinyint" | "smallint" | "int" | "bigint" | "float" | "double"
                        | "decimal" | "string" | "date" | "timestamp" | "time" | "binary",
                        [a],
                    ) => a.clone(),
                    ("try_to_time", _) => format!("try_to_time(to_time({}))", names.join(", ")),
                    ("log", [x]) => format!("LOG(E(), {x})"),
                    ("log", [b, x]) => format!("LOG({b}, {x})"),
                    ("round", [x]) => format!("round({x}, 0)"),
                    ("substring" | "substr", [s, p]) => format!("{name}({s}, {p}, 2147483647)"),
                    ("unary_minus", [a]) => format!("(- {a})"),
                    ("sort_array", [a]) => format!("sort_array({a}, true)"),
                    ("make_ym_interval", _) => {
                        let mut parts = names.clone();
                        while parts.len() < 2 {
                            parts.push("0".into());
                        }
                        format!("make_ym_interval({})", parts.join(", "))
                    }
                    ("make_dt_interval", _) => {
                        let mut parts = names.clone();
                        while parts.len() < 3 {
                            parts.push("0".into());
                        }
                        if parts.len() < 4 {
                            parts.push("0.000000".into());
                        }
                        format!("make_dt_interval({})", parts.join(", "))
                    }
                    ("make_interval", _) => {
                        let mut parts = names.clone();
                        while parts.len() < 6 {
                            parts.push("0".into());
                        }
                        if parts.len() < 7 {
                            parts.push("0.000000".into());
                        }
                        format!("make_interval({})", parts.join(", "))
                    }
                    ("[]", [base, key]) => format!("{base}[{key}]"),
                    // `TryMakeTimestamp.parameters` omits the zone of the 7-argument form.
                    ("try_make_timestamp", _) if names.len() == 7 => {
                        format!("try_make_timestamp({})", names[..6].join(", "))
                    }
                    _ => format!("{name}({})", names.join(", ")),
                };
                // `ExtractValue` on a base that holds nothing to extract, whatever the key is.
                if name == "[]" && args.len() == 2 && args[0].ty != T::Null && !types::is_complex(&args[0].ty) {
                    return Err(plain_analysis(
                        "INVALID_EXTRACT_BASE_FIELD_TYPE",
                        [format!("\"{}\"", names[0]), format!("\"{}\"", types::spark_sql_type(&args[0].ty))],
                    ));
                }
                if random::is_random(&name) {
                    return random::bind(&name, args, names, ctx, &mut self.budget, self.random_errors.as_mut());
                }
                let names_scope = scalar::ArgSqlScope::enter(&name, &args, &names);
                let x = expand_marked(&name, args, &names, &label, coerced, ctx, &mut self.budget)?;
                drop(names_scope);
                let label = if name == "from_json" && matches!(x.ty, T::Map(..)) {
                    "entries".into()
                } else if name == "[]"
                    && names.len() == 2
                    && matches!(
                        &x.kind,
                        Kind::Call(bc, _)
                            if matches!(bc.def.id, Func::StructExtract | Func::ArrayStructExtract)
                    )
                {
                    format!("{}.{}", names[0], names[1])
                } else {
                    label
                };
                Ok((label, x))
            }
            E::Window { function, spec, ignore_nulls } => {
                if !self.allow_window {
                    return Err(scalar::FuncKind::Window.reject("expression"));
                }
                self.allow_window = false;
                let res = self.bind_window_expr(function, spec, *ignore_nulls, group);
                self.allow_window = true;
                let (label, extracted) = res?;
                let id = extracted.id;
                let ty = extracted.call.ty.clone();
                let nullable = extracted.call.nullable;
                self.pending_windows.push(extracted);
                Ok((label, Expr { kind: Kind::Ref(id), ty, nullable }))
            }
            E::ScalarSubquery(plan) => {
                let (sub, outer_refs, outer_names) =
                    self.bind_subquery_plan(plan, group.as_deref())?;
                if sub.output.len() != 1 {
                    return Err(analysis(
                        "INVALID_SUBQUERY_EXPRESSION.SCALAR_SUBQUERY_RETURN_MORE_THAN_ONE_OUTPUT_COLUMN",
                        [sub.output.len().to_string()],
                    ));
                }
                let ty = sub.output[0].ty.clone();
                let body_fallible = stage_has_fallible(&sub, &self.cte_risk);
                Ok((
                    format!("scalarsubquery({})", outer_names.join(", ")),
                    Expr {
                        kind: Kind::ScalarSubquery {
                            subquery: Box::new(sub),
                            outer_refs,
                            body_fallible,
                        },
                        ty,
                        nullable: true,
                    },
                ))
            }
            E::Exists { subquery, negated } => {
                let (sub, outer_refs, _) = self.bind_subquery_plan(subquery, group.as_deref())?;
                if sub.output.is_empty() {
                    return Err(unsupported("subquery", "zero-column EXISTS subquery"));
                }
                let body_fallible = stage_has_fallible(&sub, &self.cte_risk);
                let label = if *negated { "(NOT exists())" } else { "exists()" };
                Ok((
                    label.into(),
                    Expr {
                        kind: Kind::Exists {
                            subquery: Box::new(sub),
                            negated: *negated,
                            outer_refs,
                            body_fallible,
                        },
                        ty: T::Boolean,
                        nullable: false,
                    },
                ))
            }
            E::InSubquery { expr, subquery, negated } => {
                let (lhs_lbl, mut lhs) = self.scoped_expr(expr, group.as_deref_mut())?;
                let (mut sub, outer_refs, _) =
                    self.bind_subquery_plan(subquery, group.as_deref())?;
                if sub.output.len() != 1 {
                    return Err(unsupported("in-subquery", "IN subquery must return 1 column"));
                }
                let rhs_ty = sub.output[0].ty.clone();
                let ansi = self.rules.ctx.mode == Mode::Ansi;
                let common = if types::is_complex(&lhs.ty) || types::is_complex(&rhs_ty) {
                    types::compare_type(&lhs.ty, &rhs_ty, ansi)
                        .or_else(|| types::common_type(&lhs.ty, &rhs_ty, ansi))
                } else if !ansi
                    && ((types::is_string(&lhs.ty)
                        && (types::is_numeric(&rhs_ty)
                            || matches!(rhs_ty, T::Date | T::Timestamp | T::TimestampNtz)))
                        || (types::is_string(&rhs_ty)
                            && (types::is_numeric(&lhs.ty)
                                || matches!(lhs.ty, T::Date | T::Timestamp | T::TimestampNtz))))
                {
                    // Legacy Spark `InConversion` promotes string+numeric/temporal to String
                    // (`'01' IN (SELECT 1)` -> `'01' IN ('1')` -> false;
                    //  `'2024-01-01' IN (SELECT DATE '2024-01-01')` -> true).
                    Some(T::String)
                } else if ansi {
                    types::compare_type(&lhs.ty, &rhs_ty, true)
                } else {
                    types::common_type(&lhs.ty, &rhs_ty, false)
                }
                .ok_or_else(|| unsupported("in-subquery", "incompatible IN subquery types"))?;
                if types::contains_map(&common) {
                    return Err(analysis(
                        "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
                        [
                            format!("\"({lhs_lbl} IN (listquery()))\""),
                            "`insubquery`".into(),
                            format!("\"{}\"", types::spark_sql_type(&common)),
                        ],
                    ));
                }
                if !place::join_key_type(&common) && !matches!(common, T::Date | T::Timestamp | T::Null) {
                    return Err(unsupported("in-subquery", "unsupported IN subquery key type"));
                }
                if lhs.ty != common {
                    lhs = types::implicit_cast(lhs, &common, &self.rules.ctx)?;
                }
                if rhs_ty != common {
                    let cast = types::implicit_cast(sub.output[0].reference(), &common, &self.rules.ctx)?;
                    let id = self.budget.id()?;
                    sub.output[0].id = id;
                    sub.output[0].ty = common;
                    sub.output[0].nullable = cast.nullable;
                    sub.ops.push(Op::Let(Binding::Project(vec![(id, cast)])));
                }
                let body_fallible = stage_has_fallible(&sub, &self.cte_risk);
                let nullable = lhs.nullable || sub.output[0].nullable;
                let label = if *negated {
                    format!("(NOT ({lhs_lbl} IN (listquery())))")
                } else {
                    format!("({lhs_lbl} IN (listquery()))")
                };
                Ok((
                    label,
                    Expr {
                        kind: Kind::InSubquery {
                            expr: Box::new(lhs),
                            subquery: Box::new(sub),
                            negated: *negated,
                            outer_refs,
                            body_fallible,
                        },
                        ty: T::Boolean,
                        nullable,
                    },
                ))
            }
            E::NamedArg { .. } => {
                return Err(unsupported("named-arg", "named argument outside function call"));
            }
            E::LambdaVar(parts) => self.bind_lambda_var(parts, group),
            E::Lambda { .. } => Err(unsupported("sql-expr", "lambda function outside a function call")),
            E::Function { filter: Some(_), .. } => Err(unsupported("agg-filter", "FILTER outside aggregate")),
            E::Function { .. } => Err(unsupported("distinct-call", "distinct function")),
            E::MultiAlias { .. } => Err(unsupported("multi-alias", "multiple aliases")),
            E::Star { .. } => Err(unsupported("star", "unexpanded star argument")),
        }
    }
}

fn negative(name: &str, v: impl ToString) -> Status {
    analysis("INVALID_LIMIT_LIKE_EXPRESSION.IS_NEGATIVE", [v.to_string(), name.into(), v.to_string()])
}

// Balance the OR tree without reordering its leaves. Any earlier TRUE
// suppresses every later comparison, including its right-hand operand.
fn membership(key: &Expr, mut list: Vec<Expr>, ctx: &Ctx) -> Result<Expr> {
    if list.len() == 1 {
        return Func::Eq.bind(vec![key.clone(), list.remove(0)], ctx);
    }
    let right = list.split_off(list.len() / 2);
    Func::Or.bind(vec![membership(key, list, ctx)?, membership(key, right, ctx)?], ctx)
}

fn select_string(index: Expr, values: Vec<Expr>, ctx: &Ctx) -> Result<Expr> {
    // The STRING coercion below is not audited for the nanosecond timestamp types.
    if values.iter().chain([&index]).any(|x| types::contains_timestamp_nanos(&x.ty)) {
        return Err(unsupported("type", "nanosecond timestamp function argument"));
    }
    let count = Expr::lit(L::Int(values.len() as i32))?;
    let mut branches = vec![];
    for (i, value) in values.into_iter().enumerate() {
        let pos = Expr::lit(L::Int(i as i32 + 1))?;
        branches.push(Func::Eq.bind(vec![index.clone(), pos], ctx)?);
        if types::contains_calendar_interval(&value.ty) {
            return Err(unsupported("type", "INTERVAL in elt"));
        }
        branches.push(types::implicit_cast(value, &T::String, ctx)?);
    }
    branches.push(if ctx.mode == Mode::Ansi {
        Func::InvalidArrayIndex.bind(vec![index, count], ctx)?
    } else {
        Expr::null(T::String)
    });
    Func::CaseWhen.bind(branches, ctx)
}

// Runtime replacements belong to analysis. A binder never allocates a
// column or occurrence id and only sees a canonical operation.
/// Collects input column IDs retained in Spark's `Window` output:
/// 1. Direct column references (`Kind::Ref(id)`) in window partition/order/args
///    (compound expressions like `x + 1` become internal `_w0` aliases).
/// 2. Any input column referenced by a SELECT item that contains a window expression
///    (e.g. `row_number() OVER (...) + t.x`), since Spark evaluates window-containing
///    SELECT items above `Window` and non-window SELECT items below `Window`.
fn collect_window_refs(
    windows: &[window::ExtractedWindow],
    items: &[(Id, Expr)],
) -> std::collections::HashSet<Id> {
    let mut refs = std::collections::HashSet::new();
    let mut win_ids = std::collections::HashSet::new();
    for w in windows {
        win_ids.insert(w.id);
        for p in &w.partition {
            if let Some(id) = p.id() {
                refs.insert(id);
            }
        }
        for o in &w.order {
            if let Some(id) = o.expr.id() {
                refs.insert(id);
            }
        }
        for a in &w.call.args {
            if let Some(id) = a.id() {
                refs.insert(id);
            }
        }
    }
    if !win_ids.is_empty() {
        for (_, expr) in items {
            let mut item_refs = std::collections::HashSet::new();
            expr.refs(&mut item_refs);
            if item_refs.iter().any(|id| win_ids.contains(id)) {
                for id in item_refs {
                    if !win_ids.contains(&id) {
                        refs.insert(id);
                    }
                }
            }
        }
    }
    refs
}

fn canonical_name(name: &str) -> &str {
    match name {
        "try_add" => "+",
        "try_subtract" => "-",
        "try_multiply" => "*",
        "try_divide" => "/",
        "try_mod" => "%",
        _ => name,
    }
}

fn type_ctor_target(name: &str) -> Option<T> {
    Some(match name {
        "boolean" => T::Boolean,
        "tinyint" => T::Byte,
        "smallint" => T::Short,
        "int" => T::Int,
        "bigint" => T::Long,
        "float" => T::Float,
        "double" => T::Double,
        "decimal" => T::Decimal(10, 0),
        "string" => T::String,
        "date" => T::Date,
        "timestamp" => T::Timestamp,
        "time" => T::Time(6),
        "binary" => T::Binary,
        _ => return None,
    })
}

fn expanded(name: &str) -> bool {
    matches!(
        name,
        "between"
            | "nullif"
            | "nvl"
            | "ifnull"
            | "nvl2"
            | "nullifzero"
            | "zeroifnull"
            | "typeof"
            | "assert_true"
            | "in"
            | "elt"
            | "$isunknown"
            | "$isnotunknown"
    ) || type_ctor_target(name).is_some()
}

fn rearrange_named_args(func_name: &str, args: &[E]) -> Result<Vec<E>> {
    let params: Vec<(&'static str, Option<E>)> = match func_name {
        "mask" => vec![
            ("str", None),
            ("upperChar", Some(E::Literal(L::String("X".into())))),
            ("lowerChar", Some(E::Literal(L::String("x".into())))),
            ("digitChar", Some(E::Literal(L::String("n".into())))),
            ("otherChar", Some(E::Literal(L::Null(T::Null)))),
        ],
        _ => {
            // Do not fabricate NAMED_PARAMETERS_NOT_SUPPORTED for generators or unimplemented
            // functions that may support named arguments in Spark (e.g. `explode(collection => ...)`).
            let canon = canonical_name(func_name);
            let def = scalar::lookup(canon)?;
            if def.kind != scalar::FuncKind::Scalar {
                return Err(def.kind.reject(func_name));
            }
            return Err(plain_analysis(
                "NAMED_PARAMETERS_NOT_SUPPORTED",
                [format!("`{func_name}`")],
            ));
        }
    };
    let mut assigned: Vec<Option<E>> = vec![None; params.len()];
    let mut by_pos = vec![false; params.len()];
    let mut first_named: Option<String> = None;
    let mut pos_idx = 0usize;
    for arg in args {
        match arg {
            E::NamedArg { name: arg_name, value } => {
                if first_named.is_none() {
                    first_named = Some(arg_name.clone());
                }
                let Some(idx) = params.iter().position(|(p, _)| p.eq_ignore_ascii_case(arg_name))
                else {
                    let proposal = params
                        .iter()
                        .take(3)
                        .map(|(p, _)| format!("`{p}`"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    return Err(plain_analysis(
                        "UNRECOGNIZED_PARAMETER_NAME",
                        [format!("`{func_name}`"), format!("`{arg_name}`"), proposal],
                    ));
                };
                if assigned[idx].is_some() {
                    let cond = if by_pos[idx] {
                        "DUPLICATE_ROUTINE_PARAMETER_ASSIGNMENT.BOTH_POSITIONAL_AND_NAMED"
                    } else {
                        "DUPLICATE_ROUTINE_PARAMETER_ASSIGNMENT.DOUBLE_NAMED_ARGUMENT_REFERENCE"
                    };
                    return Err(plain_analysis(
                        cond,
                        [format!("`{func_name}`"), format!("`{}`", params[idx].0)],
                    ));
                }
                assigned[idx] = Some((**value).clone());
            }
            positional => {
                if let Some(prev) = &first_named {
                    return Err(plain_analysis(
                        "UNEXPECTED_POSITIONAL_ARGUMENT",
                        [format!("`{func_name}`"), format!("`{prev}`")],
                    ));
                }
                if pos_idx >= params.len() {
                    return Err(plain_analysis(
                        "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                        [
                            format!("`{func_name}`"),
                            format!("[1, {}]", params.len()),
                            args.len().to_string(),
                            "https://spark.apache.org/docs/latest".into(),
                        ],
                    ));
                }
                assigned[pos_idx] = Some(positional.clone());
                by_pos[pos_idx] = true;
                pos_idx += 1;
            }
        }
    }
    let mut out = Vec::with_capacity(params.len());
    for (idx, (pname, default)) in params.into_iter().enumerate() {
        if let Some(e) = assigned[idx].take() {
            out.push(e);
        } else if let Some(def) = default {
            out.push(def);
        } else {
            return Err(plain_analysis(
                "REQUIRED_PARAMETER_NOT_FOUND",
                [format!("`{func_name}`"), format!("`{pname}`"), idx.to_string()],
            ));
        }
    }
    Ok(out)
}

/// The column names Spark gives `mask` and the JSON functions: a NULL literal argument is
/// spelled `NULL`, `mask` lists its defaults, and the JSON functions name only their input.
#[inline(never)]
fn json_mask_label(name: &str, names: &[String], args: &[Expr]) -> String {
    let spelled = |i: usize| {
        if args.get(i).is_some_and(|x| x.ty == T::Null) { "NULL" } else { names[i].as_str() }
    };
    match name {
        "mask" => {
            let defs = ["X", "x", "n", "NULL"];
            let mut parts = vec![spelled(0)];
            parts.extend((1..5).map(|i| if i < names.len() { spelled(i) } else { defs[i - 1] }));
            format!("mask({})", parts.join(", "))
        }
        "schema_of_json" => format!("schema_of_json({})", names[0]),
        _ => format!("{name}({})", spelled(0)),
    }
}

/// `expand`, with the mark of what Spark defers on the result. Kept out of `bind_expr`, whose
/// frame is paid once per nesting level of an expression.
#[inline(never)]
fn expand_marked(
    name: &str,
    args: Vec<Expr>,
    arg_names: &[String],
    call_label: &str,
    coerced: collation::Coerced,
    ctx: &Ctx,
    budget: &mut Budget,
) -> Result<Expr> {
    coerced.check(call_label)?;
    let time_arg = matches!(args.first(), Some(Expr { ty: T::Time(..), .. }));
    let inherited = inherited_spark_fold(name, &args);
    let x = expand(name, args, arg_names, call_label, ctx, budget)?;
    let fold = spark_fold(name, arg_names.len(), time_arg, &x.ty).max(inherited);
    coerced.apply(apply_spark_fold(x, fold, ctx)?, ctx)
}

fn expand(
    name: &str,
    mut a: Vec<Expr>,
    arg_names: &[String],
    call_label: &str,
    ctx: &Ctx,
    budget: &mut Budget,
) -> Result<Expr> {
    // `Ascii` casts atomic inputs to STRING implicitly; complex types have no such cast.
    if name == "ascii" && a.len() == 1 && matches!(a[0].ty, T::Array(..) | T::Map(..) | T::Struct(_)) {
        return Err(analysis(
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            [
                format!(r#""{call_label}""#),
                "first".into(),
                r#""STRING""#.into(),
                format!(r#""{}""#, arg_names[0]),
                format!(r#""{}""#, types::spark_sql_type(&a[0].ty)),
            ],
        ));
    }
    if name == "mask" {
        if a.is_empty() || a.len() > 5 {
            return Err(plain_analysis(
                "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                [
                    "`mask`".into(),
                    "[1, 2, 3, 4, 5]".into(),
                    a.len().to_string(),
                    "https://spark.apache.org/docs/latest".into(),
                ],
            ));
        }
        let param_names = ["upperChar", "lowerChar", "digitChar", "otherChar"];
        let ordinals = ["first", "second", "third", "fourth", "fifth"];
        let defaults: [Option<char>; 4] = [Some('X'), Some('x'), Some('n'), None];
        let mut chosen = defaults;
        // Pass 1 (Spark ExpectsInputTypes): validate all argument types left-to-right first.
        for i in 0..a.len() {
            let p = &a[i];
            if !matches!(p.ty, T::String | T::Null) {
                return Err(analysis(
                    "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                    [
                        format!(r#""{call_label}""#),
                        ordinals[i].into(),
                        r#""STRING""#.into(),
                        format!(r#""{}""#, arg_names[i]),
                        format!(r#""{}""#, types::spark_sql_type(&p.ty)),
                    ],
                ));
            }
        }
        // Pass 2: validate foldability and single-codepoint length for replacement chars.
        for i in 1..a.len() {
            let p = &a[i];
            let pname = param_names[i - 1];
            // Spark ExpectsInputTypes replaces NullType expressions (including raise_error)
            // with Literal(null, StringType) before foldability and length checks.
            if p.ty == T::Null {
                chosen[i - 1] = None;
                continue;
            }
            if !p.spark_foldable() {
                return Err(analysis(
                    "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
                    [
                        format!(r#""{call_label}""#),
                        format!("`{pname}`"),
                        r#""STRING""#.into(),
                        format!(r#""{}""#, arg_names[i]),
                    ],
                ));
            }
            let folded = if p.atom() {
                p.clone()
            } else {
                simplify::simplify(p.clone(), false, &HashMap::new(), &mut facts::Columns::new(), budget)?
            };
            // Spark evaluates any foldable replacement expression.
            let value = match &folded.kind {
                Kind::Lit(L::Null(_)) => Some(None),
                Kind::Lit(L::String(s)) => Some(Some(s.clone())),
                _ => crate::scalar::eval_foldable_str(&folded),
            };
            match value {
                Some(None) => chosen[i - 1] = None,
                Some(Some(s)) => {
                    let mut chars = s.chars();
                    match (chars.next(), chars.next()) {
                        (Some(ch), None) => chosen[i - 1] = Some(ch),
                        _ => {
                            return Err(analysis(
                                "DATATYPE_MISMATCH.INPUT_SIZE_NOT_ONE",
                                [format!(r#""{call_label}""#), pname.into()],
                            ));
                        }
                    }
                }
                None => {
                    return Err(unsupported(
                        "sql-expr",
                        "mask replacement expression is not evaluated at analysis time",
                    ));
                }
            }
        }
        let mut params = Params::default();
        for (k, v) in ["upper", "lower", "digit", "other"].into_iter().zip(chosen) {
            if let Some(ch) = v {
                params.options.push((k.into(), ch.to_string()));
            }
        }
        let input = a.remove(0);
        return Func::Mask.definition().bind_with(vec![input], params, ctx);
    }
    if name == "to_json" {
        return expand_to_json(a, call_label, ctx, budget);
    }
    if name == "from_json" {
        return expand_from_json(a, arg_names, call_label, ctx, budget);
    }
    if name == "schema_of_json" {
        return expand_schema_of_json(a, arg_names, call_label, ctx, budget);
    }
    if (name == "like" || name == "ilike") && a.len() == 3 {
        let esc = a.pop().unwrap();
        let esc_name = arg_names.get(2).cloned().unwrap_or_default();
        let folded = if esc.atom() {
            esc
        } else {
            simplify::simplify(esc, false, &HashMap::new(), &mut facts::Columns::new(), budget)?
        };
        let esc_ch = match &folded.kind {
            Kind::Lit(L::String(s)) if s.encode_utf16().count() == 1 => s.clone(),
            _ => {
                return Err(analysis("INVALID_ESCAPE_CHAR", [format!("\"{esc_name}\"")]));
            }
        };
        let mut params = Params::default();
        params.options.push(("escape".into(), esc_ch));
        let func = if name == "like" { Func::Like } else { Func::ILike };
        return func.definition().bind_with(a, params, ctx);
    }
    if let Some(target) = type_ctor_target(name) {
        if !ctx.time_type_enabled && types::contains_time(&target) {
            return Err(plain_analysis("UNSUPPORTED_TIME_TYPE", []));
        }
        if a.len() != 1 {
            return Err(plain_analysis(
                "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                [
                    format!("`{name}`"),
                    "1".into(),
                    a.len().to_string(),
                    "https://spark.apache.org/docs/latest".into(),
                ],
            ));
        }
        return Func::Cast.definition().bind_with(a, Params::target(target), ctx);
    }
    if matches!(name, "ceil" | "ceiling" | "floor") {
        if a.is_empty() || a.len() > 2 {
            return Err(plain_analysis(
                "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                [
                    format!("`{name}`"),
                    "2".into(),
                    a.len().to_string(),
                    "https://spark.apache.org/docs/latest".into(),
                ],
            ));
        }
        if a.len() == 2 {
            let scale = &a[1];
            // A function Spark keeps non-foldable while it analyzes (`nvl`) fails too.
            if !scale.spark_foldable()
                || scale.ty != T::Int
                || matches!(scale.kind, Kind::Lit(L::Null(_)))
            {
                return Err(plain_analysis(
                    "NON_FOLDABLE_ARGUMENT",
                    [format!("`{name}`"), "`scale`".into(), r#""INT""#.into()],
                ));
            }
        }
    }
    // Spark checks these with `Expression.foldable`, for which a call it keeps non-foldable
    // until optimization (`nvl(1, 2)`, `nullif(1, 2)`) is not foldable in either mode.
    let constant_input = match name {
        "regexp_replace" if a.len() == 4 => Some((3, "`position`")),
        "round" | "bround" if a.len() == 2 => Some((1, "`scale`")),
        _ => None,
    };
    if let Some((i, input)) = constant_input
        && !a[i].spark_foldable()
    {
        // `RoundBase` and `RegExpReplace` check the input types first, under the implicit
        // casts `ImplicitCastInputTypes` allows: STRING to a number, and any atomic type to
        // STRING (a bare INTERVAL too under ANSI coercion).
        for (j, x) in a.iter().enumerate() {
            let number = types::is_numeric(&x.ty) || matches!(x.ty, T::String | T::Null);
            let text = match x.ty {
                T::Array(..) | T::Map(..) | T::Struct(..) => false,
                T::CalendarInterval => ctx.mode == Mode::Ansi,
                _ => true,
            };
            let (required, ok) = match j {
                0 if name != "regexp_replace" => ("\"NUMERIC\"", number),
                _ if j == i => ("\"INT\"", number),
                _ => ("\"STRING\"", text),
            };
            if !ok {
                let ordinal = ["first", "second", "third", "4th"][j];
                return Err(analysis(
                    "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                    [
                        format!("\"{call_label}\""),
                        ordinal.into(),
                        required.into(),
                        format!("\"{}\"", arg_names[j]),
                        format!("\"{}\"", types::spark_sql_type(&x.ty)),
                    ],
                ));
            }
        }
        return Err(analysis(
            "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
            [format!("\"{call_label}\""), input.into(), "\"INT\"".into(), format!("\"{}\"", arg_names[i])],
        ));
    }
    if expanded(name) {
        let valid = match name {
            "between" | "nvl2" => a.len() == 3,
            "nullifzero" | "zeroifnull" | "typeof" | "$isunknown" | "$isnotunknown" => a.len() == 1,
            "assert_true" => matches!(a.len(), 1 | 2),
            "in" | "elt" => a.len() >= 2,
            _ => a.len() == 2,
        };
        if !valid {
            return Err(unsupported("argument-count", name));
        }
        if matches!(name, "$isunknown" | "$isnotunknown") {
            let x = a.remove(0);
            if !matches!(x.ty, T::Boolean | T::Null) {
                return Err(analysis(
                    "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                    [
                        format!("\"{call_label}\""),
                        "first".into(),
                        "\"BOOLEAN\"".into(),
                        format!("\"{}\"", arg_names[0]),
                        format!("\"{}\"", types::spark_sql_type(&x.ty)),
                    ],
                ));
            }
            let f = if name == "$isunknown" { Func::IsNull } else { Func::IsNotNull };
            return f.bind(vec![x], ctx);
        }
        if matches!(name, "nvl" | "ifnull") {
            return Func::Coalesce.bind(a, ctx);
        }
        if name == "nvl2" {
            let cond = Func::IsNotNull.bind(vec![a.remove(0)], ctx)?;
            let yes = a.remove(0);
            let no = a.remove(0);
            return Func::If.bind(vec![cond, yes, no], ctx);
        }
        if name == "zeroifnull" {
            let x = a.remove(0);
            if x.ty == T::String {
                if ctx.mode == Mode::Ansi {
                    let casted = types::implicit_cast(x, &T::Long, ctx)?;
                    return Func::Coalesce.bind(vec![casted, Expr::lit(L::Long(0))?], ctx);
                } else {
                    return Func::Coalesce.bind(vec![x, Expr::lit(L::String("0".into()))?], ctx);
                }
            }
            return Func::Coalesce.bind(vec![x, Expr::lit(L::Int(0))?], ctx);
        }
        if name == "typeof" {
            return Expr::lit(L::String(types::spark_simple_type(&a[0].ty)));
        }
        if name == "assert_true" {
            let mut cond = a.remove(0);
            if cond.ty == T::Null {
                cond = types::implicit_cast(cond, &T::Boolean, ctx)?;
            }
            let msg = if let Some(m) = a.pop() {
                m
            } else {
                Expr::lit(L::String(format!("'{}' is not true!", arg_names[0])))?
            };
            let err = Func::RaiseError.bind(vec![msg], ctx)?;
            return Func::If.bind(vec![cond, Expr::null(T::Null), err], ctx);
        }
        budget.charge(a.len())?;
        if name == "in" {
            // IN validates type compatibility across the whole list BEFORE checking MAP ordering,
            // matching Spark (`map(1,1) IN (1)` -> `DATA_DIFF_TYPES`; `map(1,1) IN (map(1,1))` ->
            // `INVALID_ORDERING_TYPE`). When Spark allows string coercion we don't execute yet
            // (e.g. `array(1) IN (array('1'))`), fail closed as `unsupported`, never a fake error.
            let ansi = ctx.mode == Mode::Ansi;
            let all_types: Vec<&T> = a.iter().map(|x| &x.ty).collect();
            let any_complex = a.iter().any(|x| types::is_complex(&x.ty));
            let any_temporal = a.iter().any(|x| types::is_temporal_foundation(&x.ty));
            let full_set_incompatible =
                types::spark_multi_type_compat(&all_types, ansi) == types::SparkMultiTypeCompat::Incompatible;
            // Whether Spark finds a common type through a string where ours does not. Spark's
            // `In` coercion folds the whole list with `findWiderCommonType` in both modes, so
            // one string-coercible pair does not hide a mismatch elsewhere in the list. Legacy
            // folds the operands holding a string (directly or in nested arrays, never in a
            // struct) first, and `stringPromotion` leaves BOOLEAN and BINARY out.
            let spark_coerces_with_string =
                scalar::collection_wider_common_type(&all_types, ansi).is_some();
            // `In.checkInputDataTypes` accepts differing struct field names only when every
            // operand already has the same type; it never combines that with widening.
            let same_ignoring_names =
                a.iter().all(|x| types::same_type_ignore_names(&a[0].ty, &x.ty));
            let ty = a.iter().try_fold(T::Null, |t, x| {
                let common = if types::is_complex(&t) || types::is_complex(&x.ty) {
                    // Spark `InConversion` uses `findWiderCommonType` over all operands (which
                    // includes Decimal widening, e.g. `array(1.1) IN (array(1.10))`, and needs
                    // matching struct field names).
                    if same_ignoring_names {
                        types::compare_type(&t, &x.ty, ansi)
                    } else {
                        types::tightest_common_type(&t, &x.ty, ansi)
                            .or_else(|| types::common_type(&t, &x.ty, ansi))
                    }
                } else if ansi {
                    types::compare_type(&t, &x.ty, true)
                } else {
                    types::common_type(&t, &x.ty, false)
                };
                match common {
                    Some(c) => Ok(c),
                    None if full_set_incompatible => {
                        let list = a
                            .iter()
                            .map(|e| format!("\"{}\"", types::spark_sql_type(&e.ty)))
                            .collect::<Vec<_>>()
                            .join(", ");
                        Err(analysis(
                            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
                            [format!("\"{call_label}\""), "`in`".into(), format!("[{list}]")],
                        ))
                    }
                    // Legacy `array(TIME) IN (array(1), array('x'))` compares as ARRAY<STRING>.
                    None if any_complex && spark_coerces_with_string => {
                        Err(unsupported("cast-pair", "IN list complex string coercion"))
                    }
                    None if any_complex => {
                        let list = a
                            .iter()
                            .map(|e| format!("\"{}\"", types::spark_sql_type(&e.ty)))
                            .collect::<Vec<_>>()
                            .join(", ");
                        Err(analysis(
                            "DATATYPE_MISMATCH.DATA_DIFF_TYPES",
                            [format!("\"{call_label}\""), "`in`".into(), format!("[{list}]")],
                        ))
                    }
                    None if any_temporal => {
                        Err(unsupported("type", "IN list temporal string coercion"))
                    }
                    None => Err(unsupported("comparison", "IN list types")),
                }
            })?;
            if types::contains_map(&ty) {
                return Err(analysis(
                    "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE",
                    [
                        format!("\"{call_label}\""),
                        "`in`".into(),
                        format!("\"{}\"", types::spark_sql_type(&ty)),
                    ],
                ));
            }
            a = a.into_iter().map(|x| types::implicit_cast(x, &ty, ctx)).collect::<Result<_>>()?;
        }
        let id = budget.id()?;
        let mut value = a.remove(0);
        if name == "elt" {
            if !matches!(value.ty, T::Int | T::Byte | T::Short | T::Null)
                || a.iter().any(|v| v.ty == T::Binary)
            {
                return Err(unsupported("cast-pair", "elt index or binary result"));
            }
            value = types::implicit_cast(value, &T::Int, ctx)?;
        }
        let atom = Expr { kind: Kind::Ref(id), ty: value.ty.clone(), nullable: value.nullable };
        let body = if name == "in" {
            membership(&atom, a, ctx)?
        } else if name == "elt" {
            select_string(atom, a, ctx)?
        } else if name == "between" {
            let compare = |f: Func, r: Expr| {
                let mut pair = vec![atom.clone(), r];
                if let Some((i, v)) = scalar::decimal_threshold(f.definition().name, &pair)? {
                    pair[i] = Expr::lit(L::Long(v))?;
                }
                f.bind(pair, ctx)
            };
            let lo = compare(Func::Ge, a.remove(0))?;
            let hi = compare(Func::Le, a.remove(0))?;
            Func::And.bind(vec![lo, hi], ctx)?
        } else if name == "nullifzero" {
            let eq = Func::Eq.bind(vec![atom.clone(), Expr::lit(L::Int(0))?], ctx)?;
            Func::If.bind(vec![eq, Expr::null(atom.ty.clone()), atom], ctx)?
        } else {
            let eq = Func::Eq.bind(vec![atom.clone(), a.remove(0)], ctx)?;
            Func::If.bind(vec![eq, Expr::null(atom.ty.clone()), atom], ctx)?
        };
        return Ok(Expr {
            ty: body.ty.clone(),
            nullable: body.nullable,
            kind: Kind::With(id, Box::new(value), Box::new(body)),
        });
    }
    let canonical = canonical_name(name);
    if canonical == "not" && a.len() == 1 {
        if contains_in_subquery(&a[0]) {
            return push_not_in_subquery(a.remove(0), ctx);
        }
        if let Kind::Exists { subquery, negated, outer_refs, body_fallible } = a[0].kind.clone() {
            return Ok(Expr {
                kind: Kind::Exists { subquery, negated: !negated, outer_refs, body_fallible },
                ty: T::Boolean,
                nullable: false,
            });
        }
    }
    let def = scalar::lookup(canonical)?;
    // Spark's public 2-arg `trim(trimStr, str)`, `ltrim(trimStr, str)`, and
    // `rtrim(trimStr, str)` take `trimStr` first, whereas `btrim(str, trimStr)`
    // takes `str` first. Normalize once to `[srcStr, trimStr]` here so
    // `bind_trim` stays idempotent during `simplify` re-binding.
    if a.len() == 2 && matches!(canonical, "trim" | "ltrim" | "rtrim") {
        a.swap(0, 1);
    }
    // `ToTimestamp.nullable` reads the pattern before the optimizer folds it.
    let mut nullable_pattern = false;
    // A constant argument that ConstantFolding, not NullPropagation, makes NULL.
    let mut constant_null = false;
    for (i, x) in a.iter_mut().enumerate() {
        if def.folds_argument(i) && x.foldable() && !x.atom() {
            nullable_pattern |= x.nullable;
            let propagated = simplify::propagates_null(x, &HashMap::new());
            // Spark may evaluate the argument itself (`randstr` evaluates its length, and
            // with it this call): a part that fails must not vanish in `simplify`.
            let failing = if x.fallible() { random::failing_parts(x, budget)? } else { 0 };
            *x = simplify::simplify(
                std::mem::replace(x, Expr::null(T::Null)),
                false,
                &HashMap::new(),
                &mut facts::Columns::new(),
                budget,
            )?;
            if failing > 0 && random::failing_parts(x, budget)? < failing {
                return Err(unsupported("constant-fold", format!("{name} argument with a dropped fallible part")));
            }
            constant_null |= !propagated && matches!(x.kind, Kind::Lit(L::Null(_)));
            if let Kind::Call(b, inner) = &x.kind
                && b.def.id == Func::Cast
                && inner.len() == 1
                && let Kind::Lit(lit) = &inner[0].kind
                && matches!(x.ty, T::Double | T::Float)
            {
                let mut invalid_string_float: Option<String> = None;
                let num_str: Option<String> = match lit {
                    L::Decimal { value, scale, .. } => Some(if *scale >= 0 {
                        format!("{value}e-{scale}")
                    } else {
                        format!("{value}e{}", -(*scale))
                    }),
                    L::String(s) => {
                        // Spark CastUtils.stringToDouble / stringToFloat trims Java ASCII <= 0x20
                        // only (NEVER 0x7F DEL).
                        let t = s.trim_matches(|c: char| (c as u32) <= 0x20);
                        let low = t.to_ascii_lowercase();
                        if low == "nan" || matches!(t, "+NaN" | "-NaN") {
                            Some("NaN".into())
                        } else if matches!(low.as_str(), "inf" | "+inf" | "infinity" | "+infinity") {
                            Some("inf".into())
                        } else if matches!(low.as_str(), "-inf" | "-infinity") {
                            Some("-inf".into())
                        } else if low.starts_with("0x")
                            || low.starts_with("+0x")
                            || low.starts_with("-0x")
                        {
                            None
                        } else {
                            let core = t.strip_suffix(['f', 'F', 'd', 'D']).unwrap_or(t);
                            let bare = core.trim_start_matches(['+', '-']).to_ascii_lowercase();
                            if !core.is_empty()
                                && core.is_ascii()
                                && !matches!(bare.as_str(), "nan" | "inf" | "infinity")
                                && core.parse::<f64>().is_ok()
                            {
                                Some(core.to_string())
                            } else {
                                invalid_string_float = Some(s.clone());
                                None
                            }
                        }
                    }
                    _ => None,
                };
                if let Some(bad) = invalid_string_float {
                    if b.params.mode(&b.ctx) == Mode::Ansi {
                        let tgt = if x.ty == T::Float { "\"FLOAT\"" } else { "\"DOUBLE\"" };
                        return Err(crate::errors::SparkErrorSite::new(
                            "CAST_INVALID_INPUT",
                            crate::errors::SparkExceptionKind::NumberFormat,
                        )
                        .error(vec![
                            format!("'{bad}'"),
                            "\"STRING\"".into(),
                            tgt.into(),
                            "\"spark.sql.ansi.enabled\"".into(),
                        ])
                        .into_status());
                    }
                    *x = Expr::null(x.ty.clone());
                } else if let Some(s) = num_str {
                    match x.ty {
                        T::Double => {
                            if let Ok(v) = s.parse::<f64>() {
                                *x = Expr::lit(L::Double(v))?;
                            }
                        }
                        T::Float => {
                            if let Ok(v) = s.parse::<f32>() {
                                *x = Expr::lit(L::Float(v))?;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let (args, mut params) = def.extract(a)?;
    if nullable_pattern && matches!(def.id, Func::UnixTimestamp | Func::ToUnixTimestamp) {
        params.options.push(("nullable_pattern".into(), "1".into()));
    }
    if constant_null && scalar::marks_constant_null(def.id) {
        params.options.push((scalar::CONSTANT_NULL.into(), "1".into()));
    }
    if name == "getbit" {
        params.options.push(("alias".into(), "getbit".into()));
    }
    if canonical == "[]"
        && args.len() == 2
        && matches!(args[0].ty, T::Struct(_))
        && let Some(key_lbl) = arg_names.get(1)
    {
        params.options.push(("key_label".into(), key_lbl.clone()));
    }
    if canonical != name {
        let supported = args.iter().all(|x| {
            types::is_numeric(&x.ty)
                || matches!(
                    x.ty,
                    T::String
                        | T::Date
                        | T::Timestamp
                        | T::TimestampNtz
                        | T::Time(..)
                        | T::YearMonthInterval(..)
                        | T::DayTimeInterval(..)
                        | T::Null
                )
        });
        if !supported {
            return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
        }
        params.eval_mode = Some(Mode::Try);
    }
    let mut x = def.bind_with(args, params, ctx)?;
    if let Kind::Call(b, _) = &mut x.kind
        && (b.state == StateKind::OrderedStream || b.positional)
    {
        Arc::make_mut(b).occurrence_id = Some(budget.occurrence()?);
    }
    Ok(x)
}

/// The functions Spark 4.3.0 keeps non-foldable while it analyzes a constant-only argument,
/// by SQL name. The list was measured, not derived: `Expression.foldable` was read off the
/// analyzed plan of every example in Spark's function documentation, and compared with what
/// Goose folds. Most entries are `RuntimeReplaceable`; `arrays_zip` simply never overrides
/// `foldable`.
fn spark_fold(name: &str, argc: usize, time_arg: bool, ty: &T) -> SparkFold {
    match name {
        // Replaced by a `With` expression.
        "nullif" | "between" => SparkFold::DeferredWith,
        "nvl" | "ifnull" | "nvl2" | "nullifzero" | "zeroifnull" | "array_size" | "arrays_zip"
        | "btrim" | "encode" | "ilike" | "left" | "right" | "map_contains_key" | "parse_url"
        | "regexp_count" | "regexp_substr" | "split_part" | "to_binary" | "try_to_binary"
        | "to_date" | "to_timestamp" | "try_to_timestamp" | "try_add" | "try_divide"
        | "try_mod" | "try_multiply" | "try_subtract" | "try_element_at" | "try_url_decode"
        | "url_decode" | "url_encode" | "vector_norm" | "vector_normalize"
        | "vector_cosine_similarity" | "vector_inner_product" | "vector_l2_distance"
        | "try_make_timestamp" | "make_time" | "to_time" | "try_to_time" => SparkFold::Deferred,
        // Only the BINARY forms are replaced.
        "lpad" | "rpad" if *ty == T::Binary => SparkFold::Deferred,
        // Only the `(date, time[, zone])` form is replaced.
        "make_timestamp" if argc <= 3 => SparkFold::Deferred,
        "hour" | "minute" | "second" if time_arg => SparkFold::Deferred,
        // Higher-order functions never override `foldable`.
        _ if higher_order::is_higher_order(name) => SparkFold::Deferred,
        _ => SparkFold::Plain,
    }
}

/// `DATE ± year-month interval` of the literal fast path. Spark wraps the subtraction in the
/// replaced `DatetimeSub`.
#[inline(never)]
fn date_add_months(date: Expr, months: Expr, is_sub: bool, ctx: &Ctx) -> Result<Expr> {
    let expr = Func::DateAddMonths.definition().bind_with(vec![date, months], Params::default(), ctx)?;
    apply_spark_fold(expr, if is_sub { SparkFold::Deferred } else { SparkFold::Plain }, ctx)
}

/// The strongest mark inside the constant arguments of a call. Such an argument can be folded
/// away or lifted into the call's parameters while the call is bound; what Spark defers inside
/// it still makes the whole call non-foldable. Two exceptions: Spark evaluates the schema and
/// options arguments of the JSON functions while it builds the expression, so they are not
/// its children; and `typeof` is foldable whatever its argument is, since it only reads the
/// argument's type.
// ponytail: walks each constant argument, quadratic in the depth of a constant-only chain;
// cache the mark on `Bound` if that ever shows up.
fn inherited_spark_fold(name: &str, args: &[Expr]) -> SparkFold {
    if matches!(name, "to_json" | "from_json" | "schema_of_json" | "typeof") {
        return SparkFold::Plain;
    }
    let inherited =
        args.iter().filter(|a| a.foldable()).map(Expr::spark_fold).max().unwrap_or(SparkFold::Plain);
    if datetime_sub(name, args) { inherited.max(SparkFold::Deferred) } else { inherited }
}

/// Whether Spark's `BinaryArithmeticWithDatetimeResolver` rewrites this subtraction to the
/// replaced `DatetimeSub`: an interval taken from anything that is not an interval. The one
/// exception is a whole-day interval taken from a DATE, which becomes a plain `DateAdd`; a
/// NULL left operand is first cast to the interval type.
fn datetime_sub(name: &str, args: &[Expr]) -> bool {
    use ir::DayTimeField::Day;
    let [left, right] = args else { return false };
    let interval = |t: &T| matches!(t, T::YearMonthInterval(..) | T::DayTimeInterval(..));
    name == "-"
        && interval(&right.ty)
        && !interval(&left.ty)
        && left.ty != T::Null
        && !matches!((&left.ty, &right.ty), (T::Date, T::DayTimeInterval(Day, Day)))
}

/// Records `fold` on the call an expansion evaluates last. Every path of `bind_expr` that
/// builds a call Spark defers goes through here.
fn apply_spark_fold(mut e: Expr, fold: SparkFold, ctx: &Ctx) -> Result<Expr> {
    fn mark(e: &mut Expr, fold: SparkFold) {
        match &mut e.kind {
            Kind::Call(b, _) => Arc::make_mut(b).spark_fold = fold,
            Kind::With(_, _, body) | Kind::Guard(_, _, body) => mark(body, fold),
            // A reference has nothing left to fold.
            _ => {}
        }
    }
    if fold != SparkFold::Plain {
        // An expansion already folded to a literal keeps a call to carry the mark.
        if matches!(e.kind, Kind::Lit(_)) {
            e = Func::Coalesce.bind(vec![e], ctx)?;
        }
        mark(&mut e, fold);
    }
    Ok(e)
}

/// Reads a constant `map(...)` of JSON options. Keys come back lower-cased and unique: Spark
/// looks options up through a `CaseInsensitiveMap`, in which the last spelling of a key wins.
fn parse_json_options_map(
    opt_expr: &Expr,
    ctx: &Ctx,
    budget: &mut Budget,
) -> Result<Vec<(String, String)>> {
    let Kind::Call(bc, map_args) = &opt_expr.kind else {
        return Err(plain_analysis("INVALID_OPTIONS.NON_MAP_FUNCTION", []));
    };
    if bc.def.id != Func::Map {
        return Err(plain_analysis("INVALID_OPTIONS.NON_MAP_FUNCTION", []));
    }
    let T::Map(kty, vty, _) = &opt_expr.ty else {
        return Err(plain_analysis("INVALID_OPTIONS.NON_MAP_FUNCTION", []));
    };
    if !matches!((kty.as_ref(), vty.as_ref()), (T::String, T::String)) {
        return Err(plain_analysis(
            "INVALID_OPTIONS.NON_STRING_TYPE",
            [format!("\"{}\"", types::spark_sql_type(&opt_expr.ty))],
        ));
    }
    // `CreateMap` keeps one slot per exact key, in order of first appearance.
    let mut slots: Vec<(String, String)> = Vec::with_capacity(map_args.len() / 2);
    for chunk in map_args.chunks_exact(2) {
        let (k_expr, v_expr) = (&chunk[0], &chunk[1]);
        if !k_expr.foldable() || !v_expr.foldable() {
            return Err(unsupported("json-option", "non-foldable JSON options map"));
        }
        // Spark evaluates the options before optimization, where the `With` expression such a
        // function is replaced by cannot be evaluated: it fails with an internal error.
        if chunk.iter().any(|e| e.spark_fold() == SparkFold::DeferredWith) {
            return Err(unsupported("json-option", "nullif or BETWEEN inside a JSON options map"));
        }
        let kf = if k_expr.atom() {
            k_expr.clone()
        } else {
            simplify::simplify(k_expr.clone(), false, &HashMap::new(), &mut facts::Columns::new(), budget)?
        };
        let vf = if v_expr.atom() {
            v_expr.clone()
        } else {
            simplify::simplify(v_expr.clone(), false, &HashMap::new(), &mut facts::Columns::new(), budget)?
        };
        let k_str = match &kf.kind {
            Kind::Lit(L::String(s)) => s.clone(),
            Kind::Lit(L::Null(_)) => {
                return Err(crate::errors::SparkErrorSite::new(
                    "NULL_MAP_KEY",
                    crate::errors::SparkExceptionKind::Runtime,
                )
                .error(vec![])
                .into_status());
            }
            _ => return Err(unsupported("json-option", "non-constant JSON option key")),
        };
        // `CreateMap` rejects an exact duplicate key unless the dedup policy is LAST_WIN, which
        // overwrites the value in the key's existing slot.
        let slot = slots.iter().position(|(k, _)| k == &k_str);
        if slot.is_some() && !ctx.map_key_dedup_last_win {
            return Err(crate::errors::SparkErrorSite::new(
                "DUPLICATED_MAP_KEY",
                crate::errors::SparkExceptionKind::Runtime,
            )
            .error(vec![
                k_str,
                "\"spark.sql.mapKeyDedupPolicy\"".into(),
            ])
            .into_status());
        }
        let v_str = match &vf.kind {
            Kind::Lit(L::String(s)) => s.clone(),
            Kind::Lit(L::Null(_)) => "null".into(),
            _ => return Err(unsupported("json-option", "non-constant JSON option value")),
        };
        match slot {
            Some(i) => slots[i].1 = v_str,
            None => slots.push((k_str, v_str)),
        }
    }
    // `CaseInsensitiveMap` then folds the slots in iteration order, a later spelling of the
    // same option replacing an earlier one.
    let exact_keys = slots.len();
    let mut pairs: Vec<(String, String)> = Vec::with_capacity(exact_keys);
    let mut respelled = false;
    for (k, v) in slots {
        let key = k.to_ascii_lowercase();
        if let Some(i) = pairs.iter().position(|(k, _)| k == &key) {
            respelled = true;
            pairs.remove(i);
        }
        pairs.push((key, v));
    }
    // A Scala `Map` of more than four entries iterates in hash order, so which spelling
    // comes last is not the written order.
    if respelled && exact_keys > 4 {
        return Err(unsupported(
            "json-option",
            "JSON option spelled in several letter cases among more than four options",
        ));
    }
    Ok(pairs)
}

fn parse_json_bool_opt(key: &str, val: &str) -> Result<bool> {
    if val.eq_ignore_ascii_case("true") {
        Ok(true)
    } else if val.eq_ignore_ascii_case("false") {
        Ok(false)
    } else {
        Err(unsupported(
            "json-option",
            format!("invalid boolean value '{val}' for JSON option '{key}'"),
        ))
    }
}

fn ddl_contains_char_varchar(ddl: &str) -> bool {
    let mut in_quote: Option<char> = None;
    let bytes = ddl.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if let Some(q) = in_quote {
            if ch == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if matches!(ch, '\'' | '"' | '`') {
            in_quote = Some(ch);
            i += 1;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let w = &ddl[start..i];
            if w.eq_ignore_ascii_case("char")
                || w.eq_ignore_ascii_case("varchar")
                || w.eq_ignore_ascii_case("character")
            {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' {
                    return true;
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

fn ddl_mentions_unsupported_spark_type(ddl: &str) -> bool {
    ddl.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|w| {
            w.eq_ignore_ascii_case("variant")
                || w.eq_ignore_ascii_case("interval")
                || w.eq_ignore_ascii_case("geography")
                || w.eq_ignore_ascii_case("geometry")
        })
}

fn parse_json_ddl_schema(ddl: &str) -> Result<T> {
    let trimmed = ddl.trim();
    if trimmed.starts_with('{') {
        return Err(unsupported(
            "json-schema",
            "JSON-formatted DataType schema string in from_json",
        ));
    }
    match ir::parse_ddl_type(ddl) {
        Ok((ty, has_annotations)) => {
            if has_annotations && ddl_contains_char_varchar(ddl) {
                return Err(plain_analysis("UNSUPPORTED_CHAR_OR_VARCHAR_AS_STRING", []));
            }
            Ok(ty)
        }
        Err(e) => {
            // A deliberate refusal from the type parser already says what is missing.
            if e.code() == tonic::Code::Unimplemented {
                return Err(e);
            }
            if ddl_mentions_unsupported_spark_type(trimmed) {
                return Err(unsupported("type", "unsupported Spark type in from_json schema"));
            }
            if trimmed.is_empty() {
                return Err(plain_analysis("PARSE_EMPTY_STATEMENT", []));
            }
            // Spark reports the failure of its final attempt, parsing the whole string as one
            // data type. Only the two shapes whose outcome is certain are mapped; quoting
            // would need Spark's real lexer.
            if !trimmed.contains(['`', '\'', '"']) {
                let is_word = |t: &str| {
                    !t.as_bytes()[0].is_ascii_digit()
                        && t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                };
                let mut toks = trimmed
                    .split_whitespace()
                    .flat_map(|w| w.split_inclusive(|c: char| !(c.is_ascii_alphanumeric() || c == '_')))
                    .flat_map(|t| {
                        let cut = t
                            .char_indices()
                            .next_back()
                            .filter(|(_, c)| !(c.is_ascii_alphanumeric() || *c == '_'))
                            .map_or(t.len(), |(i, _)| i);
                        [&t[..cut], &t[cut..]]
                    })
                    .filter(|t| !t.is_empty());
                let (first, second) = (toks.next(), toks.next());
                match (first, second) {
                    // `name type ...`: the first word reads as a type name and the second
                    // word is the unexpected token. ANTLR calls it extra input only when
                    // dropping it would complete the parse, i.e. when nothing follows.
                    // An unknown word followed by `<` fails the same way: only ARRAY, MAP
                    // and STRUCT take type arguments.
                    (Some(first), Some(second))
                        if is_word(first)
                            && (is_word(second)
                                || (second == "<"
                                    && !["array", "map", "struct"]
                                        .iter()
                                        .any(|k| first.eq_ignore_ascii_case(k)))) =>
                    {
                        let hint = match toks.next() {
                            None => format!(": extra input '{second}'"),
                            Some(_) => String::new(),
                        };
                        return Err(plain_analysis("PARSE_SYNTAX_ERROR", [format!("'{second}'"), hint]));
                    }
                    // A single (possibly nested) type with an unknown type name.
                    (Some(first), second) if is_word(first) && second.is_none_or(|t| t == "<") => {
                        // ponytail: the type name is read back from the parser's message;
                        // return it as data from `parse_ddl_type` if a second caller appears.
                        if let Some(name) = e
                            .message()
                            .strip_prefix("[UNSUPPORTED_DATATYPE] Unsupported data type ")
                            .and_then(|rest| rest.split('"').nth(1))
                        {
                            return Err(plain_analysis(
                                "UNSUPPORTED_DATATYPE",
                                [format!("\"{name}\"")],
                            ));
                        }
                    }
                    _ => {}
                }
            }
            Err(unsupported("json-schema", "schema string not recognized in from_json"))
        }
    }
}

fn schema_has_non_string_map_key(ty: &T) -> bool {
    match ty {
        T::Map(k, v, _) => {
            !matches!(k.as_ref(), T::String)
                || schema_has_non_string_map_key(k)
                || schema_has_non_string_map_key(v)
        }
        T::Array(e, _) => schema_has_non_string_map_key(e),
        T::Struct(fs) => fs.iter().any(|f| schema_has_non_string_map_key(&f.ty)),
        _ => false,
    }
}

fn eval_schema_of_json_call(
    bc: &crate::scalar::Bound,
    args: &[Expr],
    budget: &mut Budget,
) -> Result<Option<String>> {
    let json_expr = &args[0];
    let folded = if json_expr.atom() {
        json_expr.clone()
    } else {
        simplify::simplify(json_expr.clone(), false, &HashMap::new(), &mut facts::Columns::new(), budget)?
    };
    // Spark evaluates any foldable JSON argument, not only one the simplifier reduces.
    let evaluated;
    let s = match &folded.kind {
        Kind::Lit(L::String(s)) => s,
        _ => match crate::scalar::eval_foldable_str(&folded) {
            Some(Some(s)) => {
                evaluated = s;
                &evaluated
            }
            _ => return Ok(None),
        },
    };
    let flag = |key: &str, def: bool| match bc
        .params
        .options
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
    {
        Some("1") => true,
        Some("0") => false,
        _ => def,
    };
    let opts = crate::spark_kernels::JsonInferOptions {
        primitives_as_string: flag("ps", false),
        prefers_decimal: flag("pd", false),
        drop_field_if_all_null: flag("df", false),
        scanner: crate::spark_kernels::JsonScannerOpts {
            allow_single_quotes: flag("sq", true),
            allow_unquoted_control_chars: flag("ctrl", false),
            allow_numeric_leading_zeros: flag("lz", false),
            allow_non_numeric_numbers: flag("nn", true),
            allow_comments: flag("cm", false),
            allow_unquoted_field_names: flag("uf", false),
            allow_backslash_escaping_any_char: flag("bs", false),
        },
    };
    match crate::spark_kernels::infer_json_schema(s, opts) {
        Ok(ddl) => Ok(Some(ddl)),
        Err(crate::spark_kernels::JsonInferError::NegativeScale(scale)) => Err(plain_analysis(
            "NEGATIVE_SCALE_DISALLOWED",
            [scale.to_string(), crate::spark_kernels::NEGATIVE_SCALE_CONF.into()],
        )),
        Err(e) => Err(unsupported("json-schema", e.message())),
    }
}

fn expand_to_json(
    mut a: Vec<Expr>,
    call_label: &str,
    ctx: &Ctx,
    budget: &mut Budget,
) -> Result<Expr> {
    if a.is_empty() || a.len() > 2 {
        return Err(plain_analysis(
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            [
                "`to_json`".into(),
                "[1, 2]".into(),
                a.len().to_string(),
                "https://spark.apache.org/docs/latest".into(),
            ],
        ));
    }
    let mut params = Params::default();
    let pairs = match a.len() {
        2 => parse_json_options_map(&a.pop().unwrap(), ctx, budget)?,
        _ => Vec::new(),
    };
    // Spark's type check runs at analysis, before any option value is interpreted.
    if a[0].ty != T::Null && !matches!(a[0].ty, T::Struct(_) | T::Array(..) | T::Map(..)) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_JSON_SCHEMA",
            [
                format!("\"{call_label}\""),
                format!("\"{}\"", types::spark_sql_type(&a[0].ty)),
            ],
        ));
    }
    {
        for (k, v) in pairs {
            match k.as_str() {
                "ignorenullfields" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("in".into(), if b { "1" } else { "0" }.into()));
                }
                "dateformat" => params.options.push(("df".into(), v)),
                "timestampformat" => params.options.push(("tf".into(), v)),
                "timestampntzformat" => params.options.push(("nf".into(), v)),
                // Spark builds the formatter even when no TIME value is written.
                "timeformat" => params.options.push(("mf".into(), v)),
                // An unknown zone is reported by the kernel on the first non-NULL row.
                "timezone" => params.options.push(("tz".into(), v)),
                "pretty" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("p".into(), if b { "1" } else { "0" }.into()));
                }
                "writenonasciicharacterascodepoint" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("na".into(), if b { "1" } else { "0" }.into()));
                }
                "mode" => {}
                _ => {
                    return Err(unsupported(
                        "json-option",
                        format!("unsupported to_json option '{k}'"),
                    ));
                }
            }
        }
    }
    // Spark prints a STRUCT or ARRAY map key through `toString` of its physical form, which
    // is only readable text when the whole input was constant-folded.
    fn has_nested_map_key(t: &T) -> bool {
        match t {
            T::Map(k, v, _) => {
                matches!(k.as_ref(), T::Struct(_) | T::Array(..) | T::Map(..))
                    || has_nested_map_key(v)
            }
            T::Array(e, _) => has_nested_map_key(e),
            T::Struct(fs) => fs.iter().any(|f| has_nested_map_key(&f.ty)),
            _ => false,
        }
    }
    fn reads_input(e: &Expr, bound: &mut Vec<Id>) -> bool {
        match &e.kind {
            Kind::Lit(_) => false,
            Kind::Ref(id) => !bound.contains(id),
            Kind::Call(_, args) => args.iter().any(|x| reads_input(x, bound)),
            Kind::With(id, value, body) => {
                if reads_input(value, bound) {
                    return true;
                }
                bound.push(*id);
                let reads = reads_input(body, bound);
                bound.pop();
                reads
            }
            // Guards, subqueries and outer references are never constant-folded here.
            _ => true,
        }
    }
    let constant = !reads_input(&a[0], &mut Vec::new()) && !a[0].produces_draw();
    if !constant && has_nested_map_key(&a[0].ty) {
        return Err(unsupported("type", "non-constant STRUCT or ARRAY map key inside to_json"));
    }
    Func::ToJson.definition().bind_with(a, params, ctx)
}

fn expand_from_json(
    mut a: Vec<Expr>,
    arg_names: &[String],
    call_label: &str,
    ctx: &Ctx,
    budget: &mut Budget,
) -> Result<Expr> {
    if a.len() < 2 || a.len() > 3 {
        return Err(plain_analysis(
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            [
                "`from_json`".into(),
                "[2, 3]".into(),
                a.len().to_string(),
                "https://spark.apache.org/docs/latest".into(),
            ],
        ));
    }
    let opt_expr = if a.len() == 3 { Some(a.pop().unwrap()) } else { None };
    let schema_expr = a.pop().unwrap();
    let schema_label = arg_names.get(1).cloned().unwrap_or_default();
    let bad_schema = || {
        plain_analysis(
            "INVALID_SCHEMA.NON_STRING_LITERAL",
            [format!("\"{schema_label}\"")],
        )
    };
    if !schema_expr.spark_foldable() || schema_expr.ty != T::String {
        return Err(bad_schema());
    }
    let ddl_str = if let Kind::Call(bc, sargs) = &schema_expr.kind
        && bc.def.id == Func::SchemaOfJson
    {
        eval_schema_of_json_call(bc, sargs, budget)?.ok_or_else(bad_schema)?
    } else {
        let folded = if schema_expr.atom() {
            schema_expr.clone()
        } else {
            simplify::simplify(schema_expr, false, &HashMap::new(), &mut facts::Columns::new(), budget)?
        };
        match &folded.kind {
            Kind::Lit(L::String(s)) => s.clone(),
            Kind::Lit(L::Null(_)) => return Err(bad_schema()),
            // Spark evaluates any foldable schema expression.
            _ => match crate::scalar::eval_foldable_str(&folded) {
                Some(Some(s)) => s,
                Some(None) => return Err(bad_schema()),
                None => {
                    return Err(unsupported(
                        "json-schema",
                        "from_json schema expression is not evaluated at analysis time",
                    ));
                }
            },
        }
    };
    let schema_ty = parse_json_ddl_schema(&ddl_str)?;
    // `JsonToStructs.sql` renders a MAP-typed call as `entries`.
    let call_label = if matches!(schema_ty, T::Map(..)) { "entries" } else { call_label };

    let mut params = Params::default();
    let mut corrupt_col = "_corrupt_record".to_owned();
    let pairs = match opt_expr {
        Some(opt_expr) => parse_json_options_map(&opt_expr, ctx, budget)?,
        None => Vec::new(),
    };
    // `JsonToStructs.checkInputDataTypes`: the option's presence alone, then the schema, then
    // the input type. Option values are only interpreted afterwards.
    if pairs.iter().any(|(k, _)| k == "explodeembeddedarray") {
        return Err(plain_analysis(
            "EXPLODE_EMBEDDED_ARRAY_UNSUPPORTED_USAGE",
            ["the from_json function".into()],
        ));
    }
    if !matches!(schema_ty, T::Struct(_) | T::Array(..) | T::Map(..)) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_JSON_SCHEMA",
            [
                format!("\"{call_label}\""),
                format!("\"{}\"", types::spark_sql_type(&schema_ty)),
            ],
        ));
    }
    // Spark accepts a map key of any string type; the JSON kernels read plain strings only.
    if types::contains_collation(&schema_ty) {
        return Err(unsupported("collation", "collated string in a JSON schema"));
    }
    if schema_has_non_string_map_key(&schema_ty) {
        return Err(analysis(
            "DATATYPE_MISMATCH.INVALID_JSON_MAP_KEY_TYPE",
            [
                format!("\"{call_label}\""),
                format!("\"{}\"", types::spark_sql_type(&schema_ty)),
            ],
        ));
    }
    if a[0].ty != T::Null && a[0].ty != T::String {
        return Err(analysis(
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            [
                format!("\"{call_label}\""),
                "first".into(),
                "\"STRING\"".into(),
                format!("\"{}\"", arg_names[0]),
                format!("\"{}\"", types::spark_sql_type(&a[0].ty)),
            ],
        ));
    }
    {
        for (k, v) in pairs {
            match k.as_str() {
                "mode" => {
                    if v.eq_ignore_ascii_case("dropmalformed") {
                        // Spark raises `PARSE_MODE_UNSUPPORTED` when it builds the parser on
                        // the first non-NULL row; the kernel does the same.
                        params.options.push(("um".into(), "DROPMALFORMED".into()));
                    } else if v.eq_ignore_ascii_case("failfast") {
                        return Err(unsupported("json-option", "FAILFAST mode in from_json"));
                    }
                    // Spark falls back to PERMISSIVE on unknown mode values.
                }
                "dateformat" => params.options.push(("df".into(), v)),
                "timestampformat" => params.options.push(("tf".into(), v)),
                "timestampntzformat" => params.options.push(("nf".into(), v)),
                "timeformat" => params.options.push(("mf".into(), v)),
                // An unknown zone is reported by the kernel on the first non-NULL row.
                "timezone" => params.options.push(("tz".into(), v)),
                "columnnameofcorruptrecord" => {
                    corrupt_col = v.clone();
                    params.options.push(("cc".into(), v));
                }
                "allowcomments" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("cm".into(), if b { "1" } else { "0" }.into()));
                }
                "allowunquotedfieldnames" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("uf".into(), if b { "1" } else { "0" }.into()));
                }
                "allowsinglequotes" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("sq".into(), if b { "1" } else { "0" }.into()));
                }
                "allownumericleadingzeros" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("lz".into(), if b { "1" } else { "0" }.into()));
                }
                "allownonnumericnumbers" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("nn".into(), if b { "1" } else { "0" }.into()));
                }
                "allowbackslashescapinganycharacter" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("bs".into(), if b { "1" } else { "0" }.into()));
                }
                "allowunquotedcontrolchars" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("ctrl".into(), if b { "1" } else { "0" }.into()));
                }
                "primitivesasstring" | "prefersdecimal" => {
                    let _ = parse_json_bool_opt(&k, &v)?;
                }
                _ => {
                    return Err(unsupported(
                        "json-option",
                        format!("unsupported from_json option '{k}'"),
                    ));
                }
            }
        }
    }

    // Spark wraps an ARRAY or MAP schema in a struct with one field named `value`; a corrupt
    // record column of that name removes the field and the result is NULL or a cast failure.
    if !matches!(schema_ty, T::Struct(_)) && corrupt_col == "value" {
        return Err(unsupported(
            "json-option",
            "columnNameOfCorruptRecord 'value' with an ARRAY or MAP schema in from_json",
        ));
    }
    // `StructType.getFieldIndex` resolves a duplicated name to its last field. A non-STRING
    // corrupt-record column is an error of the lazily built parser, so it is deferred too.
    if let T::Struct(fields) = &schema_ty
        && let Some(cf) = fields.iter().rev().find(|f| f.name == corrupt_col)
        && cf.ty != T::String
    {
        params
            .options
            .push(("ct".into(), format!("\"{}\"", types::spark_sql_type(&cf.ty))));
    }
    params.target = Some(schema_ty);
    Func::FromJson.definition().bind_with(a, params, ctx)
}

fn expand_schema_of_json(
    mut a: Vec<Expr>,
    arg_names: &[String],
    call_label: &str,
    ctx: &Ctx,
    budget: &mut Budget,
) -> Result<Expr> {
    if a.is_empty() || a.len() > 2 {
        return Err(plain_analysis(
            "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
            [
                "`schema_of_json`".into(),
                "[1, 2]".into(),
                a.len().to_string(),
                "https://spark.apache.org/docs/latest".into(),
            ],
        ));
    }
    let mut params = Params::default();
    if a.len() == 2 {
        let opt_expr = a.pop().unwrap();
        let pairs = parse_json_options_map(&opt_expr, ctx, budget)?;
        for (k, v) in pairs {
            match k.as_str() {
                "primitivesasstring" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("ps".into(), if b { "1" } else { "0" }.into()));
                }
                "prefersdecimal" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("pd".into(), if b { "1" } else { "0" }.into()));
                }
                "dropfieldifallnull" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("df".into(), if b { "1" } else { "0" }.into()));
                }
                "allowcomments" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("cm".into(), if b { "1" } else { "0" }.into()));
                }
                "allowunquotedfieldnames" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("uf".into(), if b { "1" } else { "0" }.into()));
                }
                "allowsinglequotes" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("sq".into(), if b { "1" } else { "0" }.into()));
                }
                "allownumericleadingzeros" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("lz".into(), if b { "1" } else { "0" }.into()));
                }
                "allownonnumericnumbers" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("nn".into(), if b { "1" } else { "0" }.into()));
                }
                "allowbackslashescapinganycharacter" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("bs".into(), if b { "1" } else { "0" }.into()));
                }
                "allowunquotedcontrolchars" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    params.options.push(("ctrl".into(), if b { "1" } else { "0" }.into()));
                }
                "infertimestamp" => {
                    let b = parse_json_bool_opt(&k, &v)?;
                    if b {
                        return Err(unsupported(
                            "json-option",
                            "inferTimestamp=true in schema_of_json",
                        ));
                    }
                }
                _ => {
                    return Err(unsupported(
                        "json-option",
                        format!("unsupported schema_of_json option '{k}'"),
                    ));
                }
            }
        }
    }
    let json_arg = &a[0];
    if !json_arg.spark_foldable() {
        return Err(analysis(
            "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT",
            [
                format!("\"{call_label}\""),
                "`json`".into(),
                format!("\"{}\"", types::spark_sql_type(&json_arg.ty)),
                format!("\"{}\"", arg_names[0]),
            ],
        ));
    }
    let folded = if json_arg.atom() {
        json_arg.clone()
    } else {
        simplify::simplify(json_arg.clone(), false, &HashMap::new(), &mut facts::Columns::new(), budget)?
    };
    if matches!(folded.kind, Kind::Lit(L::Null(_))) {
        return Err(analysis(
            "DATATYPE_MISMATCH.UNEXPECTED_NULL",
            [format!("\"{call_label}\""), "json".into()],
        ));
    }
    if json_arg.ty != T::String {
        return Err(analysis(
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            [
                format!("\"{call_label}\""),
                "first".into(),
                "\"STRING\"".into(),
                format!("\"{}\"", arg_names[0]),
                format!("\"{}\"", types::spark_sql_type(&json_arg.ty)),
            ],
        ));
    }
    Func::SchemaOfJson.definition().bind_with(a, params, ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analyze(plan: ir::Plan, conf: &HashMap<String, String>) -> Result<Read> {
        super::analyze(plan, &Snapshot { settings: conf.clone(), now: 0 }, &EvidenceMap::new())
    }

    #[test]
    fn duplicate_plan_id_cannot_replace_an_existing_scope() {
        let mut input = ir::Plan::boxed(Node::Empty { one_row: true });
        input.plan_id = Some(7);
        let plan =
            ir::Plan { plan_id: Some(7), node: Node::Alias { input, name: "a".into(), columns: vec![] } };
        let err = analyze(plan, &HashMap::new()).err().expect("duplicate plan id");
        assert!(err.message().contains("[U-multi]"));
    }

    #[test]
    fn union_scopes_plan_ids_and_allocates_fresh_outputs() {
        let union = |right_id| {
            let mut plan =
                crate::from_sql::parse_query("SELECT id FROM range(1) UNION ALL SELECT id FROM range(1)")
                    .unwrap();
            let Node::SetOp { left, right, .. } = &mut plan.node else { panic!() };
            left.plan_id = Some(1);
            right.plan_id = Some(right_id);
            plan.plan_id = Some(3);
            plan
        };
        let project = |id| {
            ir::Plan::new(Node::Project {
                input: Some(Box::new(union(2))),
                exprs: vec![E::Column { name: vec!["id".into()], plan_id: Some(id) }],
            })
        };
        for plan in [union(1), union(3), project(1), project(2)] {
            let err = analyze(plan, &HashMap::new()).err().unwrap();
            assert!(err.message().contains("[U-multi]"), "{err}");
        }
        let r = analyze(project(3), &HashMap::new()).unwrap();
        let Input::Set { left, right, columns, .. } = &r.plan.input else { panic!() };
        assert_eq!(columns[0].id, r.plan.output[0].id);
        let ids = [left.output[0].id, right.output[0].id, columns[0].id];
        assert_eq!(ids.into_iter().collect::<std::collections::HashSet<_>>().len(), 3);
    }

    #[test]
    fn positional_union_aligns_types_and_rejects_unproved_pairs() {
        let bind = |sql| analyze(crate::from_sql::parse_query(sql).unwrap(), &HashMap::new());
        let r = bind("SELECT 1 AS a, 2L AS b UNION ALL SELECT 3L AS x, NULL AS y").unwrap();
        let Input::Set { left, right, columns, .. } = &r.plan.input else { panic!() };
        assert_eq!(columns[0].name, "a");
        assert_eq!(columns[1].name, "b");
        assert!(!columns[0].nullable && columns[1].nullable);
        assert!(left.output.iter().chain(&right.output).chain(columns).all(|a| a.ty == T::Long));
        assert!(left.ops.last().unwrap().exprs()[0].call(Func::Cast).is_some());
        for sql in [
            "SELECT '1' UNION ALL SELECT id FROM range(2)",
            "SELECT '1' UNION ALL SELECT 2",
            "SELECT CAST(NULL AS DECIMAL(38, 20)) UNION ALL SELECT CAST(NULL AS DECIMAL(38, 0))",
            "SELECT 1.0 UNION ALL SELECT 1e0",
        ] {
            let err = bind(sql).err().expect(sql);
            assert_eq!(err.code(), tonic::Code::Unimplemented, "{sql}: {err}");
        }
        for sql in [
            "SELECT array(1) UNION ALL SELECT array(2)",
            "SELECT array(1) UNION SELECT array(2)",
            "SELECT 1 INTERSECT SELECT 1",
            "SELECT 1 EXCEPT ALL SELECT 1",
        ] {
            assert!(bind(sql).is_ok(), "{sql}: {:?}", bind(sql).err());
        }
    }

    fn by_name(l: &str, r: &str, allow_missing: bool) -> Result<Read> {
        let plan = ir::Plan::new(Node::SetOp {
            left: Box::new(crate::from_sql::parse_query(l).unwrap()),
            right: Box::new(crate::from_sql::parse_query(r).unwrap()),
            op: ir::SetOpKind::Union,
            all: true,
            by_name: true,
            allow_missing,
        });
        analyze(plan, &HashMap::new())
    }

    // Spark 4.3.0 ResolveUnion, probed live through Connect unionByName.
    #[test]
    fn union_by_name_reports_spark_resolution_errors() {
        for (l, r, allow_missing, expected) in [
            ("SELECT 1 z, 2 Z, 3 B, 4 b", "SELECT 1 a", false, "[COLUMN_ALREADY_EXISTS] The column `b` "),
            ("SELECT 1 A, 2 a", "SELECT 1 a", true, "[COLUMN_ALREADY_EXISTS] The column `a` already"),
            ("SELECT 1 a, 2 c", "SELECT 1 a, 2 a", false, "[COLUMN_ALREADY_EXISTS] The column `a` already"),
            ("SELECT 1 a, 2 b", "SELECT 1 a, 2 a", true, "[COLUMN_ALREADY_EXISTS] The column `a` already"),
            ("SELECT 1 a, 2 b", "SELECT 1 a", false, r#"Cannot resolve column name "b" among (a)."#),
            ("SELECT 1 x, 2 b", "SELECT 1 a, 2 c, 3 B", false, r#"column name "x" among (a, c, B)."#),
            ("SELECT 1 a", "SELECT 1 A, 2 b", false, "first input has 1 columns and the second input has 2 columns."),
            ("SELECT 1 `a.b`, 2 `a.b`", "SELECT 1 a", false, "[COLUMN_ALREADY_EXISTS] The column `a`.`b` already"),
        ] {
            let err = by_name(l, r, allow_missing).err().expect(l);
            assert!(err.message().contains(expected), "{l} | {r}: {err}");
        }
        // allow_missing without by_name is rejected rather than ignored.
        let bad = ir::Plan::new(Node::SetOp {
            left: Box::new(crate::from_sql::parse_query("SELECT 1 a").unwrap()),
            right: Box::new(crate::from_sql::parse_query("SELECT 2 a").unwrap()),
            op: ir::SetOpKind::Union,
            all: true,
            by_name: false,
            allow_missing: true,
        });
        assert!(analyze(bad, &HashMap::new()).is_err());
        // Cross-branch proofs (lossy_cast, peer_rows) survive unionByName reorder and padding.
        let cast_plan = ir::Plan::new(Node::SetOp {
            left: Box::new(
                crate::from_sql::parse_query(
                    "SELECT CAST(id AS FLOAT) AS v, 1L k FROM range(16777217, 16777218)",
                )
                .unwrap(),
            ),
            right: Box::new(crate::from_sql::parse_query("SELECT 2e0 AS v").unwrap()),
            op: ir::SetOpKind::Union,
            all: true,
            by_name: true,
            allow_missing: true,
        });
        let mut cast_read = super::analyze(cast_plan, &Default::default(), &Default::default()).unwrap();
        super::place::place_for_plan(&mut cast_read).unwrap();
        let peer_union = ir::Plan::new(Node::SetOp {
            left: Box::new(
                crate::from_sql::parse_query("SELECT id AS k FROM range(3) GROUP BY id LIMIT 2").unwrap(),
            ),
            right: Box::new(crate::from_sql::parse_query("SELECT 1L AS m").unwrap()),
            op: ir::SetOpKind::Union,
            all: true,
            by_name: true,
            allow_missing: true,
        });
        let peer_div = ir::Plan::new(Node::Filter {
            input: Box::new(peer_union),
            cond: crate::ir::Expr::Function {
                name: "==".into(),
                args: vec![
                    crate::ir::Expr::Function {
                        name: "div".into(),
                        args: vec![
                            crate::ir::Expr::Literal(crate::ir::Literal::Long(1)),
                            crate::ir::Expr::Column { name: vec!["k".into()], plan_id: None },
                        ],
                        distinct: false,
                        filter: None,
                    },
                    crate::ir::Expr::Literal(crate::ir::Literal::Long(1)),
                ],
                distinct: false,
                filter: None,
            },
        });
        let mut peer_read = super::analyze(peer_div, &Default::default(), &Default::default()).unwrap();
        let peer_err = super::place::place_for_plan(&mut peer_read).unwrap_err();
        assert!(peer_err.message().contains("[U-peer-limit]"), "{peer_err}");
        // Spark would merge nested fields by name; only flat scalars are aligned.
        for allow_missing in [false, true] {
            let array = ir::Field { name: "a".into(), ty: T::Array(Box::new(T::Long), true), nullable: true };
            let local = Node::LocalRelation { data: None, schema: Some(vec![array]) };
            let plan = ir::Plan::new(Node::SetOp {
                left: ir::Plan::boxed(local.clone()),
                right: ir::Plan::boxed(local),
                op: ir::SetOpKind::Union,
                all: true,
                by_name: true,
                allow_missing,
            });
            let err = analyze(plan, &HashMap::new()).err().unwrap();
            assert!(err.message().contains("unionByName with a non-scalar column"), "{err}");
        }
    }

    #[test]
    fn union_by_name_aligns_right_and_pads_both_sides() {
        let r = by_name("SELECT t.id, t.id + 1 AS k FROM range(2) t", "SELECT 7L K, 8 ID", false).unwrap();
        let Input::Set { left, right, columns, .. } = &r.plan.input else { panic!() };
        assert_eq!(right.output.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(), ["ID", "K"]);
        assert_eq!(columns.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(), ["id", "k"]);
        assert_eq!(columns[0].qualifier.as_deref(), Some("t"));
        assert!(columns.iter().all(|a| a.ty == T::Long && !a.nullable));
        assert_eq!(left.output.len(), 2);
        // Left columns first, then right-only ones; pads are typed NULLs.
        let r = by_name("SELECT t.id, 2.5 d FROM range(1) t", "SELECT 3 x, 4L ID", true).unwrap();
        let Input::Set { left, right, columns, .. } = &r.plan.input else { panic!() };
        let shape: Vec<_> = columns.iter().map(|a| (a.name.as_str(), a.ty.clone(), a.nullable)).collect();
        assert_eq!(shape, [("id", T::Long, false), ("d", T::Decimal(2, 1), true), ("x", T::Int, true)]);
        assert_eq!(columns[0].qualifier.as_deref(), Some("t"));
        assert!(columns[1].qualifier.is_none() && columns[2].qualifier.is_none());
        let pad =
            |s: &Stage| s.ops.iter().flat_map(Op::exprs).any(|x| x.ty == T::Decimal(2, 1) && x.nullable);
        assert!(pad(right) && !pad(left));
    }

    #[test]
    fn zero_column_distinct_never_becomes_global() {
        let input = ir::Plan::boxed(Node::Empty { one_row: true });
        let plan = ir::Plan::new(Node::Distinct { input, columns: vec![] });
        let err = analyze(plan, &HashMap::new()).err().expect("empty DISTINCT must fail");
        assert!(err.message().contains("[U-empty-project]"));
    }

    #[test]
    fn seeded_occurrences_and_per_call_modes_are_independent() {
        let r = analyze(
            crate::from_sql::parse_query("SELECT rand(7),rand(7),try_add(CAST('x' AS INT),1)").unwrap(),
            &HashMap::new(),
        )
        .unwrap();
        let Some(Op::Let(Binding::Project(items))) = r.plan.ops.last() else { panic!() };
        let call = |i: usize| match &items[i].1.kind {
            Kind::Call(b, _) => b,
            _ => panic!(),
        };
        assert_ne!(call(0).occurrence_id, call(1).occurrence_id);
        for i in 0..2 {
            assert_eq!(call(i).params.seed, Some(7));
            assert!(call(i).positional && !call(i).foldable);
            assert_eq!(call(i).state, StateKind::OrderedStream);
        }
        assert_eq!(call(0).body, call(1).body);
        assert_eq!(call(2).params.eval_mode, Some(Mode::Try));
        let unsupported = crate::from_sql::parse_query("SELECT try_add(true,1)").unwrap();
        let Err(err) = analyze(unsupported, &HashMap::new()) else { panic!() };
        assert!(err.message().contains("[U-try-eval]"));
        assert_eq!(call(2).ctx.mode, Mode::Ansi);
        assert!(!call(2).fallible && items[2].1.fallible());
    }

    #[test]
    fn unknown_integer_bounds_cannot_become_all_null() {
        use arrow_array::{Int64Array, UInt64Array};
        use arrow_schema::DataType as A;
        let mut range = LocalBounds::AllNull;
        local_bounds(&Int64Array::from(vec![None]), &A::Int64, &mut range);
        assert_eq!(range, LocalBounds::AllNull);
        local_bounds(&Int64Array::from(vec![4]), &A::Int64, &mut range);
        assert_eq!(range, LocalBounds::Values(4, 4));
        local_bounds(&Int64Array::from(vec![2]), &A::Int32, &mut range);
        local_bounds(&Int64Array::from(vec![1]), &A::Int64, &mut range);
        assert_eq!(range, LocalBounds::Unknown);
        range = LocalBounds::AllNull;
        local_bounds(&UInt64Array::from(vec![1]), &A::UInt64, &mut range);
        assert_eq!(range, LocalBounds::Unknown);
    }
    #[test]
    fn star_ordinal_and_duplicate_outputs() {
        let read = analyze(
            crate::from_sql::parse_query("SELECT *, id FROM range(2) ORDER BY 2").unwrap(),
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(read.plan.output[0].id, read.plan.output[1].id);
        assert!(matches!(read.plan.ops.last(),Some(Op::Sort(keys)) if keys[0].id==read.plan.output[1].id));
    }
    #[test]
    fn sort_name_resolution_stops_at_the_current_select() {
        let bind = |sql| analyze(crate::from_sql::parse_query(sql).unwrap(), &HashMap::new());
        for sql in [
            "SELECT x FROM (SELECT id x FROM range(4)) ORDER BY id DESC",
            "SELECT x FROM (SELECT id x FROM range(4)) q ORDER BY q.id+1",
            "SELECT 1 AS x, 2 AS x ORDER BY x",
        ] {
            assert!(bind(sql).err().unwrap().message().contains("UNRESOLVED_COLUMN"));
        }
        for sql in [
            "SELECT y FROM (SELECT id y, id%2 id FROM range(5)) ORDER BY id",
            "SELECT id%2 id, id FROM range(5) ORDER BY id",
            "SELECT id*2 b FROM range(3) ORDER BY id%2, id",
        ] {
            let r = bind(sql).unwrap();
            let Some(Op::Sort(keys)) = r.plan.ops.last() else { panic!() };
            assert_eq!(keys.last().unwrap().id, if sql.starts_with("SELECT y") { 3 } else { 1 });
        }
    }

    #[test]
    fn case_sensitive_configuration_precedes_name_resolution() {
        let conf = HashMap::from([("spark.sql.caseSensitive".into(), "true".into())]);
        let plan = crate::from_sql::parse_query("SELECT a FROM (SELECT 1 AS a, 2 AS A) t").unwrap();
        let err = analyze(plan.clone(), &conf).err().unwrap();
        assert!(err.message().contains("[U-configuration]"), "{err}");
        let err = analyze(plan, &HashMap::new()).err().unwrap();
        assert!(err.message().contains("[AMBIGUOUS_REFERENCE]"), "{err}");
    }

    #[test]
    fn generated_labels_only_need_ascii_for_name_resolution() {
        let bind = |sql| analyze(crate::from_sql::parse_query(sql).unwrap(), &HashMap::new());
        bind("SELECT '\u{212a}'").unwrap();
        for sql in ["SELECT k FROM (SELECT '\u{212a}') t", "SELECT 1 AS `É`", "SELECT `é` FROM range(1)"] {
            let err = bind(sql).err().unwrap();
            assert!(err.message().contains("[U-case-collision]"), "{sql}: {err}");
        }
    }

    #[test]
    fn unmodeled_conf_is_not_ignored() {
        for key in ["spark.sql.caseSensitive", "spark.sql.codegen.unmodeled"] {
            let conf = HashMap::from([(key.into(), "true".into())]);
            assert!(analyze(crate::from_sql::parse_query("SELECT 1").unwrap(), &conf).is_err());
        }
    }
}
