//! Rule S normalizes a bound plan. Rule E then schedules each live definition
//! once, at its first point of demand. Neither pass queries the execution engine.
use super::facts::{self, Columns, infer};
use super::simplify::{boolean, factors, same_pred, simplify};
use crate::ir::{DataType as T, Literal as L};
use crate::logical::*;
use crate::scalar::{Func as F, Test, Tpl};
use crate::{types, unsupported};
use std::collections::{HashMap, HashSet};
use tonic::Status;

pub(super) fn range_rows(start: i64, end: i64, step: i64) -> u64 {
    if (step > 0 && start < end) || (step < 0 && start > end) {
        start.abs_diff(end).div_ceil(step.unsigned_abs())
    } else {
        0
    }
}

/// Demand-based placement for direct `goose-plan` lowering.
/// Preserves left-to-right short-circuit guarding for nullable fallible producers
/// (such as `WHERE id > 0 AND x > 3` over `x = 10 DIV id`) without hoisting
/// `IS NOT NULL` checks ahead of earlier guard predicates, allows unbounded
/// `SUM`/`AVG`/`TRY_SUM`/`TRY_AVG` aggregates handled by native Spark UDAFs,
/// and enforces join volatility and transitive-filter safety.
pub fn place_for_plan(r: &mut Read) -> Result<()> {
    let strict = contains_join(&r.plan);
    let ctes = HashMap::new();
    place_stage_with(&mut r.plan, &mut r.budget, &r.rules.ctx, 1, strict, &ctes)?;
    verify_placed_with(r)
}

fn expr_contains_join(expr: &Expr) -> bool {
    match &expr.kind {
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            contains_join(subquery)
        }
        Kind::InSubquery { expr, subquery, .. } => {
            expr_contains_join(expr) || contains_join(subquery)
        }
        Kind::Call(_, args) => args.iter().any(expr_contains_join),
        Kind::With(_, v, body) => expr_contains_join(v) || expr_contains_join(body),
        Kind::Guard(_, _, body) => expr_contains_join(body),
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => false,
    }
}

fn contains_join(plan: &Stage) -> bool {
    let mut pending = vec![plan];
    while let Some(stage) = pending.pop() {
        if stage.ops.iter().any(|op| op.exprs().into_iter().any(expr_contains_join)) {
            return true;
        }
        match &stage.input {
            Input::Join { .. } => return true,
            Input::Set { left, right, .. } => pending.extend([&**left, &**right]),
            Input::WithCtes { ctes, body, .. } => {
                pending.push(body);
                pending.extend(ctes.iter().map(|c| &c.plan));
            }
            Input::Leaf(_) => {}
        }
    }
    false
}

#[inline(never)]
fn stage_col_deps(
    input_deps: Vec<(Id, HashSet<Id>)>,
    ops: &[Op],
    output: &[Attr],
) -> Box<Vec<HashSet<Id>>> {
    let mut deps: HashMap<Id, HashSet<Id>> = input_deps.into_iter().collect();
    let expand = |expr: &Expr, deps: &HashMap<Id, HashSet<Id>>| -> HashSet<Id> {
        let mut raw = HashSet::new();
        expr.refs(&mut raw);
        let mut out = HashSet::new();
        for id in raw {
            if let Some(d) = deps.get(&id) {
                out.extend(d.iter().copied());
            } else {
                out.insert(id);
            }
        }
        out
    };
    for op in ops {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (id, x) in items {
                    let mut d = expand(x, &deps);
                    d.insert(*id);
                    deps.insert(*id, d);
                }
            }
            Op::Let(Binding::Slot { id, expr, .. }) => {
                let mut d = expand(expr, &deps);
                d.insert(*id);
                deps.insert(*id, d);
            }
            Op::Aggregate { keys, calls } => {
                let mut next = HashMap::new();
                for (id, x) in keys {
                    let mut d = expand(x, &deps);
                    d.insert(*id);
                    next.insert(*id, d);
                }
                for (id, _) in calls {
                    next.insert(*id, HashSet::from([*id]));
                }
                deps = next;
            }
            Op::Window { calls, .. } => {
                for (id, _) in calls {
                    deps.insert(*id, HashSet::from([*id]));
                }
            }
            _ => {}
        }
    }
    Box::new(
        output
            .iter()
            .map(|a| deps.remove(&a.id).unwrap_or_else(|| HashSet::from([a.id])))
            .collect(),
    )
}

#[inline(never)]
fn set_input_deps(
    columns: &[Attr],
    l: &VerifiedOutput,
    r: &VerifiedOutput,
) -> Vec<(Id, HashSet<Id>)> {
    columns
        .iter()
        .enumerate()
        .map(|(pos, col)| {
            let mut combined = HashSet::from([col.id]);
            if let Some(d) = l.col_deps.as_deref().and_then(|v| v.get(pos)) {
                combined.extend(d.iter().copied());
            } else if let Some((a, _)) = l.columns.get(pos) {
                combined.insert(a.id);
            }
            if let Some(d) = r.col_deps.as_deref().and_then(|v| v.get(pos)) {
                combined.extend(d.iter().copied());
            } else if let Some((a, _)) = r.columns.get(pos) {
                combined.insert(a.id);
            }
            (col.id, combined)
        })
        .collect()
}

#[inline(never)]
fn join_input_deps(
    columns: &[Attr],
    split: usize,
    on: &[JoinCond],
    l: &VerifiedOutput,
    r: &VerifiedOutput,
) -> Vec<(Id, HashSet<Id>)> {
    let mut child_deps: HashMap<Id, HashSet<Id>> = HashMap::new();
    for (pos, (a, _)) in l.columns.iter().enumerate() {
        let d = l
            .col_deps
            .as_deref()
            .and_then(|v| v.get(pos))
            .cloned()
            .unwrap_or_else(|| HashSet::from([a.id]));
        child_deps.insert(a.id, d);
    }
    for (pos, (a, _)) in r.columns.iter().enumerate() {
        let d = r
            .col_deps
            .as_deref()
            .and_then(|v| v.get(pos))
            .cloned()
            .unwrap_or_else(|| HashSet::from([a.id]));
        child_deps.insert(a.id, d);
    }
    for eq in on {
        let mut combined = HashSet::new();
        if let Some(d) = child_deps.get(&eq.left) {
            combined.extend(d.iter().copied());
        } else {
            combined.insert(eq.left);
        }
        if let Some(d) = child_deps.get(&eq.right) {
            combined.extend(d.iter().copied());
        } else {
            combined.insert(eq.right);
        }
        for d in child_deps.values_mut() {
            if d.iter().any(|id| combined.contains(id)) {
                d.extend(combined.iter().copied());
            }
        }
    }
    let mut out = Vec::with_capacity(columns.len());
    for (pos, (a, _)) in l.columns.iter().take(split).enumerate() {
        let mut d = child_deps.get(&a.id).cloned().unwrap_or_else(|| HashSet::from([a.id]));
        d.insert(columns[pos].id);
        out.push((columns[pos].id, d));
    }
    for (pos, (a, _)) in r.columns.iter().take(columns.len().saturating_sub(split)).enumerate() {
        let mut d = child_deps.get(&a.id).cloned().unwrap_or_else(|| HashSet::from([a.id]));
        d.insert(columns[split + pos].id);
        out.push((columns[split + pos].id, d));
    }
    out
}

#[inline(never)]
fn with_ctes_boundary_and_deps(
    columns: &[Attr],
    defs: &[CteDef],
    body_out: &VerifiedOutput,
    strict: bool,
) -> (Box<Boundary>, Vec<(Id, HashSet<Id>)>) {
    let mut facts = Columns::new();
    let mut col_pushable = HashMap::new();
    let mut col_non_key_agg = HashMap::new();
    let mut col_fallible = HashMap::new();
    let mut col_lower_barrier = HashMap::new();
    let mut col_overflow_agg_key = HashMap::new();
    let mut risky = HashSet::new();
    let mut deps = Vec::new();
    for (pos, (out_attr, (_, fact))) in columns.iter().zip(&body_out.columns).enumerate() {
        facts.insert(out_attr.id, facts::join_column(*fact, false));
        if body_out.col_risky.get(pos).copied().unwrap_or(false) {
            risky.insert(out_attr.id);
        }
        col_pushable.insert(
            out_attr.id,
            body_out.col_pushable.get(pos).copied().unwrap_or(false),
        );
        col_non_key_agg.insert(
            out_attr.id,
            body_out.col_non_key_agg.get(pos).copied().unwrap_or(false),
        );
        col_fallible.insert(
            out_attr.id,
            body_out.col_fallible.get(pos).copied().unwrap_or(false),
        );
        col_lower_barrier.insert(
            out_attr.id,
            body_out.col_lower_barrier.get(pos).copied().unwrap_or(false),
        );
        if let Some(ok) = body_out.col_overflow_agg_key.get(pos).copied().flatten() {
            col_overflow_agg_key.insert(out_attr.id, ok);
        }
        if strict {
            let mut d = body_out
                .col_deps
                .as_deref()
                .and_then(|v| v.get(pos))
                .cloned()
                .unwrap_or_else(|| HashSet::from([out_attr.id]));
            d.insert(out_attr.id);
            deps.push((out_attr.id, d));
        }
    }
    let mut escaped_ctes = HashSet::new();
    let mut own_fallible = body_out.own_fallible;
    for &cte_id in &body_out.fallible_ctes {
        if defs.iter().any(|d| d.id == cte_id) {
            own_fallible = true;
        } else {
            escaped_ctes.insert(cte_id);
        }
    }
    (
        Box::new(Boundary {
            columns: facts,
            col_pushable,
            col_non_key_agg,
            col_fallible,
            col_lower_barrier,
            col_overflow_agg_key,
            fallible: body_out.fallible,
            own_fallible,
            fallible_ctes: escaped_ctes,
            fallible_set: false,
            peer_rows: body_out.peer_rows,
            has_filter: body_out.has_filter,
            risky,
        }),
        deps,
    )
}

#[inline(never)]
fn cte_ref_boundary_and_deps(
    id: CteId,
    columns: &[Attr],
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
    strict: bool,
) -> (Box<Boundary>, Vec<(Id, HashSet<Id>)>) {
    let mut input = Box::new(Boundary::default());
    let mut deps = Vec::new();
    if let Some(cte_out) = ctes.get(&id) {
        input.fallible = cte_out.fallible;
        if cte_out.fallible {
            if cte_out.own_fallible {
                input.fallible_ctes.insert(id);
            }
            input.fallible_ctes.extend(cte_out.fallible_ctes.iter().copied());
        }
        input.peer_rows = cte_out.peer_rows;
        input.has_filter = cte_out.has_filter;
        for (pos, col) in columns.iter().enumerate() {
            input.col_pushable.insert(
                col.id,
                cte_out.col_pushable.get(pos).copied().unwrap_or(false),
            );
            input.col_non_key_agg.insert(
                col.id,
                cte_out.col_non_key_agg.get(pos).copied().unwrap_or(false),
            );
            input.col_fallible.insert(
                col.id,
                cte_out.col_fallible.get(pos).copied().unwrap_or(false),
            );
            // Spark inlines single-reference and deterministic CTEs
            // (`InlineCTE.scala:77-88`), so a consumer TRY also covers them.
            if cte_out.col_risky.get(pos).copied().unwrap_or(false) {
                input.risky.insert(col.id);
            }
            input.col_lower_barrier.insert(
                col.id,
                cte_out.col_lower_barrier.get(pos).copied().unwrap_or(false),
            );
            if let Some(ok) = cte_out.col_overflow_agg_key.get(pos).copied().flatten() {
                input.col_overflow_agg_key.insert(col.id, ok);
            }
        }
        if strict
            && let Some(col_deps) = cte_out.col_deps.as_deref()
        {
            for (col, d) in columns.iter().zip(col_deps) {
                let mut dep = d.clone();
                dep.insert(col.id);
                deps.push((col.id, dep));
            }
        }
    }
    (input, deps)
}

// A `TryEval` call catches errors from its whole argument subtree: a fallible argument
// (e.g. `raise_error`) or a reference to a fallible producer projection that Spark
// collapses into it. Goose cannot recover either, so fail closed.
fn check_try_eval_args(args: &[Expr], risky: impl Fn(Id) -> bool) -> Result<()> {
    let mut refs = HashSet::new();
    for arg in args {
        arg.refs(&mut refs);
    }
    if args.iter().any(crate::scalar::fallible_under_try) || refs.into_iter().any(risky) {
        return Err(unsupported("try-eval", "subtree TRY requires recoverable engine errors"));
    }
    Ok(())
}

// Every `TryEval` call in `x`, at any depth, over the columns `risky` accepts.
fn check_try_eval_expr(x: &Expr, risky: &dyn Fn(Id) -> bool) -> Result<()> {
    match &x.kind {
        Kind::Call(b, args) => {
            if b.try_eval {
                check_try_eval_args(args, risky)?;
            }
            args.iter().try_for_each(|a| check_try_eval_expr(a, risky))
        }
        Kind::With(id, c, body) => {
            check_try_eval_expr(c, risky)?;
            let mut refs = HashSet::new();
            c.refs(&mut refs);
            let (id, c_risky) = (*id, refs.into_iter().any(risky));
            check_try_eval_expr(body, &|r| (r == id && c_risky) || risky(r))
        }
        Kind::Guard(_, _, inner) => check_try_eval_expr(inner, risky),
        Kind::InSubquery { expr, .. } => check_try_eval_expr(expr, risky),
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) | Kind::ScalarSubquery { .. } | Kind::Exists { .. } => {
            Ok(())
        }
    }
}

#[derive(Default)]
struct SubqueryEffects {
    fallible: bool,
    own_fallible: bool,
    fallible_ctes: HashSet<CteId>,
}

#[inline(never)]
fn place_join_filter(
    expr: Expr,
    l: &VerifiedOutput,
    r: &VerifiedOutput,
    budget: &mut Budget,
    ctx: &Ctx,
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
) -> Result<(Expr, SubqueryEffects)> {
    let mut child_cols: Columns =
        l.columns.iter().chain(&r.columns).map(|(a, f)| (a.id, *f)).collect();
    let forbidden = |x: &Expr| x.produces_draw() || seeded(x);
    if forbidden(&expr) {
        return Err(unsupported("join", "fallible or volatile join condition"));
    }
    check_join_filter_values(&expr, &mut child_cols, 1)?;
    // `PushPredicateThroughJoin` moves a single-side ON predicate into that child, where the
    // child's producer projection collapses into any `TryEval` in it.
    let mut risky: HashSet<Id> = [l, r]
        .into_iter()
        .flat_map(|side| side.columns.iter().zip(&side.col_risky).filter(|(_, r)| **r).map(|((a, _), _)| a.id))
        .collect();
    // Before `simplify` folds a NULL-scale call away, as in any operator.
    check_null_scale(&expr, &mut risky, &mut HashSet::new(), None)?;
    let expr = simplify(expr, true, &HashMap::new(), &mut child_cols, budget)?;
    check_expr_depth(&expr, 1)?;
    if forbidden(&expr) {
        return Err(unsupported("join", "fallible or volatile join condition"));
    }
    let mut env = HashMap::new();
    let mut expr = inline_with(expr, &mut env, budget, 1)?;
    check_expr_depth(&expr, 1)?;
    if forbidden(&expr) {
        return Err(unsupported("join", "fallible or volatile join condition"));
    }
    check_join_filter_values(&expr, &mut child_cols, 1)?;
    check_try_eval_expr(&expr, &|id| risky.contains(&id))?;
    let mut effects = SubqueryEffects::default();
    place_subqueries_in_expr(&mut expr, budget, ctx, ctes, &mut effects)?;
    Ok((expr, effects))
}

/// Returns `true` only when `b` lowers to a pure native, infallible,
/// non-`ExternalScalar` GooseDB expression that `PredicatePushdown` (`push.rs:249`,
/// `safety.rs:78`) always accepts for filter pushdown and projection mapping.
fn is_native_pushable_call(b: &crate::scalar::Bound) -> bool {
    !b.fallible
        && b.def.stability != crate::scalar::Stability::Volatile
        && (matches!(
            b.def.id,
            F::Eq
                | F::Ne
                | F::Lt
                | F::Le
                | F::Gt
                | F::Ge
                | F::NullSafe
                | F::And
                | F::Or
                | F::Not
                | F::IsNull
                | F::IsNotNull
                | F::If
                | F::CaseWhen
                | F::Coalesce
                | F::Positive
        ) || (b.def.id == F::Cast && matches!(&b.body, Tpl::Arg(0))))
}

fn is_native_pushable_with(
    e: &Expr,
    bound: &mut HashSet<Id>,
    ref_ok: &impl Fn(Id) -> bool,
) -> bool {
    match &e.kind {
        Kind::Ref(id) => bound.contains(id) || ref_ok(*id),
        Kind::Lit(_) => true,
        Kind::Call(b, args) => {
            let literal_widening_cast = b.def.id == F::Cast
                && !b.fallible
                && b.def.stability != crate::scalar::Stability::Volatile
                && matches!(&b.body, Tpl::Cast(inner, _, false) if matches!(inner.as_ref(), Tpl::Arg(0)))
                && args.len() == 1
                && matches!(args[0].kind, Kind::Lit(_));
            (is_native_pushable_call(b) || literal_widening_cast)
                && args.iter().all(|a| is_native_pushable_with(a, bound, ref_ok))
        }
        Kind::With(id, v, body) => {
            if !is_native_pushable_with(v, bound, ref_ok) {
                return false;
            }
            let inserted = bound.insert(*id);
            let ok = is_native_pushable_with(body, bound, ref_ok);
            if inserted {
                bound.remove(id);
            }
            ok
        }
        Kind::Guard(..)
        | Kind::OuterRef { .. }
        | Kind::ScalarSubquery { .. }
        | Kind::Exists { .. }
        | Kind::InSubquery { .. } => false,
    }
}

fn is_native_pushable_expr(e: &Expr, pushable: &HashMap<Id, bool>) -> bool {
    let mut bound = HashSet::new();
    is_native_pushable_with(e, &mut bound, &|id| {
        pushable.get(&id).copied().unwrap_or(false)
    })
}

pub(crate) fn is_native_pushable_over(e: &Expr, allowed: &HashSet<Id>) -> bool {
    let mut bound = HashSet::new();
    is_native_pushable_with(e, &mut bound, &|id| allowed.contains(&id))
}

/// Type-based ANSI aggregate overflow check shared between `lower_plan.rs` (which marks
/// potentially overflowing aggregate outputs in `self.fallible_ids` to trigger `CASE` filter
/// barriers) and `place.rs` (which tracks the exact same barrier closure so cross-stage
/// post-aggregate grouping-key filters never drift from `lower_plan.rs`).
pub(crate) fn agg_call_type_can_overflow(call: &AggCall) -> bool {
    match (call.func, call.arg.as_ref().map(|a| &a.ty)) {
        (
            AggFunc::Sum | AggFunc::Avg,
            Some(T::YearMonthInterval(..) | T::DayTimeInterval(..)),
        ) => true,
        (
            AggFunc::Sum,
            Some(T::Byte | T::Short | T::Int | T::Long | T::Decimal(_, _)),
        )
        | (AggFunc::Avg, Some(T::Decimal(_, _))) => call.ansi,
        _ => false,
    }
}

/// P2-1 (Astra Round 5, 6, 7 & 8; Opus Round 7 & 8): Reject post-aggregate pure grouping-key
/// predicates above an overflow-possible `Aggregate` when GooseDB `push.rs:249` /
/// `safety.rs:76-79` cannot push them below `Aggregate` (e.g. `ExternalScalar` calls like
/// `lower(k) = 'b'`, float grouping keys marked coarse by `push.rs:619`, outer filters
/// blocked behind an `ExternalScalar`/fallible `HAVING` filter via `push.rs:437, 249`,
/// same-filter mixed `ExternalScalar` + grouping-key predicates, or cross-stage grouping-key
/// conjuncts guarded by or following a `lower_plan.rs` barrier-triggering predicate).
/// Spark `Optimizer.scala:2338, 2587` pushes deterministic grouping-key predicates before
/// the aggregate (avoiding overflow on filtered-out groups).
fn check_and_export_post_agg_group_key_filters(
    plan: &Stage,
    input_lower_barrier: &HashMap<Id, bool>,
    input_overflow_agg_key: &HashMap<Id, bool>,
    agg_fallible_ids: &HashSet<Id>,
    enforce: bool,
) -> Result<(Vec<Option<bool>>, Vec<bool>)> {
    let mut gk_ids: HashSet<Id> = input_overflow_agg_key.keys().copied().collect();
    let mut gk_pushable: HashMap<Id, bool> = input_overflow_agg_key.clone();
    // Conservative superset of `lower_plan.rs`'s `self.fallible_ids` (using the shared
    // `agg_call_type_can_overflow` rule), which determines whether `lower_plan.rs` wraps a
    // trailing conjunct or stacked `Op::Filter` in a `CASE` barrier.
    let mut barrier_ids: HashSet<Id> = input_lower_barrier
        .iter()
        .filter_map(|(&id, &b)| b.then_some(id))
        .collect();
    // Grouping keys produced by an `Op::Aggregate` in THIS stage (matching `lower_plan.rs`'s
    // `agg_group_key_ids`, which hoists pure grouping-key conjuncts unguarded out of `Guard`
    // chains and stacked post-agg filters). Imported CTE/Union/Join keys are NOT hoisted.
    let mut in_stage_agg_keys: HashSet<Id> = HashSet::new();
    // Mirrors `lower_plan.rs`'s `seen_fallible_slot` for non-subquery fallible `Op::Let`s:
    // once set, any `Op::Filter` creates a `CASE`-barrier anchor for subsequent stacked filters.
    let mut seen_fallible_slot = false;
    // Tracks whether an earlier `Op::Filter` in this stage touched `barrier_ids` or ran after
    // `seen_fallible_slot` (causing `lower_plan.rs` to fold/guard later stacked filters into
    // `CASE` unless hoisted via `in_stage_agg_keys`).
    let mut seen_barrier_filter = false;
    // Tracks whether each slot's expression is free of `ExternalScalar` / volatile / fallible
    // calls (for GooseDB `push.rs:249` filter-merge blocking across CTE/HAVING boundaries).
    // Subquery expressions (`core.has_subquery()`) are decorrelated into joins before
    // `PredicatePushdown` runs, so they do not trip `push.rs:249`.
    let mut slot_native_249: HashMap<Id, bool> = HashMap::new();
    let mut slots: HashMap<Id, &Expr> = HashMap::new();

    fn strip_guards(mut e: &Expr) -> &Expr {
        while let Kind::Guard(_, _, inner) = &e.kind {
            e = inner;
        }
        e
    }

    fn strip_guards_tracking<'a>(
        mut e: &'a Expr,
        barrier_ids: &HashSet<Id>,
    ) -> (&'a Expr, bool) {
        let mut guarded_by_barrier = false;
        while let Kind::Guard(g, _, inner) = &e.kind {
            if barrier_ids.contains(g) {
                guarded_by_barrier = true;
            }
            e = inner;
        }
        (e, guarded_by_barrier)
    }

    // Iterative worklist (O(N), no depth truncation) collecting conjuncts alongside whether
    // each conjunct sits behind a `lower_plan.rs` barrier-triggering `Kind::Guard` slot.
    // A prerequisite slot `g` can be visited both unguarded (at its true SSA evaluation
    // point before a barrier) and redundantly inside a later interned guard prefix; a slot
    // reached unguarded at least once is evaluated unguarded in `lower_plan.rs`.
    fn collect_conjuncts<'a>(
        root: &'a Expr,
        slots: &HashMap<Id, &'a Expr>,
        barrier_ids: &HashSet<Id>,
        out: &mut Vec<(&'a Expr, bool)>,
    ) {
        let mut stack: Vec<(&'a Expr, Option<Id>, bool)> = vec![(root, None, false)];
        let mut visited: HashSet<(Id, bool)> = HashSet::new();
        let mut unguarded_slots: HashSet<Id> = HashSet::new();
        let mut raw: Vec<(Option<Id>, &'a Expr, bool)> = Vec::new();
        while let Some((e, origin, guarded)) = stack.pop() {
            match &e.kind {
                Kind::Call(b, args) if b.def.id == F::And && args.len() == 2 => {
                    stack.push((&args[1], origin, guarded));
                    stack.push((&args[0], origin, guarded));
                }
                Kind::Guard(g, Test::True, body) => {
                    let g_is_barrier = barrier_ids.contains(g);
                    let body_guarded = guarded || g_is_barrier;
                    // Preserve `origin` across non-barrier internal guards of `origin` so
                    // `unguarded_slots` recognizes when this slot was already evaluated
                    // unguarded; clear `origin` if `g` itself introduces a new barrier.
                    let body_origin = if g_is_barrier { None } else { origin };
                    stack.push((body, body_origin, body_guarded));
                    if !guarded {
                        unguarded_slots.insert(*g);
                    }
                    // `g` is evaluated BEFORE `body`, so it inherits the outer `guarded`
                    // state (never `body_guarded`).
                    if visited.insert((*g, guarded))
                        && let Some(&g_expr) = slots.get(g)
                    {
                        stack.push((g_expr, Some(*g), guarded));
                    }
                }
                Kind::Ref(id) => {
                    if !guarded {
                        unguarded_slots.insert(*id);
                    }
                    if let Some(&slot_expr) = slots.get(id)
                        && (matches!(&slot_expr.kind, Kind::Guard(_, Test::True, _))
                            || matches!(&slot_expr.kind, Kind::Call(b, args) if b.def.id == F::And && args.len() == 2))
                    {
                        if visited.insert((*id, guarded)) {
                            stack.push((slot_expr, Some(*id), guarded));
                        }
                    } else {
                        raw.push((Some(*id), e, guarded));
                    }
                }
                _ => raw.push((origin, e, guarded)),
            }
        }
        for (origin, e, guarded) in raw {
            let eff_guarded =
                guarded && !origin.is_some_and(|id| unguarded_slots.contains(&id));
            out.push((e, eff_guarded));
        }
    }

    let is_native_249 = |e: &Expr, native_map: &HashMap<Id, bool>| -> bool {
        let mut bound = HashSet::new();
        is_native_pushable_with(e, &mut bound, &|id| {
            native_map.get(&id).copied().unwrap_or(true)
        })
    };

    for op in &plan.ops {
        match op {
            Op::Aggregate { keys, calls } => {
                let prev_gk_ids = std::mem::take(&mut gk_ids);
                let prev_gk_pushable = std::mem::take(&mut gk_pushable);
                in_stage_agg_keys.clear();
                seen_fallible_slot = false;
                seen_barrier_filter = false;
                let has_ovf = calls.iter().any(|(id, _)| agg_fallible_ids.contains(id));
                if !keys.is_empty() && has_ovf {
                    for (id, x) in keys {
                        gk_ids.insert(*id);
                        // GooseDB `push.rs:619` marks float/double grouping keys coarse.
                        let mut pushable = !types::is_fractional(&x.ty);
                        // Opus B2: If this key also derives from an inner overflow-possible
                        // aggregate key, preserve any inner non-pushability (e.g. an inner
                        // CTE with an ExternalScalar HAVING filter).
                        let core = strip_guards(x);
                        if !prev_gk_ids.is_empty()
                            && !core.has_subquery()
                            && !core.produces_draw()
                        {
                            let mut refs = HashSet::new();
                            core.refs(&mut refs);
                            if !refs.is_empty() && refs.iter().all(|r| prev_gk_ids.contains(r)) {
                                pushable &= is_native_pushable_expr(core, &prev_gk_pushable);
                            }
                        }
                        gk_pushable.insert(*id, pushable);
                        if pushable && !x.fallible() {
                            in_stage_agg_keys.insert(*id);
                        }
                        slot_native_249.insert(*id, true);
                    }
                } else if !keys.is_empty() && !prev_gk_ids.is_empty() {
                    // Opus N2: Preserve overflow-agg grouping-key lineage through an outer
                    // non-overflow `Aggregate` whose grouping keys derive from inner keys.
                    for (id, x) in keys {
                        let core = strip_guards(x);
                        if !core.has_subquery() && !core.produces_draw() {
                            let mut refs = HashSet::new();
                            core.refs(&mut refs);
                            if !refs.is_empty() && refs.iter().all(|r| prev_gk_ids.contains(r)) {
                                let pushable = !types::is_fractional(&x.ty)
                                    && is_native_pushable_expr(core, &prev_gk_pushable);
                                gk_ids.insert(*id);
                                gk_pushable.insert(*id, pushable);
                                if pushable && !x.fallible() {
                                    in_stage_agg_keys.insert(*id);
                                }
                            }
                        }
                        slot_native_249.insert(*id, true);
                    }
                }
                for (id, x) in keys {
                    let mut kr = HashSet::new();
                    x.refs(&mut kr);
                    if (x.fallible() && !x.has_subquery())
                        || kr.iter().any(|r| barrier_ids.contains(r))
                    {
                        barrier_ids.insert(*id);
                        // Astra Round 9 P1: Match `lower_plan.rs:1283-1287`, which excludes
                        // keys in `self.fallible_ids` from `agg_group_key_ids`.
                        in_stage_agg_keys.remove(id);
                    }
                }
                for (id, call) in calls {
                    slot_native_249.insert(*id, true);
                    let mut cr = HashSet::new();
                    if let Some(a) = &call.arg {
                        a.refs(&mut cr);
                    }
                    if let Some(f) = &call.filter {
                        f.refs(&mut cr);
                    }
                    if agg_call_type_can_overflow(call)
                        || call.arg.as_ref().is_some_and(|a| a.fallible() && !a.has_subquery())
                        || call.filter.as_ref().is_some_and(|f| f.fallible() && !f.has_subquery())
                        || cr.iter().any(|r| barrier_ids.contains(r))
                    {
                        barrier_ids.insert(*id);
                    }
                }
            }
            Op::Window { .. } | Op::Limit { .. } => {
                gk_ids.clear();
                gk_pushable.clear();
                in_stage_agg_keys.clear();
                seen_fallible_slot = false;
                seen_barrier_filter = false;
            }
            Op::Sort(_) => {
                in_stage_agg_keys.clear();
            }
            Op::Let(Binding::Project(items)) => {
                let mut proj_fallible = false;
                for (id, x) in items {
                    slots.insert(*id, x);
                    let mut all_refs = HashSet::new();
                    x.refs(&mut all_refs);
                    if (x.fallible() && !x.has_subquery())
                        || all_refs.iter().any(|r| barrier_ids.contains(r))
                    {
                        barrier_ids.insert(*id);
                    }
                    let core = strip_guards(x);
                    let n249 = core.has_subquery() || is_native_249(core, &slot_native_249);
                    slot_native_249.insert(*id, n249);
                    if x.fallible() && !x.has_subquery() {
                        proj_fallible = true;
                    }
                    if !gk_ids.is_empty() && !core.has_subquery() && !core.produces_draw() {
                        let mut refs = HashSet::new();
                        core.refs(&mut refs);
                        if !refs.is_empty() && refs.iter().all(|r| gk_ids.contains(r)) {
                            gk_ids.insert(*id);
                            gk_pushable.insert(*id, is_native_pushable_expr(core, &gk_pushable));
                            if !in_stage_agg_keys.is_empty()
                                && is_native_pushable_over(core, &in_stage_agg_keys)
                            {
                                in_stage_agg_keys.insert(*id);
                            }
                        }
                    }
                }
                if proj_fallible {
                    seen_fallible_slot = true;
                    in_stage_agg_keys.clear();
                }
            }
            Op::Let(Binding::Slot { id, expr, materialize }) => {
                slots.insert(*id, expr);
                let mut all_refs = HashSet::new();
                expr.refs(&mut all_refs);
                if (expr.fallible() && !expr.has_subquery())
                    || all_refs.iter().any(|r| barrier_ids.contains(r))
                {
                    barrier_ids.insert(*id);
                }
                let core = strip_guards(expr);
                let n249 = core.has_subquery() || is_native_249(core, &slot_native_249);
                slot_native_249.insert(*id, n249);
                if !gk_ids.is_empty() && !core.has_subquery() && !core.produces_draw() {
                    let mut refs = HashSet::new();
                    core.refs(&mut refs);
                    if !refs.is_empty() && refs.iter().all(|r| gk_ids.contains(r)) {
                        gk_ids.insert(*id);
                        gk_pushable.insert(*id, is_native_pushable_expr(core, &gk_pushable));
                        if !in_stage_agg_keys.is_empty()
                            && is_native_pushable_over(core, &in_stage_agg_keys)
                        {
                            in_stage_agg_keys.insert(*id);
                        }
                    }
                }
                if *materialize {
                    // `materialize: true` emits `spark.volatile_barrier@1`, which blocks
                    // `push.rs:463` from pushing downstream filters past this `Project`.
                    for ok in gk_pushable.values_mut() {
                        *ok = false;
                    }
                    in_stage_agg_keys.clear();
                }
                if expr.fallible() && !expr.has_subquery() {
                    seen_fallible_slot = true;
                    in_stage_agg_keys.clear();
                }
            }
            Op::Filter(cond) if !gk_ids.is_empty() => {
                let mut conjuncts = Vec::new();
                collect_conjuncts(cond, &slots, &barrier_ids, &mut conjuncts);
                // Opus B1: Compute `filter_blocks_249` BEFORE enforcing pure-gk conjuncts
                // in this same `Op::Filter` (e.g. `HAVING lower(CAST(SUM(v) AS STRING)) = '2'
                // AND k = 'b'`). If any non-subquery conjunct contains an `ExternalScalar` /
                // fallible / volatile call, GooseDB `push.rs:249` refuses to push the entire
                // merged filter.
                let filter_blocks_249 = conjuncts.iter().any(|&(c, _)| {
                    let core = strip_guards(c);
                    !core.has_subquery() && !is_native_249(core, &slot_native_249)
                });
                if filter_blocks_249 {
                    for ok in gk_pushable.values_mut() {
                        *ok = false;
                    }
                }
                let mut filter_triggers_barrier = false;
                let last_real_conjunct_idx = conjuncts
                    .iter()
                    .rposition(|&(c, _)| !matches!(strip_guards(c).kind, Kind::Lit(L::Boolean(true))));
                let has_multiple_conjuncts = conjuncts.len() > 1;
                let multi_conjunct_after_fallible = seen_fallible_slot && has_multiple_conjuncts;
                for (idx, (c, guarded)) in conjuncts.into_iter().enumerate() {
                    let (core, inner_guarded) = strip_guards_tracking(c, &barrier_ids);
                    let mut all_refs = HashSet::new();
                    c.refs(&mut all_refs);
                    let c_touches_barrier = (core.fallible() && !core.has_subquery())
                        || all_refs.iter().any(|r| barrier_ids.contains(r));
                    if c_touches_barrier {
                        filter_triggers_barrier = true;
                    }
                    // Astra Round 10 & 11 / Opus Round 11: If `c` itself touches `barrier_ids`
                    // and at least one real conjunct follows `c` in evaluation order (e.g.
                    // `HAVING (n <=> 2L) AND NOT (s <=> 0L)` or `HAVING (n <=> 2L) AND
                    // COUNT(*) > 0L`), `lower_plan.rs` starts a `CASE WHEN c THEN rest ELSE
                    // FALSE END` group at `c`, preventing pushdown below `Aggregate`. When `c`
                    // is the final conjunct (e.g. `HAVING COUNT(*) > 0L AND (n <=> 2L)`),
                    // `rest` is empty so `lower_plan.rs` emits flat `AND` and `c` pushes down.
                    let has_following_conjunct =
                        last_real_conjunct_idx.is_some_and(|last| idx < last);
                    let guarded_by_barrier = seen_barrier_filter
                        || multi_conjunct_after_fallible
                        || (c_touches_barrier && has_following_conjunct)
                        || guarded
                        || inner_guarded;
                    if core.has_subquery() || core.produces_draw() {
                        continue;
                    }
                    let mut refs = HashSet::new();
                    core.refs(&mut refs);
                    if !refs.is_empty() && refs.iter().all(|r| gk_ids.contains(r)) && enforce {
                        let non_pushable = !is_native_pushable_expr(core, &gk_pushable);
                        // Astra P1 / Opus Note 1: A pure grouping-key conjunct sitting
                        // behind or after any `lower_plan.rs` barrier-triggering predicate
                        // lowers to a `CASE` barrier unless `lower_plan.rs` hoists it via
                        // `in_stage_agg_keys`.
                        let unhoisted_guarded = guarded_by_barrier
                            && !refs.iter().all(|r| in_stage_agg_keys.contains(r));
                        if non_pushable || unhoisted_guarded {
                            return Err(unsupported(
                                "agg-filter",
                                "non-pushable grouping-key predicate above fallible aggregate",
                            ));
                        }
                    }
                }
                if filter_triggers_barrier || seen_fallible_slot {
                    seen_barrier_filter = true;
                }
            }
            Op::Filter(_) => {}
        }
    }
    let col_overflow_agg_key = plan
        .output
        .iter()
        .map(|a| {
            gk_ids
                .contains(&a.id)
                .then(|| gk_pushable.get(&a.id).copied().unwrap_or(false))
        })
        .collect();
    let col_lower_barrier = plan
        .output
        .iter()
        .map(|a| barrier_ids.contains(&a.id))
        .collect();
    Ok((col_overflow_agg_key, col_lower_barrier))
}

#[inline(never)]
fn expr_refs_fallible_col(expr: &Expr, col_fallible: &HashMap<Id, bool>) -> bool {
    let mut refs = HashSet::new();
    expr.refs(&mut refs);
    refs.iter().any(|id| col_fallible.get(id).copied().unwrap_or(false))
}

fn compute_stage_col_pushable(
    plan: &Stage,
    input_pushable: &HashMap<Id, bool>,
    input_non_key_agg: &HashMap<Id, bool>,
    input_fallible: &HashMap<Id, bool>,
    agg_fallible_ids: &HashSet<Id>,
) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
    let mut map = input_pushable.clone();
    let mut non_key_agg = input_non_key_agg.clone();
    let mut col_fallible = input_fallible.clone();
    match &plan.input {
        Input::Leaf(Leaf::Range { id, .. }) => {
            map.insert(*id, true);
        }
        Input::Leaf(Leaf::Values { columns, .. }) | Input::Leaf(Leaf::Local { columns, .. }) => {
            for &id in columns {
                map.insert(id, true);
            }
        }
        Input::Leaf(Leaf::Scan(scan)) => {
            for c in &scan.columns {
                map.insert(c.id, true);
            }
        }
        Input::Leaf(Leaf::Empty(cols)) => {
            for &(id, _) in cols {
                map.insert(id, true);
            }
        }
        Input::Leaf(Leaf::One)
        | Input::Leaf(Leaf::CteRef { .. })
        | Input::Set { .. }
        | Input::Join { .. }
        | Input::WithCtes { .. } => {}
    }
    for op in &plan.ops {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (id, x) in items {
                    let ok = is_native_pushable_expr(x, &map);
                    map.insert(*id, ok);
                    let f = x.fallible() || expr_refs_fallible_col(x, &col_fallible);
                    col_fallible.insert(*id, f);
                    if x.fallible() {
                        non_key_agg.clear();
                    } else if let Some(src) = x.id()
                        && non_key_agg.get(&src).copied().unwrap_or(false)
                    {
                        non_key_agg.insert(*id, true);
                    }
                }
            }
            Op::Let(Binding::Slot { id, expr, .. }) => {
                let ok = is_native_pushable_expr(expr, &map);
                map.insert(*id, ok);
                let f = expr.fallible() || expr_refs_fallible_col(expr, &col_fallible);
                col_fallible.insert(*id, f);
                if expr.fallible() {
                    non_key_agg.clear();
                } else if let Some(src) = expr.id()
                    && non_key_agg.get(&src).copied().unwrap_or(false)
                {
                    non_key_agg.insert(*id, true);
                }
            }
            Op::Filter(cond) => {
                // In GooseDB `push.rs:447`, pushing an outer filter into an existing
                // `Filter` merges the inner predicate BEFORE the outer predicate. If
                // the inner predicate is fallible or contains an `ExternalScalar`,
                // pushdown stops and the inner predicate runs first.
                if !is_native_pushable_expr(cond, &map) {
                    for ok in map.values_mut() {
                        *ok = false;
                    }
                }
                if cond.fallible() {
                    non_key_agg.clear();
                }
            }
            Op::Aggregate { keys, calls } => {
                let mut next = HashMap::new();
                let mut next_non_key = HashMap::new();
                let mut next_fallible = HashMap::new();
                for (id, x) in keys {
                    let ok = !types::is_fractional(&x.ty) && is_native_pushable_expr(x, &map);
                    next.insert(*id, ok);
                    next_fallible.insert(
                        *id,
                        x.fallible() || expr_refs_fallible_col(x, &col_fallible),
                    );
                }
                for (id, call) in calls {
                    next.insert(*id, false);
                    next_non_key.insert(*id, true);
                    let f = agg_fallible_ids.contains(id)
                        || call
                            .arg
                            .as_ref()
                            .is_some_and(|a| a.fallible() || expr_refs_fallible_col(a, &col_fallible))
                        || call
                            .filter
                            .as_ref()
                            .is_some_and(|p| p.fallible() || expr_refs_fallible_col(p, &col_fallible));
                    next_fallible.insert(*id, f);
                }
                map = next;
                non_key_agg = next_non_key;
                col_fallible = next_fallible;
            }
            Op::Window { partition, calls, .. } => {
                let part_ids: HashSet<Id> = partition.iter().filter_map(Expr::id).collect();
                for (id, ok) in &mut map {
                    if !part_ids.contains(id) {
                        *ok = false;
                    }
                }
                for (id, call) in calls {
                    map.insert(*id, false);
                    let f = call
                        .args
                        .iter()
                        .any(|a| a.fallible() || expr_refs_fallible_col(a, &col_fallible))
                        || call
                            .filter
                            .as_ref()
                            .is_some_and(|p| p.fallible() || expr_refs_fallible_col(p, &col_fallible));
                    col_fallible.insert(*id, f);
                }
                non_key_agg.clear();
            }
            Op::Limit { .. } => {
                for ok in map.values_mut() {
                    *ok = false;
                }
                non_key_agg.clear();
            }
            Op::Sort(_) => {}
        }
    }
    let pushable_out = plan
        .output
        .iter()
        .map(|a| map.get(&a.id).copied().unwrap_or(false))
        .collect();
    let non_key_agg_out = plan
        .output
        .iter()
        .map(|a| non_key_agg.get(&a.id).copied().unwrap_or(false))
        .collect();
    let fallible_out = plan
        .output
        .iter()
        .map(|a| col_fallible.get(&a.id).copied().unwrap_or(false))
        .collect();
    (pushable_out, non_key_agg_out, fallible_out)
}

fn split_and_conjuncts<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Kind::Call(b, args) = &e.kind
        && b.def.id == F::And
    {
        for a in args {
            split_and_conjuncts(a, out);
        }
    } else {
        out.push(e);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn check_join_post_filter_guard(
    kind: JoinKind,
    l: &VerifiedOutput,
    r: &VerifiedOutput,
    on: &[JoinCond],
    filter: Option<&Expr>,
    columns: &[Attr],
    visible_left: usize,
    ops: &[Op],
) -> Result<()> {
    if !l.fallible && !r.fallible {
        return Ok(());
    }
    // P2-3a & P2-3b (Astra Round 5):
    // Track whether each side has a filter either inside its child stage OR in the
    // JOIN's own ON residual `filter` (e.g. `ON a.id = b.id AND b.id <> 1L`).
    let mut l_has_filter = l.has_filter;
    let mut r_has_filter = r.has_filter;
    if let Some(res) = filter {
        let l_child_ids: HashSet<Id> = l.columns.iter().map(|(a, _)| a.id).collect();
        let r_child_ids: HashSet<Id> = r.columns.iter().map(|(a, _)| a.id).collect();
        let mut refs = HashSet::new();
        res.refs(&mut refs);
        if refs.iter().any(|id| l_child_ids.contains(id)) {
            l_has_filter = true;
        }
        if refs.iter().any(|id| r_child_ids.contains(id)) {
            r_has_filter = true;
        }
    }
    // On GooseDB `96af3959`, `push.rs:248` now pushes pure native, infallible,
    // non-`ExternalScalar` predicates across `Join` and deterministic `Project`
    // nodes with unreferenced `ExternalScalar` outputs on unpadded join sides.
    // Still guard:
    // 1. Opposite-side visible columns that are equi-join keys or derive from the
    //    same underlying column inside the opposite child stage, because GooseDB
    //    `propagate.rs:641` does not propagate `NotEq` / negated predicates across
    //    equi-join keys (`c_pd_join_transitive`).
    // 2. Same-side post-join filter conjuncts that GooseDB will not push below a
    //    fallible child projection (padded outer-join sides, conjuncts containing
    //    `ExternalScalar` or fallible calls, or conjuncts referencing non-pushable
    //    columns of the fallible child).
    let visible_right = columns.len().saturating_sub(visible_left);
    let mut guarded_opposite_keys = HashSet::new();
    let l_side_ids: HashSet<Id> = columns[..visible_left].iter().map(|c| c.id).collect();
    let r_side_ids: HashSet<Id> = columns[visible_left..].iter().map(|c| c.id).collect();
    let l_non_key_agg_ids: HashSet<Id> = columns[..visible_left]
        .iter()
        .enumerate()
        .filter_map(|(pos, c)| l.col_non_key_agg.get(pos).copied().unwrap_or(false).then_some(c.id))
        .collect();
    let r_non_key_agg_ids: HashSet<Id> = columns[visible_left..]
        .iter()
        .enumerate()
        .filter_map(|(pos, c)| r.col_non_key_agg.get(pos).copied().unwrap_or(false).then_some(c.id))
        .collect();
    let mut l_pushable_ids = HashSet::new();
    let mut r_pushable_ids = HashSet::new();
    if l.fallible {
        if !kind.pads_left() {
            for (pos, col) in columns[..visible_left].iter().enumerate() {
                if l.col_pushable.get(pos).copied().unwrap_or(false) {
                    l_pushable_ids.insert(col.id);
                }
            }
        }
        if !on.is_empty() {
            let r_deps = r.col_deps.as_deref();
            let mut key_roots = HashSet::new();
            for c in on.iter() {
                if let Some(pos) = r.columns.iter().position(|(a, _)| a.id == c.right)
                    && let Some(d) = r_deps.and_then(|v| v.get(pos))
                {
                    key_roots.extend(d.iter().copied());
                } else {
                    key_roots.insert(c.right);
                }
            }
            for (pos, (a, _)) in r.columns.iter().take(visible_right).enumerate() {
                let intersects = r_deps
                    .and_then(|v| v.get(pos))
                    .map_or_else(|| key_roots.contains(&a.id), |d| d.iter().any(|root| key_roots.contains(root)));
                if intersects {
                    guarded_opposite_keys.insert(columns[visible_left + pos].id);
                }
            }
        }
    }
    if r.fallible {
        if !kind.pads_right() {
            for (pos, col) in columns[visible_left..].iter().enumerate() {
                if r.col_pushable.get(pos).copied().unwrap_or(false) {
                    r_pushable_ids.insert(col.id);
                }
            }
        }
        if !on.is_empty() {
            let l_deps = l.col_deps.as_deref();
            let mut key_roots = HashSet::new();
            for c in on.iter() {
                if let Some(pos) = l.columns.iter().position(|(a, _)| a.id == c.left)
                    && let Some(d) = l_deps.and_then(|v| v.get(pos))
                {
                    key_roots.extend(d.iter().copied());
                } else {
                    key_roots.insert(c.left);
                }
            }
            for (pos, (a, _)) in l.columns.iter().take(visible_left).enumerate() {
                let intersects = l_deps
                    .and_then(|v| v.get(pos))
                    .map_or_else(|| key_roots.contains(&a.id), |d| d.iter().any(|root| key_roots.contains(root)));
                if intersects {
                    guarded_opposite_keys.insert(columns[pos].id);
                }
            }
        }
    }
    let mut base_pushable: HashMap<Id, bool> = HashMap::new();
    for col in &columns[..visible_left] {
        base_pushable.insert(col.id, !l.fallible || l_pushable_ids.contains(&col.id));
    }
    for col in &columns[visible_left..] {
        base_pushable.insert(col.id, !r.fallible || r_pushable_ids.contains(&col.id));
    }
    let expand = |expr: &Expr, aliases: &HashMap<Id, HashSet<Id>>| -> HashSet<Id> {
        let mut raw = HashSet::new();
        expr.refs(&mut raw);
        let mut out = HashSet::new();
        for id in raw {
            if let Some(deps) = aliases.get(&id) {
                out.extend(deps.iter().copied());
            } else {
                out.insert(id);
            }
        }
        out
    };
    // Pre-pass: detect cross-side conjuncts in post-join `WHERE` clauses (e.g.
    // `CROSS JOIN ... WHERE a.id = b.id AND b.id <> 1L`, which GooseDB `push.rs:875`
    // converts into an equi-join key while `propagate.rs:641` still does not propagate
    // `NotEq` across it). Add the opposite-side columns (and their `col_deps` siblings)
    // to `where_equi_opposite_keys` so any other conjunct filtering them is rejected.
    // Also check Spark `EliminateOuterJoin.canFilterOutNull` conservatively so
    // `WHERE b.flag IS NOT NULL` flips `LeftOuter -> Inner`, while `WHERE b.flag IS NULL`
    // does NOT eliminate the outer join.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum NullEval {
        Untouched,
        DefTrue,
        DefFalse,
        DefNull,
        MayReject,
    }
    fn eval_id_with_padded_null(
        id: Id,
        padded_cols: &HashSet<Id>,
        slot_exprs: &HashMap<Id, &Expr>,
        pre_agg_eval: &HashMap<Id, NullEval>,
        memo: &mut HashMap<Id, NullEval>,
    ) -> NullEval {
        if let Some(&v) = memo.get(&id) {
            return v;
        }
        let v = if padded_cols.contains(&id) {
            NullEval::DefNull
        } else if let Some(&v) = pre_agg_eval.get(&id) {
            v
        } else if let Some(&slot_e) = slot_exprs.get(&id) {
            eval_with_padded_null(slot_e, padded_cols, slot_exprs, pre_agg_eval, memo)
        } else {
            NullEval::Untouched
        };
        memo.insert(id, v);
        v
    }
    fn eval_with_padded_null(
        e: &Expr,
        padded_cols: &HashSet<Id>,
        slot_exprs: &HashMap<Id, &Expr>,
        pre_agg_eval: &HashMap<Id, NullEval>,
        memo: &mut HashMap<Id, NullEval>,
    ) -> NullEval {
        match &e.kind {
            Kind::Ref(id) => {
                eval_id_with_padded_null(*id, padded_cols, slot_exprs, pre_agg_eval, memo)
            }
            Kind::Lit(L::Null(_)) => NullEval::DefNull,
            Kind::Lit(L::Boolean(true)) => NullEval::DefTrue,
            Kind::Lit(L::Boolean(false)) => NullEval::DefFalse,
            Kind::Lit(_) => NullEval::Untouched,
            Kind::Guard(g, Test::True, body) => {
                let gv = eval_id_with_padded_null(*g, padded_cols, slot_exprs, pre_agg_eval, memo);
                let bv = eval_with_padded_null(body, padded_cols, slot_exprs, pre_agg_eval, memo);
                match (gv, bv) {
                    (NullEval::DefFalse | NullEval::DefNull | NullEval::MayReject, _)
                    | (_, NullEval::DefFalse | NullEval::DefNull | NullEval::MayReject) => {
                        NullEval::MayReject
                    }
                    (NullEval::DefTrue, NullEval::DefTrue) => NullEval::DefTrue,
                    _ => NullEval::Untouched,
                }
            }
            Kind::Guard(g, _, body) => {
                // Opus Note 4: Also inspect the guard slot `g` for non-`True` guards
                // (`Test::False`, `Test::NotNull`).
                let gv = eval_id_with_padded_null(*g, padded_cols, slot_exprs, pre_agg_eval, memo);
                if gv != NullEval::Untouched {
                    return NullEval::MayReject;
                }
                match eval_with_padded_null(body, padded_cols, slot_exprs, pre_agg_eval, memo) {
                    NullEval::Untouched => NullEval::Untouched,
                    _ => NullEval::MayReject,
                }
            }
            Kind::Call(b, args) => match (b.def.id, args.as_slice()) {
                (F::IsNull, [a]) => {
                    match eval_with_padded_null(a, padded_cols, slot_exprs, pre_agg_eval, memo) {
                        NullEval::DefNull => NullEval::DefTrue,
                        NullEval::Untouched => NullEval::Untouched,
                        _ => NullEval::MayReject,
                    }
                }
                (F::IsNotNull, [a]) => {
                    match eval_with_padded_null(a, padded_cols, slot_exprs, pre_agg_eval, memo) {
                        NullEval::DefNull => NullEval::DefFalse,
                        NullEval::Untouched => NullEval::Untouched,
                        _ => NullEval::MayReject,
                    }
                }
                (F::Not, [a]) => {
                    match eval_with_padded_null(a, padded_cols, slot_exprs, pre_agg_eval, memo) {
                        NullEval::DefTrue => NullEval::DefFalse,
                        NullEval::DefFalse => NullEval::DefTrue,
                        NullEval::DefNull => NullEval::DefNull,
                        NullEval::Untouched => NullEval::Untouched,
                        NullEval::MayReject => NullEval::MayReject,
                    }
                }
                (F::And, [lhs, rhs]) => {
                    let lv =
                        eval_with_padded_null(lhs, padded_cols, slot_exprs, pre_agg_eval, memo);
                    let rv =
                        eval_with_padded_null(rhs, padded_cols, slot_exprs, pre_agg_eval, memo);
                    match (lv, rv) {
                        (NullEval::DefFalse | NullEval::DefNull | NullEval::MayReject, _)
                        | (_, NullEval::DefFalse | NullEval::DefNull | NullEval::MayReject) => {
                            NullEval::MayReject
                        }
                        (NullEval::DefTrue, NullEval::DefTrue) => NullEval::DefTrue,
                        _ => NullEval::Untouched,
                    }
                }
                (F::Or, [lhs, rhs]) => {
                    let lv =
                        eval_with_padded_null(lhs, padded_cols, slot_exprs, pre_agg_eval, memo);
                    let rv =
                        eval_with_padded_null(rhs, padded_cols, slot_exprs, pre_agg_eval, memo);
                    match (lv, rv) {
                        (NullEval::DefTrue, _) | (_, NullEval::DefTrue) => NullEval::DefTrue,
                        (NullEval::Untouched, NullEval::Untouched) => NullEval::Untouched,
                        _ => NullEval::MayReject,
                    }
                }
                (F::NullSafe, [lhs, rhs]) => {
                    let lv =
                        eval_with_padded_null(lhs, padded_cols, slot_exprs, pre_agg_eval, memo);
                    let rv =
                        eval_with_padded_null(rhs, padded_cols, slot_exprs, pre_agg_eval, memo);
                    match (lv, rv) {
                        (NullEval::DefNull, NullEval::DefNull) => NullEval::DefTrue,
                        (NullEval::Untouched, NullEval::Untouched) => NullEval::Untouched,
                        _ => NullEval::MayReject,
                    }
                }
                (F::Cast, [a]) => {
                    match eval_with_padded_null(a, padded_cols, slot_exprs, pre_agg_eval, memo) {
                        NullEval::DefNull => NullEval::DefNull,
                        NullEval::Untouched => NullEval::Untouched,
                        _ => NullEval::MayReject,
                    }
                }
                (F::Coalesce, items) => {
                    let mut all_null = !items.is_empty();
                    let mut all_untouched = true;
                    for a in items {
                        let v =
                            eval_with_padded_null(a, padded_cols, slot_exprs, pre_agg_eval, memo);
                        all_null &= v == NullEval::DefNull;
                        all_untouched &= v == NullEval::Untouched;
                    }
                    if all_null {
                        NullEval::DefNull
                    } else if all_untouched {
                        NullEval::Untouched
                    } else {
                        NullEval::MayReject
                    }
                }
                _ => {
                    if args.iter().all(|a| {
                        eval_with_padded_null(a, padded_cols, slot_exprs, pre_agg_eval, memo)
                            == NullEval::Untouched
                    }) {
                        NullEval::Untouched
                    } else {
                        NullEval::MayReject
                    }
                }
            },
            _ => NullEval::MayReject,
        }
    }
    let post_filter_may_reject_nulls = |cond: &Expr,
                                        padded_cols: &HashSet<Id>,
                                        slot_exprs: &HashMap<Id, &Expr>,
                                        pre_agg_eval: &HashMap<Id, NullEval>,
                                        memo: &mut HashMap<Id, NullEval>|
     -> bool {
        matches!(
            eval_with_padded_null(cond, padded_cols, slot_exprs, pre_agg_eval, memo),
            NullEval::DefFalse | NullEval::DefNull | NullEval::MayReject
        )
    };

    let mut where_equi_opposite_keys = HashSet::new();
    let mut post_filter_rejects_l_nulls = false;
    let mut post_filter_rejects_r_nulls = false;
    {
        let mut pre_aliases: HashMap<Id, HashSet<Id>> = HashMap::new();
        let mut pre_slot_exprs: HashMap<Id, &Expr> = HashMap::new();
        // Astra P1 #3: Preserve `NullEval` for grouping keys across `Op::Aggregate` so
        // `GROUP BY f HAVING f IS NOT NULL` still recognizes `f` as derived from the padded
        // outer-join side (matching Spark `PushDownPredicates` -> `EliminateOuterJoin`).
        let mut pre_agg_eval_l: HashMap<Id, NullEval> = HashMap::new();
        let mut pre_agg_eval_r: HashMap<Id, NullEval> = HashMap::new();
        let add_opposite_siblings = |side_ids: &HashSet<Id>,
                                     child: &VerifiedOutput,
                                     offset: usize,
                                     vis: usize,
                                     target: &mut HashSet<Id>| {
            let deps = child.col_deps.as_deref();
            let mut roots = HashSet::new();
            for &col_id in side_ids {
                target.insert(col_id);
                if let Some(pos) = columns[offset..offset + vis]
                    .iter()
                    .position(|c| c.id == col_id)
                {
                    if let Some(d) = deps.and_then(|v| v.get(pos)) {
                        roots.extend(d.iter().copied());
                    } else if let Some((a, _)) = child.columns.get(pos) {
                        roots.insert(a.id);
                    }
                }
            }
            for (pos, (a, _)) in child.columns.iter().take(vis).enumerate() {
                let intersects = deps
                    .and_then(|v| v.get(pos))
                    .map_or_else(|| roots.contains(&a.id), |d| d.iter().any(|root| roots.contains(root)));
                if intersects {
                    target.insert(columns[offset + pos].id);
                }
            }
        };
        for op in ops {
            match op {
                Op::Let(Binding::Project(items)) => {
                    for (id, x) in items {
                        pre_aliases.insert(*id, expand(x, &pre_aliases));
                        pre_slot_exprs.insert(*id, x);
                    }
                }
                Op::Let(Binding::Slot { id, expr, .. }) => {
                    pre_aliases.insert(*id, expand(expr, &pre_aliases));
                    pre_slot_exprs.insert(*id, expr);
                }
                Op::Aggregate { keys, .. } => {
                    let mut next = HashMap::new();
                    let mut memo_l = HashMap::new();
                    let mut memo_r = HashMap::new();
                    let mut next_eval_l = HashMap::new();
                    let mut next_eval_r = HashMap::new();
                    for (id, x) in keys {
                        next.insert(*id, expand(x, &pre_aliases));
                        next_eval_l.insert(
                            *id,
                            eval_with_padded_null(
                                x,
                                &l_side_ids,
                                &pre_slot_exprs,
                                &pre_agg_eval_l,
                                &mut memo_l,
                            ),
                        );
                        next_eval_r.insert(
                            *id,
                            eval_with_padded_null(
                                x,
                                &r_side_ids,
                                &pre_slot_exprs,
                                &pre_agg_eval_r,
                                &mut memo_r,
                            ),
                        );
                    }
                    pre_aliases = next;
                    pre_agg_eval_l = next_eval_l;
                    pre_agg_eval_r = next_eval_r;
                    pre_slot_exprs.clear();
                }
                Op::Filter(cond) => {
                    let mut conjuncts = Vec::new();
                    split_and_conjuncts(cond, &mut conjuncts);
                    let mut memo_l = HashMap::new();
                    let mut memo_r = HashMap::new();
                    for c in conjuncts {
                        let refs = expand(c, &pre_aliases);
                        let l_refs: HashSet<Id> =
                            refs.iter().copied().filter(|id| l_side_ids.contains(id)).collect();
                        let r_refs: HashSet<Id> =
                            refs.iter().copied().filter(|id| r_side_ids.contains(id)).collect();
                        if !l_refs.is_empty() {
                            post_filter_rejects_l_nulls |= post_filter_may_reject_nulls(
                                c,
                                &l_side_ids,
                                &pre_slot_exprs,
                                &pre_agg_eval_l,
                                &mut memo_l,
                            );
                        }
                        if !r_refs.is_empty() {
                            post_filter_rejects_r_nulls |= post_filter_may_reject_nulls(
                                c,
                                &r_side_ids,
                                &pre_slot_exprs,
                                &pre_agg_eval_r,
                                &mut memo_r,
                            );
                        }
                        if !l_refs.is_empty() && !r_refs.is_empty() {
                            if l.fallible {
                                // P2-3: A cross-side WHERE equality over a fallible child
                                // joined with an already-filtered opposite child lets Spark's
                                // `InferFiltersFromConstraints` propagate the child's filter
                                // (including `NotEq`) across the equality while GooseDB does not.
                                if r_has_filter {
                                    return Err(unsupported(
                                        "join",
                                        "fallible child stage under filtered cross-join key",
                                    ));
                                }
                                add_opposite_siblings(
                                    &r_refs,
                                    r,
                                    visible_left,
                                    visible_right,
                                    &mut where_equi_opposite_keys,
                                );
                            }
                            if r.fallible {
                                if l_has_filter {
                                    return Err(unsupported(
                                        "join",
                                        "fallible child stage under filtered cross-join key",
                                    ));
                                }
                                add_opposite_siblings(
                                    &l_refs,
                                    l,
                                    0,
                                    visible_left,
                                    &mut where_equi_opposite_keys,
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // P2-3b (Astra Round 5, 6 & 7): Spark runs `EliminateOuterJoin` (`canFilterOutNull`)
    // BEFORE `InferFiltersFromConstraints` (`Optimizer.scala:2216-2220`). Only a post-join
    // filter that can reject NULLs on the padded side converts the outer join and re-enables
    // opposite-side filter propagation across `on` keys; anti-join predicates like
    // `WHERE b.flag IS NULL` do NOT eliminate `LeftOuter`.
    let effective_kind = match kind {
        JoinKind::LeftOuter if post_filter_rejects_r_nulls => JoinKind::Inner,
        JoinKind::RightOuter if post_filter_rejects_l_nulls => JoinKind::Inner,
        JoinKind::FullOuter if post_filter_rejects_l_nulls && post_filter_rejects_r_nulls => {
            JoinKind::Inner
        }
        JoinKind::FullOuter if post_filter_rejects_r_nulls => JoinKind::RightOuter,
        JoinKind::FullOuter if post_filter_rejects_l_nulls => JoinKind::LeftOuter,
        other => other,
    };
    let propagates_r_to_l = matches!(
        effective_kind,
        JoinKind::Inner | JoinKind::RightOuter | JoinKind::LeftSemi
    );
    let propagates_l_to_r = matches!(
        effective_kind,
        JoinKind::Inner | JoinKind::LeftOuter | JoinKind::LeftSemi | JoinKind::LeftAnti
    );
    if !on.is_empty()
        && ((l.fallible && propagates_r_to_l && r_has_filter)
            || (r.fallible && propagates_l_to_r && l_has_filter))
    {
        return Err(unsupported("join", "fallible child stage under filtered equi-join"));
    }
    let is_pure_cross_equi = |c: &Expr, aliases: &HashMap<Id, HashSet<Id>>| -> bool {
        let Some([lhs, rhs]) = c.call(F::Eq) else {
            return false;
        };
        let lr = expand(lhs, aliases);
        let rr = expand(rhs, aliases);
        if lr.is_empty() || rr.is_empty() {
            return false;
        }
        let l_only_left = lr.iter().all(|id| l_side_ids.contains(id));
        let l_only_right = lr.iter().all(|id| r_side_ids.contains(id));
        let r_only_left = rr.iter().all(|id| l_side_ids.contains(id));
        let r_only_right = rr.iter().all(|id| r_side_ids.contains(id));
        (l_only_left && r_only_right) || (l_only_right && r_only_left)
    };
    let mut aliases: HashMap<Id, HashSet<Id>> = HashMap::new();
    let mut pushable = base_pushable;
    let mut seen_non_native_filter = false;
    let mut seen_fallible_side_filter = false;
    for op in ops {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (id, x) in items {
                    let deps = expand(x, &aliases);
                    let ok = is_native_pushable_expr(x, &pushable);
                    aliases.insert(*id, deps);
                    pushable.insert(*id, ok);
                }
            }
            Op::Let(Binding::Slot { id, expr, .. }) => {
                let deps = expand(expr, &aliases);
                let ok = is_native_pushable_expr(expr, &pushable);
                aliases.insert(*id, deps);
                pushable.insert(*id, ok);
            }
            Op::Aggregate { keys, calls } => {
                let mut next_aliases = HashMap::new();
                let mut next_pushable = HashMap::new();
                for (id, x) in keys {
                    next_aliases.insert(*id, expand(x, &aliases));
                    let ok = !types::is_fractional(&x.ty) && is_native_pushable_expr(x, &pushable);
                    next_pushable.insert(*id, ok);
                }
                for (id, _) in calls {
                    next_pushable.insert(*id, false);
                }
                aliases = next_aliases;
                pushable = next_pushable;
            }
            Op::Window { calls, .. } => {
                for (id, _) in calls {
                    pushable.insert(*id, false);
                }
            }
            Op::Filter(cond) => {
                let mut conjuncts = Vec::new();
                split_and_conjuncts(cond, &mut conjuncts);
                let mut touches_fallible = false;
                let mut all_native_pushable = true;
                for c in conjuncts {
                    let refs = expand(c, &aliases);
                    if refs.iter().any(|id| guarded_opposite_keys.contains(id)) {
                        return Err(unsupported("join", "fallible child stage under post-join filter"));
                    }
                    if !is_pure_cross_equi(c, &aliases)
                        && refs.iter().any(|id| where_equi_opposite_keys.contains(id))
                    {
                        return Err(unsupported("join", "fallible child stage under post-join filter"));
                    }
                    // A conjunct is a same-side filter pushable by Spark into `l` (or `r`)
                    // only when it references exclusively that side's columns and does NOT
                    // reference a non-key aggregate output of a child with no post-aggregate
                    // fallibility (cross-side equi-predicates like `s_suppkey = supplier_no`
                    // and aggregate-output filters like `total_revenue = (SELECT MAX(...))`
                    // in TPC-H Q15 cannot be pushed below the child's aggregate by Spark).
                    let has_left = refs.iter().any(|id| l_side_ids.contains(id));
                    let has_right = refs.iter().any(|id| r_side_ids.contains(id));
                    let touches_fallible_left = l.fallible
                        && has_left
                        && !has_right
                        && !refs.iter().any(|id| l_non_key_agg_ids.contains(id));
                    let touches_fallible_right = r.fallible
                        && has_right
                        && !has_left
                        && !refs.iter().any(|id| r_non_key_agg_ids.contains(id));
                    touches_fallible |= touches_fallible_left || touches_fallible_right;
                    all_native_pushable &= is_native_pushable_expr(c, &pushable);
                }
                // GooseDB `push.rs:249` refuses to push an entire `Filter` if ANY conjunct
                // inside it calls an `ExternalScalar` (and `push.rs:437` / filter fusion
                // merges adjacent filters into one predicate). Reject whenever a post-join
                // filter touching a fallible child is mixed with any non-native conjunct.
                if (seen_non_native_filter || !all_native_pushable)
                    && (seen_fallible_side_filter || touches_fallible)
                {
                    return Err(unsupported("join", "fallible child stage under post-join filter"));
                }
                seen_non_native_filter |= !all_native_pushable;
                seen_fallible_side_filter |= touches_fallible;
            }
            _ => {}
        }
    }
    Ok(())
}

fn expr_references_cte(e: &Expr, target: CteId) -> bool {
    match &e.kind {
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            stage_references_cte(subquery, target)
        }
        Kind::InSubquery { expr, subquery, .. } => {
            expr_references_cte(expr, target) || stage_references_cte(subquery, target)
        }
        Kind::Call(_, args) => args.iter().any(|a| expr_references_cte(a, target)),
        Kind::With(_, v, b) => expr_references_cte(v, target) || expr_references_cte(b, target),
        Kind::Guard(_, _, b) => expr_references_cte(b, target),
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => false,
    }
}

fn stage_references_cte(stage: &Stage, target: CteId) -> bool {
    if stage.ops.iter().flat_map(Op::exprs).any(|e| expr_references_cte(e, target)) {
        return true;
    }
    match &stage.input {
        Input::Leaf(Leaf::CteRef { id, .. }) => *id == target,
        Input::Leaf(Leaf::Values { rows, .. }) => {
            rows.iter().flatten().any(|e| expr_references_cte(e, target))
        }
        Input::Leaf(_) => false,
        Input::Set { left, right, .. } => {
            stage_references_cte(left, target) || stage_references_cte(right, target)
        }
        Input::Join { left, right, filter, .. } => {
            stage_references_cte(left, target)
                || stage_references_cte(right, target)
                || filter.as_ref().is_some_and(|f| expr_references_cte(f, target))
        }
        Input::WithCtes { ctes, body, .. } => {
            ctes.iter().any(|c| stage_references_cte(&c.plan, target))
                || stage_references_cte(body, target)
        }
    }
}

fn count_cte_uses_in_expr(e: &Expr, target: CteId) -> usize {
    match &e.kind {
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            count_cte_uses_in_stage(subquery, target)
        }
        Kind::InSubquery { expr, subquery, .. } => {
            count_cte_uses_in_expr(expr, target)
                .saturating_add(count_cte_uses_in_stage(subquery, target))
        }
        Kind::Call(_, args) => args
            .iter()
            .fold(0usize, |acc, a| acc.saturating_add(count_cte_uses_in_expr(a, target))),
        Kind::With(_, v, b) => {
            count_cte_uses_in_expr(v, target).saturating_add(count_cte_uses_in_expr(b, target))
        }
        Kind::Guard(_, _, b) => count_cte_uses_in_expr(b, target),
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => 0,
    }
}

fn count_cte_uses_in_stage(stage: &Stage, target: CteId) -> usize {
    let mut n = stage
        .ops
        .iter()
        .flat_map(Op::exprs)
        .fold(0usize, |acc, e| acc.saturating_add(count_cte_uses_in_expr(e, target)));
    n = n.saturating_add(match &stage.input {
        Input::Leaf(Leaf::CteRef { id, .. }) => usize::from(*id == target),
        Input::Leaf(Leaf::Values { rows, .. }) => rows
            .iter()
            .flatten()
            .fold(0usize, |acc, e| acc.saturating_add(count_cte_uses_in_expr(e, target))),
        Input::Leaf(_) => 0,
        Input::Set { left, right, .. } => {
            count_cte_uses_in_stage(left, target)
                .saturating_add(count_cte_uses_in_stage(right, target))
        }
        Input::Join { left, right, filter, .. } => count_cte_uses_in_stage(left, target)
            .saturating_add(count_cte_uses_in_stage(right, target))
            .saturating_add(filter.as_ref().map_or(0, |f| count_cte_uses_in_expr(f, target))),
        Input::WithCtes { ctes, body, .. } => ctes
            .iter()
            .fold(0usize, |acc, c| acc.saturating_add(count_cte_uses_in_stage(&c.plan, target)))
            .saturating_add(count_cte_uses_in_stage(body, target)),
    });
    n
}

// Conservative half-caps below GooseDB's `cte.rs` (`MAX_CTE_PREDICATE_NODES = 128`)
// and `safety.rs` (`MAX_SUBSTITUTED_PREDICATE_NODES = 256`, `MAX_PROJECTED_PREDICATE_BYTES = 2 MiB`)
// so `cte::restrict_definitions` never silently drops or weakens a disjunctive restriction.
const MAX_MULTI_CTE_PREDICATE_NODES: usize = 64;
const MAX_MULTI_CTE_SUBSTITUTED_NODES: usize = 128;
const MAX_MULTI_CTE_LITERAL_BYTES: usize = 64 * 1024;
const MAX_MULTI_CTE_UNION_ARMS: usize = 8;

fn lit_payload_bytes(l: &L) -> usize {
    match l {
        L::String(s) => s.len(),
        L::Binary(b) => b.len(),
        _ => 0,
    }
}

/// Conservatively estimates GooseDB AST node count and literal payload bytes for `expr`
/// after expanding references through `node_map` / `byte_map`.
fn expr_pushdown_cost(
    expr: &Expr,
    node_map: &HashMap<Id, usize>,
    byte_map: &HashMap<Id, usize>,
) -> (usize, usize) {
    match &expr.kind {
        Kind::Ref(id) => (
            node_map.get(id).copied().unwrap_or(1),
            byte_map.get(id).copied().unwrap_or(0),
        ),
        Kind::Lit(l) => (1, lit_payload_bytes(l)),
        Kind::Call(b, args) => {
            let mut nodes = 1usize;
            let mut bytes = 0usize;
            for a in args {
                let (an, ab) = expr_pushdown_cost(a, node_map, byte_map);
                nodes = nodes.saturating_add(an);
                bytes = bytes.saturating_add(ab);
            }
            // Account conservatively for GooseDB lowering expansions (e.g. COALESCE/CASE/IF).
            if matches!(b.def.id, F::Coalesce | F::CaseWhen | F::If) {
                nodes = nodes.saturating_mul(2).saturating_add(2);
            }
            (nodes, bytes)
        }
        Kind::Guard(g, _, body) => {
            let gn = node_map.get(g).copied().unwrap_or(1);
            let gb = byte_map.get(g).copied().unwrap_or(0);
            let (bn, bb) = expr_pushdown_cost(body, node_map, byte_map);
            (gn.saturating_add(bn).saturating_add(1), gb.saturating_add(bb))
        }
        Kind::With(id, v, b) => {
            let (vn, vb) = expr_pushdown_cost(v, node_map, byte_map);
            let mut inner_nodes = node_map.clone();
            let mut inner_bytes = byte_map.clone();
            inner_nodes.insert(*id, vn);
            inner_bytes.insert(*id, vb);
            let (bn, bb) = expr_pushdown_cost(b, &inner_nodes, &inner_bytes);
            (bn.saturating_add(1), bb)
        }
        Kind::OuterRef { .. }
        | Kind::ScalarSubquery { .. }
        | Kind::Exists { .. }
        | Kind::InSubquery { .. } => (usize::MAX, usize::MAX),
    }
}

struct CteDefBudgets {
    col_nodes: Vec<usize>,
    col_bytes: Vec<usize>,
    union_arms: usize,
    existing_filter_nodes: usize,
    existing_filter_bytes: usize,
}

/// Checks whether a CTE definition is a pushdown-friendly projection/filter/set over a leaf
/// (with no subqueries, which decorrelate into `JoinType::Single` pushdown barriers in GooseDB)
/// so GooseDB `cte::restrict_definitions` (`cte.rs`) + `push.rs:248` is guaranteed to push
/// consumer disjunction filters below its fallible `ExternalScalar` projections.
fn cte_def_pushdown_budgets(stage: &Stage) -> Option<CteDefBudgets> {
    let mut pushable: HashMap<Id, bool> = HashMap::new();
    let mut node_cost: HashMap<Id, usize> = HashMap::new();
    let mut byte_cost: HashMap<Id, usize> = HashMap::new();
    let mut union_arms = 1usize;
    let mut existing_filter_nodes = 0usize;
    let mut existing_filter_bytes = 0usize;
    match &stage.input {
        Input::Leaf(Leaf::Range { id, .. }) => {
            pushable.insert(*id, true);
            node_cost.insert(*id, 1);
            byte_cost.insert(*id, 0);
        }
        Input::Leaf(Leaf::Values { columns, rows, .. }) => {
            if rows.iter().flatten().any(Expr::has_subquery) {
                return None;
            }
            for &id in columns {
                pushable.insert(id, true);
                node_cost.insert(id, 1);
                byte_cost.insert(id, 0);
            }
        }
        Input::Leaf(Leaf::Local { columns, .. }) => {
            for &id in columns {
                pushable.insert(id, true);
                node_cost.insert(id, 1);
                byte_cost.insert(id, 0);
            }
        }
        Input::Leaf(Leaf::Scan(scan)) => {
            for c in &scan.columns {
                pushable.insert(c.id, true);
                node_cost.insert(c.id, 1);
                byte_cost.insert(c.id, 0);
            }
        }
        Input::Leaf(Leaf::Empty(cols)) => {
            for &(id, _) in cols {
                pushable.insert(id, true);
                node_cost.insert(id, 1);
                byte_cost.insert(id, 0);
            }
        }
        Input::Leaf(Leaf::One) => {}
        Input::Set { left, right, columns, .. } => {
            let lb = cte_def_pushdown_budgets(left)?;
            let rb = cte_def_pushdown_budgets(right)?;
            union_arms = lb.union_arms.saturating_add(rb.union_arms);
            if union_arms > MAX_MULTI_CTE_UNION_ARMS {
                return None;
            }
            existing_filter_nodes =
                lb.existing_filter_nodes.saturating_add(rb.existing_filter_nodes);
            existing_filter_bytes =
                lb.existing_filter_bytes.saturating_add(rb.existing_filter_bytes);
            for (pos, c) in columns.iter().enumerate() {
                pushable.insert(c.id, true);
                let nc = lb
                    .col_nodes
                    .get(pos)
                    .copied()
                    .unwrap_or(1)
                    .max(rb.col_nodes.get(pos).copied().unwrap_or(1));
                let bc = lb
                    .col_bytes
                    .get(pos)
                    .copied()
                    .unwrap_or(0)
                    .max(rb.col_bytes.get(pos).copied().unwrap_or(0));
                node_cost.insert(c.id, nc);
                byte_cost.insert(c.id, bc);
            }
        }
        Input::Leaf(Leaf::CteRef { .. }) | Input::Join { .. } | Input::WithCtes { .. } => {
            return None;
        }
    }
    for op in &stage.ops {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (id, x) in items {
                    if x.has_subquery() {
                        return None;
                    }
                    pushable.insert(*id, is_native_pushable_expr(x, &pushable));
                    let (nc, bc) = expr_pushdown_cost(x, &node_cost, &byte_cost);
                    node_cost.insert(*id, nc);
                    byte_cost.insert(*id, bc);
                }
            }
            Op::Let(Binding::Slot { id, expr, .. }) => {
                if expr.has_subquery() {
                    return None;
                }
                pushable.insert(*id, is_native_pushable_expr(expr, &pushable));
                let (nc, bc) = expr_pushdown_cost(expr, &node_cost, &byte_cost);
                node_cost.insert(*id, nc);
                byte_cost.insert(*id, bc);
            }
            Op::Filter(cond) => {
                if cond.has_subquery() || !is_native_pushable_expr(cond, &pushable) {
                    return None;
                }
                // P2-4: Count the CTE definition's own `Op::Filter` nodes (plus connecting
                // `AND` nodes between stacked filters) into GooseDB's
                // `existing_filter_nodes(plan)` budget (`safety.rs:210-213`, `cte.rs:380-395`).
                let (fnodes, fbytes) = expr_pushdown_cost(cond, &node_cost, &byte_cost);
                existing_filter_nodes = existing_filter_nodes
                    .saturating_add(usize::from(existing_filter_nodes > 0))
                    .saturating_add(fnodes);
                existing_filter_bytes = existing_filter_bytes.saturating_add(fbytes);
            }
            Op::Sort(_) => {}
            Op::Aggregate { .. } | Op::Window { .. } | Op::Limit { .. } => return None,
        }
    }
    let col_nodes = stage
        .output
        .iter()
        .map(|a| node_cost.get(&a.id).copied().unwrap_or(1))
        .collect();
    let col_bytes = stage
        .output
        .iter()
        .map(|a| byte_cost.get(&a.id).copied().unwrap_or(0))
        .collect();
    Some(CteDefBudgets {
        col_nodes,
        col_bytes,
        union_arms,
        existing_filter_nodes,
        existing_filter_bytes,
    })
}

fn collect_direct_cte_consumers<'a>(
    stage: &'a Stage,
    target: CteId,
    out: &mut Vec<(&'a Stage, &'a [Attr])>,
) -> bool {
    if stage.ops.iter().flat_map(Op::exprs).any(|e| expr_references_cte(e, target)) {
        return false;
    }
    match &stage.input {
        Input::Leaf(Leaf::CteRef { id, columns }) if *id == target => {
            out.push((stage, columns.as_slice()));
            true
        }
        Input::Set { left, right, .. } => {
            if stage.ops.iter().any(|op| {
                matches!(
                    op,
                    Op::Filter(_) | Op::Limit { .. } | Op::Aggregate { .. } | Op::Window { .. }
                )
            }) {
                return false;
            }
            collect_direct_cte_consumers(left, target, out)
                && collect_direct_cte_consumers(right, target, out)
        }
        Input::Join { .. } | Input::WithCtes { .. } => !stage_references_cte(stage, target),
        Input::Leaf(_) => true,
    }
}

fn consumer_demands_columns(consumer: &Stage, required: &[Id]) -> bool {
    if required.is_empty() {
        return true;
    }
    let mut demanded: HashSet<Id> = consumer.output.iter().map(|a| a.id).collect();
    let mut visit = |id: Id, x: &Expr| {
        if demanded.contains(&id) {
            let source = match x.call(F::Cast) {
                Some([a]) if !x.fallible() => a.id(),
                _ => x.id(),
            };
            demanded.extend(source);
        }
    };
    for op in consumer.ops.iter().rev() {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (id, x) in items.iter().rev() {
                    visit(*id, x);
                }
            }
            Op::Let(Binding::Slot { id, expr, .. }) => visit(*id, expr),
            Op::Filter(_) | Op::Sort(_) => {}
            Op::Aggregate { .. } | Op::Window { .. } | Op::Limit { .. } => return false,
        }
    }
    required.iter().all(|id| demanded.contains(id))
}

/// Returns true when `subquery` is an unfiltered, un-limited direct consumer of `target`
/// (`Input::Leaf(Leaf::CteRef { id: target })`) that demands every column in `required_positions`
/// (either via its output or via an `Op::Aggregate` call argument/key, such as
/// `SELECT MAX(total_revenue) FROM revenue0` in TPC-H Q15).
fn scalar_subquery_is_unfiltered_full_demand(
    subquery: &Stage,
    target: CteId,
    required_positions: &[usize],
) -> bool {
    let Input::Leaf(Leaf::CteRef { id, columns }) = &subquery.input else {
        return false;
    };
    if *id != target {
        return false;
    }
    let required_ids: Vec<Id> = required_positions
        .iter()
        .filter_map(|&pos| columns.get(pos).map(|a| a.id))
        .collect();
    let mut demanded: HashSet<Id> = subquery.output.iter().map(|a| a.id).collect();
    for op in subquery.ops.iter().rev() {
        match op {
            // P2-2: Always verify zero `Op::Filter`, `Op::Limit`, and `Op::Window` even
            // when `required_ids` is empty (e.g. a CTE whose fallibility lives inside its
            // own `HAVING` clause rather than a fallible output column).
            Op::Filter(_) | Op::Limit { .. } | Op::Window { .. } => return false,
            Op::Sort(_) => {}
            Op::Let(Binding::Project(items)) => {
                for (col_id, x) in items.iter().rev() {
                    if demanded.contains(col_id) {
                        x.refs(&mut demanded);
                    }
                }
            }
            Op::Let(Binding::Slot { id: col_id, expr, .. }) => {
                if demanded.contains(col_id) {
                    expr.refs(&mut demanded);
                }
            }
            Op::Aggregate { keys, calls } => {
                let mut next = HashSet::new();
                for (col_id, x) in keys {
                    if demanded.contains(col_id) {
                        x.refs(&mut next);
                    }
                }
                for (col_id, call) in calls {
                    if demanded.contains(col_id) {
                        if let Some(arg) = &call.arg {
                            arg.refs(&mut next);
                        }
                        if let Some(f) = &call.filter {
                            f.refs(&mut next);
                        }
                    }
                }
                demanded = next;
            }
        }
    }
    required_ids.iter().all(|id| demanded.contains(id))
}

/// Checks whether `expr` unconditionally evaluates an uncorrelated `ScalarSubquery`
/// that is an unfiltered full-demand consumer of `target` (never descending into
/// conditional branches such as `CaseWhen`, `If`, `Or`, `Coalesce`, or `Guard`).
fn expr_has_unconditional_full_demand_scalar_subquery(
    expr: &Expr,
    target: CteId,
    required_positions: &[usize],
) -> bool {
    match &expr.kind {
        Kind::ScalarSubquery { subquery, outer_refs, .. } => {
            outer_refs.is_empty()
                && scalar_subquery_is_unfiltered_full_demand(subquery, target, required_positions)
        }
        Kind::Call(b, args) => {
            if matches!(b.def.id, F::CaseWhen | F::If | F::Or | F::Coalesce) {
                return false;
            }
            args.iter().any(|a| {
                expr_has_unconditional_full_demand_scalar_subquery(a, target, required_positions)
            })
        }
        Kind::With(_, v, b) => {
            expr_has_unconditional_full_demand_scalar_subquery(v, target, required_positions)
                || expr_has_unconditional_full_demand_scalar_subquery(b, target, required_positions)
        }
        Kind::Ref(_)
        | Kind::OuterRef { .. }
        | Kind::Lit(_)
        | Kind::Guard(_, _, _)
        | Kind::Exists { .. }
        | Kind::InSubquery { .. } => false,
    }
}

fn stage_has_static_empty_or_limit(stage: &Stage) -> bool {
    if stage.ops.iter().any(|op| matches!(op, Op::Limit { .. })) {
        return true;
    }
    match &stage.input {
        Input::Leaf(Leaf::Empty(_)) => true,
        Input::Leaf(Leaf::Range { start, end, step, .. }) => {
            (*step > 0 && start >= end) || (*step < 0 && start <= end)
        }
        Input::Leaf(Leaf::Values { rows, .. }) => rows.is_empty(),
        Input::Leaf(_) => false,
        Input::Set { left, right, .. } => {
            stage_has_static_empty_or_limit(left) || stage_has_static_empty_or_limit(right)
        }
        Input::Join { left, right, .. } => {
            stage_has_static_empty_or_limit(left) || stage_has_static_empty_or_limit(right)
        }
        Input::WithCtes { ctes, body, .. } => {
            ctes.iter().any(|c| stage_has_static_empty_or_limit(&c.plan))
                || stage_has_static_empty_or_limit(body)
        }
    }
}

fn stage_has_unconditional_full_demand_scalar_subquery(
    stage: &Stage,
    target: CteId,
    required_positions: &[usize],
) -> bool {
    if stage_has_static_empty_or_limit(stage) {
        return false;
    }
    for op in &stage.ops {
        match op {
            Op::Filter(cond) => {
                let mut conjuncts = Vec::new();
                split_and_conjuncts(cond, &mut conjuncts);
                if conjuncts.iter().any(|c| {
                    expr_has_unconditional_full_demand_scalar_subquery(
                        c,
                        target,
                        required_positions,
                    )
                }) {
                    return true;
                }
            }
            Op::Let(Binding::Project(items)) => {
                if items.iter().any(|(_, x)| {
                    expr_has_unconditional_full_demand_scalar_subquery(
                        x,
                        target,
                        required_positions,
                    )
                }) {
                    return true;
                }
            }
            Op::Let(Binding::Slot { expr, .. }) => {
                if expr_has_unconditional_full_demand_scalar_subquery(
                    expr,
                    target,
                    required_positions,
                ) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn expr_has_non_cte_fallible(expr: &Expr, target: CteId) -> bool {
    match &expr.kind {
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            stage_has_non_cte_fallible(subquery, target)
        }
        Kind::InSubquery { expr: e, subquery, .. } => {
            expr_has_non_cte_fallible(e, target) || stage_has_non_cte_fallible(subquery, target)
        }
        Kind::Call(b, args) => {
            b.fallible || args.iter().any(|a| expr_has_non_cte_fallible(a, target))
        }
        Kind::With(_, v, b) => {
            expr_has_non_cte_fallible(v, target) || expr_has_non_cte_fallible(b, target)
        }
        Kind::Guard(_, _, b) => expr_has_non_cte_fallible(b, target),
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => false,
    }
}

fn stage_has_non_cte_fallible(stage: &Stage, target: CteId) -> bool {
    if stage
        .ops
        .iter()
        .flat_map(Op::exprs)
        .any(|e| expr_has_non_cte_fallible(e, target))
    {
        return true;
    }
    match &stage.input {
        Input::Leaf(Leaf::CteRef { .. }) => false,
        Input::Leaf(Leaf::Values { rows, .. }) => {
            rows.iter().flatten().any(|e| expr_has_non_cte_fallible(e, target))
        }
        Input::Leaf(_) => false,
        Input::Set { left, right, .. } => {
            stage_has_non_cte_fallible(left, target) || stage_has_non_cte_fallible(right, target)
        }
        Input::Join { left, right, filter, .. } => {
            stage_has_non_cte_fallible(left, target)
                || stage_has_non_cte_fallible(right, target)
                || filter.as_ref().is_some_and(|f| expr_has_non_cte_fallible(f, target))
        }
        Input::WithCtes { ctes, body, .. } => {
            ctes.iter().any(|c| stage_has_non_cte_fallible(&c.plan, target))
                || stage_has_non_cte_fallible(body, target)
        }
    }
}

/// Post-placement check (P2-2): verifies on the PRUNED, PLACED `body` that a live,
/// unconditional, unfiltered, full-demand uncorrelated `ScalarSubquery` consumer of `target`
/// still survives in either a top-level `Op::Filter` conjunct (unwrapping only `Ref` and
/// `Test::True` filter-chain guards) or a live `stage.output` expression (never unwrapping
/// conditional branches or pruned slots).
fn placed_expr_has_unconditional_full_demand_scalar_subquery(
    expr: &Expr,
    slots: &HashMap<Id, &Expr>,
    target: CteId,
    required_positions: &[usize],
    allow_true_guard: bool,
    seen: &mut HashSet<Id>,
) -> bool {
    match &expr.kind {
        Kind::ScalarSubquery { subquery, outer_refs, .. } => {
            outer_refs.is_empty()
                && scalar_subquery_is_unfiltered_full_demand(subquery, target, required_positions)
        }
        Kind::Ref(id) => {
            if !seen.insert(*id) {
                return false;
            }
            slots.get(id).is_some_and(|e| {
                placed_expr_has_unconditional_full_demand_scalar_subquery(
                    e,
                    slots,
                    target,
                    required_positions,
                    allow_true_guard,
                    seen,
                )
            })
        }
        Kind::Guard(g, Test::True, body) if allow_true_guard => {
            let g_hit = if seen.insert(*g) {
                slots.get(g).is_some_and(|e| {
                    placed_expr_has_unconditional_full_demand_scalar_subquery(
                        e,
                        slots,
                        target,
                        required_positions,
                        true,
                        seen,
                    )
                })
            } else {
                false
            };
            g_hit
                || placed_expr_has_unconditional_full_demand_scalar_subquery(
                    body,
                    slots,
                    target,
                    required_positions,
                    true,
                    seen,
                )
        }
        Kind::Call(b, args) => {
            if matches!(b.def.id, F::CaseWhen | F::If | F::Or | F::Coalesce) {
                return false;
            }
            args.iter().any(|a| {
                placed_expr_has_unconditional_full_demand_scalar_subquery(
                    a,
                    slots,
                    target,
                    required_positions,
                    allow_true_guard,
                    seen,
                )
            })
        }
        Kind::With(_, v, b) => {
            placed_expr_has_unconditional_full_demand_scalar_subquery(
                v,
                slots,
                target,
                required_positions,
                allow_true_guard,
                seen,
            ) || placed_expr_has_unconditional_full_demand_scalar_subquery(
                b,
                slots,
                target,
                required_positions,
                allow_true_guard,
                seen,
            )
        }
        Kind::Guard(_, _, _)
        | Kind::OuterRef { .. }
        | Kind::Lit(_)
        | Kind::Exists { .. }
        | Kind::InSubquery { .. } => false,
    }
}

fn placed_stage_has_unconditional_full_demand_scalar_subquery(
    stage: &Stage,
    target: CteId,
    required_positions: &[usize],
) -> bool {
    if stage_has_static_empty_or_limit(stage) {
        return false;
    }
    let mut slots: HashMap<Id, &Expr> = HashMap::new();
    for op in &stage.ops {
        match op {
            Op::Let(Binding::Slot { id, expr, .. }) => {
                slots.insert(*id, expr);
            }
            Op::Let(Binding::Project(items)) => {
                for (id, expr) in items {
                    slots.insert(*id, expr);
                }
            }
            _ => {}
        }
    }
    let mut seen = HashSet::new();
    for op in &stage.ops {
        if let Op::Filter(cond) = op {
            let mut conjuncts = Vec::new();
            split_and_conjuncts(cond, &mut conjuncts);
            if conjuncts.iter().any(|c| {
                placed_expr_has_unconditional_full_demand_scalar_subquery(
                    c,
                    &slots,
                    target,
                    required_positions,
                    true,
                    &mut seen,
                )
            }) {
                return true;
            }
        }
    }
    let mut out_seen = HashSet::new();
    for attr in &stage.output {
        if let Some(expr) = slots.get(&attr.id)
            && placed_expr_has_unconditional_full_demand_scalar_subquery(
                expr,
                &slots,
                target,
                required_positions,
                false,
                &mut out_seen,
            )
        {
            return true;
        }
    }
    false
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn check_multi_ref_fallible_cte(
    def: &CteDef,
    cte_out: &VerifiedOutput,
    body: &Stage,
    later_defs: &[CteDef],
    check_filters: bool,
    body_out: Option<&VerifiedOutput>,
) -> Result<()> {
    if !cte_out.fallible {
        return Ok(());
    }
    let total_refs = count_cte_uses_in_stage(body, def.id).saturating_add(
        later_defs
            .iter()
            .fold(0usize, |acc, d| acc.saturating_add(count_cte_uses_in_stage(&d.plan, def.id))),
    );
    if total_refs <= 1 {
        return Ok(());
    }
    let reject = || unsupported("multi", "fallible multi-referenced CTE");
    if later_defs.iter().any(|d| stage_references_cte(&d.plan, def.id)) {
        return Err(reject());
    }
    let required_positions: Vec<usize> = cte_out
        .col_fallible
        .iter()
        .enumerate()
        .filter_map(|(pos, &is_f)| is_f.then_some(pos))
        .collect();
    // If `body` contains an unconditional, unfiltered, full-demand uncorrelated
    // `ScalarSubquery` consumer of `def` (such as TPC-H Q15's
    // `SELECT MAX(total_revenue) FROM revenue0`) that survives pruning & placement
    // and `body` is not statically empty or limited (`SparkPlan.waitForSubqueries`
    // eagerly evaluates every surviving uncorrelated `ScalarSubquery` before scanning
    // the outer table, even when the outer table yields 0 runtime rows; static
    // `WHERE false` / `LIMIT 0` collapses to `static_max_rows == 0` or is caught by
    // `stage_has_static_empty_or_limit`), Spark always evaluates `def` over all rows
    // and all fallible columns, matching `SharedCteExec`.
    if !check_filters {
        if stage_has_unconditional_full_demand_scalar_subquery(body, def.id, &required_positions) {
            return Ok(());
        }
    } else if let Some(out) = body_out
        && out.rows.static_max_rows > 0
        && !stage_has_static_empty_or_limit(body)
        && !out.own_fallible
        && out.fallible_ctes.iter().all(|&id| id == def.id)
        && !stage_has_non_cte_fallible(body, def.id)
        && placed_stage_has_unconditional_full_demand_scalar_subquery(
            body,
            def.id,
            &required_positions,
        )
    {
        return Ok(());
    }
    // Otherwise, only admit multi-ref fallible CTEs when GooseDB `cte::restrict_definitions`
    // (`cte.rs`, `MAX_CTE_DISJUNCTS = 8`, `MAX_CTE_PREDICATE_NODES = 128`) +
    // `safety.rs` (`MAX_SUBSTITUTED_PREDICATE_NODES = 256`) + `push.rs:248` is
    // guaranteed to push the exact disjunctive consumer filter below `def`'s fallible
    // projection and every consumer demands all non-pushable (fallible) columns of `def`.
    let Some(def_budgets) = cte_def_pushdown_budgets(&def.plan) else {
        return Err(reject());
    };
    let mut consumers = Vec::new();
    if !collect_direct_cte_consumers(body, def.id, &mut consumers)
        || consumers.len() != total_refs
        || consumers.len() > 8
    {
        return Err(reject());
    }
    let num_consumers = consumers.len();
    // P2-4: Account for both the `OR` nodes combining consumers (`num_consumers - 1`) AND
    // the connecting `AND` node combining the pushed consumer predicate with any existing
    // filter inside `def` (`safety.rs:210-213`, `cte.rs:384`), and enforce GooseDB
    // `cte.rs:176`'s post-substitution `existing_filter_nodes(&plan) <= MAX_CTE_PREDICATE_NODES`
    // (128) bound on `total_subst_nodes` as well as `total_pred_nodes`.
    let existing_and_overhead = usize::from(def_budgets.existing_filter_nodes > 0);
    let mut total_pred_nodes = def_budgets
        .existing_filter_nodes
        .saturating_add(num_consumers.saturating_sub(1))
        .saturating_add(existing_and_overhead);
    let mut total_subst_nodes = def_budgets
        .existing_filter_nodes
        .saturating_add(num_consumers.saturating_sub(1))
        .saturating_add(existing_and_overhead);
    let mut total_lit_bytes = def_budgets.existing_filter_bytes;
    let cte_col_nodes = &def_budgets.col_nodes;
    let cte_col_bytes = &def_budgets.col_bytes;
    for (consumer, columns) in consumers {
        let required_ids: Vec<Id> = required_positions
            .iter()
            .filter_map(|&pos| columns.get(pos).map(|a| a.id))
            .collect();
        if !consumer_demands_columns(consumer, &required_ids) {
            return Err(reject());
        }
        if !check_filters {
            continue;
        }
        let mut pushable: HashMap<Id, bool> = columns
            .iter()
            .enumerate()
            .map(|(pos, col)| (col.id, cte_out.col_pushable.get(pos).copied().unwrap_or(false)))
            .collect();
        let mut pred_node_map: HashMap<Id, usize> =
            columns.iter().map(|col| (col.id, 1)).collect();
        let mut pred_byte_map: HashMap<Id, usize> =
            columns.iter().map(|col| (col.id, 0)).collect();
        let mut subst_node_map: HashMap<Id, usize> = columns
            .iter()
            .enumerate()
            .map(|(pos, col)| (col.id, cte_col_nodes.get(pos).copied().unwrap_or(1)))
            .collect();
        let mut subst_byte_map: HashMap<Id, usize> = columns
            .iter()
            .enumerate()
            .map(|(pos, col)| (col.id, cte_col_bytes.get(pos).copied().unwrap_or(0)))
            .collect();
        let mut has_filter = false;
        let mut consumer_filters = 0usize;
        for op in &consumer.ops {
            match op {
                Op::Let(Binding::Project(items)) => {
                    for (id, x) in items {
                        let ok = is_native_pushable_expr(x, &pushable);
                        pushable.insert(*id, ok);
                        let (pn, pb) = expr_pushdown_cost(x, &pred_node_map, &pred_byte_map);
                        pred_node_map.insert(*id, pn);
                        pred_byte_map.insert(*id, pb);
                        let (sn, sb) = expr_pushdown_cost(x, &subst_node_map, &subst_byte_map);
                        subst_node_map.insert(*id, sn);
                        subst_byte_map.insert(*id, sb);
                    }
                }
                Op::Let(Binding::Slot { id, expr, .. }) => {
                    let ok = is_native_pushable_expr(expr, &pushable);
                    pushable.insert(*id, ok);
                    let (pn, pb) = expr_pushdown_cost(expr, &pred_node_map, &pred_byte_map);
                    pred_node_map.insert(*id, pn);
                    pred_byte_map.insert(*id, pb);
                    let (sn, sb) = expr_pushdown_cost(expr, &subst_node_map, &subst_byte_map);
                    subst_node_map.insert(*id, sn);
                    subst_byte_map.insert(*id, sb);
                }
                Op::Filter(cond) => {
                    if !is_native_pushable_expr(cond, &pushable) {
                        return Err(reject());
                    }
                    let (pn, _) = expr_pushdown_cost(cond, &pred_node_map, &pred_byte_map);
                    let (sn, sb) = expr_pushdown_cost(cond, &subst_node_map, &subst_byte_map);
                    let and_overhead = usize::from(consumer_filters > 0);
                    total_pred_nodes = total_pred_nodes.saturating_add(pn).saturating_add(and_overhead);
                    total_subst_nodes = total_subst_nodes.saturating_add(sn).saturating_add(and_overhead);
                    total_lit_bytes = total_lit_bytes.saturating_add(sb);
                    consumer_filters += 1;
                    has_filter = true;
                }
                Op::Sort(_) => {}
                Op::Aggregate { .. } | Op::Window { .. } | Op::Limit { .. } => {
                    return Err(reject());
                }
            }
        }
        if !has_filter {
            return Err(reject());
        }
    }
    if check_filters
        && (total_pred_nodes > MAX_MULTI_CTE_PREDICATE_NODES
            || total_subst_nodes > MAX_MULTI_CTE_PREDICATE_NODES
            || total_subst_nodes > MAX_MULTI_CTE_SUBSTITUTED_NODES
            || total_lit_bytes > MAX_MULTI_CTE_LITERAL_BYTES)
    {
        return Err(reject());
    }
    Ok(())
}

fn place_stage_with(
    plan: &mut Stage,
    budget: &mut Budget,
    ctx: &Ctx,
    depth: usize,
    strict: bool,
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
) -> Result<Box<VerifiedOutput>> {
    check_stage_depth(depth)?;
    if let Input::Join { filter: Some(f), .. } = &plan.input {
        check_expr_depth(f, 1)?;
    }
    if strict && has_draw(plan) {
        return Err(unsupported("join", "volatile expression in a join read"));
    }
    if depth > 1 {
        check_draws(plan)?;
    }
    let mut input = Box::new(Boundary::default());
    let mut input_deps = Vec::new();
    match &mut plan.input {
        Input::Set { left, right, columns, rows, order, .. } => {
            let l = place_stage_with(left, budget, ctx, depth + 1, strict, ctes)?;
            let r = place_stage_with(right, budget, ctx, depth + 1, strict, ctes)?;
            *rows = Some(l.rows.union(r.rows));
            if l.ordered && r.ordered {
                *order = Some(SetOrder { branch: budget.id()?, position: budget.id()? });
            }
            if strict {
                input_deps = set_input_deps(columns, &l, &r);
            }
            input = boundary(columns, &l, &r, &plan.ops, &plan.output)?;
        }
        Input::WithCtes { ctes: defs, body, columns, rows } => {
            let mut child_ctes = ctes.clone();
            for def in defs.iter_mut() {
                let out = place_stage_with(
                    &mut def.plan,
                    budget,
                    ctx,
                    depth + 1,
                    strict,
                    &child_ctes,
                )?;
                child_ctes.insert(def.id, out);
            }
            // Reject unsupported multi-ref fallible CTEs (such as self-joins or
            // pruned consumers) with `[U-multi]` before placing `body` so inner
            // join guards do not mask the CTE refusal tag; re-verify exact consumer
            // filter pushability (or post-prune unconditional full-demand subquery
            // soundness) after `body` has been simplified, pruned, and placed.
            for (idx, def) in defs.iter().enumerate() {
                if let Some(cte_out) = child_ctes.get(&def.id) {
                    check_multi_ref_fallible_cte(
                        def,
                        cte_out,
                        body,
                        &defs[idx + 1..],
                        false,
                        None,
                    )?;
                }
            }
            let body_out = place_stage_with(
                body,
                budget,
                ctx,
                depth + 1,
                strict,
                &child_ctes,
            )?;
            for (idx, def) in defs.iter().enumerate() {
                if let Some(cte_out) = child_ctes.get(&def.id) {
                    check_multi_ref_fallible_cte(
                        def,
                        cte_out,
                        body,
                        &defs[idx + 1..],
                        true,
                        Some(&body_out),
                    )?;
                }
            }
            *rows = Some(body_out.rows);
            (input, input_deps) = with_ctes_boundary_and_deps(columns, defs, &body_out, strict);
        }
        Input::Join { kind, left, right, on, filter, columns, split, rows } => {
            let l = place_stage_with(left, budget, ctx, depth + 1, strict, ctes)?;
            let r = place_stage_with(right, budget, ctx, depth + 1, strict, ctes)?;
            let mut filter_effects = SubqueryEffects::default();
            if let Some(expr) = filter.take() {
                let (placed_expr, effects) =
                    place_join_filter(expr, &l, &r, budget, ctx, ctes)?;
                *filter = Some(placed_expr);
                filter_effects = effects;
            }
            let has_cond = !on.is_empty() || filter.is_some();
            check_join_post_filter_guard(
                *kind,
                &l,
                &r,
                on,
                filter.as_ref(),
                columns,
                *split,
                &plan.ops,
            )?;
            if strict {
                input_deps = join_input_deps(columns, *split, on, &l, &r);
            }
            *rows = Some(l.rows.join(r.rows, *kind, has_cond));
            input = join_boundary(
                *kind,
                on,
                filter.as_ref(),
                &filter_effects,
                columns,
                *split,
                &l,
                &r,
            )?;
        }
        Input::Leaf(Leaf::CteRef { id, columns }) => {
            (input, input_deps) = cte_ref_boundary_and_deps(*id, columns, ctes, strict);
        }
        Input::Leaf(_) => {}
    }
    normalize_with(plan, budget, &input.columns, ctes)?;
    let mut out = schedule_with(plan, budget, ctx, *input, ctes)?;
    if strict {
        out.col_deps = Some(stage_col_deps(input_deps, &plan.ops, &plan.output));
    }
    Ok(out)
}

fn place_subqueries_in_expr(
    e: &mut Expr,
    budget: &mut Budget,
    ctx: &Ctx,
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
    effects: &mut SubqueryEffects,
) -> Result<()> {
    match &mut e.kind {
        Kind::Call(_, args) => {
            for a in args {
                place_subqueries_in_expr(a, budget, ctx, ctes, effects)?;
            }
        }
        Kind::With(_, v, b) => {
            place_subqueries_in_expr(v, budget, ctx, ctes, effects)?;
            place_subqueries_in_expr(b, budget, ctx, ctes, effects)?;
        }
        Kind::Guard(_, _, b) => {
            place_subqueries_in_expr(b, budget, ctx, ctes, effects)?;
        }
        Kind::ScalarSubquery { subquery, body_fallible, .. }
        | Kind::Exists { subquery, body_fallible, .. } => {
            let sub_strict = contains_join(subquery);
            let sub_out = place_stage_with(subquery, budget, ctx, 1, sub_strict, ctes)?;
            *body_fallible |= sub_out.own_fallible;
            effects.fallible |= sub_out.fallible;
            effects.own_fallible |= sub_out.own_fallible;
            effects.fallible_ctes.extend(sub_out.fallible_ctes.iter().copied());
        }
        Kind::InSubquery { expr, subquery, body_fallible, .. } => {
            place_subqueries_in_expr(expr, budget, ctx, ctes, effects)?;
            let sub_strict = contains_join(subquery);
            let sub_out = place_stage_with(subquery, budget, ctx, 1, sub_strict, ctes)?;
            *body_fallible |= sub_out.own_fallible;
            effects.fallible |= sub_out.fallible;
            effects.own_fallible |= sub_out.own_fallible;
            effects.fallible_ctes.extend(sub_out.fallible_ctes.iter().copied());
        }
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => {}
    }
    Ok(())
}

fn has_draw(plan: &Stage) -> bool {
    let draw = |e: &Expr| e.produces_draw() || seeded(e);
    plan.ops.iter().flat_map(Op::exprs).any(draw)
        || matches!(&plan.input, Input::Leaf(Leaf::Values { rows, .. }) if rows.iter().flatten().any(draw))
        || matches!(&plan.input, Input::Join { filter: Some(f), .. } if draw(f))
}

const MAX_FILTER_DEPTH: usize = 64;

fn check_filter_depth(depth: usize) -> Result<()> {
    if depth > MAX_FILTER_DEPTH {
        return Err(unsupported("expansion", "join filter depth budget"));
    }
    Ok(())
}

fn check_expr_depth(e: &Expr, depth: usize) -> Result<()> {
    check_filter_depth(depth)?;
    match &e.kind {
        Kind::Call(_, args) => {
            for a in args {
                check_expr_depth(a, depth + 1)?;
            }
        }
        Kind::With(_, v, body) => {
            check_expr_depth(v, depth + 1)?;
            check_expr_depth(body, depth + 1)?;
        }
        Kind::Guard(_, _, body) => check_expr_depth(body, depth + 1)?,
        Kind::InSubquery { expr, .. } => check_expr_depth(expr, depth + 1)?,
        Kind::Ref(_)
        | Kind::OuterRef { .. }
        | Kind::Lit(_)
        | Kind::ScalarSubquery { .. }
        | Kind::Exists { .. } => {}
    }
    Ok(())
}

fn check_join_filter_values(e: &Expr, cols: &mut Columns, depth: usize) -> Result<()> {
    check_filter_depth(depth)?;
    check_value(e, cols)?;
    match &e.kind {
        Kind::Call(_, args) => {
            for a in args {
                check_join_filter_values(a, cols, depth + 1)?;
            }
        }
        Kind::With(id, value, body) => {
            check_join_filter_values(value, cols, depth + 1)?;
            let fact = infer(value, cols);
            let prev = cols.insert(*id, fact);
            let res = check_join_filter_values(body, cols, depth + 1);
            match prev {
                Some(old) => {
                    cols.insert(*id, old);
                }
                None => {
                    cols.remove(id);
                }
            }
            res?;
        }
        Kind::Guard(_, _, body) => check_join_filter_values(body, cols, depth + 1)?,
        Kind::InSubquery { expr, .. } => check_join_filter_values(expr, cols, depth + 1)?,
        Kind::Ref(_)
        | Kind::OuterRef { .. }
        | Kind::Lit(_)
        | Kind::ScalarSubquery { .. }
        | Kind::Exists { .. } => {}
    }
    Ok(())
}

fn inline_with(
    e: Expr,
    env: &mut HashMap<Id, Expr>,
    budget: &mut Budget,
    depth: usize,
) -> Result<Expr> {
    check_filter_depth(depth)?;
    budget.charge(1)?;
    match e.kind {
        Kind::Ref(id) => match env.get(&id) {
            Some(v) => {
                budget.charge(v.size())?;
                Ok(v.clone())
            }
            None => Ok(e),
        },
        Kind::With(id, value, body) => {
            let value = inline_with(*value, env, budget, depth + 1)?;
            let prev = env.insert(id, value);
            let res = inline_with(*body, env, budget, depth + 1);
            match prev {
                Some(old) => {
                    env.insert(id, old);
                }
                None => {
                    env.remove(&id);
                }
            }
            res
        }
        Kind::Call(b, args) => {
            let args = args
                .into_iter()
                .map(|a| inline_with(a, env, budget, depth + 1))
                .collect::<Result<_>>()?;
            b.rebind(args)
        }
        Kind::InSubquery { expr, subquery, negated, outer_refs, body_fallible } => {
            let expr = inline_with(*expr, env, budget, depth + 1)?;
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
        Kind::Guard(..) => Err(unsupported("join", "guarded expression in join filter")),
        Kind::Lit(_)
        | Kind::OuterRef { .. }
        | Kind::ScalarSubquery { .. }
        | Kind::Exists { .. } => Ok(e),
    }
}

fn check_draws(plan: &Stage) -> Result<()> {
    if has_draw(plan) {
        return Err(unsupported("multi", "volatile expression in set input"));
    }
    Ok(())
}

// Spark attaches the raising site's query context (and often row values) to
// every runtime failure, so two failure sites never raise the same error.
// Only "no slot can fail" is order independent across a set boundary.
fn fails(x: &Expr, cols: &Columns) -> bool {
    x.fallible() && infer(x, cols).risk
}

#[derive(Default)]
struct Boundary {
    columns: Columns,
    col_pushable: HashMap<Id, bool>,
    col_non_key_agg: HashMap<Id, bool>,
    col_fallible: HashMap<Id, bool>,
    col_lower_barrier: HashMap<Id, bool>,
    col_overflow_agg_key: HashMap<Id, bool>,
    fallible: bool,
    own_fallible: bool,
    fallible_ctes: HashSet<CteId>,
    // True only when the direct input is a fallible UNION ALL set stage (where
    // a parent failure could race with the other branch).
    fallible_set: bool,
    // A child slice chose among peers; any later failure depends on that choice.
    peer_rows: bool,
    // True when this boundary or any nested child stage contains an `Op::Filter`.
    has_filter: bool,
    // Columns produced by a fallible row-level projection that Spark can inline
    // into a consumer TRY (InlineCTE, PushProjectionThroughUnion, CollapseProject).
    risky: HashSet<Id>,
}

// Prove unconditional demand backwards through renames and total widening
// casts. A guarded use, a computed expression, or a sort key alone does not
// prove that an output column will be evaluated for every row.
fn full_demand(columns: &[Attr], ops: &[Op], output: &[Attr]) -> bool {
    let mut demanded: HashSet<_> = output.iter().map(|a| a.id).collect();
    let mut visit = |id: Id, x: &Expr| {
        if demanded.contains(&id) {
            let source = match x.call(F::Cast) {
                Some([a]) if !x.fallible() => a.id(),
                _ => x.id(),
            };
            demanded.extend(source);
        }
    };
    for op in ops.iter().rev() {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (id, x) in items.iter().rev() {
                    visit(*id, x);
                }
            }
            Op::Let(Binding::Slot { id, expr, .. }) => visit(*id, expr),
            Op::Sort(_) => {}
            _ => return false,
        }
    }
    columns.iter().all(|a| demanded.contains(&a.id))
}

#[inline(never)]
fn boundary(
    columns: &[Attr],
    l: &VerifiedOutput,
    r: &VerifiedOutput,
    ops: &[Op],
    output: &[Attr],
) -> Result<Box<Boundary>> {
    if columns.is_empty() || columns.len() != l.columns.len() || columns.len() != r.columns.len() {
        return Err(Status::internal("set arity mismatch"));
    }
    // Two arms compete only if they carry distinct failure sites; two arms that
    // are fallible solely because both read the same single CTE share one site.
    let same_single_cte = !l.own_fallible
        && !r.own_fallible
        && l.fallible_ctes.len() == 1
        && l.fallible_ctes == r.fallible_ctes;
    if l.fallible && r.fallible && !same_single_cte {
        return Err(unsupported("multi", "competing failures in UNION ALL"));
    }
    let fallible = l.fallible || r.fallible;
    if fallible && !full_demand(columns, ops, output) {
        return Err(unsupported("multi", "partial demand above fallible UNION ALL"));
    }
    let mut facts = Columns::new();
    let mut col_pushable = HashMap::new();
    let mut col_fallible = HashMap::new();
    let mut col_lower_barrier = HashMap::new();
    let mut col_overflow_agg_key = HashMap::new();
    let mut risky = HashSet::new();
    for (pos, ((out, (a, x)), (b, y))) in columns.iter().zip(&l.columns).zip(&r.columns).enumerate() {
        if !super::set_scalar(&out.ty)
            || out.ty != a.ty
            || out.ty != b.ty
            || out.name != a.name
            || out.nullable != (a.nullable || b.nullable)
        {
            return Err(Status::internal("invalid set column"));
        }
        facts.insert(out.id, facts::union_column(*x, *y, out.nullable));
        let ok = l.col_pushable.get(pos).copied().unwrap_or(false)
            && r.col_pushable.get(pos).copied().unwrap_or(false);
        col_pushable.insert(out.id, ok);
        let f = l.col_fallible.get(pos).copied().unwrap_or(false)
            || r.col_fallible.get(pos).copied().unwrap_or(false);
        col_fallible.insert(out.id, f);
        // `PushProjectionThroughUnion` pushes a consumer TRY into both arms.
        if l.col_risky.get(pos).copied().unwrap_or(false) || r.col_risky.get(pos).copied().unwrap_or(false) {
            risky.insert(out.id);
        }
        let lb = l.col_lower_barrier.get(pos).copied().unwrap_or(false)
            || r.col_lower_barrier.get(pos).copied().unwrap_or(false);
        col_lower_barrier.insert(out.id, lb);
        match (
            l.col_overflow_agg_key.get(pos).copied().flatten(),
            r.col_overflow_agg_key.get(pos).copied().flatten(),
        ) {
            (Some(lo), Some(ro)) => {
                col_overflow_agg_key.insert(out.id, lo && ro);
            }
            (Some(o), None) | (None, Some(o)) => {
                col_overflow_agg_key.insert(out.id, o);
            }
            (None, None) => {}
        }
    }
    let mut fallible_ctes = l.fallible_ctes.clone();
    fallible_ctes.extend(r.fallible_ctes.iter().copied());
    Ok(Box::new(Boundary {
        columns: facts,
        col_pushable,
        col_non_key_agg: HashMap::new(),
        col_fallible,
        col_lower_barrier,
        col_overflow_agg_key,
        fallible,
        own_fallible: l.own_fallible || r.own_fallible,
        fallible_ctes,
        fallible_set: fallible,
        peer_rows: l.peer_rows || r.peer_rows,
        has_filter: l.has_filter || r.has_filter,
        risky,
    }))
}

// Columns of a comparable type, compared by value in Spark and stock Goose
// alike. Floating keys additionally need canonical comparison.
pub(super) fn join_key_type(ty: &T) -> bool {
    matches!(
        ty,
        T::Boolean
            | T::Byte
            | T::Short
            | T::Int
            | T::Long
            | T::Float
            | T::Double
            | T::String
            | T::YearMonthInterval(..)
            | T::DayTimeInterval(..)
            | T::Time(..)
    ) || matches!(ty, T::Decimal(..)) && super::aggregate::key_type(ty)
        || (types::is_complex(ty) && types::is_orderable_type(ty))
}

// Exports a fresh column per visible child position (left only for SEMI/ANTI).
// Equal ids are allowed only for one child definition repeated on one side.
// Every private suffix column on an exported side is a key; `on` and `filter`
// read only child outputs.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn join_boundary(
    kind: JoinKind,
    on: &[JoinCond],
    filter: Option<&Expr>,
    filter_effects: &SubqueryEffects,
    columns: &[Attr],
    split: usize,
    l: &VerifiedOutput,
    r: &VerifiedOutput,
) -> Result<Box<Boundary>> {
    let invalid = |what| Err(Status::internal(what));
    let has_cond = !on.is_empty() || filter.is_some();
    if (kind == JoinKind::Cross && has_cond) || (kind == JoinKind::Inner && !has_cond) {
        return invalid("join kind does not match its keys");
    }
    if kind.drops_right() && split != columns.len() {
        return invalid("semi or anti join exports right columns");
    }
    let visible = [split, columns.len().wrapping_sub(split)];
    let sides = [&l.columns, &r.columns];
    if sides[0].is_empty()
        || sides[1].is_empty()
        || split > columns.len()
        || visible[0] > sides[0].len()
        || visible[1] > sides[1].len()
    {
        return invalid("join arity mismatch");
    }
    let mut facts = Columns::new();
    let mut col_pushable = HashMap::new();
    let mut col_fallible = HashMap::new();
    let mut col_lower_barrier = HashMap::new();
    let mut col_overflow_agg_key = HashMap::new();
    let mut risky = HashSet::new();
    let mut origin = HashMap::new();
    let mut outputs: [HashMap<Id, (&T, bool)>; 2] = Default::default();
    for (side, child) in sides.iter().enumerate() {
        let start = if side == 0 { 0 } else { split };
        let padded = if side == 0 { kind.pads_left() } else { kind.pads_right() };
        let side_pushable = if side == 0 { &l.col_pushable } else { &r.col_pushable };
        let side_fallible = if side == 0 { &l.col_fallible } else { &r.col_fallible };
        let side_lower_barrier = if side == 0 {
            &l.col_lower_barrier
        } else {
            &r.col_lower_barrier
        };
        let side_overflow_agg_key = if side == 0 {
            &l.col_overflow_agg_key
        } else {
            &r.col_overflow_agg_key
        };
        let side_risky = if side == 0 { &l.col_risky } else { &r.col_risky };
        for (pos, (a, fact)) in child.iter().enumerate() {
            if outputs[1 - side].contains_key(&a.id) {
                return invalid("join sides share a definition");
            }
            outputs[side].insert(a.id, (&a.ty, a.nullable));
            if pos >= visible[side] {
                continue;
            }
            let out = &columns[start + pos];
            if out.name != a.name || out.ty != a.ty || out.nullable != (a.nullable || padded) {
                return invalid("invalid join column");
            }
            if *origin.entry(out.id).or_insert((side, a.id)) != (side, a.id) {
                return invalid("join column merges distinct definitions");
            }
            facts.insert(out.id, facts::join_column(*fact, padded));
            col_pushable.insert(
                out.id,
                !padded && side_pushable.get(pos).copied().unwrap_or(false),
            );
            col_fallible.insert(out.id, side_fallible.get(pos).copied().unwrap_or(false));
            col_lower_barrier.insert(
                out.id,
                side_lower_barrier.get(pos).copied().unwrap_or(false),
            );
            if let Some(ok) = side_overflow_agg_key.get(pos).copied().flatten() {
                col_overflow_agg_key.insert(out.id, ok);
            }
            if side_risky.get(pos).copied().unwrap_or(false) {
                risky.insert(out.id);
            }
        }
    }
    for (side, child) in sides.iter().enumerate() {
        if side == 1 && kind.drops_right() {
            continue;
        }
        let shown: HashSet<_> = child[..visible[side]].iter().map(|(a, _)| a.id).collect();
        for (a, _) in &child[visible[side]..] {
            let key = |c: &JoinCond| if side == 0 { c.left } else { c.right };
            if shown.contains(&a.id) || !on.iter().any(|c| key(c) == a.id) {
                return invalid("private join column is not a key");
            }
        }
    }
    for c in on {
        if !join_key_type(&c.ty)
            || outputs[0].get(&c.left).map(|(t, _)| *t) != Some(&c.ty)
            || outputs[1].get(&c.right).map(|(t, _)| *t) != Some(&c.ty)
        {
            return invalid("invalid join key");
        }
    }
    if let Some(expr) = filter {
        let child_cols: Columns =
            l.columns.iter().chain(&r.columns).map(|(a, f)| (a.id, *f)).collect();
        verify_join_filter(expr, &outputs, &child_cols)?;
    }
    // P2-3: Opposite-side equi-join keys (and their `col_deps` siblings) over a fallible
    // join side are NOT pushable through nested joins because GooseDB `propagate.rs:641`
    // does not propagate `NotEq` across equi-join keys.
    if l.fallible && !on.is_empty() && !kind.drops_right() {
        let r_deps = r.col_deps.as_deref();
        let mut key_roots = HashSet::new();
        for c in on {
            if let Some(pos) = r.columns.iter().position(|(a, _)| a.id == c.right)
                && let Some(d) = r_deps.and_then(|v| v.get(pos))
            {
                key_roots.extend(d.iter().copied());
            } else {
                key_roots.insert(c.right);
            }
        }
        for (pos, (a, _)) in r.columns.iter().take(visible[1]).enumerate() {
            let intersects = r_deps
                .and_then(|v| v.get(pos))
                .map_or_else(|| key_roots.contains(&a.id), |d| d.iter().any(|root| key_roots.contains(root)));
            if intersects {
                col_pushable.insert(columns[split + pos].id, false);
            }
        }
    }
    // `JoinKind` never drops the left side, so all visible left equi-keys are guarded.
    if r.fallible && !on.is_empty() {
        let l_deps = l.col_deps.as_deref();
        let mut key_roots = HashSet::new();
        for c in on {
            if let Some(pos) = l.columns.iter().position(|(a, _)| a.id == c.left)
                && let Some(d) = l_deps.and_then(|v| v.get(pos))
            {
                key_roots.extend(d.iter().copied());
            } else {
                key_roots.insert(c.left);
            }
        }
        for (pos, (a, _)) in l.columns.iter().take(visible[0]).enumerate() {
            let intersects = l_deps
                .and_then(|v| v.get(pos))
                .map_or_else(|| key_roots.contains(&a.id), |d| d.iter().any(|root| key_roots.contains(root)));
            if intersects {
                col_pushable.insert(columns[pos].id, false);
            }
        }
    }
    let mut fallible_ctes = l.fallible_ctes.clone();
    fallible_ctes.extend(r.fallible_ctes.iter().copied());
    fallible_ctes.extend(filter_effects.fallible_ctes.iter().copied());
    let join_filter_fallible = filter.is_some_and(|f| f.fallible()) || filter_effects.fallible;
    let join_filter_own_fallible =
        filter.is_some_and(|f| f.fallible()) || filter_effects.own_fallible;
    Ok(Box::new(Boundary {
        columns: facts,
        col_pushable,
        col_non_key_agg: HashMap::new(),
        col_fallible,
        col_lower_barrier,
        col_overflow_agg_key,
        fallible: l.fallible || r.fallible || join_filter_fallible,
        own_fallible: join_filter_own_fallible,
        fallible_ctes,
        fallible_set: false,
        peer_rows: false,
        has_filter: l.has_filter || r.has_filter || filter.is_some(),
        // A consumer TRY still covers a child's producer projection: `EliminateOuterJoin`
        // and `PropagateEmptyRelation` remove the join before `CollapseProject`, and
        // `PushPredicateThroughJoin` moves filters above any join into the child.
        risky,
    }))
}

fn verify_join_filter(
    expr: &Expr,
    outputs: &[HashMap<Id, (&T, bool)>; 2],
    child_cols: &Columns,
) -> Result<()> {
    if expr.ty != T::Boolean {
        return Err(Status::internal("non-boolean join filter"));
    }
    fn walk(
        x: &Expr,
        outputs: &[HashMap<Id, (&T, bool)>; 2],
        child_cols: &Columns,
        depth: usize,
    ) -> Result<()> {
        check_filter_depth(depth)?;
        match &x.kind {
            Kind::Ref(id) => {
                let &(ty, nullable) = outputs[0]
                    .get(id)
                    .or_else(|| outputs[1].get(id))
                    .ok_or_else(|| Status::internal("dangling join filter reference"))?;
                if ty != &x.ty {
                    return Err(Status::internal("join filter reference type mismatch"));
                }
                if nullable && !x.nullable {
                    return Err(Status::internal("join filter reference nullability mismatch"));
                }
            }
            Kind::Lit(l) => {
                let expected = types::literal(l)?;
                if expected.ty != x.ty || matches!(l, L::Null(_)) && !x.nullable {
                    return Err(Status::internal("join filter literal type mismatch"));
                }
            }
            Kind::With(..) => return Err(Status::internal("unplaced shared input in join filter")),
            Kind::Guard(..) => return Err(Status::internal("guard in join filter")),
            Kind::OuterRef { .. } => {}
            Kind::ScalarSubquery { outer_refs, .. } | Kind::Exists { outer_refs, .. } => {
                for id in outer_refs {
                    if !outputs[0].contains_key(id) && !outputs[1].contains_key(id) {
                        return Err(Status::internal("dangling join filter subquery outer reference"));
                    }
                }
            }
            Kind::InSubquery { expr, outer_refs, .. } => {
                walk(expr, outputs, child_cols, depth + 1)?;
                for id in outer_refs {
                    if !outputs[0].contains_key(id) && !outputs[1].contains_key(id) {
                        return Err(Status::internal("dangling join filter subquery outer reference"));
                    }
                }
            }
            Kind::Call(b, args) => {
                b.verify(args, &x.ty, x.nullable)?;
                if x.produces_draw() || seeded(x) {
                    return Err(Status::internal("fallible or volatile join filter"));
                }
                for a in args {
                    walk(a, outputs, child_cols, depth + 1)?;
                }
                check_value(x, child_cols)
                    .map_err(|_| Status::internal("invalid join filter value"))?;
            }
        }
        Ok(())
    }
    walk(expr, outputs, child_cols, 1)
}

fn source_facts(
    source: &Input,
    cols: &mut Columns,
    set: &Columns,
    aggregating: bool,
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
) -> Result<facts::SourceProperties> {
    match source {
        Input::Leaf(Leaf::CteRef { id, columns }) => {
            if let Some(cte_out) = ctes.get(id) {
                for (col, (_, fact)) in columns.iter().zip(&cte_out.columns) {
                    cols.insert(col.id, facts::join_column(*fact, false));
                }
                Ok(facts::SourceProperties { rows: cte_out.rows, has_ordinal: false })
            } else {
                Ok(facts::input(&Leaf::CteRef { id: *id, columns: columns.clone() }, cols, aggregating))
            }
        }
        Input::Leaf(leaf) => Ok(facts::input(leaf, cols, aggregating)),
        Input::Set { rows, .. } | Input::Join { rows, .. } | Input::WithCtes { rows, .. } => {
            cols.clone_from(set);
            Ok(facts::SourceProperties {
                rows: rows.ok_or_else(|| Status::internal("missing set row bounds"))?,
                has_ordinal: false,
            })
        }
    }
}

impl Rows {
    // Fable #15: checked arithmetic. Overflow yields Unknown ({0, u64::MAX}),
    // never exact(u64::MAX). For FULL OUTER with a condition, disjoint non-empty
    // inputs produce l + r rows, so the upper bound is max(l * r, l + r).
    pub(super) fn join(self, other: Self, kind: JoinKind, has_cond: bool) -> Self {
        let unknown = Self { static_min_rows: 0, static_max_rows: u64::MAX };
        match kind {
            JoinKind::Inner | JoinKind::Cross => {
                if self.static_max_rows == 0 || other.static_max_rows == 0 {
                    return Self::exact(0);
                }
                match self.static_max_rows.checked_mul(other.static_max_rows) {
                    None => unknown,
                    Some(max) => Self {
                        static_min_rows: if has_cond {
                            0
                        } else {
                            self.static_min_rows * other.static_min_rows
                        },
                        static_max_rows: max,
                    },
                }
            }
            JoinKind::LeftOuter => {
                if self.static_max_rows == 0 {
                    return Self::exact(0);
                }
                if other.static_max_rows == 0 {
                    return self;
                }
                match self.static_max_rows.checked_mul(other.static_max_rows) {
                    None => unknown,
                    Some(max) => Self {
                        static_min_rows: if has_cond {
                            self.static_min_rows
                        } else {
                            self.static_min_rows * other.static_min_rows.max(1)
                        },
                        static_max_rows: max,
                    },
                }
            }
            JoinKind::RightOuter => other.join(self, JoinKind::LeftOuter, has_cond),
            JoinKind::FullOuter => {
                if self.static_max_rows == 0 {
                    return other;
                }
                if other.static_max_rows == 0 {
                    return self;
                }
                let max = match (
                    self.static_max_rows.checked_mul(other.static_max_rows),
                    self.static_max_rows.checked_add(other.static_max_rows),
                ) {
                    (Some(prod), Some(sum)) if has_cond && prod.max(sum) < u64::MAX => prod.max(sum),
                    (Some(prod), _) if !has_cond && prod < u64::MAX => prod,
                    _ => return unknown,
                };
                let min = if !has_cond && self.static_min_rows > 0 && other.static_min_rows > 0 {
                    self.static_min_rows * other.static_min_rows
                } else {
                    self.static_min_rows.max(other.static_min_rows)
                };
                Self { static_min_rows: min, static_max_rows: max }
            }
            JoinKind::LeftSemi => {
                if self.static_max_rows == 0 || other.static_max_rows == 0 {
                    return Self::exact(0);
                }
                Self {
                    static_min_rows: if !has_cond && other.static_min_rows > 0 {
                        self.static_min_rows
                    } else {
                        0
                    },
                    static_max_rows: self.static_max_rows,
                }
            }
            JoinKind::LeftAnti => {
                if self.static_max_rows == 0 || (!has_cond && other.static_min_rows > 0) {
                    return Self::exact(0);
                }
                if other.static_max_rows == 0 {
                    return self;
                }
                Self { static_min_rows: 0, static_max_rows: self.static_max_rows }
            }
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            static_min_rows: self.static_min_rows.saturating_add(other.static_min_rows),
            static_max_rows: self.static_max_rows.checked_add(other.static_max_rows).unwrap_or(u64::MAX),
        }
    }

    pub(super) fn exact(n: u64) -> Self {
        Self { static_min_rows: n, static_max_rows: n }
    }
    fn binding(&self, count: Option<u64>, offset: u64) -> bool {
        count.is_some_and(|n| {
            self.static_max_rows == u64::MAX || n.saturating_add(offset) < self.static_max_rows
        })
    }
    fn slice(&mut self, count: Option<u64>, offset: u64) {
        let take = |n: u64| n.saturating_sub(offset).min(count.unwrap_or(u64::MAX));
        self.static_min_rows = take(self.static_min_rows);
        // An offset alone cannot turn an unknown upper bound into a proof.
        self.static_max_rows = if self.static_max_rows == u64::MAX {
            count.unwrap_or(u64::MAX)
        } else {
            take(self.static_max_rows)
        };
    }
}

fn prune(source: &mut Input, ops: &mut Vec<Op>, output: &[Attr]) {
    let mut live: HashSet<_> = output.iter().map(|c| c.id).collect();
    for op in ops.iter_mut().rev() {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (id, x) in items.iter().rev() {
                    if live.contains(id) {
                        x.refs(&mut live);
                    }
                }
                items.retain(|(id, x)| live.contains(id) && x.id() != Some(*id));
            }
            Op::Aggregate { keys, calls } => {
                calls.retain(|(id, _)| live.contains(id));
                live.clear();
                // Even an unselected constant key determines the cardinality.
                for (_, key) in keys {
                    key.refs(&mut live);
                }
                for (_, call) in calls {
                    for x in call.filter.iter().chain(&call.arg) {
                        x.refs(&mut live);
                    }
                }
            }
            Op::Window { partition, order, calls } => {
                calls.retain(|(id, _)| live.contains(id));
                if calls.is_empty() {
                    *op = Op::Let(Binding::Project(vec![]));
                } else {
                    for p in partition {
                        p.refs(&mut live);
                    }
                    for o in order {
                        o.expr.refs(&mut live);
                    }
                    for (_, call) in calls {
                        for x in call.filter.iter().chain(&call.args) {
                            x.refs(&mut live);
                        }
                    }
                }
            }
            Op::Sort(keys) => live.extend(keys.iter().map(|k| k.id)),
            Op::Let(Binding::Slot { id, .. }) if !live.contains(id) => {
                *op = Op::Let(Binding::Project(vec![]))
            }
            Op::Filter(x) => {
                x.refs(&mut live);
            }
            Op::Let(Binding::Slot { expr: x, .. }) => x.refs(&mut live),
            _ => {}
        }
    }
    if let Input::Leaf(Leaf::Empty(cols)) = source {
        cols.retain(|(id, _)| live.contains(id));
    }
    ops.retain(|op| !matches!(op, Op::Let(Binding::Project(items)) if items.is_empty()));
}

fn empty(output: &[Attr]) -> Leaf {
    let mut seen = HashSet::new();
    Leaf::Empty(output.iter().filter(|a| seen.insert(a.id)).map(|a| (a.id, a.ty.clone())).collect())
}

fn record(id: Id, x: &Expr, cols: &mut Columns, aliases: &mut HashMap<Id, Expr>) {
    cols.insert(id, infer(x, cols));
    if x.atom() {
        aliases.insert(id, x.clone());
    }
}

// Folding an exact integer cast to a floating literal loses the proof
// needed by SUM/AVG and MIN/MAX. Simplify its operand but keep the cast
// visible in measures, projected inputs and inline tables.
fn simplify_value(
    x: Expr,
    aliases: &HashMap<Id, Expr>,
    cols: &mut Columns,
    budget: &mut Budget,
    aggregating: bool,
) -> Result<Expr> {
    match x {
        Expr { kind: Kind::Call(b, mut args), ty, .. }
            if aggregating
                && b.def.id == F::Cast
                && types::is_fractional(&ty)
                && types::is_integral(&args[0].ty) =>
        {
            b.rebind(vec![simplify(args.remove(0), false, aliases, cols, budget)?])
        }
        _ => simplify(x, false, aliases, cols, budget),
    }
}

// S1-S3 shrink live operators or reduce Filter-above-Sort inversions.
// S4-S8 shrink expressions or replace an alias with an atom. S9 runs once
// on the resulting filter list, so inferred guards never feed this loop.
#[cfg(test)]
fn normalize(plan: &mut Stage, budget: &mut Budget, set: &Columns) -> Result<()> {
    normalize_with(plan, budget, set, &HashMap::new())
}

#[inline(never)]
fn normalize_with(
    plan: &mut Stage,
    budget: &mut Budget,
    set: &Columns,
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
) -> Result<()> {
    let source = &mut plan.input;
    // Inline tables are evaluated during Spark analysis, even under a
    // dead filter. Recheck cells after VALUES coercions before cutting a prefix.
    if let Input::Leaf(Leaf::Values { rows, .. }) = source
        && rows.iter().flatten().any(Expr::fallible)
    {
        return Err(unsupported("local", "fallible inline table"));
    }
    let aggregating = !plan.aggregates.is_empty()
        || plan.ops.iter().any(|op| matches!(op, Op::Window { .. }));
    // COUNT calls that must not fold to `0L` in a later pass, once their argument is NULL.
    let mut kept = HashSet::new();
    // Slots a NULL-scale `round` / `bround` defines, directly or through other slots.
    let mut null_scale = HashSet::new();
    loop {
        // Only Empty can be pruned or introduced here. Never clone a subtree.
        let empty_columns = |source: &Input| match source {
            Input::Leaf(Leaf::Empty(cols)) => Some(cols.clone()),
            _ => None,
        };
        let before_input = empty_columns(source);
        let before = plan.ops.clone();
        // The input still counts as one operator against the query budget.
        budget.charge(1 + before.len())?;
        prune(source, &mut plan.ops, &plan.output);
        // A counted consumer can stop after a prefix of passing rows.
        let last_slice = plan.ops.iter().rposition(|op| matches!(op, Op::Limit { .. }));
        let iter = std::mem::take(&mut plan.ops).into_iter();
        let mut cols = Columns::new();
        let mut rows = source_facts(source, &mut cols, set, false, ctes)?.rows;
        let mut ops = vec![];
        let mut aliases = HashMap::new();
        let mut previous_sort = None;
        let mut random_rows = false;
        let mut skipped_groups = 0;
        let mut empty_tuple = false;
        // Columns Spark may still compute below a NULL-scale `round` (`check_null_scale`): a
        // child stage's or CTE's outputs, aggregate and window results, fallible projections,
        // and anything that reads one.
        let mut risky: HashSet<Id> = match &*source {
            Input::Leaf(Leaf::CteRef { columns, .. })
            | Input::Set { columns, .. }
            | Input::Join { columns, .. }
            | Input::WithCtes { columns, .. } => columns.iter().map(|a| a.id).collect(),
            Input::Leaf(_) => HashSet::new(),
        };
        for (index, mut op) in iter.enumerate() {
            if rows.static_max_rows == 0 && !empty_tuple {
                // Nothing in a zero-row domain can be demanded until the
                // next global finalizer. Cut the entire dead prefix, including
                // fallible argument producers, at that exact boundary.
                let Op::Aggregate { keys, calls } = &mut op else { continue };
                let removed =
                    skipped_groups + ops.iter().filter(|x| matches!(x, Op::Aggregate { .. })).count();
                // Only a global finalizer needs an empty tuple grouping.
                // A grouped finalizer stays empty, so prune both stages.
                let stages = &plan.aggregates;
                let stage = stages.get(removed).ok_or_else(|| Status::internal("missing aggregate stage"))?;
                empty_tuple = stage.tuple_keys > 0
                    && stages.get(removed + 1).is_some_and(|outer| outer.bound_keys == 0);
                if !keys.is_empty() && !empty_tuple {
                    skipped_groups += 1;
                    continue;
                }
                plan.aggregates.drain(..removed);
                skipped_groups = 0;
                let mut empty_cols = vec![];
                for x in keys
                    .iter_mut()
                    .map(|(_, x)| x)
                    .chain(calls.iter_mut().flat_map(|(_, c)| c.filter.iter_mut().chain(&mut c.arg)))
                {
                    if !x.atom() {
                        *x = reference(budget.id()?, x);
                    }
                    if let Some(id) = x.id()
                        && !empty_cols.iter().any(|(i, _)| *i == id)
                    {
                        empty_cols.push((id, x.ty.clone()));
                    }
                }
                *source = Input::Leaf(Leaf::Empty(empty_cols));
                ops.clear();
                cols.clear();
                source_facts(source, &mut cols, set, false, ctes)?;
                aliases.clear();
            } else {
                empty_tuple = false;
            }
            match op {
                Op::Aggregate { mut keys, mut calls } => {
                    // A key keeps no `null_call` body for `Bound::verify`.
                    for (id, x) in &mut keys {
                        check_null_scale(x, &mut risky, &mut null_scale, Some(*id))?;
                        let key = std::mem::replace(x, Expr::null(T::Null));
                        *x = simplify_value(key, &aliases, &mut cols, budget, true)?;
                    }
                    for (id, call) in &mut calls {
                        for x in call.filter.iter().chain(&call.arg) {
                            check_null_scale(x, &mut risky, &mut null_scale, None)?;
                        }
                        // A NULL-scale `round` / `bround` stays a call in Spark (`RoundBase.foldable`
                        // is its child's), so a COUNT of it, directly or through a slot, still
                        // evaluates its FILTER, which can fail through a column it reads.
                        if call.filter.is_some() && call.arg.as_ref().is_some_and(|x| reads_null_scale(x, &null_scale)) {
                            kept.insert(*id);
                        }
                        if let Some(pred) = call.filter.take() {
                            call.filter = Some(simplify(pred, true, &aliases, &mut cols, budget)?);
                        }
                        if let Some(x) = call.arg.take() {
                            call.arg = Some(simplify_value(x, &aliases, &mut cols, budget, true)?);
                        }
                    }
                    // Spark NullPropagation (`expressions.scala:916-920`):
                    // `COUNT(NULL)` (with or without `DISTINCT`/`FILTER`) folds to constant `0L`,
                    // eliminating its `FILTER` predicate without evaluating it.
                    let mut const_zeros = Vec::new();
                    calls.retain(|(id, call)| {
                        if call.func == AggFunc::Count
                            && !kept.contains(id)
                            && call
                                .arg
                                .as_ref()
                                .is_some_and(|x| matches!(x.kind, Kind::Lit(L::Null(_))))
                        {
                            const_zeros.push((*id, Expr::lit(L::Long(0)).expect("long literal")));
                            false
                        } else {
                            true
                        }
                    });
                    risky.extend(calls.iter().map(|(id, _)| *id));
                    rows = facts::aggregate(&keys, &calls, rows, &mut cols, &mut random_rows).rows;
                    previous_sort = None;
                    aliases.clear();
                    ops.push(Op::Aggregate { keys, calls });
                    if !const_zeros.is_empty() {
                        for (id, x) in &const_zeros {
                            record(*id, x, &mut cols, &mut aliases);
                        }
                        ops.push(Op::Let(Binding::Project(const_zeros)));
                    }
                }
                Op::Window { mut partition, mut order, mut calls } => {
                    let inputs = partition.iter().chain(order.iter().map(|o| &o.expr));
                    for x in inputs.chain(calls.iter().flat_map(|(_, c)| c.filter.iter().chain(&c.args))) {
                        check_null_scale(x, &mut risky, &mut null_scale, None)?;
                    }
                    for p in &mut partition {
                        *p = simplify_value(
                            std::mem::replace(p, Expr::null(T::Null)),
                            &aliases,
                            &mut cols,
                            budget,
                            true,
                        )?;
                    }
                    for o in &mut order {
                        o.expr = simplify_value(
                            std::mem::replace(&mut o.expr, Expr::null(T::Null)),
                            &aliases,
                            &mut cols,
                            budget,
                            true,
                        )?;
                    }
                    for (id, call) in &mut calls {
                        if let Some(pred) = call.filter.take() {
                            call.filter = Some(simplify(pred, true, &aliases, &mut cols, budget)?);
                        }
                        for arg in &mut call.args {
                            *arg = simplify_value(
                                std::mem::replace(arg, Expr::null(T::Null)),
                                &aliases,
                                &mut cols,
                                budget,
                                true,
                            )?;
                        }
                        cols.insert(*id, facts::window_column(call.nullable));
                        risky.insert(*id);
                    }
                    previous_sort = None;
                    ops.push(Op::Window { partition, order, calls });
                }
                Op::Let(Binding::Project(mut items)) => {
                    for (id, x) in &mut items {
                        check_null_scale(x, &mut risky, &mut null_scale, Some(*id))?;
                        *x = simplify_value(
                            std::mem::replace(x, Expr::null(T::Null)),
                            &aliases,
                            &mut cols,
                            budget,
                            aggregating,
                        )?;
                        record(*id, x, &mut cols, &mut aliases);
                        if x.produces_draw() {
                            previous_sort = None;
                        }
                    }
                    ops.push(Op::Let(Binding::Project(items)));
                }
                Op::Let(Binding::Slot { id, expr: x, materialize: false }) => {
                    check_null_scale(&x, &mut risky, &mut null_scale, Some(id))?;
                    let x = simplify_value(x, &aliases, &mut cols, budget, aggregating)?;
                    record(id, &x, &mut cols, &mut aliases);
                    ops.push(Op::slot(id, x));
                }
                Op::Filter(x) => {
                    check_null_scale(&x, &mut risky, &mut null_scale, None)?;
                    let x = simplify(x, true, &aliases, &mut cols, budget)?;
                    if let Some(pass) = boolean(&x) {
                        if !pass {
                            rows = Rows::exact(0);
                        }
                        continue;
                    }
                    rows.static_min_rows = 0;
                    let predicate = infer(&x, &cols);
                    random_rows |= predicate.volatile;
                    let all = last_slice.is_none_or(|i| i <= index);
                    let can_move = !predicate.volatile && (!predicate.risk || all);
                    facts::refine(&x, &mut cols);
                    if !can_move {
                        previous_sort = None;
                    } else if let Some(i) = previous_sort {
                        // Definitions are lazy. Sort keys aren't demanded by
                        // the filter and retain their original bound ids.
                        let sort = ops.remove(i);
                        ops.push(Op::Filter(x));
                        previous_sort = Some(ops.len());
                        ops.push(sort);
                        continue;
                    }
                    ops.push(Op::Filter(x));
                }
                Op::Sort(keys) => {
                    let mut sort_keys = vec![];
                    let mut unique = false;
                    for k in keys {
                        let f = cols.get(&k.id).ok_or_else(|| Status::internal("unknown sort key"))?;
                        if !unique && !f.constant {
                            sort_keys.push(k);
                            unique = f.unique;
                        }
                    }
                    if rows.static_max_rows <= 1 || sort_keys.is_empty() {
                        continue;
                    }
                    if let Some(i) = previous_sort {
                        ops.remove(i);
                    }
                    previous_sort = Some(ops.len());
                    ops.push(Op::Sort(sort_keys));
                }
                Op::Limit { mut count, mut offset, .. } => {
                    if rows.static_max_rows != u64::MAX
                        && count.is_some_and(|n| n >= rows.static_max_rows.saturating_sub(offset))
                    {
                        count = None;
                    }
                    if count.is_none() && offset == 0 {
                        continue;
                    }
                    rows.slice(count, offset);
                    if rows.static_max_rows == 0 {
                        continue;
                    }
                    previous_sort = None;
                    // Lift output-only projections, including a Project above Sort.
                    // Direct aggregate results below Sort stay on its input side.
                    let split = ops
                        .iter()
                        .rposition(|op| match op {
                            Op::Let(Binding::Project(items)) => items.iter().any(|(_, x)| x.produces_draw()),
                            _ => true,
                        })
                        .map_or(0, |i| i + 1);
                    let projections = ops.split_off(split);
                    if let Some(Op::Limit { count: prev, offset: skip, .. }) = ops.last() {
                        if let Some(n) = prev {
                            let left = n.saturating_sub(offset);
                            count = Some(count.unwrap_or(left).min(left));
                        }
                        offset = skip.saturating_add(offset);
                        ops.pop();
                    }
                    ops.push(Op::Limit { count, offset, order: vec![] });
                    ops.extend(projections);
                }
                _ => return Err(Status::internal("unexpected operator before placement")),
            }
        }
        if rows.static_max_rows == 0 {
            *source = Input::Leaf(empty(&plan.output));
            plan.aggregates.clear();
            return Ok(());
        }
        plan.ops = ops;
        if before_input == empty_columns(source) && before == plan.ops {
            return Ok(());
        }
    }
}

fn is_null_scale(b: &crate::scalar::Bound) -> bool {
    crate::scalar::is_null_body(b) && matches!(b.def.id, F::Round | F::BRound)
}

/// Whether `x` holds a NULL-scale `round` / `bround` or reads a slot one defines.
fn reads_null_scale(x: &Expr, null_scale: &HashSet<Id>) -> bool {
    let mut ids = HashSet::new();
    x.refs(&mut ids);
    x.any(is_null_scale) || ids.iter().any(|i| null_scale.contains(i))
}

/// Whether `x`, outside the arguments of its NULL-scale calls, can fail or reads a value
/// Spark still computes: a risky column (other than one a NULL-scale call defines, whose
/// own definition passed this check) or a subquery.
fn evaluates_risk(x: &Expr, risky: &HashSet<Id>, null_scale: &HashSet<Id>) -> bool {
    let reads = |id: &Id| risky.contains(id) && !null_scale.contains(id);
    match &x.kind {
        Kind::Call(b, _) if is_null_scale(b) => false,
        Kind::Call(b, a) => b.fallible || a.iter().any(|y| evaluates_risk(y, risky, null_scale)),
        Kind::Ref(id) => reads(id),
        Kind::With(_, value, body) => {
            evaluates_risk(value, risky, null_scale) || evaluates_risk(body, risky, null_scale)
        }
        Kind::Guard(id, _, y) => reads(id) || evaluates_risk(y, risky, null_scale),
        Kind::OuterRef { .. } | Kind::Lit(_) => false,
        Kind::ScalarSubquery { .. } | Kind::Exists { .. } | Kind::InSubquery { .. } => true,
    }
}

/// A NULL-scale `round` / `bround` never evaluates its argument, but Spark still computes a
/// column the argument reads when it comes from a child stage, a CTE, an aggregate, a window
/// or a fallible projection (`CollapseProject` keeps a multi-use or non-adjacent one), and it
/// runs every subquery in the plan. Folding the call to NULL would drop a computation that can
/// fail, so it fails closed. `id` (the expression's own binding) joins `risky` when `x` can
/// fail or reads a risky column, and `null_scale` when `x` reads a NULL-scale call.
///
/// Spark also keeps the call itself (`RoundBase` is neither null-intolerant nor foldable over a
/// column), so no parent sees a NULL literal: `(1 DIV id) + round(id, NULL)` still evaluates
/// `1 DIV id`. `simplify` folds the call to NULL, and any wrapper (`+`, `coalesce`, `IF`, `CASE`)
/// may then fold over it and drop the rest of the expression. So an expression that reads a
/// NULL-scale call and evaluates anything else that can fail, or reads a risky column, fails
/// closed as a whole, whatever sits between the two.
fn check_null_scale(
    x: &Expr,
    risky: &mut HashSet<Id>,
    null_scale: &mut HashSet<Id>,
    id: Option<Id>,
) -> Result<()> {
    if reads_null_scale(x, null_scale) && evaluates_risk(x, risky, null_scale) {
        return Err(unsupported("round-scale", "NULL scale beside a value that can fail"));
    }
    let mut ids = HashSet::new();
    x.refs(&mut ids);
    if x.fallible() || ids.iter().any(|i| risky.contains(i)) {
        risky.extend(id);
    }
    if reads_null_scale(x, null_scale) {
        null_scale.extend(id);
    }
    // Expression-local `With` bindings that are risky.
    let mut local = HashSet::new();
    let mut stack = vec![x];
    while let Some(e) = stack.pop() {
        match &e.kind {
            Kind::Call(b, a) => {
                if is_null_scale(b) {
                    let mut ids = HashSet::new();
                    a.iter().for_each(|x| x.refs(&mut ids));
                    if ids.iter().any(|i| risky.contains(i) || local.contains(i)) || a.iter().any(has_subquery) {
                        return Err(unsupported("round-scale", "NULL scale over a value Spark still computes"));
                    }
                    // ConstantFolding evaluates the constant parts of a call it cannot fold whole
                    // (`round(id + (1 DIV 0), NULL)` fails); `RoundBase.eval` skips them otherwise.
                    if !super::simplify::folds_whole(e) {
                        let mut parts = Vec::new();
                        a.iter().for_each(|x| super::simplify::constant_parts(x, &mut parts));
                        for p in parts.into_iter().filter(|p| p.fallible()) {
                            // What `simplify` proves cannot fail folds (`1 + 1`, `(1 DIV 0) + NULL`).
                            let folded =
                                simplify(p.clone(), false, &HashMap::new(), &mut Columns::new(), &mut Budget::default())?;
                            if folded.fallible() {
                                return Err(unsupported("round-scale", "NULL scale over a constant part that can fail"));
                            }
                        }
                    }
                }
                stack.extend(a);
            }
            Kind::With(w, value, body) => {
                let mut ids = HashSet::new();
                value.refs(&mut ids);
                if value.fallible() || ids.iter().any(|i| risky.contains(i) || local.contains(i)) {
                    local.insert(*w);
                }
                stack.extend([&**value, &**body]);
            }
            Kind::Guard(_, _, x) => stack.push(x),
            Kind::InSubquery { expr, .. } => stack.push(expr),
            _ => {}
        }
    }
    Ok(())
}

fn has_subquery(e: &Expr) -> bool {
    match &e.kind {
        Kind::Call(_, a) => a.iter().any(has_subquery),
        Kind::With(_, value, body) => has_subquery(value) || has_subquery(body),
        Kind::Guard(_, _, x) => has_subquery(x),
        Kind::InSubquery { .. } | Kind::ScalarSubquery { .. } | Kind::Exists { .. } => true,
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => false,
    }
}

fn clamp(source: &mut Input, ops: &[Op]) {
    let Input::Leaf(Leaf::Range { start, end, step, .. }) = source else {
        return;
    };
    for op in ops {
        match op {
            Op::Let(Binding::Project(_)) => continue,
            Op::Limit { count: Some(n), offset, .. } => {
                let take = n.saturating_add(*offset);
                if take < range_rows(*start, *end, *step) {
                    *end = (*start as i128 + take as i128 * *step as i128) as i64;
                }
            }
            _ => {}
        }
        break;
    }
}

fn common_factor(op: F, args: &[Expr]) -> bool {
    let [left, right] = factors(op, args);
    left.iter().any(|x| !x.produces_draw() && right.iter().any(|y| same_pred(x, y)))
}

fn check_value(e: &Expr, cols: &Columns) -> Result<()> {
    let Kind::Call(b, a) = &e.kind else { return Ok(()) };
    let op = b.def.id;
    if matches!(op, F::And | F::Or)
        && infer(&a[0], cols).risk
        && a[1].foldable()
        && !a[1].atom()
        && !a[1].fallible()
    {
        return Err(unsupported("constant-fold", "unproved constant boolean guard"));
    }
    if matches!(op, F::And | F::Or) && infer(e, cols).risk && common_factor(op, a) {
        return Err(unsupported("boolean-factor", "common guard can suppress a partial term"));
    }
    Ok(())
}

fn reference(id: Id, x: &Expr) -> Expr {
    Expr { kind: Kind::Ref(id), ty: x.ty.clone(), nullable: x.nullable }
}

type Path = Vec<(Id, Test)>;

// A pending deterministic definition is forced at the first consumer, not
// the syntactic Project. Its recorded guard must dominate all later uses.
struct Placement<'a> {
    budget: &'a mut Budget,
    ctx: &'a Ctx,
    ctes: &'a HashMap<CteId, Box<VerifiedOutput>>,
    ops: Vec<Op>,
    cols: Columns,
    pending: HashMap<Id, Expr>,
    producers: HashMap<Id, Expr>,
    risky_producers: HashSet<Id>,
    guards: HashMap<Id, Path>,
    prefixes: HashMap<Path, Id>,
    random_rows: bool,
    peer_rows: bool,
    prefix_risk: bool,
    // The set input can fail on rows this stage also evaluates.
    fallible_input: bool,
    fallible: bool,
    own_fallible: bool,
    fallible_ctes: HashSet<CteId>,
    filter_barrier: Option<Id>,
    project: bool,
    seed_scope: HashSet<i64>,
    seeds: HashSet<i64>,
}

impl Placement<'_> {
    fn put(&mut self, id: Id, x: Expr) -> Result<Expr> {
        let atom = reference(id, &x);
        if fails(&x, &self.cols) {
            // Spark pipelines each set row through this stage, while the
            // engine can finish a branch first. Either failure can win.
            if self.fallible_input {
                return Err(unsupported("multi", "fallible expression above fallible UNION ALL"));
            }
            self.fallible = true;
            self.own_fallible = true;
        }
        let f = facts::placed(&x, &self.cols);
        self.cols.insert(id, f);
        self.ops.push(Op::slot(id, x));
        Ok(atom)
    }

    fn atom(&mut self, x: Expr) -> Result<Expr> {
        let x = self.lower(x, &[])?;
        if x.atom() { Ok(x) } else { self.slot(x) }
    }

    // Keys and aggregate predicates require a slot even for constants.
    fn column(&mut self, x: Expr) -> Result<Expr> {
        let x = self.lower(x, &[])?;
        if x.id().is_some() { Ok(x) } else { self.slot(x) }
    }

    fn update(&mut self, c: &mut AggCall) -> Result<()> {
        if c.func == AggFunc::Count
            && let Some(pred) = &c.filter
            && infer(pred, &self.cols).risk
            && let Some(arg) = &c.arg
            && may_fold_to_null(arg, &self.cols, &self.pending)
        {
            return Err(unsupported(
                "constant-fold",
                "unproved constant COUNT argument under fallible FILTER",
            ));
        }
        c.filter = c.filter.take().map(|p| self.column(p)).transpose()?;
        if let Some(x) = c.arg.take() {
            c.arg = Some(
                if let Some(id) = c.filter.as_ref().and_then(Expr::id)
                    && (x.fallible() || infer(&x, &self.cols).risk)
                {
                    let path = [(id, Test::True)];
                    let x = self.lower(x, &path)?;
                    let guarded = self.guarded(x, &path)?;
                    self.slot(guarded)?
                } else {
                    self.atom(x)?
                },
            );
        }
        Ok(())
    }

    fn slot(&mut self, x: Expr) -> Result<Expr> {
        let id = self.budget.id()?;
        self.put(id, x)
    }

    // Intern common guard prefixes. A CASE with n WHENs needs O(n) SQL,
    // including the "all earlier conditions missed" tests.
    fn guarded(&mut self, mut x: Expr, path: &[(Id, Test)]) -> Result<Expr> {
        if path.is_empty() {
            return Ok(x);
        }
        let (&(id, test), prefix) = path.split_last().unwrap();
        let guard = |id, test, x: Expr| Expr {
            ty: x.ty.clone(),
            nullable: x.nullable,
            kind: Kind::Guard(id, test, Box::new(x)),
        };
        x = guard(id, test, x);
        if !prefix.is_empty() {
            let prev = if let Some(i) = self.prefixes.get(prefix) {
                *i
            } else {
                let truth = self.guarded(Expr::lit(L::Boolean(true))?, prefix)?;
                let id = self.slot(truth)?.id().unwrap();
                self.prefixes.insert(prefix.to_vec(), id);
                id
            };
            x = guard(prev, Test::True, x);
        }
        Ok(x)
    }

    fn force(&mut self, id: Id, path: &[(Id, Test)]) -> Result<()> {
        if let Some(x) = self.pending.remove(&id) {
            let fact = infer(&x, &self.cols);
            let demand = if fact.risk || x.produces_draw() { path } else { &[] };
            let x = self.lower(x, demand)?;
            let x = self.guarded(x, demand)?;
            self.put(id, x)?;
            if !demand.is_empty() {
                self.guards.insert(id, demand.to_vec());
            }
        } else if self.guards.get(&id).is_some_and(|p| !path.starts_with(p)) {
            return Err(unsupported("shared-guard", "first use does not dominate all references"));
        }
        Ok(())
    }

    fn check_fallible_demand(&mut self, x: &Expr, path: &[(Id, Test)]) -> Result<()> {
        if x.fallible() && infer(x, &self.cols).risk {
            if self.random_rows
                || infer(x, &self.cols).volatile
                || path.iter().any(|(id, _)| self.cols.get(id).is_some_and(|c| c.volatile))
            {
                return Err(unsupported(
                    "random-guard",
                    "fallible input or demand depends on a volatile draw",
                ));
            }
            if self.peer_rows {
                return Err(unsupported("peer-limit", "failure depends on peer selection"));
            }
            self.prefix_risk = true;
        }
        Ok(())
    }

    fn lower(&mut self, e: Expr, path: &[(Id, Test)]) -> Result<Expr> {
        check_value(&e, &self.cols)?;
        let (b, mut args) = match e.kind {
            Kind::Ref(id) => {
                self.force(id, path)?;
                return Ok(e);
            }
            Kind::OuterRef { .. } | Kind::Lit(_) => return Ok(e),
            Kind::ScalarSubquery { mut subquery, outer_refs, body_fallible } => {
                for id in &outer_refs {
                    self.force(*id, path)?;
                }
                let sub_strict = contains_join(&subquery);
                let sub_out = place_stage_with(
                    &mut subquery,
                    self.budget,
                    self.ctx,
                    1,
                    sub_strict,
                    self.ctes,
                )?;
                let body_fallible = body_fallible || sub_out.own_fallible;
                if sub_out.fallible {
                    self.fallible = true;
                }
                if sub_out.own_fallible {
                    self.own_fallible = true;
                }
                self.fallible_ctes.extend(sub_out.fallible_ctes.iter().copied());
                let out = Expr {
                    kind: Kind::ScalarSubquery { subquery, outer_refs, body_fallible },
                    ..e
                };
                self.check_fallible_demand(&out, path)?;
                return Ok(out);
            }
            Kind::Exists { mut subquery, negated, outer_refs, body_fallible } => {
                for id in &outer_refs {
                    self.force(*id, path)?;
                }
                let sub_strict = contains_join(&subquery);
                let sub_out = place_stage_with(
                    &mut subquery,
                    self.budget,
                    self.ctx,
                    1,
                    sub_strict,
                    self.ctes,
                )?;
                let body_fallible = body_fallible || sub_out.own_fallible;
                if sub_out.fallible {
                    self.fallible = true;
                }
                if sub_out.own_fallible {
                    self.own_fallible = true;
                }
                self.fallible_ctes.extend(sub_out.fallible_ctes.iter().copied());
                let out = Expr {
                    kind: Kind::Exists { subquery, negated, outer_refs, body_fallible },
                    ..e
                };
                self.check_fallible_demand(&out, path)?;
                return Ok(out);
            }
            Kind::InSubquery { expr, mut subquery, negated, outer_refs, body_fallible } => {
                for id in &outer_refs {
                    self.force(*id, path)?;
                }
                let expr = self.lower(*expr, path)?;
                let sub_strict = contains_join(&subquery);
                let sub_out = place_stage_with(
                    &mut subquery,
                    self.budget,
                    self.ctx,
                    1,
                    sub_strict,
                    self.ctes,
                )?;
                let body_fallible = body_fallible || sub_out.own_fallible;
                if sub_out.fallible {
                    self.fallible = true;
                }
                if sub_out.own_fallible {
                    self.own_fallible = true;
                }
                self.fallible_ctes.extend(sub_out.fallible_ctes.iter().copied());
                let out = Expr {
                    kind: Kind::InSubquery {
                        expr: Box::new(expr),
                        subquery,
                        negated,
                        outer_refs,
                        body_fallible,
                    },
                    ..e
                };
                self.check_fallible_demand(&out, path)?;
                return Ok(out);
            }
            Kind::With(id, x, body) => {
                self.cols.insert(id, infer(&x, &self.cols));
                self.pending.insert(id, *x);
                return self.lower(*body, path);
            }
            Kind::Call(b, args) => (b, args),
            Kind::Guard(..) => return Err(Status::internal("preexisting guard")),
        };
        // Spark's CollapseProject, InlineCTE and predicate pushdown move a fallible producer
        // projection into a consumer `TryEval`, which then catches the producer's error (real
        // Aggregate/Window boundaries clear `risky_producers`).
        if b.try_eval {
            check_try_eval_args(&args, |id| {
                self.risky_producers.contains(&id)
                    || (self.pending.contains_key(&id) && self.cols.get(&id).is_some_and(|f| f.risk))
            })?;
        }
        if let Some(seed) = b.params.seed {
            if !self.project {
                return Err(unsupported("seed-position", "seeded draw outside projection"));
            }
            if !path.is_empty() {
                return Err(unsupported("seed-guard", "conditional seeded draw"));
            }
            if self.seed_scope.contains(&seed) {
                return Err(unsupported("seed-scope", "seed reused across projects"));
            }
            self.seeds.insert(seed);
        }
        let controls: HashSet<_> =
            b.contract.args.iter().flat_map(|s| s.when.iter().map(|(i, _)| *i)).collect();
        for slot in &b.contract.args {
            let i = slot.arg;
            let mut need = path.to_vec();
            for &(j, test) in &slot.when {
                if let Some(id) = args[j].id() {
                    need.push((id, test));
                } else if !matches!(args[j].kind, Kind::Lit(_)) {
                    return Err(Status::internal("missing control slot"));
                }
            }
            let x = std::mem::replace(&mut args[i], Expr::null(T::Null));
            let pre_effect = x.fallible() || x.produces_draw();
            let mut x = self.lower(x, &need)?;
            let effect = pre_effect || x.fallible() || x.produces_draw();
            if !x.atom() && (effect || controls.contains(&i) || slot.uses > 1) {
                x = self.guarded(x, &need)?;
                x = self.slot(x)?;
            } else if controls.contains(&i) && x.id().is_none() {
                // A known non-null ANSI divisor imposes no guard. Preserve
                // literal arguments that specialize a template.
                if x.nullable
                    || !matches!(b.def.id, F::Div | F::Rem | F::Quotient | F::Pmod)
                    || !matches!(b.params.mode(&b.ctx), Mode::Ansi)
                {
                    x = self.slot(x)?;
                }
            }
            args[i] = x;
        }
        let x = b.rebind(args)?;
        if let Kind::Call(bound, _) = &x.kind
            && bound.fallible
            && infer(&x, &self.cols).risk
        {
            if self.random_rows
                || infer(&x, &self.cols).volatile
                || path.iter().any(|(id, _)| self.cols.get(id).is_some_and(|c| c.volatile))
            {
                return Err(unsupported(
                    "random-guard",
                    "fallible input or demand depends on a volatile draw",
                ));
            }
            if self.peer_rows {
                return Err(unsupported("peer-limit", "failure depends on peer selection"));
            }
            self.prefix_risk = true;
        }
        Ok(x)
    }

    fn conjuncts(&mut self, x: Expr, terms: &mut Vec<Expr>) -> Result<()> {
        // Once split, an AND no longer exposes shared disjuncts to lower().
        if x.call(F::And).is_some() {
            check_value(&x, &self.cols)?;
        }
        match x.kind {
            Kind::With(id, value, body) => {
                // Bound ids are globally fresh. A shared key stays lazy and
                // every comparison in the body retains filter demand.
                self.cols.insert(id, infer(&value, &self.cols));
                self.pending.insert(id, *value);
                self.conjuncts(*body, terms)?;
            }
            Kind::Call(ref b, args) if b.def.id == F::And => {
                for arg in args {
                    self.conjuncts(arg, terms)?;
                }
            }
            _ => terms.push(x),
        }
        Ok(())
    }

    fn filter(&mut self, x: Expr, ctx: &Ctx) -> Result<()> {
        let mut terms = vec![];
        self.conjuncts(x, &mut terms)?;
        if terms.iter().skip(1).any(|term| term.foldable() && !term.atom())
            && terms.iter().any(|term| !term.foldable() && infer(term, &self.cols).risk)
        {
            return Err(unsupported("constant-fold", "unproved constant filter guard"));
        }
        // S9: only infer through null-intolerant paths. An early check
        // cannot force a nullable, partial producer past an earlier guard.
        let mut attrs = vec![];
        for x in &terms {
            // Only the top-level test asserts non-nullness. Nested tests
            // under NOT (for example) can accept a NULL argument.
            if let Some(args) = x.call(F::IsNotNull)
                && !args[0].atom()
            {
                nullable_inputs(&args[0], &mut attrs);
            } else {
                nullable_inputs(x, &mut attrs);
            }
        }
        let mut seen = HashSet::new();
        let mut checks = vec![];
        for a in attrs {
            let id = a.id().unwrap();
            let f = infer(a, &self.cols);
            if f.nonnull || !seen.insert(id) {
                continue;
            }
            // With keys are private expressions, never input attributes for S9.
            if self.pending.contains_key(&id) && !self.producers.contains_key(&id) {
                continue;
            }
            if f.risk && self.pending.contains_key(&id) {
                // Leave nullable fallible producers guarded by their preceding conjuncts.
                continue;
            }
            checks.push(F::IsNotNull.bind(vec![a.clone()], ctx)?);
        }
        let mut path = vec![];
        let mut filter_risk = false;
        for term in checks.into_iter().chain(terms.iter().cloned()) {
            let term_risk = infer(&term, &self.cols).risk;
            let x = self.lower(term, &path)?;
            let x = self.guarded(x, &path)?;
            let atom = self.slot(x)?;
            let id = atom.id().unwrap();
            path.push((id, Test::True));
            self.random_rows |= self.cols[&id].volatile;
            filter_risk |= term_risk;
        }
        // Each later conjunct is NULL if any predecessor did not pass.
        // If an earlier filter had risk, keep this filter dependent on its
        // slot so GooseDB's predicate pushdown cannot hoist a total outer
        // filter ahead of an inner fallible filter.
        let id = path.last().unwrap().0;
        let pred = Expr { kind: Kind::Ref(id), ty: T::Boolean, nullable: true };
        let pred = if let Some(prev) = self.filter_barrier {
            Expr { kind: Kind::Guard(prev, Test::True, Box::new(pred)), ty: T::Boolean, nullable: true }
        } else {
            pred
        };
        self.ops.push(Op::Filter(pred));
        if filter_risk {
            self.filter_barrier = Some(id);
        }
        self.guards.retain(|_, p| !path.starts_with(p));
        // The guarded slots above still run on the original row domain.
        for term in &terms {
            facts::refine(term, &mut self.cols);
        }
        // Pending sort-key and projection definitions may predate the
        // filter. Refresh in definition order using the surviving domains.
        let mut ids = self.pending.keys().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        for id in ids {
            let fact = infer(&self.pending[&id], &self.cols);
            self.cols.insert(id, fact);
        }
        Ok(())
    }
}

fn nullable_inputs<'a>(x: &'a Expr, attrs: &mut Vec<&'a Expr>) {
    match &x.kind {
        Kind::Ref(_) if x.nullable => attrs.push(x),
        Kind::Call(b, a) if b.null_intolerant => {
            for arg in a {
                nullable_inputs(arg, attrs);
            }
        }
        _ => {}
    }
}

// Collect every ID demanded after a Sort/Limit boundary (final outputs or any
// downstream Project/Filter/Aggregate/Sort), leaving conditional intermediates
// that are only consumed before Sort to their guarding expressions.
fn live_after_sort(tail: &[Op], output: &[Attr]) -> HashSet<Id> {
    let mut live: HashSet<_> = output.iter().map(|a| a.id).collect();
    for op in tail {
        for x in op.exprs() {
            x.refs(&mut live);
        }
        if let Op::Sort(keys) = op {
            live.extend(keys.iter().map(|k| k.id));
        }
    }
    live
}

fn may_fold_to_null(e: &Expr, cols: &Columns, pending: &HashMap<Id, Expr>) -> bool {
    match &e.kind {
        Kind::Lit(L::Null(_)) => true,
        Kind::Lit(_) => false,
        Kind::Ref(id) => {
            if let Some(def) = pending.get(id) {
                may_fold_to_null(def, cols, pending)
            } else {
                cols.get(id).is_some_and(|f| f.constant && !f.nonnull)
            }
        }
        Kind::ScalarSubquery { .. } => true,
        Kind::Call(b, args) => {
            if b.foldable && e.nullable {
                return true;
            }
            match b.def.id {
                F::If => {
                    args.len() == 3
                        && may_fold_to_null(&args[1], cols, pending)
                        && may_fold_to_null(&args[2], cols, pending)
                }
                F::CaseWhen => {
                    // Bound CaseWhen args are [cond0, val0, ..., else_val] (odd length >= 3).
                    let mut all_arms = true;
                    let mut i = 1;
                    while i < args.len() {
                        if !may_fold_to_null(&args[i], cols, pending) {
                            all_arms = false;
                            break;
                        }
                        i += 2;
                    }
                    all_arms
                        && args
                            .last()
                            .is_some_and(|else_arm| may_fold_to_null(else_arm, cols, pending))
                }
                _ => b.null_intolerant && args.iter().any(|a| may_fold_to_null(a, cols, pending)),
            }
        }
        _ => false,
    }
}

fn check_updates(
    keys: &Items,
    calls: &[(Id, AggCall)],
    stage: &AggregateStage,
    cols: &Columns,
) -> Result<()> {
    let mut partial_count = false;
    let mut has_partial = keys.iter().any(|(_, x)| infer(x, cols).partial);
    for (_, c) in calls {
        if let Some(pred) = &c.filter {
            has_partial |= infer(pred, cols).partial;
        }
        if let Some(arg) = &c.arg {
            let input = infer(arg, cols);
            // Spark NullPropagation (`expressions.scala:918-920`) and Count.scala:90-100
            // elide non-nullable non-DISTINCT COUNT(x) arguments (`isDistinct = false`,
            // `nullableChildren.isEmpty => count + 1L`). Nullable or DISTINCT inputs are
            // evaluated normally by both Spark and GooseDB.
            partial_count |= c.func == AggFunc::Count && !c.distinct && !arg.nullable && input.partial;
            has_partial |= input.partial;
        }
    }
    if stage.tuple_keys != 0 && has_partial {
        return Err(unsupported("distinct-call", "fallible tuple grouping or aggregate input"));
    }
    if partial_count {
        return Err(unsupported("aggregate-call", "fallible COUNT input"));
    }
    Ok(())
}

#[inline(never)]
fn schedule_with(
    plan: &mut Stage,
    budget: &mut Budget,
    ctx: &Ctx,
    input: Boundary,
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
) -> Result<Box<VerifiedOutput>> {
    let source = &mut plan.input;
    let mut set_order = match source {
        Input::Set { order, .. } => *order,
        _ => None,
    };
    clamp(source, &plan.ops);
    let has_windows = plan.ops.iter().any(|op| matches!(op, Op::Window { .. }));
    let mut ops = std::mem::take(&mut plan.ops).into_iter();
    if let Input::Leaf(Leaf::Values { rows, .. }) = source {
        // VALUES precedes every slot. Discharge foldable With keys here,
        // preserving the schema already derived from the original cells.
        let aliases = HashMap::new();
        let mut empty_cols = Columns::new();
        let mut refs = HashSet::new();
        for cell in rows.iter_mut().flatten().filter(|x| !x.atom()) {
            let value = std::mem::replace(cell, Expr::null(T::Null));
            *cell = simplify_value(value, &aliases, &mut empty_cols, budget, !plan.aggregates.is_empty() || has_windows)?;
            cell.refs(&mut refs);
            if !refs.is_empty() {
                return Err(unsupported("local", "unfolded shared input in VALUES"));
            }
        }
    }
    let mut cols = Columns::new();
    let facts::SourceProperties { mut rows, has_ordinal } =
        source_facts(source, &mut cols, &input.columns, !plan.aggregates.is_empty() || has_windows, ctes)?;
    let mut group_keys = HashSet::new();
    let mut p = Placement {
        budget,
        ctx,
        ctes,
        ops: vec![],
        cols,
        pending: HashMap::new(),
        producers: HashMap::new(),
        risky_producers: input.risky,
        guards: HashMap::new(),
        prefixes: HashMap::new(),
        random_rows: false,
        peer_rows: input.peer_rows,
        prefix_risk: input.fallible,
        fallible_input: input.fallible_set,
        fallible: input.fallible,
        own_fallible: input.own_fallible,
        fallible_ctes: input.fallible_ctes,
        filter_barrier: None,
        project: false,
        seed_scope: HashSet::new(),
        seeds: HashSet::new(),
    };
    let mut order = set_order.map(|o| o.keys().to_vec()).unwrap_or_default();
    let mut ordinal = has_ordinal.then_some(Ordinal);
    let mut unique = has_ordinal || set_order.is_some();
    let mut random_order = false;
    let mut agg_fallible_ids = HashSet::new();
    let mut stages = plan.aggregates.iter();
    // See `after_global_aggregate`: one row needs no ordinal and cannot grow unbounded.
    let mut one_row = false;
    while let Some(op) = ops.next() {
        if ordinal.is_none() && !one_row && op.exprs().iter().any(|x| seeded(x)) {
            return Err(unsupported("seed-source", "source has no row ordinal"));
        }
        let lone = one_row;
        one_row = match &op {
            Op::Aggregate { keys, .. } => keys.is_empty(),
            Op::Let(_) | Op::Filter(_) => one_row,
            _ => false,
        };
        match op {
            Op::Aggregate { mut keys, mut calls } => {
                let stage = stages.next().ok_or_else(|| Status::internal("missing aggregate stage"))?;
                check_updates(&keys, &calls, stage, &p.cols)?;
                for (_, x) in &mut keys {
                    *x = p.column(std::mem::replace(x, Expr::null(T::Null)))?;
                }
                for (id, call) in &mut calls {
                    p.update(call)?;
                    if facts::agg_call_can_overflow(call, rows, &p.cols) {
                        p.fallible = true;
                        p.own_fallible = true;
                        agg_fallible_ids.insert(*id);
                    }
                }
                let next = facts::aggregate(&keys, &calls, rows, &mut p.cols, &mut p.random_rows);
                rows = next.rows;
                ordinal = next.has_ordinal.then_some(Ordinal);
                set_order = None;
                unique = keys.is_empty();
                group_keys = keys.iter().map(|(id, _)| *id).collect();
                p.pending.clear();
                p.producers.clear();
                p.risky_producers.clear();
                p.guards.clear();
                p.prefixes.clear();
                p.filter_barrier = None;
                p.prefix_risk = false;
                random_order = false;
                order.clear();
                p.ops.push(Op::Aggregate { keys, calls });
            }
            Op::Window { mut partition, order: mut win_order, mut calls } => {
                for key in &mut partition {
                    let x = std::mem::replace(key, Expr::null(T::Null));
                    *key = p.atom(x)?;
                }
                for key in &mut win_order {
                    let x = std::mem::replace(&mut key.expr, Expr::null(T::Null));
                    key.expr = p.atom(x)?;
                }
                for (_, call) in &mut calls {
                    call.filter = call.filter.take().map(|f| p.column(f)).transpose()?;
                    // Spark `Analyzer.scala:3633-3639`: window aggregate arguments and FILTER
                    // predicates are extracted independently before the window operator.
                    // Never guard fallible arguments with FILTER (which would mask ANSI errors).
                    for arg in &mut call.args {
                        let x = std::mem::replace(arg, Expr::null(T::Null));
                        *arg = p.atom(x)?;
                    }
                    if matches!(call.func, WindowFunc::Sum | WindowFunc::Avg)
                        && !facts::window_agg_safe(call, &win_order, rows, &p.cols)
                    {
                        return Err(unsupported(
                            "window-call",
                            "unproved window aggregate exactness or overflow",
                        ));
                    }
                    if let Some(WindowFrame::Range { start, end }) = &call.frame
                        && (matches!(start, RangeBound::Preceding(_) | RangeBound::Following(_))
                            || matches!(end, RangeBound::Preceding(_) | RangeBound::Following(_)))
                        && !(win_order.len() == 1
                            && facts::window_range_offset_safe(
                                &win_order[0].expr,
                                win_order[0].desc,
                                start,
                                end,
                                &p.cols,
                            ))
                    {
                        return Err(unsupported(
                            "window-call",
                            "unproved RANGE offset overflow",
                        ));
                    }
                }
                for (id, call) in &calls {
                    p.cols.insert(*id, facts::window_column(call.nullable));
                }
                ordinal = None;
                set_order = None;
                unique = false;
                random_order = false;
                p.filter_barrier = None;
                order.clear();
                p.ops.push(Op::Window { partition, order: win_order, calls });
            }
            Op::Let(Binding::Project(items)) => {
                if ordinal.is_none() && !lone && items.iter().any(|(_, x)| x.produces_draw()) {
                    return Err(unsupported("draw-scan", "volatile projection on a file scan"));
                }
                let mut pinned = false;
                p.project = true;
                for (id, x) in items {
                    let fact = infer(&x, &p.cols);
                    p.cols.insert(id, fact);
                    let produces_draw = x.produces_draw();
                    if !produces_draw {
                        p.producers.insert(id, x.clone());
                    }
                    // Facts of boundary inputs carry no risk, so propagate
                    // inherited risky columns through renames explicitly.
                    if fact.risk || {
                        let mut refs = HashSet::new();
                        x.refs(&mut refs);
                        refs.iter().any(|r| p.risky_producers.contains(r))
                    } {
                        p.risky_producers.insert(id);
                    }
                    p.pending.insert(id, x);
                    if produces_draw {
                        pinned = true;
                        p.force(id, &[])?;
                    }
                }
                p.project = false;
                if pinned {
                    p.seed_scope.extend(p.seeds.drain());
                    p.filter_barrier = None;
                    let Some(Op::Let(Binding::Slot { materialize, .. })) = p.ops.last_mut() else {
                        return Err(Status::internal("missing volatile projection slot"));
                    };
                    *materialize = true;
                }
            }
            Op::Let(Binding::Slot { id, expr: x, materialize: false }) => {
                let fact = infer(&x, &p.cols);
                p.cols.insert(id, fact);
                p.pending.insert(id, x);
            }
            Op::Filter(x) => {
                p.filter(x, ctx)?;
                rows.static_min_rows = 0;
            }
            Op::Sort(keys) => {
                // D1-B. A secondary key is demanded only on ties. S3 has
                // already discarded suffixes behind a proven unique prefix.
                unique = false;
                random_order = false;
                for (i, k) in keys.iter().enumerate() {
                    let f = *p.cols.get(&k.id).ok_or_else(|| Status::internal("unknown sort key"))?;
                    if f.risk && (i > 0 || rows.static_min_rows < 2) {
                        return Err(unsupported("sort-key-lazy", "unproved comparator demand"));
                    }
                    p.force(k.id, &[])?;
                    unique |= f.unique;
                    random_order |= f.volatile;
                }
                unique |= covers_group(&keys, &group_keys, &p.cols);
                if !group_keys.is_empty()
                    && unique
                    && matches!(ops.as_slice().first(), Some(Op::Limit { .. }))
                {
                    // HashAggregate materializes every result expression live across the
                    // Sort/Limit boundary before Top-K. Intermediates referenced only by
                    // IF/CASE before Sort stay lazy so their guards survive; outer
                    // projections defined after Sort are not in pending and stay lazy.
                    let live = live_after_sort(ops.as_slice(), &plan.output);
                    let mut ids: Vec<_> = p
                        .pending
                        .keys()
                        .copied()
                        .filter(|id| live.contains(id) && p.cols.get(id).is_some_and(|f| f.risk))
                        .collect();
                    ids.sort_unstable();
                    for id in ids {
                        p.force(id, &[])?;
                    }
                }
                p.prefix_risk = false;
                p.filter_barrier = None;
                p.ops.push(Op::Sort(keys.clone()));
                order = keys;
                // Like a source ordinal, set order only breaks ties. It never
                // proves the sort unique, so a later slice still selects peers.
                if !unique && let Some(set) = set_order {
                    order.extend(set.keys());
                }
            }
            Op::Limit { count, offset, .. } => {
                // D2-A. Only a counted stop strictly before the maximum
                // can expose a failure after the last requested row.
                let binding = rows.binding(count, offset);
                if binding && p.prefix_risk {
                    return Err(unsupported("limit-prefix", "unproved stopping row for a partial input"));
                }
                if binding || offset > 0 {
                    p.peer_rows |= !unique;
                    p.random_rows |= random_order;
                }
                let mut keys = order.clone();
                if let Some(ord) = ordinal
                    && (!unique || keys.is_empty())
                {
                    keys.push(SortKey { id: ord.id(), desc: false, first: true });
                }
                p.filter_barrier = None;
                p.ops.push(Op::Limit { count, offset, order: keys });
                rows.slice(count, offset);
            }
            _ => return Err(Status::internal("unexpected operator during placement")),
        }
    }
    // A direct output demands the whole column even if a conditional
    // consumer appears earlier in the select list.
    let mut used = HashSet::new();
    for x in p.pending.values() {
        x.refs(&mut used);
    }
    for a in plan.output.iter().filter(|a| used.contains(&a.id)).chain(&plan.output) {
        p.force(a.id, &[])?;
    }
    if let Input::Leaf(Leaf::Scan(scan)) = source {
        // Placement has eliminated unused definitions. Count only actual
        // consumers, including private sort keys and guarded predicates.
        let mut live: HashSet<_> = plan.output.iter().map(|a| a.id).collect();
        for op in &p.ops {
            if let Op::Sort(keys) = op {
                live.extend(keys.iter().map(|k| k.id));
            }
            for x in op.exprs() {
                x.refs(&mut live);
            }
        }
        scan.columns.retain(|c| live.contains(&c.id));
    }
    // A global aggregate with no remaining calls still needs a row-producing finalizer.
    let mut stages = plan.aggregates.iter_mut();
    for op in &mut p.ops {
        let Op::Aggregate { keys, calls } = op else { continue };
        let stage = stages.next().ok_or_else(|| Status::internal("missing aggregate stage"))?;
        if keys.is_empty() && calls.is_empty() {
            let id = p.budget.id()?;
            calls.push((
                id,
                AggCall {
                    func: AggFunc::CountStar,
                    arg: None,
                    distinct: false,
                    filter: None,
                    ty: T::Long,
                    nullable: false,
                    ansi: false,
                },
            ));
            stage.private_count = Some(id);
        }
    }
    plan.ops = p.ops;
    plan.order = order;
    let ordered = ordinal.is_some() || set_order.is_some() || unique;
    let has_filter =
        input.has_filter || plan.ops.iter().any(|op| matches!(op, Op::Filter(_)));
    let (col_overflow_agg_key, col_lower_barrier) = check_and_export_post_agg_group_key_filters(
        plan,
        &input.col_lower_barrier,
        &input.col_overflow_agg_key,
        &agg_fallible_ids,
        true,
    )?;
    let (col_pushable, col_non_key_agg, col_fallible) = compute_stage_col_pushable(
        plan,
        &input.col_pushable,
        &input.col_non_key_agg,
        &input.col_fallible,
        &agg_fallible_ids,
    );
    let col_risky = plan.output.iter().map(|a| p.risky_producers.contains(&a.id)).collect();
    export(
        plan,
        &p.cols,
        col_pushable,
        col_non_key_agg,
        col_fallible,
        col_lower_barrier,
        col_overflow_agg_key,
        col_risky,
        rows,
        ordered,
        p.fallible,
        p.own_fallible,
        p.fallible_ctes,
        p.peer_rows,
        has_filter,
    )
}

fn covers_group(order: &[SortKey], keys: &HashSet<Id>, cols: &Columns) -> bool {
    !keys.is_empty()
        && keys.iter().all(|id| order.iter().any(|k| cols.get(&k.id).and_then(|f| f.group_key) == Some(*id)))
}

pub(super) fn seeded(x: &Expr) -> bool {
    x.any(|b| b.params.seed.is_some())
}

/// The rows reaching `ops.len()` are the single row of a global aggregate, which Spark
/// evaluates in partition 0: no later operator but projections and filters.
pub(crate) fn after_global_aggregate(ops: &[Op]) -> bool {
    ops.iter()
        .rposition(|op| !matches!(op, Op::Let(_) | Op::Filter(_)))
        .is_some_and(|k| matches!(&ops[k], Op::Aggregate { keys, .. } if keys.is_empty()))
}

// Owned, positional exports. Private slots, guards and ordinals never cross
// a stage boundary, even when an output aliases a private grouping key.
#[derive(Clone)]
struct VerifiedOutput {
    columns: Vec<(Attr, facts::Fact)>,
    col_deps: Option<Box<Vec<HashSet<Id>>>>,
    col_pushable: Vec<bool>,
    col_non_key_agg: Vec<bool>,
    col_fallible: Vec<bool>,
    col_lower_barrier: Vec<bool>,
    col_overflow_agg_key: Vec<Option<bool>>,
    rows: Rows,
    ordered: bool,
    fallible: bool,
    own_fallible: bool,
    fallible_ctes: HashSet<CteId>,
    peer_rows: bool,
    has_filter: bool,
    // Per output: produced by a fallible row-level projection above the last
    // aggregate (see `Boundary::risky`).
    col_risky: Vec<bool>,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn export(
    plan: &Stage,
    cols: &Columns,
    col_pushable: Vec<bool>,
    col_non_key_agg: Vec<bool>,
    col_fallible: Vec<bool>,
    col_lower_barrier: Vec<bool>,
    col_overflow_agg_key: Vec<Option<bool>>,
    col_risky: Vec<bool>,
    rows: Rows,
    ordered: bool,
    fallible: bool,
    own_fallible: bool,
    fallible_ctes: HashSet<CteId>,
    peer_rows: bool,
    has_filter: bool,
) -> Result<Box<VerifiedOutput>> {
    if col_risky.len() != plan.output.len() {
        return Err(Status::internal("missing output TRY risk"));
    }
    let columns = plan
        .output
        .iter()
        .map(|a| {
            let mut fact = *cols.get(&a.id).ok_or_else(|| Status::internal("missing output facts"))?;
            fact.group_key = None;
            Ok((a.clone(), fact))
        })
        .collect::<Result<_>>()?;
    Ok(Box::new(VerifiedOutput {
        columns,
        col_deps: None,
        col_pushable,
        col_non_key_agg,
        col_fallible,
        col_lower_barrier,
        col_overflow_agg_key,
        rows,
        ordered: ordered || rows.static_max_rows <= 1,
        fallible,
        own_fallible,
        fallible_ctes,
        peer_rows,
        has_filter,
        col_risky,
    }))
}

fn verify_placed_with(r: &Read) -> Result<()> {
    let strict = contains_join(&r.plan);
    let ctes = HashMap::new();
    let output = verify_stage_with(&r.plan, &r.imports, 1, &mut HashSet::new(), strict, &ctes)?;
    debug_assert_eq!(output.columns.len(), r.plan.output.len());
    debug_assert!(output.rows.static_min_rows <= output.rows.static_max_rows);
    Ok(())
}

fn verify_stage_with(
    plan: &Stage,
    imports: &[Import],
    depth: usize,
    allocated: &mut HashSet<Id>,
    strict: bool,
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
) -> Result<Box<VerifiedOutput>> {
    check_stage_depth(depth)?;
    if let Input::Join { filter: Some(f), .. } = &plan.input {
        check_expr_depth(f, 1)?;
    }
    if strict && has_draw(plan) {
        return Err(Status::internal("volatile expression in a join read"));
    }
    if depth > 1 {
        check_draws(plan)?;
    }
    let input = match &plan.input {
        Input::Leaf(Leaf::CteRef { id, columns }) => {
            cte_ref_boundary_and_deps(*id, columns, ctes, false).0
        }
        Input::Leaf(_) => Box::new(Boundary::default()),
        Input::Set { op: SetOp::UnionAll, left, right, columns, rows, order } => {
            let l = verify_stage_with(left, imports, depth + 1, allocated, strict, ctes)?;
            let r = verify_stage_with(right, imports, depth + 1, allocated, strict, ctes)?;
            if *rows != Some(l.rows.union(r.rows)) || order.is_some() != (l.ordered && r.ordered) {
                return Err(Status::internal("invalid set row bounds or order"));
            }
            boundary(columns, &l, &r, &plan.ops, &plan.output)?
        }
        Input::WithCtes { ctes: defs, body, columns, rows } => {
            let mut child_ctes = ctes.clone();
            for def in defs {
                let out = verify_stage_with(
                    &def.plan,
                    imports,
                    depth + 1,
                    allocated,
                    strict,
                    &child_ctes,
                )?;
                child_ctes.insert(def.id, out);
            }
            let body_out = verify_stage_with(
                body,
                imports,
                depth + 1,
                allocated,
                strict,
                &child_ctes,
            )?;
            if *rows != Some(body_out.rows) || columns.len() != body_out.columns.len() {
                return Err(Status::internal("invalid WithCtes row bounds or arity"));
            }
            with_ctes_boundary_and_deps(columns, defs, &body_out, false).0
        }
        Input::Join { kind, left, right, on, filter, columns, split, rows } => {
            let l = verify_stage_with(left, imports, depth + 1, allocated, strict, ctes)?;
            let r = verify_stage_with(right, imports, depth + 1, allocated, strict, ctes)?;
            let has_cond = !on.is_empty() || filter.is_some();
            if *rows != Some(l.rows.join(r.rows, *kind, has_cond)) {
                return Err(Status::internal("invalid join row bounds"));
            }
            // Join columns start a new domain: no id any child stage defined.
            if columns.iter().any(|a| allocated.contains(&a.id)) {
                return Err(Status::internal("join column reuses a child definition"));
            }
            let mut filter_effects = SubqueryEffects::default();
            if let Some(expr) = filter {
                verify_subqueries_in_expr(expr, imports, ctes, &mut filter_effects)?;
            }
            join_boundary(*kind, on, filter.as_ref(), &filter_effects, columns, *split, &l, &r)?
        }
    };
    verify_pipeline(plan, imports, *input, allocated, strict, ctes)
}

fn verify_subqueries_in_expr(
    e: &Expr,
    imports: &[Import],
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
    effects: &mut SubqueryEffects,
) -> Result<()> {
    match &e.kind {
        Kind::Call(_, args) => {
            for a in args {
                verify_subqueries_in_expr(a, imports, ctes, effects)?;
            }
        }
        Kind::With(_, v, b) => {
            verify_subqueries_in_expr(v, imports, ctes, effects)?;
            verify_subqueries_in_expr(b, imports, ctes, effects)?;
        }
        Kind::Guard(_, _, b) => verify_subqueries_in_expr(b, imports, ctes, effects)?,
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            let mut sub_alloc = HashSet::new();
            let sub_strict = contains_join(subquery);
            let sub_out = verify_stage_with(subquery, imports, 1, &mut sub_alloc, sub_strict, ctes)?;
            effects.fallible |= sub_out.fallible;
            effects.own_fallible |= sub_out.own_fallible;
            effects.fallible_ctes.extend(sub_out.fallible_ctes.iter().copied());
        }
        Kind::InSubquery { expr, subquery, .. } => {
            verify_subqueries_in_expr(expr, imports, ctes, effects)?;
            let mut sub_alloc = HashSet::new();
            let sub_strict = contains_join(subquery);
            let sub_out = verify_stage_with(subquery, imports, 1, &mut sub_alloc, sub_strict, ctes)?;
            effects.fallible |= sub_out.fallible;
            effects.own_fallible |= sub_out.own_fallible;
            effects.fallible_ctes.extend(sub_out.fallible_ctes.iter().copied());
        }
        Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => {}
    }
    Ok(())
}

#[inline(never)]
fn verify_pipeline(
    plan: &Stage,
    imports: &[Import],
    input: Boundary,
    allocated: &mut HashSet<Id>,
    strict: bool,
    ctes: &HashMap<CteId, Box<VerifiedOutput>>,
) -> Result<Box<VerifiedOutput>> {
    let mut stages = plan.aggregates.iter();
    let mut agg_fallible_ids = HashSet::new();
    let mut group_keys = HashSet::new();
    // Global definitions carry the physical types used by aggregate
    // proofs. Only ids in the current scope are legal references.
    let mut seen = HashMap::from([(0, &T::Long)]);
    let mut nullability = HashMap::<Id, bool>::new();
    let mut set_order = match &plan.input {
        Input::Set { order, .. } => *order,
        _ => None,
    };
    let mut effective_order = set_order.map(|o| o.keys().to_vec()).unwrap_or_default();
    let set_key = |set: Option<SetOrder>, id: Id| set.is_some_and(|s| id == s.branch || id == s.position);
    let mut unique = set_order.is_some();
    let mut fallible = input.fallible;
    let mut own_fallible = input.own_fallible;
    let mut peer_rows = input.peer_rows;
    let mut random_rows = false;
    let mut cols = Columns::new();
    let mut definitions: HashMap<Id, &Expr> = HashMap::new();
    let mut passed = HashSet::new();
    let mut already_evaluated = HashSet::new();
    // Column zero is the private source ordinal. Only slicing may read it.
    let mut ids = HashSet::new();
    let mut occurrences = HashSet::new();
    let mut calls = HashSet::new();
    // Independently reconstruct the paths from emitted CASE guards. A TRUE
    // prefix slot abbreviates the path of its guarded literal TRUE.
    #[derive(Default)]
    struct Guards {
        required: HashMap<Id, Path>,
        prefixes: HashMap<Id, Path>,
    }
    impl Guards {
        fn check(&self, id: Id, path: &[(Id, Test)]) -> Result<()> {
            if self.required.get(&id).is_some_and(|p| !path.starts_with(p)) {
                return Err(Status::internal("guard does not dominate use"));
            }
            Ok(())
        }

        // A use under a predicate is not sufficient: a producer may already
        // have run unconditionally. Check the actual CASE path of every
        // partial definition, including any extracted child of the argument,
        // except slots already unconditionally demanded by a prior filter/sort
        // or by an unconditional key/filter/measure in the same aggregate.
        fn check_update(
            &self,
            arg: &Expr,
            predicate: Id,
            definitions: &HashMap<Id, &Expr>,
            cols: &Columns,
            already_demanded: &HashSet<Id>,
        ) -> Result<()> {
            let mut refs = HashSet::new();
            let mut visited = HashSet::new();
            arg.refs(&mut refs);
            while let Some(id) = refs.iter().next().copied() {
                refs.remove(&id);
                if !visited.insert(id)
                    || already_demanded.contains(&id)
                    || !cols.get(&id).is_some_and(|f| f.partial)
                {
                    continue;
                }
                let path =
                    self.required.get(&id).ok_or_else(|| Status::internal("unguarded aggregate input"))?;
                if path.first() != Some(&(predicate, Test::True)) {
                    return Err(Status::internal("aggregate filter does not dominate input"));
                }
                refs.extend(path.iter().skip(1).map(|(id, _)| *id));
                definitions
                    .get(&id)
                    .ok_or_else(|| Status::internal("missing aggregate input"))?
                    .refs(&mut refs);
            }
            Ok(())
        }

        fn enter(&self, path: &mut Path, id: Id, test: Test) -> Result<()> {
            if test == Test::True
                && let Some(prefix) = self.prefixes.get(&id)
            {
                path.extend_from_slice(prefix);
            } else {
                self.check(id, path)?;
                path.push((id, test));
            }
            Ok(())
        }
    }
    let mut guards = Guards::default();
    fn verify(
        x: &Expr,
        ids: &HashSet<Id>,
        seen: &HashMap<Id, &T>,
        nullability: &HashMap<Id, bool>,
        occurrences: &mut HashSet<OccurrenceId>,
        calls: &mut HashSet<*const crate::scalar::Bound>,
        guards: &Guards,
        path: &mut Path,
    ) -> Result<()> {
        match &x.kind {
            Kind::Ref(id) if !ids.contains(id) => return Err(Status::internal("dangling reference")),
            Kind::Ref(id) if seen.get(id) != Some(&&x.ty) => {
                return Err(Status::internal("reference type mismatch"));
            }
            Kind::Ref(id) if *nullability.get(id).unwrap_or(&true) && !x.nullable => {
                return Err(Status::internal("reference nullability mismatch"));
            }
            Kind::Ref(id) => guards.check(*id, path)?,
            Kind::OuterRef { .. } => {}
            Kind::ScalarSubquery { outer_refs, .. } | Kind::Exists { outer_refs, .. } => {
                for id in outer_refs {
                    if !ids.contains(id) {
                        return Err(Status::internal("dangling subquery outer reference"));
                    }
                    guards.check(*id, path)?;
                }
            }
            Kind::InSubquery { expr, outer_refs, .. } => {
                for id in outer_refs {
                    if !ids.contains(id) {
                        return Err(Status::internal("dangling subquery outer reference"));
                    }
                    guards.check(*id, path)?;
                }
                verify(expr, ids, seen, nullability, occurrences, calls, guards, path)?;
            }
            Kind::Lit(l) => {
                let expected = types::literal(l)?;
                if expected.ty != x.ty || matches!(l, L::Null(_)) && !x.nullable {
                    return Err(Status::internal("literal type mismatch"));
                }
            }
            Kind::With(..) => return Err(Status::internal("unplaced shared input")),
            Kind::Guard(c, test, body) => {
                if !ids.contains(c) {
                    return Err(Status::internal("dangling guard"));
                }
                let valid = match test {
                    Test::Null | Test::NotNull => true,
                    Test::NonZero => seen.get(c).is_some_and(|ty| {
                        types::is_numeric(ty)
                            || matches!(ty, T::YearMonthInterval(..) | T::DayTimeInterval(..))
                    }),
                    Test::True | Test::NotTrue | Test::NotFalse => seen.get(c) == Some(&&T::Boolean),
                };
                if !valid || body.ty != x.ty {
                    return Err(Status::internal("guard type mismatch"));
                }
                guards.enter(path, *c, *test)?;
                verify(body, ids, seen, nullability, occurrences, calls, guards, path)?;
            }
            Kind::Call(b, a) => {
                b.verify(a, &x.ty, x.nullable)?;
                if b.occurrence_id.is_some_and(|o| !occurrences.insert(o))
                    || (b.fallible || x.produces_draw()) && !calls.insert(std::sync::Arc::as_ptr(b))
                {
                    return Err(Status::internal("duplicated effectful definition"));
                }
                for slot in &b.contract.args {
                    let arg = &a[slot.arg];
                    let mut need = path.clone();
                    for &(i, test) in &slot.when {
                        if let Some(id) = a[i].id() {
                            guards.enter(&mut need, id, test)?;
                        }
                    }
                    if arg.fallible() || arg.produces_draw() {
                        return Err(Status::internal("effectful operand needs a slot"));
                    }
                    verify(arg, ids, seen, nullability, occurrences, calls, guards, &mut need)?;
                }
            }
        }
        Ok(())
    }
    let source = &plan.input;
    match source {
        Input::Join { columns, .. } => {
            // A repeated id is one definition; join_boundary proved it.
            for a in columns {
                if seen.get(&a.id).is_some_and(|t| *t != &a.ty) {
                    return Err(Status::internal("invalid join definition"));
                }
                seen.insert(a.id, &a.ty);
                ids.insert(a.id);
                nullability.insert(a.id, a.nullable);
            }
        }
        Input::Set { columns, order, .. } => {
            if let Some(order) = order {
                for key in order.keys() {
                    if seen.insert(key.id, &T::Long).is_some() {
                        return Err(Status::internal("invalid set order definition"));
                    }
                }
            }
            for a in columns {
                if seen.insert(a.id, &a.ty).is_some() || !ids.insert(a.id) {
                    return Err(Status::internal("invalid set definition"));
                }
                nullability.insert(a.id, a.nullable);
            }
        }
        Input::WithCtes { columns, .. } => {
            for a in columns {
                if seen.get(&a.id).is_some_and(|t| *t != &a.ty) {
                    return Err(Status::internal("invalid WithCtes definition"));
                }
                seen.insert(a.id, &a.ty);
                ids.insert(a.id);
                nullability.insert(a.id, a.nullable);
            }
        }
        Input::Leaf(Leaf::CteRef { columns, .. }) => {
            for a in columns {
                if seen.get(&a.id).is_some_and(|t| *t != &a.ty) {
                    return Err(Status::internal("invalid CteRef definition"));
                }
                seen.insert(a.id, &a.ty);
                ids.insert(a.id);
                nullability.insert(a.id, a.nullable);
            }
        }
        Input::Leaf(Leaf::Range { id, .. }) => {
            ids.insert(*id);
            seen.insert(*id, &T::Long);
            nullability.insert(*id, false);
        }
        Input::Leaf(Leaf::One) => {}
        Input::Leaf(Leaf::Local { import, columns, ord, ranges, .. }) => {
            let import = imports.get(import.0).ok_or_else(|| Status::internal("missing local import"))?;
            if *ord == 0
                || seen.insert(*ord, &T::Long).is_some()
                || columns.len() != import.fields.len()
                || ranges.len() != columns.len()
                || !columns.iter().all(|id| *id != *ord && ids.insert(*id))
            {
                return Err(Status::internal("invalid local columns"));
            }
            seen.extend(columns.iter().copied().zip(import.fields.iter().map(|f| &f.ty)));
            nullability.extend(columns.iter().copied().zip(import.fields.iter().map(|f| f.nullable)));
        }
        Input::Leaf(Leaf::Values { columns, ord, rows }) => {
            // Cells have no access to the columns or ordinal they define.
            for x in rows.iter().flatten() {
                if x.fallible() {
                    return Err(Status::internal("fallible inline table"));
                }
                verify(x, &ids, &seen, &nullability, &mut occurrences, &mut calls, &guards, &mut vec![])?;
            }
            if *ord == 0
                || seen.insert(*ord, &T::Long).is_some()
                || rows.is_empty()
                || rows.iter().any(|row| row.len() != columns.len())
                || !columns.iter().all(|id| *id != *ord && ids.insert(*id))
            {
                return Err(Status::internal("invalid VALUES columns"));
            }
            seen.extend(columns.iter().copied().zip(rows[0].iter().map(|x| &x.ty)));
            nullability.extend(
                columns
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(idx, id)| (id, rows.iter().any(|r| r[idx].nullable))),
            );
        }
        Input::Leaf(Leaf::Scan(scan)) => {
            if scan.inputs.is_empty()
                || !scan
                    .columns
                    .iter()
                    .all(|c| c.id != 0 && ids.insert(c.id) && c.names.len() == scan.inputs.len())
            {
                return Err(Status::internal("invalid scan columns"));
            }
            seen.extend(scan.columns.iter().map(|c| (c.id, &c.ty)));
            nullability.extend(scan.columns.iter().map(|c| (c.id, true)));
        }
        Input::Leaf(Leaf::Empty(cols)) => {
            if !cols.iter().all(|(id, _)| ids.insert(*id)) {
                return Err(Status::internal("invalid empty columns"));
            }
            seen.extend(cols.iter().map(|(id, t)| (*id, t)));
            nullability.extend(cols.iter().map(|(id, _)| (*id, false)));
        }
    }
    if ids.contains(&0) {
        return Err(Status::internal("invalid source definition"));
    }
    fn unconditional_refs(e: &Expr, out: &mut HashSet<Id>) {
        match &e.kind {
            Kind::Ref(id) => {
                out.insert(*id);
            }
            Kind::Call(b, args) => {
                for slot in &b.contract.args {
                    if slot.when.is_empty() {
                        unconditional_refs(&args[slot.arg], out);
                    }
                }
            }
            Kind::Guard(c, _, _) => {
                out.insert(*c);
            }
            Kind::ScalarSubquery { outer_refs, .. } | Kind::Exists { outer_refs, .. } => {
                out.extend(outer_refs.iter().copied());
            }
            Kind::InSubquery { expr, outer_refs, .. } => {
                unconditional_refs(expr, out);
                out.extend(outer_refs.iter().copied());
            }
            Kind::OuterRef { .. } | Kind::Lit(_) | Kind::With(..) => {}
        }
    }
    fn mark_unconditional_demand(
        roots: impl IntoIterator<Item = Id>,
        definitions: &HashMap<Id, &Expr>,
        required: &HashMap<Id, Path>,
        out: &mut HashSet<Id>,
    ) {
        let mut work: Vec<Id> = roots.into_iter().collect();
        while let Some(id) = work.pop() {
            if !out.insert(id) {
                continue;
            }
            if !required.contains_key(&id)
                && let Some(&expr) = definitions.get(&id)
            {
                let mut next = HashSet::new();
                unconditional_refs(expr, &mut next);
                work.extend(next);
            }
        }
    }
    let has_windows = plan.ops.iter().any(|op| matches!(op, Op::Window { .. }));
    let facts::SourceProperties { mut rows, mut has_ordinal } =
        source_facts(source, &mut cols, &input.columns, !plan.aggregates.is_empty() || has_windows, ctes)?;
    for (i, op) in plan.ops.iter().enumerate() {
        let inputs: Vec<_> = if let Op::Aggregate { keys, calls } = op {
            keys.iter()
                .map(|(_, x)| (x, None))
                .chain(calls.iter().flat_map(|(_, c)| {
                    c.filter
                        .iter()
                        .map(|x| (x, None))
                        .chain(c.arg.iter().map(|x| (x, c.filter.as_ref().and_then(Expr::id))))
                }))
                .collect()
        } else if let Op::Window { partition, order, calls } = op {
            partition
                .iter()
                .map(|x| (x, None))
                .chain(order.iter().map(|k| (&k.expr, None)))
                .chain(calls.iter().flat_map(|(_, c)| {
                    c.filter
                        .iter()
                        .map(|x| (x, None))
                        .chain(c.args.iter().map(|x| (x, None)))
                }))
                .collect()
        } else {
            op.exprs().into_iter().map(|x| (x, None)).collect()
        };
        let mut agg_demanded = already_evaluated.clone();
        if let Op::Aggregate { keys, calls } = op {
            let mut work = HashSet::new();
            for (_, x) in keys {
                unconditional_refs(x, &mut work);
            }
            for (_, c) in calls {
                if let Some(f) = &c.filter {
                    unconditional_refs(f, &mut work);
                } else if let Some(a) = &c.arg {
                    unconditional_refs(a, &mut work);
                }
            }
            mark_unconditional_demand(work, &definitions, &guards.required, &mut agg_demanded);
        }
        for (x, predicate) in inputs {
            if !has_ordinal && !after_global_aggregate(&plan.ops[..i]) && seeded(x) {
                return Err(Status::internal("seeded expression without source ordinal"));
            }
            let mut path = Vec::new();
            if let Some(id) = predicate {
                guards.check_update(x, id, &definitions, &cols, &agg_demanded)?;
                guards.enter(&mut path, id, Test::True)?;
            }
            if let Op::Filter(term) = op {
                // Only a previously passed filter can act as a pushdown barrier.
                // Check it in the incoming domain, before granting any new facts.
                let terminal = match &term.kind {
                    Kind::Guard(prev, Test::True, body) if passed.contains(prev) => {
                        guards.check(*prev, &[])?;
                        body.as_ref()
                    }
                    Kind::Ref(_) => term,
                    _ => return Err(Status::internal("invalid filter barrier")),
                };
                let id = terminal.id().ok_or_else(|| Status::internal("invalid filter terminal"))?;
                if !matches!(
                    plan.ops[..i].last(),
                    Some(Op::Let(Binding::Slot { id: last, expr, materialize: false }))
                        if id == *last && expr.ty == T::Boolean
                ) {
                    return Err(Status::internal("filter must consume its terminal slot"));
                }
                // A guarded terminal is NULL off-path. Only its truth as the
                // entire predicate establishes the path for subsequent uses.
                path = guards.required.get(&id).cloned().unwrap_or_default();
                verify(terminal, &ids, &seen, &nullability, &mut occurrences, &mut calls, &guards, &mut path)?;
                path.push((id, Test::True));
                for &(slot, test) in &path {
                    random_rows |= cols.get(&slot).is_some_and(|f| f.volatile);
                    if test == Test::True
                        && let Some(&expr) = definitions.get(&slot)
                    {
                        facts::refine(expr, &mut cols);
                    }
                }
                guards.required.retain(|_, p| !path.starts_with(p));
                passed.insert(id);
                mark_unconditional_demand(
                    path.iter().map(|(slot, _)| *slot),
                    &definitions,
                    &guards.required,
                    &mut already_evaluated,
                );
                continue;
            }
            verify(x, &ids, &seen, &nullability, &mut occurrences, &mut calls, &guards, &mut path)?;
            if let Op::Let(Binding::Slot { id, .. }) = op {
                let mut body = x;
                while let Kind::Guard(_, _, value) = &body.kind {
                    body = value;
                }
                definitions.insert(*id, body);
                if path.is_empty() {
                    continue;
                }
                if boolean(body) == Some(true) {
                    guards.prefixes.insert(*id, path.clone());
                }
                guards.required.insert(*id, path);
            }
        }
        if let Op::Sort(keys) | Op::Limit { order: keys, .. } = op {
            for key in keys {
                guards.check(key.id, &[])?;
            }
        }
        match op {
            Op::Aggregate { keys, calls } => {
                let stage = stages.next().ok_or_else(|| Status::internal("missing aggregate metadata"))?;
                if stage.bound_keys != keys.len()
                    || keys.is_empty() && calls.is_empty()
                    || stage.tuple_keys > keys.len()
                    || stage.tuple_keys == 1
                    || keys.iter().enumerate().any(|(idx, (_, x))| {
                        x.id().is_none()
                            || !(super::aggregate::groupable_key_type(&x.ty)
                                || idx >= keys.len() - stage.tuple_keys && x.ty == T::Null)
                    })
                {
                    return Err(Status::internal("invalid grouping keys or cardinality"));
                }
                check_updates(keys, calls, stage, &cols)?;
                for (id, c) in calls {
                    let arg = c.arg.as_ref();
                    if arg.is_some_and(|x| !x.atom())
                        || c.func.signature(arg) != Some((c.ty.clone(), c.nullable))
                        || c.filter.as_ref().is_some_and(|x| x.ty != T::Boolean || x.id().is_none())
                        || c.distinct
                            && (!matches!(
                                c.func,
                                AggFunc::Count
                                    | AggFunc::Sum
                                    | AggFunc::Avg
                                    | AggFunc::TrySum
                                    | AggFunc::TryAvg
                                    | AggFunc::First { .. }
                                    | AggFunc::Last { .. }
                            ) || arg.is_none_or(|x| !super::aggregate::groupable_key_type(&x.ty) && x.ty != T::Null))
                    {
                        return Err(Status::internal("invalid aggregate signature or operand"));
                    }
                    if facts::agg_call_can_overflow(c, rows, &cols) {
                        fallible = true;
                        own_fallible = true;
                        agg_fallible_ids.insert(*id);
                    }
                }
                ids.clear();
                for (id, ty, nullable) in keys
                    .iter()
                    .map(|(i, x)| (*i, &x.ty, x.nullable))
                    .chain(calls.iter().map(|(i, c)| (*i, &c.ty, c.nullable)))
                {
                    if seen.insert(id, ty).is_some() || !ids.insert(id) {
                        return Err(Status::internal("reused aggregate definition"));
                    }
                    nullability.insert(id, nullable);
                }
                // A synthetic COUNT is visible only to the renderer. No user
                // expression, sort key, next stage or output may reference it.
                if let Some(id) = stage.private_count {
                    if !matches!(calls.last(), Some((i, c)) if *i == id && c.func == AggFunc::CountStar && c.filter.is_none())
                        || !(keys.is_empty() && calls.len() == 1)
                    {
                        return Err(Status::internal("invalid private aggregate count"));
                    }
                    ids.remove(&id);
                }
                let next = facts::aggregate(keys, calls, rows, &mut cols, &mut random_rows);
                rows = next.rows;
                has_ordinal = next.has_ordinal;
                group_keys = keys.iter().map(|(id, _)| *id).collect();
                guards = Guards::default();
                passed.clear();
                already_evaluated.clear();
                definitions.clear();
                effective_order.clear();
                set_order = None;
                unique = keys.is_empty();
            }
            Op::Window { calls, .. } => {
                for (id, c) in calls {
                    if seen.insert(*id, &c.ty).is_some() || !ids.insert(*id) {
                        return Err(Status::internal("reused window definition"));
                    }
                    nullability.insert(*id, c.nullable);
                    cols.insert(*id, facts::window_column(c.nullable));
                }
                has_ordinal = false;
                effective_order.clear();
                set_order = None;
                unique = false;
            }
            Op::Let(Binding::Slot { id, expr, materialize })
                if (!materialize || has_ordinal || after_global_aggregate(&plan.ops[..i]))
                    && seen.insert(*id, &expr.ty).is_none()
                    && ids.insert(*id) =>
            {
                if fails(expr, &cols) {
                    if input.fallible_set {
                        return Err(Status::internal("fallible expression above fallible set"));
                    }
                    fallible = true;
                    own_fallible = true;
                }
                if peer_rows && infer(expr, &cols).risk {
                    return Err(Status::internal("fallible expression after peer limit"));
                }
                nullability.insert(*id, expr.nullable);
                cols.insert(*id, facts::placed(expr, &cols));
            }
            Op::Sort(keys) if !keys.is_empty() && keys.iter().all(|k| ids.contains(&k.id)) => {
                mark_unconditional_demand(
                    keys.iter().map(|k| k.id),
                    &definitions,
                    &guards.required,
                    &mut already_evaluated,
                );
                effective_order.clone_from(keys);
                unique = keys.iter().any(|k| cols.get(&k.id).is_some_and(|f| f.unique))
                    || covers_group(keys, &group_keys, &cols);
                if !unique && let Some(set) = set_order {
                    effective_order.extend(set.keys());
                }
            }
            Op::Limit { count, offset, order } => {
                if rows.binding(*count, *offset) || *offset > 0 {
                    // Placement's refined facts are stronger; replay only
                    // the slices that cannot be ordered by a source ordinal.
                    // In a join read, any unordered slice without a source
                    // ordinal (e.g. a Scan) or any non-unique explicit ORDER BY
                    // selects peers even when a source ordinal is present.
                    peer_rows |= !unique
                        && (!effective_order.is_empty()
                            || !group_keys.is_empty()
                            || matches!(plan.input, Input::Set { .. } | Input::Join { .. })
                            || strict && !has_ordinal);
                    for k in effective_order.iter().filter(|k| !set_key(set_order, k.id)) {
                        random_rows |=
                            cols.get(&k.id).ok_or_else(|| Status::internal("unknown sort key"))?.volatile;
                    }
                }
                rows.slice(*count, *offset);
                let valid = match order.strip_prefix(effective_order.as_slice()) {
                    Some([]) => !has_ordinal || unique,
                    Some([SortKey { id: 0, desc: false, first: true }]) => has_ordinal,
                    _ => false,
                };
                if !valid {
                    return Err(Status::internal("invalid slice order"));
                }
            }
            Op::Filter(_) => rows.static_min_rows = 0,
            _ => return Err(Status::internal("invalid single-source pipeline")),
        }
    }
    if stages.next().is_some()
        || plan.order != effective_order
        || ids.contains(&0)
        || plan.order.iter().any(|k| !ids.contains(&k.id) && !set_key(set_order, k.id))
    {
        return Err(Status::internal("dangling output"));
    }
    if seen.keys().any(|&id| id != 0 && !allocated.insert(id)) {
        return Err(Status::internal("reused definition across stages"));
    }
    for a in &plan.output {
        if !ids.contains(&a.id) || seen.get(&a.id) != Some(&&a.ty) || guards.required.contains_key(&a.id) {
            return Err(Status::internal("dangling output"));
        }
        if *nullability.get(&a.id).unwrap_or(&true) && !a.nullable {
            return Err(Status::internal("output nullability mismatch"));
        }
    }
    let has_filter =
        input.has_filter || plan.ops.iter().any(|op| matches!(op, Op::Filter(_)));
    let (col_overflow_agg_key, col_lower_barrier) = check_and_export_post_agg_group_key_filters(
        plan,
        &input.col_lower_barrier,
        &input.col_overflow_agg_key,
        &agg_fallible_ids,
        false,
    )?;
    let (col_pushable, col_non_key_agg, col_fallible) = compute_stage_col_pushable(
        plan,
        &input.col_pushable,
        &input.col_non_key_agg,
        &input.col_fallible,
        &agg_fallible_ids,
    );
    export(
        plan,
        &cols,
        col_pushable,
        col_non_key_agg,
        col_fallible,
        col_lower_barrier,
        col_overflow_agg_key,
        // Verification replays an already placed plan; placement alone enforces TRY risk.
        vec![false; plan.output.len()],
        rows,
        has_ordinal || set_order.is_some() || unique,
        fallible,
        own_fallible,
        input.fallible_ctes,
        peer_rows,
        has_filter,
    )
}

#[cfg(test)]
mod tests;
