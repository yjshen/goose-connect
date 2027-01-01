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
    body_out: &VerifiedOutput,
    strict: bool,
) -> (Boundary, Vec<(Id, HashSet<Id>)>) {
    let mut facts = Columns::new();
    let mut deps = Vec::new();
    for (pos, (out_attr, (_, fact))) in columns.iter().zip(&body_out.columns).enumerate() {
        facts.insert(out_attr.id, facts::join_column(*fact, false));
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
    (
        Boundary {
            columns: facts,
            fallible: body_out.fallible,
            fallible_set: false,
            peer_rows: body_out.peer_rows,
        },
        deps,
    )
}

#[inline(never)]
fn cte_ref_boundary_and_deps(
    id: CteId,
    columns: &[Attr],
    ctes: &HashMap<CteId, VerifiedOutput>,
    strict: bool,
) -> (Boundary, Vec<(Id, HashSet<Id>)>) {
    let mut input = Boundary::default();
    let mut deps = Vec::new();
    if let Some(cte_out) = ctes.get(&id) {
        input.fallible = cte_out.fallible;
        input.peer_rows = cte_out.peer_rows;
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

#[inline(never)]
fn place_join_filter(
    expr: Expr,
    l: &VerifiedOutput,
    r: &VerifiedOutput,
    budget: &mut Budget,
    ctx: &Ctx,
    ctes: &HashMap<CteId, VerifiedOutput>,
) -> Result<Expr> {
    let mut child_cols: Columns =
        l.columns.iter().chain(&r.columns).map(|(a, f)| (a.id, *f)).collect();
    let forbidden = |x: &Expr| x.produces_draw() || seeded(x);
    if forbidden(&expr) {
        return Err(unsupported("join", "fallible or volatile join condition"));
    }
    check_join_filter_values(&expr, &mut child_cols, 1)?;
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
    place_subqueries_in_expr(&mut expr, budget, ctx, ctes)?;
    Ok(expr)
}

#[inline(never)]
fn check_join_post_filter_guard(
    l: &VerifiedOutput,
    r: &VerifiedOutput,
    on: &[JoinCond],
    columns: &[Attr],
    visible_left: usize,
    ops: &[Op],
) -> Result<()> {
    if !l.fallible && !r.fallible {
        return Ok(());
    }
    // On locked GooseDB e05bdb21 (`push.rs:246-249`), post-join filters are not pushed
    // past unreferenced `ExternalScalar` projections on the same side, and
    // `propagate.rs:639-650` does not propagate `NotEq` across equi-join keys. Guard:
    // 1. All visible columns of any fallible child (same-side post-join filters),
    // 2. Any opposite-side visible column that is an equi-join key or derives from the
    //    same underlying column inside the opposite child stage (including CTEs and
    //    UNION ALL). Unrelated opposite-side filters remain unblocked.
    let visible_right = columns.len().saturating_sub(visible_left);
    let mut guarded_keys = HashSet::new();
    if l.fallible {
        for col in &columns[..visible_left] {
            guarded_keys.insert(col.id);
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
                    guarded_keys.insert(columns[visible_left + pos].id);
                }
            }
        }
    }
    if r.fallible {
        for col in &columns[visible_left..] {
            guarded_keys.insert(col.id);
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
                    guarded_keys.insert(columns[pos].id);
                }
            }
        }
    }
    if !guarded_keys.is_empty() && outer_filter_references_any(ops, &guarded_keys) {
        return Err(unsupported("join", "fallible child stage under post-join filter"));
    }
    Ok(())
}

fn outer_filter_references_any(ops: &[Op], targets: &HashSet<Id>) -> bool {
    let mut aliases: HashMap<Id, HashSet<Id>> = HashMap::new();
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
    for op in ops {
        match op {
            Op::Let(Binding::Project(items)) => {
                for (id, x) in items {
                    let deps = expand(x, &aliases);
                    aliases.insert(*id, deps);
                }
            }
            Op::Let(Binding::Slot { id, expr, .. }) => {
                let deps = expand(expr, &aliases);
                aliases.insert(*id, deps);
            }
            Op::Aggregate { keys, .. } => {
                let mut next = HashMap::new();
                for (id, x) in keys {
                    next.insert(*id, expand(x, &aliases));
                }
                aliases = next;
            }
            Op::Filter(cond) => {
                if expand(cond, &aliases).iter().any(|id| targets.contains(id)) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn place_stage_with(
    plan: &mut Stage,
    budget: &mut Budget,
    ctx: &Ctx,
    depth: usize,
    strict: bool,
    ctes: &HashMap<CteId, VerifiedOutput>,
) -> Result<VerifiedOutput> {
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
    let mut input = Boundary::default();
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
            let body_out = place_stage_with(
                body,
                budget,
                ctx,
                depth + 1,
                strict,
                &child_ctes,
            )?;
            *rows = Some(body_out.rows);
            (input, input_deps) = with_ctes_boundary_and_deps(columns, &body_out, strict);
        }
        Input::Join { kind, left, right, on, filter, columns, split, rows } => {
            let l = place_stage_with(left, budget, ctx, depth + 1, strict, ctes)?;
            let r = place_stage_with(right, budget, ctx, depth + 1, strict, ctes)?;
            if let Some(expr) = filter.take() {
                *filter = Some(place_join_filter(expr, &l, &r, budget, ctx, ctes)?);
            }
            let has_cond = !on.is_empty() || filter.is_some();
            check_join_post_filter_guard(&l, &r, on, columns, *split, &plan.ops)?;
            if strict {
                input_deps = join_input_deps(columns, *split, on, &l, &r);
            }
            *rows = Some(l.rows.join(r.rows, *kind, has_cond));
            input = join_boundary(
                *kind,
                on,
                filter.as_ref(),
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
    let mut out = schedule_with(plan, budget, ctx, input, ctes)?;
    if strict {
        out.col_deps = Some(stage_col_deps(input_deps, &plan.ops, &plan.output));
    }
    Ok(out)
}

fn place_subqueries_in_expr(
    e: &mut Expr,
    budget: &mut Budget,
    ctx: &Ctx,
    ctes: &HashMap<CteId, VerifiedOutput>,
) -> Result<()> {
    match &mut e.kind {
        Kind::Call(_, args) => {
            for a in args {
                place_subqueries_in_expr(a, budget, ctx, ctes)?;
            }
        }
        Kind::With(_, v, b) => {
            place_subqueries_in_expr(v, budget, ctx, ctes)?;
            place_subqueries_in_expr(b, budget, ctx, ctes)?;
        }
        Kind::Guard(_, _, b) => {
            place_subqueries_in_expr(b, budget, ctx, ctes)?;
        }
        Kind::ScalarSubquery { subquery, .. } | Kind::Exists { subquery, .. } => {
            let sub_strict = contains_join(subquery);
            place_stage_with(subquery, budget, ctx, 1, sub_strict, ctes)?;
        }
        Kind::InSubquery { expr, subquery, .. } => {
            place_subqueries_in_expr(expr, budget, ctx, ctes)?;
            let sub_strict = contains_join(subquery);
            place_stage_with(subquery, budget, ctx, 1, sub_strict, ctes)?;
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
    fallible: bool,
    // True only when the direct input is a fallible UNION ALL set stage (where
    // a parent failure could race with the other branch).
    fallible_set: bool,
    // A child slice chose among peers; any later failure depends on that choice.
    peer_rows: bool,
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

fn boundary(
    columns: &[Attr],
    l: &VerifiedOutput,
    r: &VerifiedOutput,
    ops: &[Op],
    output: &[Attr],
) -> Result<Boundary> {
    if columns.is_empty() || columns.len() != l.columns.len() || columns.len() != r.columns.len() {
        return Err(Status::internal("set arity mismatch"));
    }
    if l.fallible && r.fallible {
        return Err(unsupported("multi", "competing failures in UNION ALL"));
    }
    let fallible = l.fallible || r.fallible;
    if fallible && !full_demand(columns, ops, output) {
        return Err(unsupported("multi", "partial demand above fallible UNION ALL"));
    }
    let mut facts = Columns::new();
    for ((out, (a, x)), (b, y)) in columns.iter().zip(&l.columns).zip(&r.columns) {
        if !super::set_scalar(&out.ty)
            || out.ty != a.ty
            || out.ty != b.ty
            || out.name != a.name
            || out.nullable != (a.nullable || b.nullable)
        {
            return Err(Status::internal("invalid set column"));
        }
        facts.insert(out.id, facts::union_column(*x, *y, out.nullable));
    }
    Ok(Boundary {
        columns: facts,
        fallible,
        fallible_set: fallible,
        peer_rows: l.peer_rows || r.peer_rows,
    })
}

// Columns of a comparable flat scalar type, compared by value in Spark and
// stock Goose alike. Floating keys additionally need canonical comparison.
pub(super) fn join_key_type(ty: &T) -> bool {
    matches!(
        ty,
        T::Boolean | T::Byte | T::Short | T::Int | T::Long | T::Float | T::Double | T::String
    ) || matches!(ty, T::Decimal(..)) && super::aggregate::key_type(ty)
}

// Exports a fresh column per visible child position (left only for SEMI/ANTI).
// Equal ids are allowed only for one child definition repeated on one side.
// Every private suffix column on an exported side is a key; `on` and `filter`
// read only child outputs.
#[allow(clippy::too_many_arguments)]
fn join_boundary(
    kind: JoinKind,
    on: &[JoinCond],
    filter: Option<&Expr>,
    columns: &[Attr],
    split: usize,
    l: &VerifiedOutput,
    r: &VerifiedOutput,
) -> Result<Boundary> {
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
    let mut origin = HashMap::new();
    let mut outputs: [HashMap<Id, (&T, bool)>; 2] = Default::default();
    for (side, child) in sides.iter().enumerate() {
        let start = if side == 0 { 0 } else { split };
        let padded = if side == 0 { kind.pads_left() } else { kind.pads_right() };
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
    Ok(Boundary { columns: facts, fallible: false, fallible_set: false, peer_rows: false })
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
    ctes: &HashMap<CteId, VerifiedOutput>,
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

fn normalize_with(
    plan: &mut Stage,
    budget: &mut Budget,
    set: &Columns,
    ctes: &HashMap<CteId, VerifiedOutput>,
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
                Op::Aggregate { keys, mut calls } => {
                    for (_, call) in &mut calls {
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
                    }
                    previous_sort = None;
                    ops.push(Op::Window { partition, order, calls });
                }
                Op::Let(Binding::Project(mut items)) => {
                    for (id, x) in &mut items {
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
                    let x = simplify_value(x, &aliases, &mut cols, budget, aggregating)?;
                    record(id, &x, &mut cols, &mut aliases);
                    ops.push(Op::slot(id, x));
                }
                Op::Filter(x) => {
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
                    let mut kept = vec![];
                    let mut unique = false;
                    for k in keys {
                        let f = cols.get(&k.id).ok_or_else(|| Status::internal("unknown sort key"))?;
                        if !unique && !f.constant {
                            kept.push(k);
                            unique = f.unique;
                        }
                    }
                    if rows.static_max_rows <= 1 || kept.is_empty() {
                        continue;
                    }
                    if let Some(i) = previous_sort {
                        ops.remove(i);
                    }
                    previous_sort = Some(ops.len());
                    ops.push(Op::Sort(kept));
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
    ctes: &'a HashMap<CteId, VerifiedOutput>,
    ops: Vec<Op>,
    cols: Columns,
    pending: HashMap<Id, Expr>,
    producers: HashMap<Id, Expr>,
    guards: HashMap<Id, Path>,
    prefixes: HashMap<Path, Id>,
    random_rows: bool,
    peer_rows: bool,
    prefix_risk: bool,
    // The set input can fail on rows this stage also evaluates.
    fallible_input: bool,
    fallible: bool,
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

    fn update(&mut self, c: &mut AggCall, rows: Rows) -> Result<()> {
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
        c.proof = if !c.distinct
            && matches!(c.func, AggFunc::Sum | AggFunc::Avg | AggFunc::TrySum | AggFunc::TryAvg)
        {
            match facts::proof(c, rows, &self.cols) {
                Ok(proof) => proof,
                Err(status) if crate::reject::is_unsupported(&status) => None,
                Err(status) => return Err(status),
            }
        } else {
            facts::proof(c, rows, &self.cols)?
        };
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
                place_stage_with(
                    &mut subquery,
                    self.budget,
                    self.ctx,
                    1,
                    sub_strict,
                    self.ctes,
                )?;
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
                place_stage_with(
                    &mut subquery,
                    self.budget,
                    self.ctx,
                    1,
                    sub_strict,
                    self.ctes,
                )?;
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
                place_stage_with(
                    &mut subquery,
                    self.budget,
                    self.ctx,
                    1,
                    sub_strict,
                    self.ctes,
                )?;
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
            let effect = x.fallible() || x.produces_draw();
            let mut x = self.lower(x, &need)?;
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

fn schedule_with(
    plan: &mut Stage,
    budget: &mut Budget,
    ctx: &Ctx,
    input: Boundary,
    ctes: &HashMap<CteId, VerifiedOutput>,
) -> Result<VerifiedOutput> {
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
        guards: HashMap::new(),
        prefixes: HashMap::new(),
        random_rows: false,
        peer_rows: input.peer_rows,
        prefix_risk: input.fallible,
        fallible_input: input.fallible_set,
        fallible: input.fallible,
        filter_barrier: None,
        project: false,
        seed_scope: HashSet::new(),
        seeds: HashSet::new(),
    };
    let mut order = set_order.map(|o| o.keys().to_vec()).unwrap_or_default();
    let mut ordinal = has_ordinal.then_some(Ordinal);
    let mut unique = has_ordinal || set_order.is_some();
    let mut random_order = false;
    let mut stages = plan.aggregates.iter();
    while let Some(op) = ops.next() {
        if ordinal.is_none() && op.exprs().iter().any(|x| seeded(x)) {
            return Err(unsupported("seed-source", "source has no row ordinal"));
        }
        match op {
            Op::Aggregate { mut keys, mut calls } => {
                let stage = stages.next().ok_or_else(|| Status::internal("missing aggregate stage"))?;
                check_updates(&keys, &calls, stage, &p.cols)?;
                for (_, x) in &mut keys {
                    *x = p.column(std::mem::replace(x, Expr::null(T::Null)))?;
                }
                for (_, call) in &mut calls {
                    p.update(call, rows)?;
                }
                let next = facts::aggregate(&keys, &calls, rows, &mut p.cols, &mut p.random_rows);
                rows = next.rows;
                ordinal = next.has_ordinal.then_some(Ordinal);
                set_order = None;
                unique = keys.is_empty();
                group_keys = keys.iter().map(|(id, _)| *id).collect();
                p.pending.clear();
                p.producers.clear();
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
                if ordinal.is_none() && items.iter().any(|(_, x)| x.produces_draw()) {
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
                    proof: None,
                },
            ));
            stage.private_count = Some(id);
        }
    }
    plan.ops = p.ops;
    plan.order = order;
    let ordered = ordinal.is_some() || set_order.is_some() || unique;
    export(plan, &p.cols, rows, ordered, p.fallible, p.peer_rows)
}

fn covers_group(order: &[SortKey], keys: &HashSet<Id>, cols: &Columns) -> bool {
    !keys.is_empty()
        && keys.iter().all(|id| order.iter().any(|k| cols.get(&k.id).and_then(|f| f.group_key) == Some(*id)))
}

pub(super) fn seeded(x: &Expr) -> bool {
    x.any(|b| b.params.seed.is_some() || b.body.any(|t| matches!(t, Tpl::Seeded(_))))
}

// Owned, positional exports. Private slots, guards and ordinals never cross
// a stage boundary, even when an output aliases a private grouping key.
#[derive(Clone)]
struct VerifiedOutput {
    columns: Vec<(Attr, facts::Fact)>,
    col_deps: Option<Box<Vec<HashSet<Id>>>>,
    rows: Rows,
    ordered: bool,
    fallible: bool,
    peer_rows: bool,
}

fn export(
    plan: &Stage,
    cols: &Columns,
    rows: Rows,
    ordered: bool,
    fallible: bool,
    peer_rows: bool,
) -> Result<VerifiedOutput> {
    let columns = plan
        .output
        .iter()
        .map(|a| {
            let mut fact = *cols.get(&a.id).ok_or_else(|| Status::internal("missing output facts"))?;
            fact.group_key = None;
            Ok((a.clone(), fact))
        })
        .collect::<Result<_>>()?;
    Ok(VerifiedOutput {
        columns,
        col_deps: None,
        rows,
        ordered: ordered || rows.static_max_rows <= 1,
        fallible,
        peer_rows,
    })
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
    ctes: &HashMap<CteId, VerifiedOutput>,
) -> Result<VerifiedOutput> {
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
        Input::Leaf(_) => Boundary::default(),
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
            with_ctes_boundary_and_deps(columns, &body_out, false).0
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
            join_boundary(*kind, on, filter.as_ref(), columns, *split, &l, &r)?
        }
    };
    verify_pipeline(plan, imports, input, allocated, strict, ctes)
}

fn verify_pipeline(
    plan: &Stage,
    imports: &[Import],
    input: Boundary,
    allocated: &mut HashSet<Id>,
    strict: bool,
    ctes: &HashMap<CteId, VerifiedOutput>,
) -> Result<VerifiedOutput> {
    let mut stages = plan.aggregates.iter();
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
                    Test::NonZero => seen.get(c).is_some_and(|ty| types::is_numeric(ty)),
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
            if !has_ordinal && seeded(x) {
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
                            || !(super::aggregate::key_type(&x.ty)
                                || idx >= keys.len() - stage.tuple_keys && x.ty == T::Null)
                    })
                {
                    return Err(Status::internal("invalid grouping keys or cardinality"));
                }
                check_updates(keys, calls, stage, &cols)?;
                for (_, c) in calls {
                    let arg = c.arg.as_ref();
                    if arg.is_some_and(|x| !x.atom())
                        || c.func.signature(arg) != Some((c.ty.clone(), c.nullable))
                        || c.filter.as_ref().is_some_and(|x| x.ty != T::Boolean || x.id().is_none())
                        || c.distinct
                            && (!matches!(c.func, AggFunc::Count | AggFunc::Sum | AggFunc::Avg)
                                || arg.is_none_or(|x| !super::aggregate::key_type(&x.ty) && x.ty != T::Null))
                    {
                        return Err(Status::internal("invalid aggregate signature or operand"));
                    }
                    let expected = if !c.distinct
                        && matches!(c.func, AggFunc::Sum | AggFunc::Avg | AggFunc::TrySum | AggFunc::TryAvg)
                    {
                        match facts::proof(c, rows, &cols) {
                            Ok(proof) => proof,
                            Err(status) if crate::reject::is_unsupported(&status) => None,
                            Err(status) => return Err(status),
                        }
                    } else {
                        facts::proof(c, rows, &cols)
                            .map_err(|_| Status::internal("unproved aggregate signature or bounds"))?
                    };
                    if expected != c.proof {
                        return Err(Status::internal("invalid aggregate proof"));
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
                if (!materialize || has_ordinal)
                    && seen.insert(*id, &expr.ty).is_none()
                    && ids.insert(*id) =>
            {
                if fails(expr, &cols) {
                    if input.fallible_set {
                        return Err(Status::internal("fallible expression above fallible set"));
                    }
                    fallible = true;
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
    export(plan, &cols, rows, has_ordinal || set_order.is_some() || unique, fallible, peer_rows)
}

#[cfg(test)]
mod tests;
