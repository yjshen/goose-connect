//! S4-S8. Only replace calls with values whose Spark result is proved here.
//! In particular an unsuccessful fold always leaves the original call live.
use super::facts::{Columns, infer, integer};
use crate::ir::{DataType as T, Literal as L};
use crate::logical::*;
use crate::scalar::{self, Func as F};
use crate::{types, unsupported};
use std::collections::{HashMap, HashSet};

fn lit(e: &Expr) -> Option<&L> {
    if let Kind::Lit(l) = &e.kind { Some(l) } else { None }
}
fn null(e: &Expr) -> bool {
    matches!(lit(e), Some(L::Null(_)))
}
pub(super) fn boolean(e: &Expr) -> Option<bool> {
    if let Some(L::Boolean(v)) = lit(e) { Some(*v) } else { None }
}
fn number(n: i128, t: &T) -> Option<L> {
    Some(match t {
        T::Byte => L::Byte(n.try_into().ok()?),
        T::Short => L::Short(n.try_into().ok()?),
        T::Int => L::Int(n.try_into().ok()?),
        T::Long => L::Long(n.try_into().ok()?),
        T::Double => L::Double(n as f64),
        T::Float => L::Float(n as f32),
        T::Decimal(p, s) if *s >= 0 => {
            let value = n.checked_mul(10_i128.checked_pow(*s as u32)?)?;
            if value.unsigned_abs() >= 10_u128.checked_pow(*p as u32)? {
                return None;
            }
            L::Decimal { value, precision: *p, scale: *s }
        }
        T::String => L::String(n.to_string()),
        _ => return None,
    })
}

fn fold(op: F, t: &T, a: &[Expr]) -> Option<L> {
    let x = lit(a.first()?)?;
    if op == F::Not {
        return Some(L::Boolean(!boolean(&a[0])?));
    }
    if op == F::Cast {
        if let (L::Decimal { value, scale, .. }, T::Decimal(p, s)) = (x, t) {
            let value = crate::spark_kernels::decimal_cast(*value, *scale, *p, *s)?;
            return Some(L::Decimal { value, precision: *p, scale: *s });
        }
        return match (x, t) {
            (L::Float(v), T::Double) => Some(L::Double(*v as f64)),
            (L::Double(v), T::Float) => Some(L::Float(*v as f32)),
            (L::String(v), T::Boolean) => {
                let trimmed = v.trim_matches(|c: char| c.is_ascii_control() || c == ' ');
                if matches!(trimmed.to_ascii_lowercase().as_str(), "true" | "t" | "yes" | "y" | "1") {
                    Some(L::Boolean(true))
                } else if matches!(trimmed.to_ascii_lowercase().as_str(), "false" | "f" | "no" | "n" | "0") {
                    Some(L::Boolean(false))
                } else {
                    None
                }
            }
            (L::String(v), _) if types::is_integral(t) => {
                number(v.trim_matches(|c: char| c.is_ascii_control() || c == ' ').parse().ok()?, t)
            }
            _ => number(integer(x)?, t),
        };
    }
    if op == F::Abs || op == F::Negative {
        let i = integer(x)?;
        return number(if op == F::Abs { i.abs() } else { -i }, t);
    }
    if op == F::CharLength {
        if let L::String(s) = x {
            return i32::try_from(s.chars().count()).ok().map(L::Int);
        }
    }
    if op == F::OctetLength {
        if let L::String(s) = x {
            return i32::try_from(s.len()).ok().map(L::Int);
        }
    }
    if op == F::BitLength {
        if let L::String(s) = x {
            return i32::try_from(s.len().saturating_mul(8)).ok().map(L::Int);
        }
    }
    if let L::Date(days) = x {
        use crate::spark_kernels::DatePartField;
        let field = match op {
            F::Year => Some(DatePartField::Year),
            F::Month => Some(DatePartField::Month),
            F::DayOfMonth => Some(DatePartField::DayOfMonth),
            F::Quarter => Some(DatePartField::Quarter),
            F::DayOfWeek => Some(DatePartField::DayOfWeek),
            F::DayOfYear => Some(DatePartField::DayOfYear),
            F::WeekOfYear => Some(DatePartField::WeekOfYear),
            _ => None,
        };
        if let Some(f) = field {
            return Some(L::Int(crate::spark_kernels::extract_date_part(*days, f)));
        }
    }
    let y = lit(a.get(1)?)?;
    if let (L::Date(days), Some(n)) = (x, integer(y).and_then(|v| i32::try_from(v).ok())) {
        match op {
            F::DateAdd => return Some(L::Date(days.wrapping_add(n))),
            F::DateSub => return Some(L::Date(days.wrapping_sub(n))),
            F::DateAddMonths => {
                return crate::spark_kernels::date_add_months(*days, n).map(L::Date);
            }
            _ => {}
        }
    }
    if op.comparison() {
        let order = match (x, y) {
            (L::Double(l), L::Double(r)) => l.partial_cmp(r)?,
            (L::Float(l), L::Float(r)) => l.partial_cmp(r)?,
            (L::String(l), L::String(r)) => l.cmp(r),
            (L::Boolean(l), L::Boolean(r)) => l.cmp(r),
            (L::Decimal { value: l, scale: s, .. }, L::Decimal { value: r, scale: u, .. }) => {
                let scale = (*s).max(*u);
                let align = |v: i128, n: i8| v.checked_mul(10_i128.checked_pow((scale - n) as u32)?);
                align(*l, *s)?.cmp(&align(*r, *u)?)
            }
            _ => integer(x)?.cmp(&integer(y)?),
        };
        return Some(L::Boolean(match op {
            F::Eq | F::NullSafe => order.is_eq(),
            F::Ne => !order.is_eq(),
            F::Lt => order.is_lt(),
            F::Le => order.is_le(),
            F::Gt => order.is_gt(),
            F::Ge => order.is_ge(),
            _ => return None,
        }));
    }
    if let (L::Float(l), L::Float(r), T::Float) = (x, y, t) {
        let v = match op {
            F::Add => l + r,
            F::Sub => l - r,
            F::Mul => l * r,
            F::Div if *r != 0.0 => l / r,
            F::Rem | F::Pmod if *r != 0.0 => {
                let v = l % r;
                if op == F::Pmod && v < 0.0 { (v + r) % r } else { v }
            }
            _ => return None,
        };
        return Some(L::Float(v));
    }
    if let (L::Double(l), L::Double(r)) = (x, y) {
        let v = match op {
            F::Add => l + r,
            F::Sub => l - r,
            F::Mul => l * r,
            F::Div if *r != 0.0 => l / r,
            F::Rem | F::Pmod if *r != 0.0 => {
                let v = l % r;
                if op == F::Pmod && v < 0.0 { (v + r) % r } else { v }
            }
            _ => return None,
        };
        return Some(L::Double(v));
    }
    if let (
        L::Decimal { value: l, scale: s1, .. },
        L::Decimal { value: r, scale: s2, .. },
        T::Decimal(p, s),
    ) = (x, y, t)
    {
        let value = match op {
            F::Add => crate::spark_kernels::decimal_add_sub(*l, *s1, *r, *s2, false, *p, *s)?,
            F::Sub => crate::spark_kernels::decimal_add_sub(*l, *s1, *r, *s2, true, *p, *s)?,
            F::Mul => crate::spark_kernels::decimal_mul(*l, *s1, *r, *s2, *p, *s)?,
            F::Div => crate::spark_kernels::decimal_div(*l, *s1, *r, *s2, *p, *s).ok()??,
            F::Rem => crate::spark_kernels::decimal_mod_fold(*l, *s1, *r, *s2, *p, *s)?,
            _ => return None,
        };
        return Some(L::Decimal { value, precision: *p, scale: *s });
    }
    if let (
        F::Quotient,
        L::Decimal { value: l, scale: s1, .. },
        L::Decimal { value: r, scale: s2, .. },
        T::Long,
    ) = (op, x, y, t)
    {
        return Some(L::Long(crate::spark_kernels::decimal_int_div(*l, *s1, *r, *s2)?));
    }
    let (l, r) = (integer(x)?, integer(y)?);
    let v = match op {
        F::Add => l + r,
        F::Sub => l - r,
        F::Mul => l * r,
        F::Quotient => l.checked_div(r)?,
        F::Rem => l.checked_rem(r)?,
        F::Pmod => {
            let rem = l.checked_rem(r)?;
            if rem < 0 {
                number(rem + r, t)?;
                (rem + r) % r
            } else {
                rem
            }
        }
        _ => return None,
    };
    number(v, t)
}

fn refs_known(e: &Expr, cols: &Columns) -> bool {
    fn walk(e: &Expr, cols: &Columns, bound: &mut Vec<Id>) -> bool {
        match &e.kind {
            Kind::Ref(id) => bound.contains(id) || cols.contains_key(id),
            Kind::OuterRef { .. } | Kind::Lit(_) => true,
            Kind::Call(_, args) => args.iter().all(|a| walk(a, cols, bound)),
            Kind::Guard(id, _, body) => (bound.contains(id) || cols.contains_key(id)) && walk(body, cols, bound),
            Kind::With(id, value, body) => {
                if !walk(value, cols, bound) {
                    return false;
                }
                bound.push(*id);
                let ok = walk(body, cols, bound);
                bound.pop();
                ok
            }
            Kind::ScalarSubquery { outer_refs, .. } | Kind::Exists { outer_refs, .. } => {
                outer_refs.iter().all(|id| bound.contains(id) || cols.contains_key(id))
            }
            Kind::InSubquery { expr, outer_refs, .. } => {
                walk(expr, cols, bound)
                    && outer_refs.iter().all(|id| bound.contains(id) || cols.contains_key(id))
            }
        }
    }
    walk(e, cols, &mut Vec::new())
}

// Two operands of a binary op can commute with identical evaluation and failure
// visibility iff all referenced columns have known facts in `cols` and:
// - For short-circuiting Boolean ops (And/Or): neither can fail.
// - For non-Boolean binary ops: both cannot fail simultaneously, and neither
//   nullable side can short-circuit a potentially failing sibling.
fn safe_commute(op: F, l: &Expr, r: &Expr, cols: &Columns) -> bool {
    if matches!(l.kind, Kind::Ref(_)) && l == r {
        return true;
    }
    if !refs_known(l, cols) || !refs_known(r, cols) {
        return false;
    }
    let fl = infer(l, cols);
    let fr = infer(r, cols);
    if matches!(op, F::And | F::Or) {
        !fl.risk && !fr.risk
    } else {
        !(fl.risk && fr.risk) && !(fl.risk && r.nullable) && !(fr.risk && l.nullable)
    }
}

// Compare normalized operands without rewriting the evaluation order.
fn same(x: &Expr, y: &Expr, aliases: &HashMap<Id, Expr>, cols: &Columns) -> bool {
    let resolve = |e: &Expr| e.id().and_then(|id| aliases.get(&id));
    let x = resolve(x).unwrap_or(x);
    let y = resolve(y).unwrap_or(y);
    if x.produces_draw() || y.produces_draw() {
        return false;
    }
    x == y
        || matches!((&x.kind, &y.kind), (Kind::Call(b, a), Kind::Call(c, d))
        if b == c && matches!(b.def.id, F::Add | F::Mul) && types::is_integral(&x.ty)
            && a[0] == d[1] && a[1] == d[0]
            && safe_commute(b.def.id, &a[0], &a[1], cols))
}

// For OR, split each arm into conjuncts. For AND, split into disjuncts.
// A singleton is also a possible common factor (absorption).
pub(super) fn factors(op: F, args: &[Expr]) -> [Vec<&Expr>; 2] {
    fn split<'a>(e: &'a Expr, dual: F, terms: &mut Vec<&'a Expr>) {
        if let Some(children) = e.call(dual) {
            for child in children {
                split(child, dual, terms);
            }
        } else {
            terms.push(e);
        }
    }
    let dual = if op == F::And { F::Or } else { F::And };
    [0, 1].map(|i| {
        let mut terms = vec![];
        split(&args[i], dual, &mut terms);
        terms
    })
}

fn same_pred_with(x: &Expr, y: &Expr, cols: Option<&Columns>) -> bool {
    if x == y {
        return true;
    }
    let (Kind::Call(b, a), Kind::Call(c, d)) = (&x.kind, &y.kind) else { return false };
    if x.ty != y.ty || b.params != c.params || b.ctx != c.ctx || a.len() != d.len() {
        return false;
    }
    if b.def.id == c.def.id {
        if a.iter().zip(d).all(|(l, r)| same_pred_with(l, r, cols)) {
            return true;
        }
        return matches!(b.def.id, F::Eq | F::Ne | F::NullSafe | F::Add | F::Mul | F::And | F::Or)
            && a.len() == 2
            && same_pred_with(&a[0], &d[1], cols)
            && same_pred_with(&a[1], &d[0], cols)
            && cols.is_none_or(|c| safe_commute(b.def.id, &a[0], &a[1], c));
    }
    matches!(
        (b.def.id, c.def.id),
        (F::Lt, F::Gt) | (F::Gt, F::Lt) | (F::Le, F::Ge) | (F::Ge, F::Le)
    ) && a.len() == 2
        && same_pred_with(&a[0], &d[1], cols)
        && same_pred_with(&a[1], &d[0], cols)
        && cols.is_none_or(|c| safe_commute(b.def.id, &a[0], &a[1], c))
}

pub(super) fn same_pred(x: &Expr, y: &Expr) -> bool {
    same_pred_with(x, y, None)
}

fn opposite(x: &Expr, y: &Expr, and: bool, cols: &Columns) -> bool {
    if x.produces_draw() || y.produces_draw() || x.fallible() || y.fallible() {
        return false;
    }
    if x.call(F::Not).is_some_and(|a| same_pred_with(&a[0], y, Some(cols)))
        || y.call(F::Not).is_some_and(|a| same_pred_with(&a[0], x, Some(cols)))
    {
        return true;
    }
    let (Kind::Call(b, a), Kind::Call(c, d)) = (&x.kind, &y.kind) else { return false };
    if !b.def.id.comparison() || !c.def.id.comparison() {
        return false;
    }
    let op = if a.len() == 2
        && d.len() == 2
        && same_pred_with(&a[0], &d[0], Some(cols))
        && same_pred_with(&a[1], &d[1], Some(cols))
    {
        c.def.id
    } else if a.len() == 2
        && d.len() == 2
        && same_pred_with(&a[0], &d[1], Some(cols))
        && same_pred_with(&a[1], &d[0], Some(cols))
        && safe_commute(b.def.id, &a[0], &a[1], cols)
    {
        match c.def.id {
            F::Lt => F::Gt,
            F::Gt => F::Lt,
            F::Le => F::Ge,
            F::Ge => F::Le,
            op => op,
        }
    } else {
        // Different integral equalities on the same operand cannot both pass.
        return and
            && b.def.id == F::Eq
            && c.def.id == F::Eq
            && a[0] == d[0]
            && matches!((lit(&a[1]).and_then(integer), lit(&d[1]).and_then(integer)),
                (Some(l), Some(r)) if l != r);
    };
    matches!(
        (b.def.id, op),
        (F::Eq, F::Ne) | (F::Ne, F::Eq) | (F::Lt, F::Ge) | (F::Ge, F::Lt) | (F::Gt, F::Le) | (F::Le, F::Gt)
    )
}

pub(super) fn contains_nullable_index_rejection(
    e: &Expr,
    aliases: &HashMap<Id, Expr>,
    cols: &Columns,
) -> bool {
    fn walk(
        e: &Expr,
        aliases: &HashMap<Id, Expr>,
        cols: &Columns,
        seen: &mut Vec<Id>,
    ) -> bool {
        match &e.kind {
            Kind::Ref(id) => {
                if cols.get(id).is_some_and(|f| f.nullable_index_rejection) {
                    return true;
                }
                if seen.contains(id) {
                    return false;
                }
                if let Some(target) = aliases.get(id) {
                    seen.push(*id);
                    let hit = walk(target, aliases, cols, seen);
                    seen.pop();
                    hit
                } else {
                    false
                }
            }
            Kind::Call(bc, args) => {
                (matches!(bc.def.id, F::ElementAt | F::Subscript)
                    && !e.nullable
                    && args.get(1).is_some_and(|i| i.nullable))
                    || args.iter().any(|a| walk(a, aliases, cols, seen))
            }
            Kind::With(_, value, body) => {
                walk(value, aliases, cols, seen) || walk(body, aliases, cols, seen)
            }
            Kind::Guard(_, _, body) => walk(body, aliases, cols, seen),
            Kind::InSubquery { expr, .. } => walk(expr, aliases, cols, seen),
            Kind::OuterRef { .. }
            | Kind::Lit(_)
            | Kind::ScalarSubquery { .. }
            | Kind::Exists { .. } => false,
        }
    }
    walk(e, aliases, cols, &mut Vec::new())
}

pub(super) fn simplify(
    e: Expr,
    predicate: bool,
    aliases: &HashMap<Id, Expr>,
    cols: &mut Columns,
    budget: &mut Budget,
) -> Result<Expr> {
    let x = rewrite(e, predicate, aliases, cols, budget)?;
    if predicate && null(&x) { Expr::lit(L::Boolean(false)) } else { Ok(x) }
}

fn rewrite(
    e: Expr,
    predicate: bool,
    aliases: &HashMap<Id, Expr>,
    cols: &mut Columns,
    budget: &mut Budget,
) -> Result<Expr> {
    let (b, mut a) = match e.kind {
        Kind::Ref(id) if aliases.get(&id).is_some_and(Expr::atom) => {
            budget.charge(aliases[&id].size())?;
            return Ok(aliases[&id].clone());
        }
        Kind::With(id, value, body) => {
            let value = simplify(*value, false, aliases, cols, budget)?;
            let prev = cols.insert(id, infer(&value, cols));
            let res = if value.atom() {
                let mut scoped = aliases.clone();
                scoped.insert(id, value);
                simplify(*body, predicate, &scoped, cols, budget)
            } else {
                // Preserve sharing while allowing self-comparison against the
                // original deterministic expression (e.g. the upper BETWEEN bound).
                let mut scoped = aliases.clone();
                scoped.insert(id, value.clone());
                simplify(*body, predicate, &scoped, cols, budget).map(|body| {
                    let mut refs = HashSet::new();
                    body.refs(&mut refs);
                    if !refs.contains(&id) {
                        body
                    } else {
                        Expr { kind: Kind::With(id, Box::new(value), Box::new(body)), ..e }
                    }
                })
            };
            match prev {
                Some(f) => {
                    cols.insert(id, f);
                }
                None => {
                    cols.remove(&id);
                }
            }
            return res;
        }
        Kind::InSubquery { expr, subquery, negated, outer_refs, body_fallible } => {
            let expr = simplify(*expr, false, aliases, cols, budget)?;
            // Spark 4.3.0 NullPropagation (`expressions.scala:960-963`):
            // An uncorrelated `NULL IN (sub)` simplifies to `IF(EXISTS(sub), NULL, FALSE)`,
            // and `NULL NOT IN (sub)` to `IF(EXISTS(sub), NULL, TRUE)`.
            if null(&expr) && outer_refs.is_empty() {
                let exists = Expr {
                    kind: Kind::Exists {
                        subquery,
                        negated: false,
                        outer_refs: Vec::new(),
                        body_fallible,
                    },
                    ty: T::Boolean,
                    nullable: false,
                };
                let ctx = crate::logical::Ctx {
                    mode: Mode::Ansi,
                    tz: std::sync::Arc::from("UTC"),
                    now: 0,
                    legacy_size_of_null: false,
                    map_key_dedup_last_win: false,
                    insert_map_sort_in_distinct_aggregates: true,
                    legacy_negative_index_in_array_insert: false,
                    time_type_enabled: true,
                    timestamp_nanos_enabled: false,
                };
                return F::If.bind(
                    vec![exists, Expr::null(T::Boolean), Expr::lit(L::Boolean(negated))?],
                    &ctx,
                );
            }
            return Ok(Expr {
                kind: Kind::InSubquery {
                    expr: Box::new(expr),
                    subquery,
                    negated,
                    outer_refs,
                    body_fallible,
                },
                ..e
            });
        }
        Kind::Call(b, a) => (b, a),
        _ => return Ok(e),
    };
    let op = b.def.id;
    let last = a.len().saturating_sub(1);
    for (i, x) in a.iter_mut().enumerate() {
        let pred = matches!(op, F::If | F::CaseWhen) && i < last && i % 2 == 0
            || predicate && matches!(op, F::And | F::Or)
            || predicate && e.ty == T::Boolean && matches!(op, F::If | F::CaseWhen);
        *x = simplify(std::mem::replace(x, Expr::null(T::Null)), pred, aliases, cols, budget)?;
    }
    let truth = |v| Expr::lit(L::Boolean(v));
    // A non-nullable ANSI element_at / subscript with a NULL index must retain its
    // explicit runtime rejection. Its analyzed schema cannot carry a NULL.
    let ambiguous_index = matches!(op, F::ElementAt | F::Subscript) && !e.nullable && null(&a[1]);
    if b.null_intolerant && !ambiguous_index && a.iter().any(null) && !a.iter().any(Expr::produces_draw) {
        return Ok(Expr::null(e.ty));
    }
    match op {
        // A `TryEval` call must reach placement intact: rewriting it into one of its arguments
        // (`x + 0`, `x * 1`, identity casts) would drop the guard. A parent `IS NULL` is kept
        // from folding by the call's `nullable = true`, not by this arm.
        _ if b.try_eval => {}
        F::Positive => return Ok(a.remove(0)),
        F::StructExtract => {
            // Spark SimplifyExtractValueOps: `GetStructField(CreateStruct(..), ord) -> args[ord]`.
            if let Kind::Call(inner_b, inner_a) = &mut a[0].kind
                && inner_b.def.id == F::Struct
                && let Some(ord) = b
                    .params
                    .options
                    .iter()
                    .find(|(k, _)| k == "ord")
                    .and_then(|(_, v)| v.parse::<usize>().ok())
                && ord < inner_a.len()
                && !inner_a.iter().enumerate().any(|(i, x)| i != ord && x.produces_draw())
            {
                return Ok(inner_a.swap_remove(ord));
            }
        }
        F::ArrayStructExtract => {
            // Spark SimplifyExtractValueOps: `GetArrayStructFields(CreateArray(elems), f, ord)`
            // -> `CreateArray(elems.map(GetStructField(_, ord)))`.
            if let Kind::Call(inner_b, inner_a) = &a[0].kind
                && inner_b.def.id == F::Array
                && inner_a.iter().any(|el| {
                    matches!(&el.kind, Kind::Call(eb, _) if eb.def.id == F::Struct)
                })
                && !inner_a.iter().any(Expr::produces_draw)
            {
                let mut mapped = Vec::with_capacity(inner_a.len());
                for elem in inner_a {
                    let ex = F::StructExtract.definition().bind_with(
                        vec![elem.clone()],
                        b.params.clone(),
                        &b.ctx,
                    )?;
                    mapped.push(ex);
                }
                let mut arr_params = scalar::Params::default();
                if matches!(&e.ty, T::Array(_, true)) {
                    arr_params.options.push(("cn".into(), "1".into()));
                }
                let rebuilt = F::Array.definition().bind_with(mapped, arr_params, &b.ctx)?;
                return simplify(rebuilt, predicate, aliases, cols, budget);
            }
        }
        F::Subscript | F::Get => {
            // Spark SimplifyExtractValueOps:
            // - `GetArrayItem / Get(CreateArray(elems), const_idx)` -> `elems[idx]` when the
            //   constant index evaluates without overflow and is in bounds (matching Spark,
            //   unreferenced siblings are dropped unless they produce a random draw); for `Get`
            //   or Legacy `Subscript`, an out-of-bounds / negative constant index folds to NULL.
            // - `GetMapValue(CreateMap(..), k)` with fallible value sibling -> `CaseWhen` when
            //   keys are statically safe, or fail closed if keys are dynamic/unsafe.
            // Spark `SimplifyExtractValueOps` (`ComplexTypes.scala:56`) matches `IntegerLiteral`
            // on `GetArrayItem` (`[]`, so `Byte`/`Short`/`Long` ordinals never fold), whereas
            // `Get` implicitly casts its index to `IntegerType` first so `get(arr, 2S)` folds.
            let can_fold_array_item = op == F::Get
                || (a[1].ty == T::Int
                    && !b.params.options.iter().any(|(k, _)| k == "non_int_idx"));
            if can_fold_array_item
                && let Some(ord) = scalar::eval_const_int_ordinal(&a[1])
                && let Kind::Call(inner_b, inner_a) = &mut a[0].kind
                && inner_b.def.id == F::Array
            {
                if ord >= 0 && (ord as usize) < inner_a.len() {
                    if !inner_a
                        .iter()
                        .enumerate()
                        .any(|(i, x)| i != ord as usize && x.produces_draw())
                    {
                        return Ok(inner_a.swap_remove(ord as usize));
                    }
                } else if (op == F::Get || b.ctx.mode != Mode::Ansi)
                    && !inner_a.iter().any(Expr::produces_draw)
                {
                    return Ok(Expr::null(e.ty));
                }
            }
            if op == F::Subscript
                && let Kind::Call(inner_b, inner_a) = &a[0].kind
                && inner_b.def.id == F::Map
                && (1..inner_a.len()).step_by(2).any(|i| inner_a[i].fallible())
            {
                if scalar::map_keys_statically_safe(inner_a)
                    && !inner_a.iter().any(Expr::produces_draw)
                    && !a[1].produces_draw()
                    && !a[1].fallible()
                {
                    let key = a[1].clone();
                    let mut case_args = Vec::with_capacity(inner_a.len() + 1);
                    for i in (0..inner_a.len()).step_by(2) {
                        let cond = F::Eq.bind(vec![key.clone(), inner_a[i].clone()], &b.ctx)?;
                        case_args.push(cond);
                        case_args.push(inner_a[i + 1].clone());
                    }
                    case_args.push(Expr::null(e.ty.clone()));
                    let rewritten = F::CaseWhen.bind(case_args, &b.ctx)?;
                    return simplify(rewritten, predicate, aliases, cols, budget);
                }
                return Err(unsupported(
                    "collection-call",
                    "subscript on map with fallible value and unproved keys",
                ));
            }
        }
        F::Cast if a[0].ty == e.ty => return Ok(a.remove(0)),
        F::IsNull | F::IsNotNull
            if (!a[0].nullable && !contains_nullable_index_rejection(&a[0], aliases, cols))
                || null(&a[0]) =>
        {
            return truth(null(&a[0]) == (op == F::IsNull));
        }
        F::NullSafe if a.iter().any(null) => {
            let i = usize::from(null(&a[0]));
            return F::IsNull.bind(vec![a.remove(i)], &b.ctx);
        }
        F::Coalesce => {
            a.retain(|x| !null(x));
            if let Some(i) = a
                .iter()
                .position(|x| !x.nullable && !contains_nullable_index_rejection(x, aliases, cols))
            {
                a.truncate(i + 1);
            }
            if a.is_empty() {
                return Ok(Expr::null(e.ty));
            }
            if a.len() == 1 {
                return Ok(a.remove(0));
            }
        }
        F::Not => {
            if let Kind::InSubquery { expr, subquery, negated, outer_refs, body_fallible } =
                a[0].kind.clone()
            {
                return Ok(Expr {
                    kind: Kind::InSubquery {
                        expr,
                        subquery,
                        negated: !negated,
                        outer_refs,
                        body_fallible,
                    },
                    ty: T::Boolean,
                    nullable: a[0].nullable,
                });
            }
            if let Kind::Exists { subquery, negated, outer_refs, body_fallible } =
                a[0].kind.clone()
            {
                return Ok(Expr {
                    kind: Kind::Exists { subquery, negated: !negated, outer_refs, body_fallible },
                    ty: T::Boolean,
                    nullable: false,
                });
            }
            if let Kind::Call(child, args) = &a[0].kind {
                if child.def.id == F::Not {
                    return Ok(args[0].clone());
                }
                if matches!(child.def.id, F::And | F::Or) {
                    let dual = if child.def.id == F::And { F::Or } else { F::And };
                    let negated = args
                        .iter()
                        .map(|arg| {
                            let n = F::Not.bind(vec![arg.clone()], &b.ctx)?;
                            simplify(n, predicate, aliases, cols, budget)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    return dual.bind(negated, &b.ctx);
                }
            }
        }
        F::Eq | F::Ne
            if a[0].ty == T::Boolean && a[1].ty == T::Boolean && a.iter().any(|x| boolean(x).is_some()) =>
        {
            for i in 0..2 {
                if let Some(v) = boolean(&a[i]) {
                    let other = a.remove(1 - i);
                    return if v == (op == F::Eq) {
                        Ok(other)
                    } else {
                        let n = F::Not.bind(vec![other], &b.ctx)?;
                        simplify(n, predicate, aliases, cols, budget)
                    };
                }
            }
        }
        F::And | F::Or => {
            let stop = op == F::Or;
            if !a.iter().any(Expr::produces_draw) {
                let terms = factors(op, &a);
                for i in 0..2 {
                    // A singleton keeps the common term's evaluation order.
                    // Two compounds may order their shared partial terms differently.
                    if let [term] = terms[i].as_slice()
                        && terms[1 - i].iter().any(|u| same_pred_with(u, term, Some(cols)))
                    {
                        return Ok(a.remove(i));
                    }
                }
            }
            if ((!a[0].nullable && !a[1].nullable) || predicate && !stop)
                && !contains_nullable_index_rejection(&a[0], aliases, cols)
                && !contains_nullable_index_rejection(&a[1], aliases, cols)
                && opposite(&a[0], &a[1], !stop, cols)
            {
                return truth(stop);
            }
            for i in 0..2 {
                if let Some(v) = boolean(&a[i]) {
                    if v != stop {
                        return Ok(a.remove(1 - i));
                    }
                    if i == 0 || !a[0].produces_draw() {
                        return truth(stop);
                    }
                }
            }
        }
        F::If | F::CaseWhen => {
            let mut kept = vec![];
            let mut it = a.into_iter();
            let otherwise = loop {
                let cond = it.next().expect("bound conditional has an else");
                let Some(value) = it.next() else {
                    break cond;
                };
                match boolean(&cond) {
                    Some(false) => continue,
                    Some(true) => break value,
                    None => kept.extend([cond, value]),
                }
            };
            while kept.len() >= 2
                && !kept[kept.len() - 2].produces_draw()
                && kept.last() == Some(&otherwise)
                && !otherwise.produces_draw()
            {
                kept.truncate(kept.len() - 2);
            }
            if kept.is_empty() {
                return Ok(otherwise);
            }
            kept.push(otherwise);
            a = kept;
        }
        F::Add
            if types::is_integral(&e.ty)
                && a.len() == 2
                && a[0].ty == e.ty
                && a[1].ty == e.ty
                && a.iter().any(|x| lit(x).and_then(integer) == Some(0)) =>
        {
            return Ok(a.remove(usize::from(lit(&a[0]).and_then(integer) == Some(0))));
        }
        F::Mul
            if types::is_integral(&e.ty)
                && a.len() == 2
                && a[0].ty == e.ty
                && a[1].ty == e.ty
                && a.iter().any(|x| lit(x).and_then(integer) == Some(1)) =>
        {
            return Ok(a.remove(usize::from(lit(&a[0]).and_then(integer) == Some(1))));
        }
        F::Mul
            if !e.nullable
                && types::is_integral(&e.ty)
                && a.iter().all(|x| {
                    !x.nullable
                        && !x.produces_draw()
                        && !contains_nullable_index_rejection(x, aliases, cols)
                })
                && a.iter().any(|x| lit(x).and_then(integer) == Some(0)) =>
        {
            return Expr::lit(number(0, &e.ty).expect("integral zero"));
        }
        _ if op.comparison()
            && same(&a[0], &a[1], aliases, cols)
            && !a[0].produces_draw()
            && !contains_nullable_index_rejection(&a[0], aliases, cols)
            && !contains_nullable_index_rejection(&a[1], aliases, cols)
            && (!a[0].nullable || op == F::NullSafe) =>
        {
            return truth(matches!(op, F::Eq | F::Le | F::Ge | F::NullSafe));
        }
        _ => {}
    }
    let call = b.rebind(a)?;
    if let Kind::Call(bound, args) = &call.kind
        && bound.foldable
    {
        if let Some(v) = fold(op, &call.ty, args) {
            return Expr::lit(v);
        }
        // For an integral or boolean TRY_CAST, fold accepts the exact Spark
        // literal grammar. A failed parse or narrowing yields NULL.
        if op == F::Cast
            && bound.params.mode(&bound.ctx) == Mode::Try
            && (types::is_integral(&call.ty) || call.ty == T::Boolean)
            && matches!(lit(&args[0]), Some(L::String(_)))
        {
            return Ok(Expr::null(call.ty));
        }
    }
    Ok(call)
}
