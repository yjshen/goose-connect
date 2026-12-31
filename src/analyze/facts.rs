//! Conservative integral domains and column provenance for the unary slice.
use super::place::{Rows, range_rows};
use crate::ir::{DataType as T, Literal as L};
use crate::logical::*;
use crate::scalar::{Func as F, Stability};
use crate::types;
use std::collections::{HashMap, HashSet};

pub(super) type Columns = HashMap<Id, Fact>;
type Interval = (i128, i128);

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Fact {
    pub range: Option<Interval>,
    // Only a materialized, successful value contributes to SUM or AVG.
    // This bound never licenses eliding a scalar failure.
    contribution: Option<Interval>,
    pub unique: bool,
    pub group_key: Option<Id>,
    nonzero: bool,
    pub nonnull: bool,
    pub volatile: bool,
    pub risk: bool,
    // Unlike pending evaluation risk, COUNT needs to know whether any
    // producer could fail even after a sort or filter has forced its slot.
    pub partial: bool,
    pub constant: bool,
}

pub(super) fn integer(l: &L) -> Option<i128> {
    Some(match l {
        L::Byte(i) => *i as i128,
        L::Short(i) => *i as i128,
        L::Int(i) => *i as i128,
        L::Long(i) => *i as i128,
        _ => return None,
    })
}

pub(super) fn fits(t: &T, (lo, hi): Interval) -> bool {
    let bits = match t {
        T::Byte => 8,
        T::Short => 16,
        T::Int => 32,
        T::Long => 64,
        _ => return false,
    };
    let half = 1i128 << (bits - 1);
    lo >= -half && hi < half
}

pub(super) struct SourceProperties {
    pub rows: Rows,
    pub has_ordinal: bool,
}

pub(super) fn source(op: &Op, cols: &mut Columns) -> SourceProperties {
    input(op, cols, false)
}

pub(super) fn input(op: &Op, cols: &mut Columns, aggregating: bool) -> SourceProperties {
    let n = match op {
        Op::One => 1,
        Op::Empty(columns) => {
            cols.extend(columns.iter().map(|(id, _)| (*id, Fact::default())));
            return SourceProperties { rows: Rows::exact(0), has_ordinal: false };
        }
        Op::Scan(scan) => {
            cols.extend(scan.columns.iter().map(|c| (c.id, Fact::default())));
            // Keep scan scheduling independent of statistics outside aggregation.
            let mut max = u64::MAX;
            if aggregating && let Some(bounds) = &scan.bounds {
                max = bounds.rows;
                for c in &scan.columns {
                    if let Some(&(l, h)) = bounds.ranges.get(&c.id) {
                        let interval = (i128::from(l), i128::from(h));
                        if fits(&c.ty, interval) {
                            cols.get_mut(&c.id).unwrap().range = Some(interval);
                        }
                    }
                }
            }
            return SourceProperties {
                rows: Rows { static_min_rows: 0, static_max_rows: max },
                has_ordinal: false,
            };
        }
        Op::Range { id, start, end, step, .. } => {
            let n = range_rows(*start, *end, *step);
            let first = *start as i128;
            let last = first + *step as i128 * n.saturating_sub(1) as i128;
            cols.insert(
                *id,
                Fact {
                    range: Some((first.min(last), first.max(last))),
                    unique: true,
                    nonnull: true,
                    ..Fact::default()
                },
            );
            n
        }
        Op::Values { rows, columns, .. } => {
            for (i, id) in columns.iter().enumerate() {
                let mut f = Fact { nonnull: rows.iter().all(|r| !r[i].nullable), ..Fact::default() };
                let mut points = HashSet::new();
                let mut unique = true;
                let mut bounds = None;
                for row in rows {
                    let x = &row[i];
                    if matches!(x.kind, Kind::Lit(L::Null(_))) {
                        unique = false;
                        continue;
                    }
                    let Some((l, h)) = infer(x, &Columns::new()).range else {
                        bounds = None;
                        unique = false;
                        break;
                    };
                    unique &= l == h && points.insert(l);
                    bounds = Some(bounds.map_or((l, h), |(a, b): Interval| (l.min(a), b.max(h))));
                }
                f.range = bounds.or_else(|| {
                    rows.iter().all(|r| matches!(r[i].kind, Kind::Lit(L::Null(_)))).then_some((0, 0))
                });
                // Preserve the ordinary scalar slice's conservative proofs
                // for nullable VALUES (including filter pushdown barriers).
                if !aggregating && !f.nonnull {
                    f.range = None;
                }
                f.unique = unique;
                f.nonzero = f.range.is_some_and(|(l, h)| l > 0 || h < 0);
                cols.insert(*id, f);
            }
            rows.len() as u64
        }
        Op::Local { rows, columns, ranges, .. } => {
            for (id, range) in columns.iter().zip(ranges) {
                let range = range.filter(|_| aggregating).map(|(l, h)| (i128::from(l), i128::from(h)));
                cols.insert(*id, Fact { range, ..Fact::default() });
            }
            *rows
        }
        _ => unreachable!("not a source"),
    };
    SourceProperties { rows: Rows::exact(n), has_ordinal: true }
}

pub(super) fn placed(x: &Expr, cols: &Columns) -> Fact {
    let mut f = infer(x, cols);
    f.risk = false;
    if let Kind::Call(b, args) = &x.kind
        && matches!(b.def.id, F::Quotient | F::Rem)
        && types::is_integral(&args[1].ty)
        && let Some((l, h)) = infer(&args[0], cols).range
    {
        let magnitude = l.abs().max(h.abs());
        f.contribution = Some((-magnitude, magnitude));
    }
    f
}

pub(super) fn proof(call: &AggCall, rows: Rows, cols: &Columns) -> Option<AggProof> {
    let arg = call.arg.as_ref()?;
    let n = rows.static_max_rows;
    if n == u64::MAX {
        return None;
    }
    let input = infer(arg, cols);
    let interval = if n == 0 || matches!(arg.kind, Kind::Lit(L::Null(_))) {
        (0, 0)
    } else if let Some(range) = input.range.or(input.contribution) {
        range
    } else {
        let bits = match arg.ty {
            T::Byte => 8,
            T::Short => 16,
            T::Int => 32,
            T::Long => 64,
            _ => return None,
        };
        let half = 1i128 << (bits - 1);
        (-half, half - 1)
    };
    let (l, h) = interval;
    if l > h || !fits(&arg.ty, interval) {
        return None;
    }
    let count = i128::from(n);
    // i64 endpoints times a u64 count fit i128, including abs(i64::MIN).
    let safe = match call.func {
        AggFunc::Sum => fits(&T::Long, (count * l.min(0), count * h.max(0))),
        AggFunc::Avg => count <= 1 << 53 && count * l.abs().max(h.abs()) <= 1 << 53,
        _ => false,
    };
    safe.then_some(AggProof { rows: n, interval })
}

// An aggregate closes the child domain. No child IDs, ordering, or
// non-null guarantees for nullable measures cross this boundary.
pub(super) fn aggregate(
    keys: &Items,
    calls: &[(Id, AggCall)],
    rows: Rows,
    cols: &mut Columns,
    random_rows: &mut bool,
) -> SourceProperties {
    let mut out = Columns::new();
    for (id, x) in keys {
        let mut f = infer(x, cols);
        // A unique input key remains unique in a composite grouping.
        f.unique |= keys.len() == 1;
        f.group_key = Some(*id);
        f.risk = false;
        f.partial = false;
        out.insert(*id, f);
    }
    for (id, c) in calls {
        let input = c.arg.as_ref().map(|x| infer(x, cols)).unwrap_or_default();
        let range = match c.func {
            AggFunc::CountStar | AggFunc::Count => {
                (rows.static_max_rows <= i64::MAX as u64).then_some((0, i128::from(rows.static_max_rows)))
            }
            AggFunc::Min | AggFunc::Max => input.range,
            AggFunc::Sum => proof(c, rows, cols).map(|p| {
                let n = i128::from(p.rows);
                (n * p.interval.0.min(0), n * p.interval.1.max(0))
            }),
            AggFunc::Avg => None,
        };
        out.insert(*id, Fact { range, nonnull: !c.nullable, volatile: input.volatile, ..Fact::default() });
    }
    // A volatile key changes group membership, including COUNT(*) and
    // measures with deterministic arguments. Preserve that dependency.
    *random_rows |= out.values().any(|f| f.volatile);
    if *random_rows {
        for f in out.values_mut() {
            f.volatile = true;
        }
    }
    *cols = out;
    let rows = if keys.is_empty() { Rows::exact(1) } else { Rows { static_min_rows: 0, ..rows } };
    SourceProperties { rows, has_ordinal: false }
}

// A comparison contributes facts only on rows that passed the filter.
// Never propagate through disjunction, negated ranges or lossy coercions.
pub(super) fn refine(e: &Expr, cols: &mut Columns) {
    let Kind::Call(b, a) = &e.kind else { return };
    if b.def.id == F::And {
        for term in a {
            refine(term, cols);
        }
        return;
    }
    let op = b.def.id;
    if !op.comparison() || op == F::NullSafe {
        return;
    }
    // Both signed zeros compare equal. NaN may survive != 0, but it cannot
    // trigger a divide-by-zero error. This proves neither finiteness nor order.
    if op == F::Ne && types::is_fractional(&a[0].ty) {
        for (input, rhs) in [(&a[0], &a[1]), (&a[1], &a[0])] {
            let zero = match &rhs.kind {
                Kind::Lit(L::Float(v)) => *v == 0.0,
                Kind::Lit(L::Double(v)) => *v == 0.0,
                Kind::Call(b, args) if b.def.id == F::Cast => {
                    matches!(&args[0].kind, Kind::Lit(L::Decimal { value: 0, .. } | L::Int(0) | L::Long(0)))
                }
                _ => false,
            };
            let input = match input.call(F::Cast) {
                Some([x]) if x.ty == T::Float && input.ty == T::Double => x,
                _ => input,
            };
            if zero && let Some(f) = input.id().and_then(|id| cols.get_mut(&id)) {
                f.nonzero = true;
                f.nonnull = true;
            }
        }
        return;
    }
    let (id, lit, op) = match (&a[0].kind, &a[1].kind) {
        (Kind::Ref(id), Kind::Lit(l)) if types::is_integral(&a[0].ty) => (id, l, op),
        (Kind::Lit(l), Kind::Ref(id)) if types::is_integral(&a[1].ty) => (
            id,
            l,
            match op {
                F::Le => F::Ge,
                F::Ge => F::Le,
                F::Lt => F::Gt,
                F::Gt => F::Lt,
                _ => op,
            },
        ),
        _ => return,
    };
    let (Some(n), Some(f)) = (integer(lit), cols.get_mut(id)) else { return };
    f.nonnull = true;
    let (mut lo, mut hi) = f.range.unwrap_or((i64::MIN as i128, i64::MAX as i128));
    match op {
        F::Gt => lo = lo.max(n + 1),
        F::Ge => lo = lo.max(n),
        F::Lt => hi = hi.min(n - 1),
        F::Le => hi = hi.min(n),
        F::Eq => {
            lo = lo.max(n);
            hi = hi.min(n);
        }
        F::Ne => {
            f.nonzero |= n == 0;
            if lo == n {
                lo += 1;
            }
            if hi == n {
                hi -= 1;
            }
        }
        _ => return,
    }
    if lo <= hi {
        f.range = Some((lo, hi));
        f.nonzero |= lo > 0 || hi < 0;
    }
}

fn interval(op: F, a: &[Fact]) -> Option<Interval> {
    let (l, h) = a.first()?.range?;
    match op {
        F::Cast | F::Positive => Some((l, h)),
        F::Negative => Some((-h, -l)),
        // A physical Range cap can exclude a zero that Spark evaluates
        // before LIMIT. Only compose the bound for a fixed nonzero divisor.
        // Successful contributions to an aggregate are handled by placed().
        F::Quotient | F::Rem
            if a.get(1).is_some_and(|d| d.nonzero && d.range.is_some_and(|(l, h)| l == h)) =>
        {
            let magnitude = l.abs().max(h.abs());
            Some((-magnitude, magnitude))
        }
        F::Abs => Some((if l <= 0 && h >= 0 { 0 } else { l.abs().min(h.abs()) }, l.abs().max(h.abs()))),
        _ => {
            let (u, v) = a.get(1)?.range?;
            match op {
                F::Add => Some((l + u, h + v)),
                F::Sub => Some((l - v, h - u)),
                F::Mul => {
                    let ends = [l * u, l * v, h * u, h * v];
                    Some((*ends.iter().min()?, *ends.iter().max()?))
                }
                _ => None,
            }
        }
    }
}

pub(super) fn infer(e: &Expr, cols: &Columns) -> Fact {
    let mut f = Fact { nonnull: !e.nullable, ..Fact::default() };
    match &e.kind {
        Kind::Ref(i) => {
            if let Some(c) = cols.get(i) {
                f = *c;
                f.nonnull |= !e.nullable;
            }
        }
        Kind::Lit(l) => {
            f.constant = true;
            f.range = integer(l).map(|n| (n, n));
            f.nonzero = matches!(l,L::Float(v) if *v!=0.0)
                || matches!(l,L::Double(v) if *v!=0.0)
                || matches!(l,L::Decimal{value,..} if *value!=0);
        }
        Kind::With(id, x, body) => {
            let mut scoped = cols.clone();
            scoped.insert(*id, infer(x, cols));
            f = infer(body, &scoped);
        }
        Kind::Guard(c, _, x) => {
            f = infer(x, cols);
            f.nonnull = false;
            f.volatile |= cols.get(c).is_some_and(|v| v.volatile);
        }
        Kind::Call(b, args) => {
            let op = b.def.id;
            let a: Vec<_> = args.iter().map(|x| infer(x, cols)).collect();
            f.volatile = b.def.stability == Stability::Volatile || a.iter().any(|c| c.volatile);
            f.constant = b.foldable;
            // Intermediates fit i128 because child domains always fit i64.
            f.range = interval(op, &a).filter(|r| fits(&e.ty, *r));
            if op == F::Cast
                && types::is_fractional(&e.ty)
                && (types::is_integral(&args[0].ty) || args[0].ty == T::Float && e.ty == T::Double)
            {
                f.nonzero = a[0].nonzero;
            }
            let safe = match op {
                F::Div if a[1].nonzero && !matches!(e.ty, T::Decimal(..)) => true,
                F::Add | F::Sub | F::Mul | F::Negative | F::Abs | F::Cast => f.range.is_some(),
                F::Div | F::Quotient | F::Rem | F::Pmod => {
                    !matches!(e.ty, T::Decimal(..))
                        && a[1].nonzero
                        && (op != F::Quotient
                            || a[1].range.is_some_and(|(lo, hi)| lo > 0 || hi < -1)
                            || a[0].range.is_some_and(|(min, _)| min > i64::MIN as i128))
                }
                _ => false,
            };
            f.risk = b.fallible && !safe || a.iter().any(|c| c.risk);
            f.partial = f.risk || a.iter().any(|c| c.partial);
            if f.risk {
                f.range = None;
            }
            f.unique = match op {
                F::Cast if types::is_fractional(&e.ty) => {
                    let bound = 1i128 << if e.ty == T::Double { 53 } else { 24 };
                    a[0].unique && a[0].range.is_some_and(|(l, h)| l >= -bound && h <= bound)
                }
                F::Cast | F::Positive | F::Negative => a[0].unique && f.range.is_some(),
                F::Add | F::Sub | F::Mul => {
                    f.range.is_some()
                        && (0..2).any(|i| {
                            a[i].unique
                                && a[1 - i].nonnull
                                && a[1 - i].range.is_some_and(|(l, h)| l == h && (op != F::Mul || l != 0))
                        })
                }
                _ => false,
            };
        }
    }
    f.nonzero |= f.range.is_some_and(|(l, h)| l > 0 || h < 0);
    f
}
