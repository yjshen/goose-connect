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
    pub unique: bool,
    nonzero: bool,
    pub nonnull: bool,
    pub volatile: bool,
    pub risk: bool,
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
    let n = match op {
        Op::One => 1,
        Op::Empty(columns) => {
            cols.extend(columns.iter().map(|(id, _)| (*id, Fact::default())));
            return SourceProperties { rows: Rows::exact(0), has_ordinal: false };
        }
        Op::Scan(scan) => {
            cols.extend(scan.columns.iter().map(|c| (c.id, Fact::default())));
            return SourceProperties {
                rows: Rows { static_min_rows: 0, static_max_rows: u64::MAX },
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
                let vals = rows
                    .iter()
                    .map(|r| match &r[i].kind {
                        Kind::Lit(l) => integer(l),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>();
                let mut f = Fact { nonnull: rows.iter().all(|r| !r[i].nullable), ..Fact::default() };
                if let Some(v) = vals {
                    f.unique = v.iter().collect::<HashSet<_>>().len() == v.len();
                    f.range = v.iter().min().zip(v.iter().max()).map(|(a, b)| (*a, *b));
                }
                f.nonzero = f.range.is_some_and(|(l, h)| l > 0 || h < 0);
                cols.insert(*id, f);
            }
            rows.len() as u64
        }
        Op::Local { rows, columns, .. } => {
            cols.extend(columns.iter().map(|id| (*id, Fact::default())));
            *rows
        }
        _ => unreachable!("not a source"),
    };
    SourceProperties { rows: Rows::exact(n), has_ordinal: true }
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
