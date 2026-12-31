//! Conservative numeric domains and column provenance for stage pipelines.
use super::place::range_rows;
use crate::ir::{DataType as T, Literal as L};
use crate::logical::*;
use crate::scalar::{Func as F, Stability};
use crate::types;
use std::collections::{HashMap, HashSet};

pub(super) type Columns = HashMap<Id, Fact>;
type Interval = (i128, i128);

// O(1) compositional summaries of integral Add/Mul chains so Catalyst's
// ReorderAssociativeOperator, Add/Multiply canonicalization, and branch
// pushdown hazards survive Project, Set, Join, and conditional boundaries
// without exponential DAG traversal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AddChain {
    pub neg: i128,
    pub pos: i128,
    pub non_legacy: bool,
    pub safe: bool,
    // Some((id, mode)) iff every flattened leaf is the exact same non-volatile
    // Ref(id) combined solely by same-mode Add (never merged across branches
    // or identity wrappers). Any parenthesization of v + v + ... + v has
    // identical overflow behavior.
    pub same_atom: Option<(Id, Mode)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MulChain {
    pub mag: u128,
    pub non_legacy: bool,
    pub safe: bool,
    // Some((id, mode)) iff every flattened leaf is the exact same non-volatile
    // Ref(id) combined solely by same-mode Mul (never merged across branches
    // or identity wrappers). Any parenthesization of v * v * ... * v has
    // identical overflow behavior.
    pub same_atom: Option<(Id, Mode)>,
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Fact {
    pub range: Option<Interval>,
    // Only a materialized, successful value contributes to SUM or AVG.
    // This bound never licenses eliding a scalar failure.
    contribution: Option<Interval>,
    // Preserve numeric provenance separately from scalar integer intervals.
    // A rounded floating cast must never prove integral arithmetic safe.
    integer_origin: Option<Interval>,
    decimal_magnitude: Option<u128>,
    zero_safe: bool,
    integral_text: bool,
    // Produced (through renames) by a widening cast that rounds. Spark can
    // drop it below a later cast (SimplifyCasts), even through a set.
    pub lossy_cast: bool,
    pub add: Option<AddChain>,
    pub mul: Option<MulChain>,
    pub float_add: bool,
    pub float_mul: bool,
    pub unique: bool,
    pub group_key: Option<Id>,
    nonzero: bool,
    pub nonnull: bool,
    pub volatile: bool,
    pub risk: bool,
    // Unlike pending evaluation risk, COUNT needs to know whether any
    // producer could fail even after a sort or filter has forced its slot.
    pub partial: bool,
    // Extracted siblings or a parent and child can fail on different rows.
    pub competing: bool,
    // Track dependencies through slots even when a call is no longer foldable.
    pub input_independent: bool,
    // Expression is NULL, contains an unfolded nullable constant, or propagates one.
    pub may_fold_null: bool,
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
    integral_domain(t).is_some_and(|(min, max)| lo >= min && hi <= max)
}

pub(super) struct SourceProperties {
    pub rows: Rows,
    pub has_ordinal: bool,
}

fn merge_add(arms: &[Fact]) -> Option<AddChain> {
    if !arms.iter().any(|c| c.add.is_some()) {
        return None;
    }
    let (mut neg, mut pos, mut non_legacy, mut safe) = (0i128, 0i128, false, true);
    for c in arms {
        if let Some(ch) = c.add {
            neg = neg.min(ch.neg);
            pos = pos.max(ch.pos);
            non_legacy |= ch.non_legacy;
            safe &= ch.safe;
        } else if let Some((lo, hi)) = c.range {
            neg = neg.min(lo.min(0));
            pos = pos.max(hi.max(0));
        } else {
            non_legacy = true;
            safe = false;
        }
    }
    Some(AddChain { neg, pos, non_legacy, safe, same_atom: None })
}

fn merge_mul(arms: &[Fact]) -> Option<MulChain> {
    if !arms.iter().any(|c| c.mul.is_some()) {
        return None;
    }
    let (mut mag, mut non_legacy, mut safe) = (1u128, false, true);
    for c in arms {
        if let Some(ch) = c.mul {
            mag = mag.max(ch.mag);
            non_legacy |= ch.non_legacy;
            safe &= ch.safe;
        } else if let Some((lo, hi)) = c.range {
            mag = mag.max(lo.unsigned_abs().max(hi.unsigned_abs()).max(1));
        } else {
            non_legacy = true;
            safe = false;
        }
    }
    Some(MulChain { mag, non_legacy, safe, same_atom: None })
}

// Propagate an inner AddChain across a wrapping arithmetic op that Catalyst
// could either eliminate across multiple rounds (e.g. * -1 * -1 => * 1) or
// keep intact. Both the inner chain and the outer op's full result range are
// merged so neither path can be underestimated.
fn wrap_add(inputs: &[Fact], result: Option<Interval>) -> Option<AddChain> {
    let mut ch = merge_add(inputs)?;
    match result {
        Some((lo, hi)) => {
            ch.neg = ch.neg.min(lo.min(0));
            ch.pos = ch.pos.max(hi.max(0));
        }
        None => {
            ch.non_legacy = true;
            ch.safe = false;
        }
    }
    Some(ch)
}

fn wrap_mul(inputs: &[Fact], result: Option<Interval>) -> Option<MulChain> {
    let mut ch = merge_mul(inputs)?;
    match result {
        Some((lo, hi)) => {
            ch.mag = ch.mag.max(lo.unsigned_abs().max(hi.unsigned_abs()).max(1));
        }
        None => {
            ch.non_legacy = true;
            ch.safe = false;
        }
    }
    Some(ch)
}

fn may_be_zero(arg: &Expr, c: &Fact) -> bool {
    match &arg.kind {
        Kind::Lit(L::Float(v)) => *v == 0.0,
        Kind::Lit(L::Double(v)) => *v == 0.0,
        _ => !c.nonzero,
    }
}

fn may_be_one(arg: &Expr, c: &Fact) -> bool {
    match &arg.kind {
        Kind::Lit(L::Float(v)) => *v == 1.0,
        Kind::Lit(L::Double(v)) => *v == 1.0,
        _ => c.range.is_none_or(|(lo, hi)| lo <= 1 && 1 <= hi),
    }
}

// A set defines new columns. Only facts true for both inputs survive;
// uniqueness, grouping, and evaluation dependencies are domain-local.
pub(super) fn union_column(a: Fact, b: Fact, nullable: bool) -> Fact {
    let hull = |a: Interval, b: Interval| (a.0.min(b.0), a.1.max(b.1));
    let arms = [a, b];
    Fact {
        range: a.range.zip(b.range).map(|(a, b)| hull(a, b)),
        integer_origin: a.integer_origin.zip(b.integer_origin).map(|(a, b)| hull(a, b)),
        decimal_magnitude: a.decimal_magnitude.zip(b.decimal_magnitude).map(|(a, b)| a.max(b)),
        zero_safe: a.zero_safe && b.zero_safe,
        nonzero: a.nonzero && b.nonzero,
        nonnull: !nullable,
        lossy_cast: a.lossy_cast || b.lossy_cast,
        add: merge_add(&arms),
        mul: merge_mul(&arms),
        float_add: a.float_add || b.float_add,
        float_mul: a.float_mul || b.float_mul,
        ..Fact::default()
    }
}

// Non-null value facts survive across a join boundary because every non-null
// output value still originates from the child. On a NULL-padded outer side,
// nonnull is cleared. Uniqueness, grouping, constants and evaluation
// dependencies are domain-local and start fresh above the join.
pub(super) fn join_column(f: Fact, padded: bool) -> Fact {
    Fact {
        range: f.range,
        integer_origin: f.integer_origin,
        decimal_magnitude: f.decimal_magnitude,
        zero_safe: f.zero_safe,
        integral_text: f.integral_text,
        nonzero: f.nonzero,
        nonnull: f.nonnull && !padded,
        lossy_cast: f.lossy_cast,
        add: f.add.map(|ch| AddChain { same_atom: None, ..ch }),
        mul: f.mul.map(|ch| MulChain { same_atom: None, ..ch }),
        float_add: f.float_add,
        float_mul: f.float_mul,
        ..Fact::default()
    }
}

#[cfg(test)]
pub(super) fn source(leaf: &Leaf, cols: &mut Columns) -> SourceProperties {
    input(leaf, cols, false)
}

pub(super) fn input(leaf: &Leaf, cols: &mut Columns, aggregating: bool) -> SourceProperties {
    let n = match leaf {
        Leaf::One => 1,
        Leaf::Empty(columns) => {
            cols.extend(columns.iter().map(|(id, _)| (*id, Fact::default())));
            return SourceProperties { rows: Rows::exact(0), has_ordinal: false };
        }
        Leaf::Scan(scan) => {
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
        Leaf::Range { id, start, end, step, .. } => {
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
        Leaf::Values { rows, columns, .. } => {
            for (i, id) in columns.iter().enumerate() {
                let mut f = Fact { nonnull: rows.iter().all(|r| !r[i].nullable), ..Fact::default() };
                if aggregating && types::is_fractional(&rows[0][i].ty) {
                    f.zero_safe = true;
                    f.integer_origin = Some((0, 0));
                    for x in rows.iter().map(|row| &row[i]) {
                        if matches!(x.kind, Kind::Lit(L::Null(_))) {
                            continue;
                        }
                        let cell = infer(x, &Columns::new());
                        f.zero_safe &= cell.nonzero || cell.zero_safe;
                        f.integer_origin = f
                            .integer_origin
                            .zip(cell.integer_origin)
                            .map(|((l, h), (a, b))| (l.min(a), h.max(b)));
                    }
                }
                if aggregating && matches!(rows[0][i].ty, T::Decimal(..)) {
                    f.decimal_magnitude = rows.iter().try_fold(0u128, |max, r| {
                        Some(max.max(infer(&r[i], &Columns::new()).decimal_magnitude?))
                    });
                }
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
        Leaf::Local { rows, columns, ranges, .. } => {
            for (id, range) in columns.iter().zip(ranges) {
                let mut fact = Fact::default();
                if aggregating {
                    match *range {
                        LocalBounds::Values(l, h) => fact.range = Some((l.into(), h.into())),
                        LocalBounds::NoFloatZero => fact.zero_safe = true,
                        LocalBounds::DecimalMagnitude(n) => fact.decimal_magnitude = Some(n),
                        LocalBounds::Unknown | LocalBounds::AllNull => {}
                    }
                }
                cols.insert(*id, fact);
            }
            *rows
        }
    };
    SourceProperties { rows: Rows::exact(n), has_ordinal: true }
}

pub(super) fn placed(x: &Expr, cols: &Columns) -> Fact {
    let mut f = infer(x, cols);
    f.risk = false;
    let mut body = x;
    while let Kind::Guard(_, _, child) = &body.kind {
        body = child;
    }
    if let Kind::Call(b, args) = &body.kind
        && matches!(b.def.id, F::Quotient | F::Rem)
        && types::is_integral(&args[1].ty)
        && let Some((l, h)) = infer(&args[0], cols).range
    {
        let magnitude = l.abs().max(h.abs());
        f.contribution = Some((-magnitude, magnitude));
    }
    f
}

fn integral_domain(t: &T) -> Option<Interval> {
    let bits = match t {
        T::Byte => 8,
        T::Short => 16,
        T::Int => 32,
        T::Long => 64,
        _ => return None,
    };
    let half = 1i128 << (bits - 1);
    Some((-half, half - 1))
}

fn exact_double(n: u64, (l, h): Interval) -> bool {
    n <= 1 << 53 && l <= h && i128::from(n) * l.abs().max(h.abs()) <= 1 << 53
}

// None is reserved for total aggregate signatures. Missing evidence for any
// other signature is an error, both at placement and on independent replay.
pub(super) fn proof(call: &AggCall, rows: Rows, cols: &Columns) -> Result<Option<AggProof>> {
    let unproved = || crate::unsupported("aggregate-call", "unproved aggregate bounds");
    let arg = call.arg.as_ref();
    if call.func.signature(arg) != Some((call.ty.clone(), call.nullable)) {
        return Err(unproved());
    }
    let n = rows.static_max_rows;
    let input = arg.map(|x| infer(x, cols)).unwrap_or_default();
    let evidence = match (call.func, arg.map(|x| &x.ty), &call.ty) {
        (AggFunc::CountStar | AggFunc::Count, _, T::Long) => return Ok(None),
        (AggFunc::Min | AggFunc::Max, _, ty) => {
            if !types::is_fractional(ty) {
                return Ok(None);
            }
            if n > 1 && !input.nonzero && !input.zero_safe {
                return Err(unproved());
            }
            AggProof::FloatExtremum { rows: n }
        }
        (AggFunc::Sum, Some(T::Decimal(p, _)), T::Decimal(precision, _)) => {
            let magnitude = input.decimal_magnitude.unwrap_or_else(|| 10u128.pow((*p).into()) - 1);
            // Spark DecimalAggregates can remove a scale-preserving widening
            // cast and sum unscaled values in a Long. Cover both accumulators
            // without depending on whether placement split the cast into slots.
            let max = (10u128.pow((*precision).into()) - 1).min(i64::MAX as u128);
            if n == u64::MAX || n > 0 && magnitude > max / u128::from(n) {
                return Err(unproved());
            }
            AggProof::DecimalSum { rows: n, magnitude, precision: *precision }
        }
        (AggFunc::Sum | AggFunc::Avg, Some(T::Float | T::Double), T::Double) => {
            let integer_origin = if n <= 2 {
                None
            } else {
                Some(input.integer_origin.filter(|r| exact_double(n, *r)).ok_or_else(unproved)?)
            };
            if call.func == AggFunc::Sum {
                AggProof::DoubleSum { rows: n, integer_origin }
            } else {
                AggProof::DoubleAvg { rows: n, integer_origin }
            }
        }
        (AggFunc::Sum | AggFunc::Avg, Some(t), _) if types::is_integral(t) => {
            let interval = if n == 0 || matches!(arg.unwrap().kind, Kind::Lit(L::Null(_))) {
                (0, 0)
            } else {
                input.range.or(input.contribution).or_else(|| integral_domain(t)).ok_or_else(unproved)?
            };
            let (l, h) = interval;
            if n == u64::MAX || l > h || !fits(t, interval) {
                return Err(unproved());
            }
            // Even the i64 endpoints times a u64 count fit in i128.
            let count = i128::from(n);
            match call.func {
                AggFunc::Sum if fits(&T::Long, (count * l.min(0), count * h.max(0))) => {
                    AggProof::IntSum { rows: n, interval }
                }
                AggFunc::Avg if exact_double(n, interval) => AggProof::IntAvg { rows: n, interval },
                _ => return Err(unproved()),
            }
        }
        _ => return Err(unproved()),
    };
    Ok(Some(evidence))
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
        // The physical grouping key canonicalizes both zero signs and NaNs.
        f.zero_safe |= types::is_fractional(&x.ty);
        f.risk = false;
        f.partial = false;
        f.competing = false;
        // PullOutGroupingExpressions gives an outer cast an attribute operand.
        f.lossy_cast = false;
        out.insert(*id, f);
    }
    for (id, c) in calls {
        let input = c.arg.as_ref().map(|x| infer(x, cols)).unwrap_or_default();
        let range = match c.func {
            AggFunc::CountStar | AggFunc::Count => {
                (rows.static_max_rows <= i64::MAX as u64).then_some((0, i128::from(rows.static_max_rows)))
            }
            AggFunc::Min | AggFunc::Max => input.range,
            AggFunc::Sum => match proof(c, rows, cols) {
                Ok(Some(AggProof::IntSum { rows, interval: (l, h) })) => {
                    let n = i128::from(rows);
                    Some((n * l.min(0), n * h.max(0)))
                }
                // Normalization can precede proof admission. Never infer an
                // integer interval for a partial or non-integral reduction.
                _ => None,
            },
            AggFunc::Avg => None,
        };
        let volatile = input.volatile || c.filter.as_ref().is_some_and(|p| infer(p, cols).volatile);
        let mut fact = Fact { range, nonnull: !c.nullable, volatile, ..Fact::default() };
        if matches!(c.func, AggFunc::Min | AggFunc::Max) {
            fact.zero_safe = input.zero_safe;
            fact.nonzero = input.nonzero;
            fact.integer_origin = input.integer_origin;
            fact.decimal_magnitude = input.decimal_magnitude;
        }
        out.insert(*id, fact);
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
            }
        }
        Kind::Lit(l) => {
            let is_null = matches!(l, L::Null(_));
            f.nonnull = !is_null;
            f.may_fold_null = is_null;
            f.constant = true;
            f.input_independent = true;
            f.range = integer(l).map(|n| (n, n));
            f.decimal_magnitude = match l {
                L::Decimal { value, .. } => Some(value.unsigned_abs()),
                L::Null(T::Decimal(..)) => Some(0),
                _ => None,
            };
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
            f.may_fold_null |= cols.get(c).is_some_and(|v| v.may_fold_null);
        }
        Kind::Call(b, args) => {
            let op = b.def.id;
            let a: Vec<_> = args.iter().map(|x| infer(x, cols)).collect();
            f.volatile = b.def.stability == Stability::Volatile || a.iter().any(|c| c.volatile);
            f.constant = b.foldable;
            f.input_independent = a.iter().all(|c| c.input_independent);
            f.may_fold_null = (f.input_independent && !f.nonnull) || a.iter().any(|c| c.may_fold_null);
            // Intermediates fit i128 because child domains always fit i64.
            f.range = interval(op, &a).filter(|r| fits(&e.ty, *r));
            if op == F::Cast && types::is_fractional(&e.ty) {
                let src = &args[0].ty;
                if types::is_integral(src) {
                    let limit = 1i128 << if e.ty == T::Float { 24 } else { 53 };
                    f.integer_origin = a[0]
                        .range
                        .or_else(|| integral_domain(src))
                        .filter(|(l, h)| *l >= -limit && *h <= limit);
                    f.nonzero = a[0].nonzero;
                    f.zero_safe = true;
                } else if matches!(src, T::Decimal(..)) {
                    f.zero_safe = true;
                } else if src == &T::Float && e.ty == T::Double || src == &e.ty {
                    f.nonzero = a[0].nonzero;
                    f.zero_safe = a[0].zero_safe;
                    f.integer_origin = a[0].integer_origin;
                }
            }
            if op == F::Cast
                && let T::Decimal(_, scale) = e.ty
            {
                let bound = match args[0].ty {
                    T::Decimal(_, s) => a[0].decimal_magnitude.map(|m| (m, s)),
                    _ => a[0].range.map(|(l, h)| (l.unsigned_abs().max(h.unsigned_abs()), 0)),
                };
                if let Some((m, s)) = bound
                    && scale >= s
                {
                    f.decimal_magnitude =
                        10u128.checked_pow((scale - s) as u32).and_then(|v| m.checked_mul(v));
                }
            }
            f.integral_text = op == F::Cast && e.ty == T::String && types::is_integral(&args[0].ty);
            f.lossy_cast = match op {
                F::Cast => {
                    (types::is_fractional(&e.ty)
                        && types::can_upcast(&args[0].ty, &e.ty)
                        && args[0].ty != e.ty
                        && matches!(
                            (&args[0].ty, &e.ty),
                            (T::Long, _) | (T::Int, T::Float) | (T::Decimal(..), _)
                        ))
                        || (args[0].ty == e.ty && a[0].lossy_cast)
                }
                F::Positive | F::Coalesce | F::If | F::CaseWhen => {
                    a.iter().any(|c| c.lossy_cast)
                }
                _ => false,
            };
            let safe = match op {
                F::Cast if e.ty == T::Long && a[0].integral_text => true,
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
            let own_failure = b.fallible && !safe;
            let failures = usize::from(own_failure) + a.iter().filter(|c| c.partial).count();
            f.risk = own_failure || a.iter().any(|c| c.risk);
            f.partial = failures > 0;
            f.competing = failures > 1 || a.iter().any(|c| c.competing);
            if f.risk {
                f.range = None;
            }
            match op {
                F::Positive => {
                    f.add = a[0].add;
                    f.mul = a[0].mul;
                    f.float_add = a[0].float_add;
                    f.float_mul = a[0].float_mul;
                }
                F::Negative => {
                    if types::is_integral(&e.ty) {
                        f.add = wrap_add(&[a[0]], f.range);
                        f.mul = wrap_mul(&[a[0]], f.range);
                    }
                    f.float_add = a[0].float_add;
                    f.float_mul = a[0].float_mul;
                }
                F::Cast if args[0].ty == e.ty => {
                    f.add = a[0].add.map(|ch| AddChain { same_atom: None, ..ch });
                    f.mul = a[0].mul.map(|ch| MulChain { same_atom: None, ..ch });
                    f.float_add = a[0].float_add;
                    f.float_mul = a[0].float_mul;
                }
                F::If | F::CaseWhen | F::Coalesce => {
                    let arms: Vec<Fact> = match op {
                        F::Coalesce => a.clone(),
                        F::If => a.get(1..).unwrap_or(&[]).to_vec(),
                        F::CaseWhen => {
                            let last = a.len().saturating_sub(1);
                            a.iter()
                                .enumerate()
                                .filter(|&(i, _)| i % 2 == 1 || (a.len() % 2 == 1 && i == last))
                                .map(|(_, c)| *c)
                                .collect()
                        }
                        _ => vec![],
                    };
                    f.add = merge_add(&arms);
                    f.mul = merge_mul(&arms);
                    f.float_add = arms.iter().any(|c| c.float_add);
                    f.float_mul = arms.iter().any(|c| c.float_mul);
                }
                F::Sub if a.len() == 2 && args[0] != args[1] => {
                    if types::is_integral(&e.ty) {
                        f.add = wrap_add(&[a[0], a[1]], f.range);
                        f.mul = wrap_mul(&[a[0], a[1]], f.range);
                    }
                    if may_be_zero(&args[1], &a[1]) {
                        f.float_add = a[0].float_add;
                        f.float_mul = a[0].float_mul;
                    }
                }
                F::Div | F::Quotient if a.len() == 2 && args[0] != args[1] => {
                    if types::is_integral(&e.ty) {
                        f.add = wrap_add(&[a[0]], f.range);
                        f.mul = wrap_mul(&[a[0]], f.range);
                    }
                    if may_be_one(&args[1], &a[1]) {
                        f.float_add = a[0].float_add;
                        f.float_mul = a[0].float_mul;
                    }
                }
                F::Add if a.len() == 2 && types::is_fractional(&e.ty) => {
                    f.float_add = true;
                    if args[0] != args[1] {
                        if may_be_zero(&args[1], &a[1]) {
                            f.float_mul |= a[0].float_mul;
                        }
                        if may_be_zero(&args[0], &a[0]) {
                            f.float_mul |= a[1].float_mul;
                        }
                    }
                }
                F::Mul if a.len() == 2 && types::is_fractional(&e.ty) => {
                    f.float_mul = true;
                    if args[0] != args[1] {
                        if may_be_one(&args[1], &a[1]) {
                            f.float_add |= a[0].float_add;
                        }
                        if may_be_one(&args[0], &a[0]) {
                            f.float_add |= a[1].float_add;
                        }
                    }
                }
                F::Add if a.len() == 2 && types::is_integral(&e.ty) => {
                    let (min_b, max_b) = integral_domain(&e.ty).unwrap();
                    let mode = b.params.mode(&b.ctx);
                    let mode_nl = mode != Mode::Legacy;
                    let side = |arg: &Expr, c: &Fact| {
                        if arg.foldable() {
                            match c.range {
                                Some((lo, hi)) => AddChain {
                                    neg: lo.min(0),
                                    pos: hi.max(0),
                                    non_legacy: false,
                                    safe: true,
                                    same_atom: None,
                                },
                                None => AddChain {
                                    neg: 0,
                                    pos: 0,
                                    non_legacy: false,
                                    safe: false,
                                    same_atom: None,
                                },
                            }
                        } else if let Some(ch) = c.add {
                            ch
                        } else {
                            let same_atom =
                                (!c.volatile).then(|| arg.id().map(|id| (id, mode))).flatten();
                            match c.range {
                                Some((lo, hi)) => AddChain {
                                    neg: lo.min(0),
                                    pos: hi.max(0),
                                    non_legacy: false,
                                    safe: true,
                                    same_atom,
                                },
                                None => AddChain {
                                    neg: 0,
                                    pos: 0,
                                    non_legacy: false,
                                    safe: false,
                                    same_atom,
                                },
                            }
                        }
                    };
                    let c0 = side(&args[0], &a[0]);
                    let c1 = side(&args[1], &a[1]);
                    let neg = c0.neg.checked_add(c1.neg);
                    let pos = c0.pos.checked_add(c1.pos);
                    let safe = c0.safe
                        && c1.safe
                        && neg.is_some_and(|n| n >= min_b)
                        && pos.is_some_and(|p| p <= max_b);
                    let same_atom = match (c0.same_atom, c1.same_atom) {
                        (Some((id0, m0)), Some((id1, m1)))
                            if id0 == id1 && m0 == mode && m1 == mode =>
                        {
                            Some((id0, mode))
                        }
                        _ => None,
                    };
                    f.add = Some(AddChain {
                        neg: neg.unwrap_or(i128::MIN),
                        pos: pos.unwrap_or(i128::MAX),
                        non_legacy: c0.non_legacy || c1.non_legacy || mode_nl,
                        safe,
                        same_atom,
                    });
                    // Multi-round reassociation (e.g. + 1 + (-1)) can collapse
                    // an outer Add to 0, exposing an inner MulChain; merge with
                    // f.range so the uncollapsed value is never underestimated.
                    if args[0] != args[1] {
                        f.mul = wrap_mul(&[a[0], a[1]], f.range);
                    }
                }
                F::Mul if a.len() == 2 && types::is_integral(&e.ty) => {
                    let (_, max_b) = integral_domain(&e.ty).unwrap();
                    let mode = b.params.mode(&b.ctx);
                    let mode_nl = mode != Mode::Legacy;
                    let side = |arg: &Expr, c: &Fact| {
                        if arg.foldable() {
                            match c.range {
                                Some((lo, hi)) => MulChain {
                                    mag: lo.unsigned_abs().max(hi.unsigned_abs()).max(1),
                                    non_legacy: false,
                                    safe: true,
                                    same_atom: None,
                                },
                                None => MulChain {
                                    mag: 0,
                                    non_legacy: false,
                                    safe: false,
                                    same_atom: None,
                                },
                            }
                        } else if let Some(ch) = c.mul {
                            ch
                        } else {
                            let same_atom =
                                (!c.volatile).then(|| arg.id().map(|id| (id, mode))).flatten();
                            match c.range {
                                Some((lo, hi)) => MulChain {
                                    mag: lo.unsigned_abs().max(hi.unsigned_abs()).max(1),
                                    non_legacy: false,
                                    safe: true,
                                    same_atom,
                                },
                                None => MulChain {
                                    mag: 0,
                                    non_legacy: false,
                                    safe: false,
                                    same_atom,
                                },
                            }
                        }
                    };
                    let c0 = side(&args[0], &a[0]);
                    let c1 = side(&args[1], &a[1]);
                    let mag = c0.mag.checked_mul(c1.mag);
                    let safe = c0.safe && c1.safe && mag.is_some_and(|m| m <= max_b as u128);
                    let same_atom = match (c0.same_atom, c1.same_atom) {
                        (Some((id0, m0)), Some((id1, m1)))
                            if id0 == id1 && m0 == mode && m1 == mode =>
                        {
                            Some((id0, mode))
                        }
                        _ => None,
                    };
                    f.mul = Some(MulChain {
                        mag: mag.unwrap_or(u128::MAX),
                        non_legacy: c0.non_legacy || c1.non_legacy || mode_nl,
                        safe,
                        same_atom,
                    });
                    // Multi-round reassociation (e.g. * -1 * -1) can collapse
                    // an outer Mul to 1, exposing an inner AddChain; merge with
                    // f.range so the uncollapsed value is never underestimated.
                    // Multiplication by a known-zero other operand annihilates
                    // to 0/NULL and can never collapse to * 1.
                    if args[0] != args[1] {
                        let mut exposed = vec![];
                        if a[1].range != Some((0, 0)) && a[0].add.is_some() {
                            exposed.push(a[0]);
                        }
                        if a[0].range != Some((0, 0)) && a[1].add.is_some() {
                            exposed.push(a[1]);
                        }
                        if !exposed.is_empty() {
                            f.add = wrap_add(&exposed, f.range);
                        }
                    }
                }
                _ => {}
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
