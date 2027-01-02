//! Spark 4.3.0 window expression resolution and validation.
//!
//! Resolves `OVER (...)` specifications (ranking, distribution, offset, value,
//! and framed aggregate window functions), validates Spark required/default
//! frames, and lowers extracted window specs into stage-level `Op::Window`
//! operators before final projection.

use super::*;

pub(super) fn contains(e: &E) -> bool {
    match e {
        E::Window { .. } => true,
        E::Function { args, filter, .. } => {
            args.iter().chain(filter.as_deref()).any(contains)
        }
        E::Alias { expr, .. }
        | E::MultiAlias { expr, .. }
        | E::Cast { expr, .. }
        | E::InSubquery { expr, .. }
        | E::NamedArg { value: expr, .. } => contains(expr),
        // Do not descend across subquery boundaries.
        E::Literal(_)
        | E::Interval(_)
        | E::Column { .. }
        | E::Star { .. }
        | E::ScalarSubquery(_)
        | E::Exists { .. }
        // A lambda body is not part of the SELECT's window scope.
        | E::Lambda { .. }
        | E::LambdaVar(_) => false,
    }
}

pub(super) struct ExtractedWindow {
    pub id: Id,
    pub partition: Vec<Expr>,
    pub order: Vec<WindowSortKey>,
    pub call: WindowCall,
}

fn format_bound_sql(b: ir::FrameBound, is_lower: bool) -> String {
    match b {
        ir::FrameBound::Unbounded => {
            if is_lower {
                "UNBOUNDED PRECEDING".into()
            } else {
                "UNBOUNDED FOLLOWING".into()
            }
        }
        ir::FrameBound::CurrentRow => "CURRENT ROW".into(),
        ir::FrameBound::Offset { value, scale, preceding, .. } => {
            let mag = if preceding { -value } else { value };
            let num = if scale == 0 {
                mag.to_string()
            } else {
                types::decimal_str(mag, scale)
            };
            if preceding {
                format!("{num} PRECEDING")
            } else {
                format!("{num} FOLLOWING")
            }
        }
    }
}

fn format_frame_sql(f: &WindowFrame) -> String {
    match f {
        WindowFrame::Rows { start, end } => {
            format!("ROWS BETWEEN {} AND {}", fmt_row_bound(*start), fmt_row_bound(*end))
        }
        WindowFrame::Range { start, end } => {
            format!("RANGE BETWEEN {} AND {}", fmt_range_bound(start), fmt_range_bound(end))
        }
    }
}

fn fmt_row_bound(b: RowBound) -> String {
    match b {
        RowBound::UnboundedPreceding => "UNBOUNDED PRECEDING".into(),
        RowBound::Preceding(n) => format!("{n} PRECEDING"),
        RowBound::CurrentRow => "CURRENT ROW".into(),
        RowBound::Following(n) => format!("{n} FOLLOWING"),
        RowBound::UnboundedFollowing => "UNBOUNDED FOLLOWING".into(),
    }
}

fn fmt_range_bound(b: &RangeBound) -> String {
    match b {
        RangeBound::UnboundedPreceding => "UNBOUNDED PRECEDING".into(),
        RangeBound::Preceding(o) => format!("{} PRECEDING", fmt_range_offset(o)),
        RangeBound::CurrentRow => "CURRENT ROW".into(),
        RangeBound::Following(o) => format!("{} FOLLOWING", fmt_range_offset(o)),
        RangeBound::UnboundedFollowing => "UNBOUNDED FOLLOWING".into(),
    }
}

fn fmt_range_offset(o: &RangeOffset) -> String {
    match o {
        RangeOffset::Exact { value, scale } => {
            if *scale == 0 {
                value.to_string()
            } else {
                types::decimal_str(*value, *scale)
            }
        }
    }
}

fn is_rows_unbounded_to_current(f: &ir::WindowFrame) -> bool {
    !f.range
        && matches!(f.lower, ir::FrameBound::Unbounded)
        && matches!(f.upper, ir::FrameBound::CurrentRow)
}

fn is_range_unbounded_to_current(f: &ir::WindowFrame) -> bool {
    f.range
        && matches!(f.lower, ir::FrameBound::Unbounded)
        && matches!(f.upper, ir::FrameBound::CurrentRow)
}

fn frame_offset_spark_type(ty: ir::FrameOffsetType) -> String {
    match ty {
        ir::FrameOffsetType::Byte => "TINYINT".into(),
        ir::FrameOffsetType::Short => "SMALLINT".into(),
        ir::FrameOffsetType::Int => "INT".into(),
        ir::FrameOffsetType::Long => "BIGINT".into(),
        ir::FrameOffsetType::Decimal(p, s) => format!("DECIMAL({p},{s})"),
    }
}

fn lower_row_bound(
    b: ir::FrameBound,
    is_lower: bool,
    frame_sql: &str,
) -> Result<RowBound> {
    Ok(match b {
        ir::FrameBound::Unbounded => {
            if is_lower {
                RowBound::UnboundedPreceding
            } else {
                RowBound::UnboundedFollowing
            }
        }
        ir::FrameBound::CurrentRow => RowBound::CurrentRow,
        ir::FrameBound::Offset { value, scale, ty, .. } => {
            if ty != ir::FrameOffsetType::Int || scale != 0 {
                let location = if is_lower { "lower" } else { "upper" };
                return Err(analysis(
                    "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_UNACCEPTED_TYPE",
                    [
                        format!(r#""{frame_sql}""#),
                        location.into(),
                        format!(r#""{}""#, frame_offset_spark_type(ty)),
                        r#""INT""#.into(),
                    ],
                ));
            }
            if value == 0 {
                RowBound::CurrentRow
            } else if value < 0 {
                let n = u64::try_from(value.unsigned_abs())
                    .map_err(|_| unsupported("window-call", "ROWS frame offset out of range"))?;
                RowBound::Preceding(n)
            } else {
                let n = u64::try_from(value)
                    .map_err(|_| unsupported("window-call", "ROWS frame offset out of range"))?;
                RowBound::Following(n)
            }
        }
    })
}

fn lower_range_bound(b: ir::FrameBound, is_lower: bool) -> Result<RangeBound> {
    Ok(match b {
        ir::FrameBound::Unbounded => {
            if is_lower {
                RangeBound::UnboundedPreceding
            } else {
                RangeBound::UnboundedFollowing
            }
        }
        ir::FrameBound::CurrentRow => RangeBound::CurrentRow,
        ir::FrameBound::Offset { value, scale, .. } => {
            if value == 0 {
                RangeBound::CurrentRow
            } else if value < 0 {
                let mag = value
                    .checked_abs()
                    .ok_or_else(|| unsupported("window-call", "RANGE frame offset overflow"))?;
                RangeBound::Preceding(RangeOffset::Exact { value: mag, scale })
            } else {
                RangeBound::Following(RangeOffset::Exact { value, scale })
            }
        }
    })
}

fn row_bound_le(start: RowBound, end: RowBound) -> bool {
    use RowBound::*;
    match (start, end) {
        (UnboundedPreceding, _) | (_, UnboundedFollowing) => true,
        (UnboundedFollowing, _) | (_, UnboundedPreceding) => false,
        (Preceding(a), Preceding(b)) => a >= b,
        (Preceding(_), CurrentRow | Following(_)) => true,
        (CurrentRow, Preceding(_)) => false,
        (CurrentRow, CurrentRow | Following(_)) => true,
        (Following(_), Preceding(_) | CurrentRow) => false,
        (Following(a), Following(b)) => a <= b,
    }
}

fn range_offset_cmp(a: &RangeOffset, b: &RangeOffset) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (RangeOffset::Exact { value: va, scale: sa }, RangeOffset::Exact { value: vb, scale: sb }) => {
            let max_s = (*sa).max(*sb);
            let a_scaled = va.checked_mul(10i128.checked_pow((max_s - sa) as u32)?)?;
            let b_scaled = vb.checked_mul(10i128.checked_pow((max_s - sb) as u32)?)?;
            Some(a_scaled.cmp(&b_scaled))
        }
    }
}

fn range_bound_le(start: &RangeBound, end: &RangeBound) -> bool {
    use RangeBound::*;
    match (start, end) {
        (UnboundedPreceding, _) | (_, UnboundedFollowing) => true,
        (UnboundedFollowing, _) | (_, UnboundedPreceding) => false,
        (Preceding(a), Preceding(b)) => {
            range_offset_cmp(a, b).is_some_and(|o| o != std::cmp::Ordering::Less)
        }
        (Preceding(_), CurrentRow | Following(_)) => true,
        (CurrentRow, Preceding(_)) => false,
        (CurrentRow, CurrentRow | Following(_)) => true,
        (Following(_), Preceding(_) | CurrentRow) => false,
        (Following(a), Following(b)) => {
            range_offset_cmp(a, b).is_some_and(|o| o != std::cmp::Ordering::Greater)
        }
    }
}

fn convert_frame(f: &ir::WindowFrame, order: &[WindowSortKey], ansi: bool) -> Result<WindowFrame> {
    let lo_sql = format_bound_sql(f.lower, true);
    let hi_sql = format_bound_sql(f.upper, false);
    let frame_sql = format!(
        "{} BETWEEN {lo_sql} AND {hi_sql}",
        if f.range { "RANGE" } else { "ROWS" }
    );
    if !f.range {
        let start = lower_row_bound(f.lower, true, &frame_sql)?;
        let end = lower_row_bound(f.upper, false, &frame_sql)?;
        // Spark `SpecifiedWindowFrame.checkInputDataTypes`:
        // 1. Only (UnboundedFollowing, _) and (_, UnboundedPreceding) are INVALID_BOUND.
        // 2. When either bound is a SpecialFrameBoundary (incl. CurrentRow), the frame is
        //    valid in Spark (e.g. `CURRENT ROW AND 1 PRECEDING` is a valid empty frame).
        // 3. When BOTH bounds are value offsets and lower > upper, report WRONG_COMPARISON.
        let both_offsets = matches!(f.lower, ir::FrameBound::Offset { .. })
            && matches!(f.upper, ir::FrameBound::Offset { .. });
        if both_offsets && !row_bound_le(start, end) {
            return Err(analysis(
                "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_WRONG_COMPARISON",
                [format!(r#""{frame_sql}""#), "less than or equal".into()],
            ));
        }
        Ok(WindowFrame::Rows { start, end })
    } else {
        let start = lower_range_bound(f.lower, true)?;
        let end = lower_range_bound(f.upper, false)?;
        let is_unbounded_all = matches!(start, RangeBound::UnboundedPreceding)
            && matches!(end, RangeBound::UnboundedFollowing);
        if order.is_empty() && !is_unbounded_all {
            return Err(analysis(
                "DATATYPE_MISMATCH.RANGE_FRAME_WITHOUT_ORDER",
                [format!(r#""({frame_sql})""#)],
            ));
        }
        let has_offset = matches!(start, RangeBound::Preceding(_) | RangeBound::Following(_))
            || matches!(end, RangeBound::Preceding(_) | RangeBound::Following(_));
        if has_offset {
            if order.len() != 1 || !types::is_numeric(&order[0].expr.ty) {
                return Err(unsupported(
                    "window-call",
                    "RANGE offset frame requires a single numeric ORDER BY key",
                ));
            }
            let key_ty = &order[0].expr.ty;
            // Spark computes RANGE boundaries via floating-point Add/Subtract in the
            // ORDER BY key type (Binary32 Float / Binary64 Double rounding), whereas
            // GooseDB compares exact decimal deltas. Reject Float/Double cleanly until
            // Spark-exact range boundary arithmetic is implemented.
            if matches!(key_ty, T::Float | T::Double) {
                return Err(unsupported(
                    "window-call",
                    "RANGE offset frame on floating-point ORDER BY key",
                ));
            }
            let check_offset = |b: &RangeBound| -> Result<()> {
                let (RangeBound::Preceding(o @ RangeOffset::Exact { value, scale })
                | RangeBound::Following(o @ RangeOffset::Exact { value, scale })) = b
                else {
                    return Ok(());
                };
                if types::is_integral(key_ty) && *scale > 0 {
                    return Err(unsupported(
                        "window-call",
                        "fractional RANGE offset on integral ORDER BY key",
                    ));
                }
                if let T::Decimal(key_p, key_s) = key_ty {
                    if i32::from(*scale) > i32::from(*key_s) {
                        return Err(unsupported(
                            "window-call",
                            "RANGE offset scale exceeds Decimal ORDER BY key scale",
                        ));
                    }
                    let shift = (i32::from(*key_s) - i32::from(*scale)) as u32;
                    let limit = 10u128.pow(u32::from(*key_p)) - 1;
                    let scaled = 10u128
                        .checked_pow(shift)
                        .and_then(|m| value.unsigned_abs().checked_mul(m));
                    if scaled.is_none_or(|v| v > limit) {
                        if ansi {
                            let signed_str = if matches!(b, RangeBound::Preceding(_)) {
                                format!("-{}", fmt_range_offset(o))
                            } else {
                                fmt_range_offset(o)
                            };
                            return Err(crate::errors::frontend(
                                crate::errors::SparkExceptionKind::Arithmetic,
                                "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
                                [
                                    signed_str,
                                    key_p.to_string(),
                                    key_s.to_string(),
                                    crate::errors::ANSI.into(),
                                ],
                            ));
                        }
                        return Err(unsupported(
                            "window-call",
                            "RANGE offset overflows Decimal ORDER BY key",
                        ));
                    }
                }
                Ok(())
            };
            check_offset(&start)?;
            check_offset(&end)?;
        }
        let both_offsets = matches!(f.lower, ir::FrameBound::Offset { .. })
            && matches!(f.upper, ir::FrameBound::Offset { .. });
        if both_offsets && !range_bound_le(&start, &end) {
            return Err(analysis(
                "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_WRONG_COMPARISON",
                [format!(r#""{frame_sql}""#), "less than or equal".into()],
            ));
        }
        // In Spark, `RANGE BETWEEN CURRENT ROW AND n PRECEDING` (or `n FOLLOWING AND CURRENT ROW`)
        // matches NULL peers (NULL - n == NULL). We only lower empty-direction RANGE frames
        // when the ORDER BY key is statically non-nullable.
        if (matches!((&start, &end), (RangeBound::CurrentRow, RangeBound::Preceding(_)))
            || matches!((&start, &end), (RangeBound::Following(_), RangeBound::CurrentRow)))
            && order.iter().any(|k| k.expr.nullable)
        {
            return Err(unsupported(
                "window-call",
                "empty-direction RANGE frame on nullable ORDER BY key",
            ));
        }
        Ok(WindowFrame::Range { start, end })
    }
}

fn is_datetime(t: &T) -> bool {
    matches!(t, T::Date | T::Timestamp | T::TimestampNtz)
}

fn is_atomic(t: &T) -> bool {
    types::is_numeric(t) || is_datetime(t) || matches!(t, T::Boolean | T::String | T::Binary)
}

/// Spark 4.3.0 `AnsiTypeCoercion.implicitCast` / `TypeCoercion.implicitCast`
/// for `FrameLessOffsetWindowFunction.inputTypes(2) = TypeCollection(input.dataType, NullType)`.
fn can_implicit_cast_offset_default(from: &T, to: &T, ansi: bool) -> bool {
    if from == to || matches!(from, T::Null) {
        return true;
    }
    if matches!(to, T::Null) {
        return false;
    }
    if types::is_numeric(from) && types::is_numeric(to) {
        return true;
    }
    if is_datetime(from) && is_datetime(to) {
        return true;
    }
    if is_atomic(from) && matches!(to, T::String) {
        return true;
    }
    if matches!(from, T::String) {
        return if ansi {
            is_atomic(to)
        } else {
            types::is_numeric(to) || is_datetime(to) || matches!(to, T::Binary)
        };
    }
    false
}

fn eval_bool_literal(e: &Expr) -> Result<bool> {
    match &e.kind {
        Kind::Lit(L::Boolean(b)) => Ok(*b),
        _ => Err(unsupported("window-call", "ignoreNulls argument must be a boolean literal")),
    }
}

fn eval_strict_i32_literal(e: &Expr, call_sql: &str, arg_sql: &str) -> Result<i32> {
    match &e.kind {
        Kind::Lit(L::Int(v)) => Ok(*v),
        Kind::Lit(_) => Err(analysis(
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            [
                format!(r#""{call_sql}""#),
                "first".into(),
                r#""INT""#.into(),
                format!(r#""{arg_sql}""#),
                format!(r#""{}""#, types::spark_sql_type(&e.ty)),
            ],
        )),
        _ => Err(unsupported("window-call", "window offset/bucket argument must be an INT literal")),
    }
}

fn eval_lag_lead_offset(e: &Expr, call_sql: &str, arg_sql: &str) -> Result<i32> {
    match &e.kind {
        Kind::Lit(L::Int(v)) => Ok(*v),
        Kind::Lit(L::Long(v)) => {
            if i32::try_from(*v).is_err() {
                return Err(crate::errors::frontend(
                    crate::errors::SparkExceptionKind::Arithmetic,
                    "CAST_OVERFLOW",
                    [
                        format!("{v}L"),
                        r#""BIGINT""#.into(),
                        r#""INT""#.into(),
                        crate::errors::ANSI.into(),
                    ],
                ));
            }
            Err(analysis(
                "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                [
                    format!(r#""{call_sql}""#),
                    "second".into(),
                    r#""INT""#.into(),
                    format!(r#""{arg_sql}""#),
                    r#""BIGINT""#.into(),
                ],
            ))
        }
        Kind::Lit(_) => Err(analysis(
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            [
                format!(r#""{call_sql}""#),
                "second".into(),
                r#""INT""#.into(),
                format!(r#""{arg_sql}""#),
                format!(r#""{}""#, types::spark_sql_type(&e.ty)),
            ],
        )),
        _ => Err(unsupported("window-call", "lag/lead offset argument must be an INT literal")),
    }
}

impl Binder<'_> {
    /// Binds PARTITION BY and ORDER BY against the current stage scope.
    fn bind_window_spec(
        &mut self,
        spec: &ir::WindowSpec,
        mut group: Option<&mut aggregate::Grouping>,
    ) -> Result<(Vec<String>, Vec<Expr>, Vec<String>, Vec<WindowSortKey>)> {
        // Every key resolves, so a later key's resolution error
        // (`PARTITION BY randstr(-1) ORDER BY rand(1, 2)`) wins over an earlier one's check, and
        // an earlier key's check error over a later one's seed error.
        let partition = spec.partition.iter().map(|p| (p, "PARTITION BY"));
        let keys = partition.chain(spec.order.iter().map(|o| (&o.expr, "ORDER BY")));
        let mut keys = self.bind_in_order(keys, |this, (e, what)| {
            let (lbl, x) = this.scoped_expr(e, group.as_deref_mut())?;
            if !aggregate::key_type(&x.ty) && x.ty != T::Null {
                return Err(unsupported("window-call", format!("unsupported window {what} type")));
            }
            Ok((lbl, x))
        })?;
        let order = keys.split_off(spec.partition.len());
        let (part_labels, partition) = keys.into_iter().unzip();
        let (order_labels, order) = spec
            .order
            .iter()
            .zip(order)
            .map(|(o, (lbl, x))| {
                let first = o.nulls_first.unwrap_or(!o.desc);
                let dir = if o.desc { "DESC" } else { "ASC" };
                let nulls = if first { "NULLS FIRST" } else { "NULLS LAST" };
                (format!("{lbl} {dir} {nulls}"), WindowSortKey { expr: x, desc: o.desc, first })
            })
            .unzip();
        Ok((part_labels, partition, order_labels, order))
    }

    /// A window aggregate's argument. When it fails, the aggregate stays unresolved and
    /// `FunctionResolution` skips its FILTER checks, but it has resolved the functions inside
    /// the FILTER first, so an error of an earlier phase there comes first, as for a plain
    /// aggregate.
    fn window_agg_arg(
        &mut self,
        a: &E,
        filter: Option<&E>,
        mut group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, Expr)> {
        match self.scoped_expr(a, group.as_deref_mut()) {
            Err(e) if let Some(f) = filter && !contains(f) && !aggregate::contains(f) => {
                match self.defer_random(|t| t.scoped_expr(f, group.as_deref_mut())) {
                    (Err(fe), _) => Err(aggregate::pick(e, fe)),
                    _ => Err(e),
                }
            }
            result => result,
        }
    }

    pub(super) fn bind_window_expr(
        &mut self,
        function: &E,
        spec: &ir::WindowSpec,
        sql_ignore_nulls: Option<bool>,
        group: Option<&mut aggregate::Grouping>,
    ) -> Result<(String, ExtractedWindow)> {
        // CheckAnalysis checks the window function before its spec, so a seed error in the spec
        // waits for the function: it is deferred once the function has bound.
        let mut spec_seed = None;
        match (self.bind_window_call(function, spec, sql_ignore_nulls, group, &mut spec_seed), spec_seed) {
            // A spec seed error is CheckAnalysis' (rank 0), so the function's own error wins.
            (Err(e), Some(_)) => Err(e),
            (Ok(v), Some(s)) => match &mut self.random_errors {
                Some(slot) => {
                    aggregate::hold(slot, s);
                    Ok(v)
                }
                None => Err(s),
            },
            (result, None) => result,
        }
    }

    fn bind_window_call(
        &mut self,
        function: &E,
        spec: &ir::WindowSpec,
        sql_ignore_nulls: Option<bool>,
        mut group: Option<&mut aggregate::Grouping>,
        spec_seed: &mut Option<Status>,
    ) -> Result<(String, ExtractedWindow)> {
        if contains(function)
            || spec.partition.iter().any(contains)
            || spec.order.iter().any(|o| contains(&o.expr))
        {
            return Err(unsupported("window-call", "nested window function"));
        }
        let E::Function { name, args, distinct, filter } = function else {
            return Err(unsupported("window-call", "non-function window expression"));
        };
        if *distinct {
            return Err(unsupported("window-call", "DISTINCT in window function"));
        }

        let canon = name.to_ascii_lowercase();
        let is_agg_window = matches!(canon.as_str(), "count" | "min" | "max" | "sum" | "avg" | "mean");
        if filter.is_some() && !is_agg_window {
            return Err(unsupported("agg-filter", "FILTER on non-aggregate window function"));
        }
        // `FunctionResolution` resolves a `lag` / `lead` only once its arguments are, so an
        // argument's error (`lag(randstr(-1), ..)`) comes before the arity, which it checks
        // after the window spec's functions.
        let (arg_error, arity) = if matches!(canon.as_str(), "lag" | "lead") && args.len() > 4 {
            // Every argument resolves, so a later argument's resolution error
            // (`lag(randstr(-1), rand(1, 2), ..)`) wins over an earlier one's check.
            let bound =
                self.bind_in_order(args, |this, a| this.scoped_expr(a, group.as_deref_mut()).map(drop));
            match bound {
                Err(e) => (Some(e), None),
                Ok(_) => (
                    None,
                    Some(crate::errors::plain_analysis(
                        "WRONG_NUM_ARGS.WITHOUT_SUGGESTION",
                        [
                            format!("`{canon}`"),
                            "[0, 1, 2, 3, 4]".into(),
                            args.len().to_string(),
                            "https://spark.apache.org/docs/latest".into(),
                        ],
                    )),
                ),
            }
        } else {
            (None, None)
        };
        let (bound, seed) = self.defer_random(|this| this.bind_window_spec(spec, group.as_deref_mut()));
        let (part_labels, partition, order_labels, order) = match bound {
            Ok(bound) => {
                if let Some(a) = arg_error.or(arity) {
                    return Err(a);
                }
                *spec_seed = seed;
                bound
            }
            Err(e) => {
                let e = match seed {
                    Some(d) => aggregate::pick(d, e),
                    None => e,
                };
                if let Some(a) = arg_error {
                    return Err(aggregate::pick(a, e));
                }
                if let Some(a) = arity {
                    return Err(aggregate::pick(e, a));
                }
                // Spark resolves the window function (its arguments, then an aggregate's FILTER)
                // before the window spec, and CheckAnalysis checks them in the same order. So the
                // function's error comes first unless only the spec's is a resolution error or a
                // refusal.
                // Every argument resolves in order, and a FILTER too, as in `window_agg_arg`.
                let mut first = self
                    .bind_in_order(args.iter().filter(|a| !matches!(a, E::Star { .. })), |this, a| {
                        this.scoped_expr(a, group.as_deref_mut()).map(drop)
                    })
                    .err();
                match (filter, first) {
                    (Some(f), None) => {
                        first = self
                            .scoped_expr(f, group.as_deref_mut())
                            .and_then(|(flbl, fx)| aggregate::check_filter(&fx, &flbl))
                            .err();
                    }
                    (Some(f), Some(a)) if !contains(f) && !aggregate::contains(f) => {
                        first = Some(match self.defer_random(|t| t.scoped_expr(f, group.as_deref_mut())) {
                            (Err(fe), _) => aggregate::pick(a, fe),
                            _ => a,
                        });
                    }
                    (_, a) => first = a,
                }
                return Err(match first {
                    Some(a) => aggregate::pick(a, e),
                    None => e,
                });
            }
        };

        let require_order = |wf_name: &str, wf_expr: &str| -> Result<()> {
            if order.is_empty() {
                return Err(analysis(
                    "WINDOW_FUNCTION_FRAME_NOT_ORDERED",
                    [wf_name.to_owned(), wf_expr.to_owned()],
                ));
            }
            Ok(())
        };

        let mut func_label: String;
        let resolved_func: WindowFunc;
        let mut resolved_args: Vec<Expr> = Vec::new();
        let resolved_frame: Option<WindowFrame>;
        let mut resolved_ignore_nulls = sql_ignore_nulls.unwrap_or(false);
        let ty: T;
        let nullable: bool;
        let mut display_frame_sql: Option<String> = None;
        let display_frame: WindowFrame;

        match canon.as_str() {
            "row_number" | "rank" | "dense_rank" | "percent_rank" => {
                if !args.is_empty() {
                    return Err(unsupported("window-call", format!("{canon} takes no arguments")));
                }
                if sql_ignore_nulls.is_some() {
                    return Err(unsupported("window-call", "IGNORE/RESPECT NULLS on ranking function"));
                }
                let upper_name = match canon.as_str() {
                    "row_number" => "row_number",
                    "rank" => "RANK",
                    "dense_rank" => "DENSE_RANK",
                    "percent_rank" => "PERCENT_RANK",
                    _ => unreachable!(),
                };
                func_label = format!("{upper_name}()");
                require_order(&func_label, &func_label)?;
                if let Some(f) = &spec.frame
                    && !is_rows_unbounded_to_current(f)
                {
                    return Err(unsupported(
                        "window-call",
                        format!("{canon} requires ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"),
                    ));
                }
                resolved_func = match canon.as_str() {
                    "row_number" => WindowFunc::RowNumber,
                    "rank" => WindowFunc::Rank,
                    "dense_rank" => WindowFunc::DenseRank,
                    "percent_rank" => WindowFunc::PercentRank,
                    _ => unreachable!(),
                };
                resolved_frame = None;
                display_frame = WindowFrame::Rows {
                    start: RowBound::UnboundedPreceding,
                    end: RowBound::CurrentRow,
                };
                ty = if canon == "percent_rank" { T::Double } else { T::Int };
                nullable = false;
            }
            "cume_dist" => {
                if !args.is_empty() {
                    return Err(unsupported("window-call", "cume_dist takes no arguments"));
                }
                if sql_ignore_nulls.is_some() {
                    return Err(unsupported("window-call", "IGNORE/RESPECT NULLS on cume_dist"));
                }
                func_label = "cume_dist()".into();
                require_order(&func_label, &func_label)?;
                if let Some(f) = &spec.frame
                    && !is_range_unbounded_to_current(f)
                {
                    return Err(unsupported(
                        "window-call",
                        "cume_dist requires RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
                    ));
                }
                resolved_func = WindowFunc::CumeDist;
                resolved_frame = None;
                display_frame = WindowFrame::Range {
                    start: RangeBound::UnboundedPreceding,
                    end: RangeBound::CurrentRow,
                };
                ty = T::Double;
                nullable = false;
            }
            "ntile" => {
                if sql_ignore_nulls.is_some() {
                    return Err(unsupported("window-call", "IGNORE/RESPECT NULLS on ntile"));
                }
                let n: i32 = match args.as_slice() {
                    [] => 1,
                    [a] => {
                        let (albl, x) = self.scoped_expr(a, group.as_deref_mut())?;
                        let call_sql = format!("ntile({albl})");
                        let n = eval_strict_i32_literal(&x, &call_sql, &albl)?;
                        if n <= 0 {
                            return Err(unsupported(
                                "window-call",
                                "ntile requires a positive INT literal",
                            ));
                        }
                        n
                    }
                    _ => return Err(unsupported("window-call", "ntile takes 1 argument")),
                };
                func_label = format!("ntile({n})");
                require_order(&func_label, &func_label)?;
                if let Some(f) = &spec.frame
                    && !is_rows_unbounded_to_current(f)
                {
                    return Err(unsupported(
                        "window-call",
                        "ntile requires ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
                    ));
                }
                resolved_func = WindowFunc::Ntile;
                resolved_args.push(Expr::lit(L::Long(i64::from(n)))?);
                resolved_frame = None;
                display_frame = WindowFrame::Rows {
                    start: RowBound::UnboundedPreceding,
                    end: RowBound::CurrentRow,
                };
                ty = T::Int;
                nullable = false;
            }
            "lag" | "lead" => {
                if args.is_empty() || args.len() > 4 {
                    return Err(unsupported("window-call", format!("{canon} takes 1 to 4 arguments")));
                }
                // Every argument resolves before the call, so a later argument's resolution
                // error (`lag(randstr(-1), rand(1, 2))`) wins over an earlier one's check, which
                // wins over a later one's seed error, and the offset is read only once all of
                // them have resolved.
                let bound = self.bind_in_order(args, |this, a| this.scoped_expr(a, group.as_deref_mut()))?;
                let mut bound = bound.into_iter();
                let (val_lbl, val_expr) = bound.next().expect("lag / lead has a value");
                if types::contains_timestamp_nanos(&val_expr.ty) {
                    return Err(unsupported("type", "nanosecond timestamp window function argument"));
                }
                if !aggregate::key_type(&val_expr.ty) && !matches!(val_expr.ty, T::Null | T::Binary) {
                    return Err(unsupported("window-call", format!("unsupported {canon} value type")));
                }
                let mut offset: i32 = 1;
                if let Some((off_lbl, off_x)) = bound.next() {
                    let call_sql = format!("{canon}({val_lbl}, {off_lbl})");
                    offset = eval_lag_lead_offset(&off_x, &call_sql, &off_lbl)?;
                }
                let (def_lbl, mut def_expr) = match bound.next() {
                    Some((dl, dx)) => (Some(dl), Some(dx)),
                    None => (None, None),
                };
                if let Some((_, ign_x)) = bound.next() {
                    if sql_ignore_nulls.is_some() {
                        return Err(unsupported("window-call", "duplicate ignoreNulls specification"));
                    }
                    resolved_ignore_nulls = eval_bool_literal(&ign_x)?;
                }

                let mut arg_lbls = vec![val_lbl, offset.to_string()];
                if let Some(dl) = &def_lbl {
                    arg_lbls.push(dl.clone());
                } else {
                    arg_lbls.push("NULL".into());
                }
                func_label = format!("{canon}({})", arg_lbls.join(", "));
                require_order(&func_label, &func_label)?;

                let signed: i32 = if canon == "lag" {
                    match offset.checked_neg() {
                        Some(v) => v,
                        None => {
                            if self.rules.ctx.mode == Mode::Ansi {
                                return Err(crate::errors::frontend(
                                    crate::errors::SparkExceptionKind::Arithmetic,
                                    "ARITHMETIC_OVERFLOW",
                                    ["overflow".into(), String::new(), crate::errors::ANSI.into()],
                                ));
                            }
                            offset.wrapping_neg()
                        }
                    }
                } else {
                    offset
                };
                let signed_i64 = i64::from(signed);
                if let Some(f) = &spec.frame {
                    // Spark `OffsetWindowFunction.fakeFrame = SpecifiedWindowFrame(RowFrame, offset, offset)`.
                    // An explicit frame is accepted iff it matches `ROWS BETWEEN <signed> FOLLOWING AND <signed> FOLLOWING`.
                    let matches_fake = !f.range
                        && matches!(
                            f.lower,
                            ir::FrameBound::Offset {
                                value,
                                scale: 0,
                                preceding: false,
                                ty: ir::FrameOffsetType::Int,
                            } if value == i128::from(signed_i64)
                        )
                        && matches!(
                            f.upper,
                            ir::FrameBound::Offset {
                                value,
                                scale: 0,
                                preceding: false,
                                ty: ir::FrameOffsetType::Int,
                            } if value == i128::from(signed_i64)
                        );
                    if !matches_fake {
                        return Err(analysis(
                            "WINDOW_FUNCTION_AND_FRAME_MISMATCH",
                            [canon.clone(), func_label.clone()],
                        ));
                    }
                }

                let (is_lead, abs_offset) = if signed_i64 < 0 {
                    (false, -signed_i64)
                } else {
                    (true, signed_i64)
                };
                resolved_func = if is_lead { WindowFunc::Lead } else { WindowFunc::Lag };

                // Spark `FrameLessOffsetWindowFunction` (`windowExpressions.scala:476, 498-501`):
                //   dataType = input.dataType
                //   inputTypes = Seq(AnyDataType, IntegerType, TypeCollection(input.dataType, NullType))
                //   nullable = default == null || default.nullable || input.nullable
                let ctx = &self.rules.ctx;
                if let Some(dx) = def_expr.take() {
                    // Refuse before the default coercion check: its rules do not model the
                    // nanosecond types (Spark casts such a default to a STRING value, say).
                    if types::contains_timestamp_nanos(&dx.ty) {
                        return Err(unsupported("type", "nanosecond timestamp window function argument"));
                    }
                    let dx = if dx.ty == val_expr.ty {
                        dx
                    } else if dx.ty == T::Null {
                        if matches!(dx.kind, Kind::Lit(L::Null(_))) {
                            Expr::null(val_expr.ty.clone())
                        } else {
                            types::implicit_cast(dx, &val_expr.ty, ctx)?
                        }
                    } else {
                        // Spark's ANSI coercion casts INTERVAL to STRING here; that implicit
                        // cast is not bound, and the mismatch below would be a wrong error.
                        if types::contains_calendar_interval(&dx.ty)
                            || types::contains_calendar_interval(&val_expr.ty)
                        {
                            return Err(unsupported("type", "INTERVAL in a window offset default"));
                        }
                        if !can_implicit_cast_offset_default(
                            &dx.ty,
                            &val_expr.ty,
                            ctx.mode == Mode::Ansi,
                        ) {
                            let dl = def_lbl.as_deref().unwrap_or("NULL");
                            return Err(analysis(
                                "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
                                [
                                    format!(r#""{func_label}""#),
                                    "third".into(),
                                    format!(
                                        r#"("{}" or "VOID")"#,
                                        types::spark_sql_type(&val_expr.ty)
                                    ),
                                    format!(r#""{dl}""#),
                                    format!(r#""{}""#, types::spark_sql_type(&dx.ty)),
                                ],
                            ));
                        }
                        types::implicit_cast(dx, &val_expr.ty, ctx)?
                    };
                    ty = val_expr.ty.clone();
                    nullable = val_expr.nullable || dx.nullable;
                    resolved_args.push(val_expr);
                    resolved_args.push(Expr::lit(L::Long(abs_offset))?);
                    resolved_args.push(dx);
                } else {
                    ty = val_expr.ty.clone();
                    nullable = true;
                    resolved_args.push(val_expr);
                    resolved_args.push(Expr::lit(L::Long(abs_offset))?);
                }
                resolved_frame = None;
                display_frame_sql =
                    Some(format!("ROWS BETWEEN {signed_i64} FOLLOWING AND {signed_i64} FOLLOWING"));
                display_frame = WindowFrame::Rows {
                    start: RowBound::CurrentRow,
                    end: RowBound::CurrentRow,
                };
            }
            "first" | "first_value" | "last" | "last_value" => {
                if args.is_empty() || args.len() > 2 {
                    return Err(unsupported("window-call", format!("{canon} takes 1 or 2 arguments")));
                }
                let (val_lbl, val_expr) = self.scoped_expr(&args[0], group.as_deref_mut())?;
                if !aggregate::key_type(&val_expr.ty) && !matches!(val_expr.ty, T::Null | T::Binary) {
                    return Err(unsupported("window-call", format!("unsupported {canon} value type")));
                }
                if let Some(ign_e) = args.get(1) {
                    if sql_ignore_nulls.is_some() {
                        return Err(unsupported("window-call", "duplicate ignoreNulls specification"));
                    }
                    let (_, ign_x) = self.scoped_expr(ign_e, group.as_deref_mut())?;
                    resolved_ignore_nulls = eval_bool_literal(&ign_x)?;
                }
                resolved_func = if canon.starts_with("first") {
                    WindowFunc::FirstValue
                } else {
                    WindowFunc::LastValue
                };
                func_label = format!("{canon}({val_lbl})");
                ty = val_expr.ty.clone();
                nullable = true;
                resolved_args.push(val_expr);
                let frame = match &spec.frame {
                    Some(f) => convert_frame(f, &order, self.rules.ctx.mode == Mode::Ansi)?,
                    None => {
                        if !order.is_empty() {
                            WindowFrame::Range {
                                start: RangeBound::UnboundedPreceding,
                                end: RangeBound::CurrentRow,
                            }
                        } else {
                            WindowFrame::Rows {
                                start: RowBound::UnboundedPreceding,
                                end: RowBound::UnboundedFollowing,
                            }
                        }
                    }
                };
                display_frame = frame.clone();
                resolved_frame = Some(frame);
            }
            "count" => {
                if sql_ignore_nulls.is_some() {
                    return Err(unsupported("window-call", "IGNORE/RESPECT NULLS on count"));
                }
                match args.as_slice() {
                    [] => {
                        return Err(analysis(
                            "WRONG_NUM_ARGS.WITH_SUGGESTION",
                            [
                                "`count`".into(),
                                " >= 1".into(),
                                "0".into(),
                                "0".into(),
                                r#""spark.sql.legacy.allowParameterlessCount""#.into(),
                                r#""true""#.into(),
                            ],
                        ));
                    }
                    [E::Star { target: None, plan_id: None }] => {
                        resolved_func = WindowFunc::CountStar;
                        func_label = "count(1)".into();
                    }
                    [a] => {
                        let (lbl, x) = self.window_agg_arg(a, filter.as_deref(), group.as_deref_mut())?;
                        resolved_func = WindowFunc::Count;
                        func_label = format!("count({lbl})");
                        resolved_args.push(x);
                    }
                    _ => return Err(unsupported("window-call", "multi-argument window count")),
                }
                ty = T::Long;
                nullable = false;
                let frame = match &spec.frame {
                    Some(f) => convert_frame(f, &order, self.rules.ctx.mode == Mode::Ansi)?,
                    None => {
                        if !order.is_empty() {
                            WindowFrame::Range {
                                start: RangeBound::UnboundedPreceding,
                                end: RangeBound::CurrentRow,
                            }
                        } else {
                            WindowFrame::Rows {
                                start: RowBound::UnboundedPreceding,
                                end: RowBound::UnboundedFollowing,
                            }
                        }
                    }
                };
                display_frame = frame.clone();
                resolved_frame = Some(frame);
            }
            "min" | "max" => {
                if sql_ignore_nulls.is_some() {
                    return Err(unsupported("window-call", format!("IGNORE/RESPECT NULLS on {canon}")));
                }
                let [a] = args.as_slice() else {
                    return Err(unsupported("window-call", format!("{canon} takes 1 argument")));
                };
                let (lbl, x) = self.window_agg_arg(a, filter.as_deref(), group.as_deref_mut())?;
                if !aggregate::key_type(&x.ty) {
                    return Err(unsupported("window-call", format!("unsupported window {canon} type")));
                }
                resolved_func = if canon == "min" { WindowFunc::Min } else { WindowFunc::Max };
                func_label = format!("{canon}({lbl})");
                ty = x.ty.clone();
                nullable = true;
                resolved_args.push(x);
                let frame = match &spec.frame {
                    Some(f) => convert_frame(f, &order, self.rules.ctx.mode == Mode::Ansi)?,
                    None => {
                        if !order.is_empty() {
                            WindowFrame::Range {
                                start: RangeBound::UnboundedPreceding,
                                end: RangeBound::CurrentRow,
                            }
                        } else {
                            WindowFrame::Rows {
                                start: RowBound::UnboundedPreceding,
                                end: RowBound::UnboundedFollowing,
                            }
                        }
                    }
                };
                display_frame = frame.clone();
                resolved_frame = Some(frame);
            }
            "sum" => {
                if sql_ignore_nulls.is_some() {
                    return Err(unsupported("window-call", "IGNORE/RESPECT NULLS on sum"));
                }
                let [a] = args.as_slice() else {
                    return Err(unsupported("window-call", "sum takes 1 argument"));
                };
                let (lbl, x) = self.window_agg_arg(a, filter.as_deref(), group.as_deref_mut())?;
                if matches!(x.ty, T::Decimal(..)) {
                    return Err(unsupported("window-call", "decimal window SUM"));
                }
                ty = if types::is_integral(&x.ty) {
                    T::Long
                } else if types::is_fractional(&x.ty) {
                    T::Double
                } else {
                    return Err(unsupported("window-call", "unsupported window SUM type"));
                };
                resolved_func = WindowFunc::Sum;
                func_label = format!("sum({lbl})");
                nullable = true;
                resolved_args.push(x);
                let frame = match &spec.frame {
                    Some(f) => convert_frame(f, &order, self.rules.ctx.mode == Mode::Ansi)?,
                    None => {
                        if !order.is_empty() {
                            WindowFrame::Range {
                                start: RangeBound::UnboundedPreceding,
                                end: RangeBound::CurrentRow,
                            }
                        } else {
                            WindowFrame::Rows {
                                start: RowBound::UnboundedPreceding,
                                end: RowBound::UnboundedFollowing,
                            }
                        }
                    }
                };
                display_frame = frame.clone();
                resolved_frame = Some(frame);
            }
            "avg" | "mean" => {
                if sql_ignore_nulls.is_some() {
                    return Err(unsupported("window-call", "IGNORE/RESPECT NULLS on avg"));
                }
                let [a] = args.as_slice() else {
                    return Err(unsupported("window-call", "avg takes 1 argument"));
                };
                let (lbl, x) = self.window_agg_arg(a, filter.as_deref(), group.as_deref_mut())?;
                if matches!(x.ty, T::Decimal(..)) {
                    return Err(unsupported("window-call", "decimal window AVG"));
                }
                if !types::is_integral(&x.ty) && !types::is_fractional(&x.ty) {
                    return Err(unsupported("window-call", "unsupported window AVG type"));
                }
                resolved_func = WindowFunc::Avg;
                func_label = format!("avg({lbl})");
                ty = T::Double;
                nullable = true;
                resolved_args.push(x);
                let frame = match &spec.frame {
                    Some(f) => convert_frame(f, &order, self.rules.ctx.mode == Mode::Ansi)?,
                    None => {
                        if !order.is_empty() {
                            WindowFrame::Range {
                                start: RangeBound::UnboundedPreceding,
                                end: RangeBound::CurrentRow,
                            }
                        } else {
                            WindowFrame::Rows {
                                start: RowBound::UnboundedPreceding,
                                end: RowBound::UnboundedFollowing,
                            }
                        }
                    }
                };
                display_frame = frame.clone();
                resolved_frame = Some(frame);
            }
            _ => return Err(scalar::FuncKind::Window.reject(name)),
        }
        // No window function is audited over the nanosecond timestamp carrier.
        if resolved_args.iter().any(|x| types::contains_timestamp_nanos(&x.ty)) {
            return Err(unsupported("type", "nanosecond timestamp window function argument"));
        }

        // The arguments bind first, as for a plain aggregate: an input error leaves the
        // aggregate unresolved, and `FunctionResolution` never checks its FILTER.
        let bound_filter = if let Some(f_expr) = filter {
            let (flbl, fx) = self.scoped_expr(f_expr, group.as_deref_mut())?;
            aggregate::check_filter(&fx, &flbl)?;
            func_label = format!("{func_label} FILTER (WHERE {flbl})");
            Some((flbl, fx))
        } else {
            None
        };

        let mut spec_parts = Vec::new();
        if !part_labels.is_empty() {
            spec_parts.push(format!("PARTITION BY {}", part_labels.join(", ")));
        }
        if !order_labels.is_empty() {
            spec_parts.push(format!("ORDER BY {}", order_labels.join(", ")));
        }
        spec_parts.push(display_frame_sql.unwrap_or_else(|| format_frame_sql(&display_frame)));
        let full_label = format!("{func_label} OVER ({})", spec_parts.join(" "));

        let id = self.budget.id()?;
        let call = WindowCall {
            func: resolved_func,
            args: resolved_args,
            frame: resolved_frame,
            filter: bound_filter.map(|(_, fx)| fx),
            ignore_nulls: resolved_ignore_nulls,
            ty,
            nullable,
        };
        Ok((full_label, ExtractedWindow { id, partition, order, call }))
    }

    pub(super) fn emit_window_stages(&mut self, extracted: Vec<ExtractedWindow>) {
        // Group compatible window calls sharing identical `(partition, order)` into
        // single `Op::Window` stages (preserving order of first appearance).
        let mut stages: Vec<(Vec<Expr>, Vec<WindowSortKey>, Vec<(Id, WindowCall)>)> = Vec::new();
        for w in extracted {
            let can_share = !w.partition.iter().any(|e| e.has_subquery() || e.produces_draw())
                && !w.order.iter().any(|k| k.expr.has_subquery() || k.expr.produces_draw())
                && !w.call.args.iter().any(|e| e.has_subquery() || e.produces_draw())
                && !w.call.filter.as_ref().is_some_and(|e| e.has_subquery() || e.produces_draw());
            if can_share
                && let Some(existing) = stages
                    .iter_mut()
                    .find(|(p, o, _)| *p == w.partition && *o == w.order)
            {
                existing.2.push((w.id, w.call));
            } else {
                stages.push((w.partition, w.order, vec![(w.id, w.call)]));
            }
        }
        for (partition, order, calls) in stages {
            self.ops.push(Op::Window { partition, order, calls });
        }
    }
}
