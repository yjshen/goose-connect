//! Spark Connect protos -> IR.

use std::fmt;

use serde_json::Value;
use tonic::Status;

use crate::from_sql;
use crate::ir::{
    DataType, Expr, Field, JoinKind, Literal, Node, Plan, SetOpKind, SortOrder, parse_ddl, split_name,
};
use crate::ir::{FrameBound, WindowFrame, WindowSpec};
use crate::pb::{self, expression, relation::RelType as R};
use crate::sources::Provider;

fn required<T>(value: Option<T>, field: &str) -> Result<T, Status> {
    value.ok_or_else(|| Status::invalid_argument(format!("missing {field}")))
}

fn unknown_variant(what: &str, variant: &impl fmt::Debug) -> Status {
    // Prost oneofs are tuple variants. Stop before formatting a child plan or IPC buffer.
    struct Name(String);
    impl fmt::Write for Name {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            if let Some((prefix, _)) = s.split_once('(') {
                self.0.push_str(prefix);
                return Err(fmt::Error);
            }
            self.0.push_str(s);
            Ok(())
        }
    }
    let mut name = Name(format!("{what} "));
    // The formatter returns an error intentionally at the opening parenthesis.
    let _ = fmt::write(&mut name, format_args!("{variant:?}"));
    crate::unsupported("proto-option", name.0)
}

fn as_nullable(ty: &mut DataType) {
    match ty {
        DataType::Struct(fields) => {
            for field in fields {
                field.nullable = true;
                as_nullable(&mut field.ty);
            }
        }
        DataType::Array(element, nullable) => {
            *nullable = true;
            as_nullable(element);
        }
        DataType::Map(key, value, nullable) => {
            *nullable = true;
            as_nullable(key);
            as_nullable(value);
        }
        _ => {}
    }
}

fn data_source(d: &pb::read::DataSource, default_format: &str) -> Result<Node, Status> {
    let unsupported_reader =
        |what: String| crate::unsupported("proto-option", format!("DataFrameReader {what}"));
    if !d.predicates.is_empty() {
        return Err(unsupported_reader("JDBC predicates".into()));
    }
    if d.source_name.is_some() {
        return Err(unsupported_reader("streaming source name".into()));
    }
    let name = d.format.as_deref().filter(|s| !s.is_empty()).unwrap_or(default_format);
    let provider = crate::sources::SOURCES.lookup(name);
    let mut schema = d
        .schema
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| match schema_type(s, provider)? {
            DataType::Struct(fields) => Ok(fields),
            _ => Err(provider
                .and_then(|p| p.schema_error("file schema must be a struct"))
                .unwrap_or_else(|| unsupported_reader("file schema must be a struct".into()))),
        })
        .transpose()?;
    if let Some(fields) = &mut schema {
        for f in fields {
            // Spark DataSource.resolveRelation defaults to forceNullable for batch files.
            f.nullable = true;
            as_nullable(&mut f.ty);
        }
    }
    if d.paths.is_empty() && provider.is_none_or(|p| p.requires_path()) {
        return Err(unsupported_reader("missing path".into()));
    }
    let provider = provider.ok_or_else(|| crate::unsupported("format", name.to_ascii_lowercase()))?;
    provider.validate_options(&d.options, schema.as_deref())?;
    Ok(Node::Files(
        crate::ir::RawScan {
            format: provider.name(),
            paths: d.paths.clone(),
            options: d.options.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            schema,
        }
        .into(),
    ))
}

pub fn plan_with_default(rel: &pb::Relation, default_format: &str) -> Result<Plan, Status> {
    let plan = |child: &pb::Relation| plan_with_default(child, default_format);
    let input =
        |child: &Option<Box<pb::Relation>>| plan(required(child.as_deref(), "input relation")?).map(Box::new);
    use pb::{aggregate::GroupType, join::JoinType, read::ReadType, set_operation::SetOpType};

    let plan_id = rel.common.as_ref().and_then(|c| c.plan_id);
    let node = match required(rel.rel_type.as_ref(), "relation type")? {
        R::Read(r) => match required(r.read_type.as_ref(), "read type")? {
            ReadType::NamedTable(t) => {
                if r.is_streaming || !t.options.is_empty() {
                    return Err(crate::unsupported(
                        "proto-option",
                        "relation Read.NamedTable with options or streaming",
                    ));
                }
                if t.unparsed_identifier.is_empty() {
                    return Err(Status::invalid_argument("missing table identifier"));
                }
                Node::Table { name: split_name(&t.unparsed_identifier)? }
            }
            ReadType::DataSource(_) if r.is_streaming => {
                return Err(crate::unsupported("proto-option", "streaming DataFrameReader"));
            }
            ReadType::DataSource(d) => data_source(d, default_format)?,
        },
        R::Project(p) => Node::Project {
            input: p.input.as_deref().map(plan).transpose()?.map(Box::new),
            exprs: exprs(&p.expressions)?,
        },
        R::Filter(f) => Node::Filter {
            input: input(&f.input)?,
            cond: expr(required(f.condition.as_ref(), "filter condition")?)?,
        },
        R::Limit(l) => Node::Limit { input: input(&l.input)?, limit: Some(l.limit.into()), offset: None },
        R::Offset(o) => Node::Limit { input: input(&o.input)?, limit: None, offset: Some(o.offset.into()) },
        R::Sort(s) => {
            if s.order.is_empty() {
                return Err(Status::invalid_argument("missing sort order"));
            }
            Node::Sort {
                global: s.is_global.unwrap_or(true),
                sql_ordinals: false,
                input: input(&s.input)?,
                order: s.order.iter().map(sort_order).collect::<Result<_, _>>()?,
            }
        }
        R::Range(r) => {
            if r.step == 0 {
                return Err(crate::errors::zero_range_step());
            }
            Node::Range {
                start: r.start.unwrap_or(0),
                end: r.end,
                step: r.step,
                partitions: r.num_partitions,
            }
        }
        R::Aggregate(a) => {
            let kind = if a.pivot.is_some() {
                GroupType::Pivot
            } else if !a.grouping_sets.is_empty() {
                GroupType::GroupingSets
            } else {
                GroupType::try_from(a.group_type)
                    .map_err(|_| Status::invalid_argument("invalid group type"))?
            };
            if kind != GroupType::Groupby {
                return Err(crate::unsupported("proto-option", format!("relation Aggregate.{kind:?}")));
            }
            Node::Aggregate {
                input: input(&a.input)?,
                group: exprs(&a.grouping_expressions)?,
                aggs: exprs(&a.aggregate_expressions)?,
                keep_group: true,
                having: None,
            }
        }
        R::Join(j) => {
            if j.join_data_type.is_some() {
                return Err(crate::unsupported("proto-option", "relation Join with join_data_type"));
            }
            if j.join_condition.is_some() && !j.using_columns.is_empty() {
                return Err(Status::invalid_argument("join cannot have both a condition and using columns"));
            }
            let kind = match j.join_type() {
                JoinType::Inner => JoinKind::Inner,
                JoinType::LeftOuter => JoinKind::LeftOuter,
                JoinType::RightOuter => JoinKind::RightOuter,
                JoinType::FullOuter => JoinKind::FullOuter,
                JoinType::LeftSemi => JoinKind::LeftSemi,
                JoinType::LeftAnti => JoinKind::LeftAnti,
                JoinType::Cross => JoinKind::Cross,
                JoinType::Unspecified => return Err(Status::invalid_argument("invalid join type")),
            };
            Node::Join {
                left: input(&j.left)?,
                right: input(&j.right)?,
                kind,
                on: j.join_condition.as_ref().map(expr).transpose()?,
                using: j.using_columns.clone(),
                natural: false,
            }
        }
        R::SetOp(s) => {
            let op = match s.set_op_type() {
                SetOpType::Union => SetOpKind::Union,
                SetOpType::Intersect => SetOpKind::Intersect,
                SetOpType::Except => SetOpKind::Except,
                SetOpType::Unspecified => return Err(Status::invalid_argument("invalid set operation type")),
            };
            if (s.by_name() && op != SetOpKind::Union) || (s.allow_missing_columns() && !s.by_name()) {
                return Err(Status::invalid_argument("invalid set operation by-name options"));
            }
            Node::SetOp {
                left: input(&s.left_input)?,
                right: input(&s.right_input)?,
                op,
                all: s.is_all(),
                by_name: s.by_name(),
                allow_missing: s.allow_missing_columns(),
            }
        }
        R::Deduplicate(d) => {
            if d.within_watermark() {
                return Err(crate::unsupported("proto-option", "relation Deduplicate within watermark"));
            }
            if d.all_columns_as_keys() != d.column_names.is_empty() {
                return Err(crate::unsupported("proto-option", "inconsistent Deduplicate keys"));
            }
            Node::Distinct { input: input(&d.input)?, columns: d.column_names.clone() }
        }
        R::SubqueryAlias(a) => {
            if !a.qualifier.is_empty() {
                return Err(crate::unsupported("proto-option", "relation SubqueryAlias with qualifier"));
            }
            Node::Alias { input: input(&a.input)?, name: a.alias.clone(), columns: vec![] }
        }
        R::ToDf(t) => Node::ToDf { input: input(&t.input)?, names: t.column_names.clone() },
        R::WithColumnsRenamed(r) => {
            #[allow(deprecated)]
            let pairs = if r.renames.is_empty() {
                let mut pairs: Vec<_> =
                    r.rename_columns_map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                pairs.sort_unstable();
                pairs
            } else {
                r.renames.iter().map(|p| (p.col_name.clone(), p.new_col_name.clone())).collect()
            };
            Node::Rename { input: input(&r.input)?, pairs }
        }
        R::Drop(d) => {
            Node::Drop { input: input(&d.input)?, exprs: exprs(&d.columns)?, names: d.column_names.clone() }
        }
        R::WithColumns(w) => Node::WithColumns {
            input: input(&w.input)?,
            exprs: w.aliases.iter().map(alias).collect::<Result<_, _>>()?,
        },
        R::LocalRelation(l) => {
            if l.data.is_none() && l.schema.is_none() {
                return Err(Status::invalid_argument("local relation without data or schema"));
            }
            Node::LocalRelation { schema: l.schema.as_deref().map(schema).transpose()?, data: l.data.clone() }
        }
        R::UnresolvedTableValuedFunction(f) => {
            Node::TableFunction { name: f.function_name.clone(), args: exprs(&f.arguments)? }
        }
        R::Sql(s) => {
            #[allow(deprecated)]
            if !s.args.is_empty()
                || !s.pos_args.is_empty()
                || !s.named_arguments.is_empty()
                || !s.pos_arguments.is_empty()
            {
                return Err(crate::unsupported("sql-parameters", "relation Sql with parameters"));
            }
            from_sql::parse_query(&s.query)?.into_node()
        }
        R::Repartition(_) => return Err(crate::unsupported("repartition", "repartition by count")),
        R::RepartitionByExpression(r) => {
            if !r.partition_exprs.iter().all(|e| {
                matches!(&e.expr_type,
                Some(expression::ExprType::UnresolvedAttribute(a)) if !a.is_metadata_column())
            }) {
                return Err(crate::unsupported("repartition-expr", "repartition requires plain columns"));
            }
            Node::RepartitionByColumn { input: input(&r.input)?, columns: exprs(&r.partition_exprs)? }
        }
        R::Hint(h) => return Err(crate::unsupported("hint", &h.name)),
        R::Sample(_) => return Err(crate::unsupported("sample", "relation Sample")),
        R::Tail(_) => return Err(crate::unsupported("tail", "relation Tail")),
        R::ShowString(_) => return Err(crate::unsupported("show", "relation ShowString")),
        other => return Err(unknown_variant("relation", other)),
    };
    Ok(Plan { plan_id, node })
}

fn exprs(es: &[pb::Expression]) -> Result<Vec<Expr>, Status> {
    es.iter().map(expr).collect()
}

fn expr(e: &pb::Expression) -> Result<Expr, Status> {
    use expression::ExprType as E;
    use expression::cast::{CastToType, EvalMode};
    Ok(match required(e.expr_type.as_ref(), "expression type")? {
        E::Literal(l) => literal_expr(l)?,
        E::UnresolvedExtractValue(x) => Expr::Function {
            name: "[]".into(),
            args: vec![
                expr(required(x.child.as_deref(), "extraction child")?)?,
                expr(required(x.extraction.as_deref(), "extraction key")?)?,
            ],
            distinct: false,
            filter: None,
        },
        E::UnresolvedAttribute(a) => {
            if a.is_metadata_column() {
                return Err(crate::unsupported(
                    "proto-option",
                    "expression UnresolvedAttribute metadata column",
                ));
            }
            Expr::Column { name: split_name(&a.unparsed_identifier)?, plan_id: a.plan_id }
        }
        E::UnresolvedStar(s) => {
            let target = match &s.unparsed_target {
                Some(t) => {
                    let name = t
                        .strip_suffix(".*")
                        .filter(|n| !n.is_empty())
                        .ok_or_else(|| Status::invalid_argument("invalid star target"))?;
                    Some(split_name(name)?)
                }
                None => None,
            };
            Expr::Star { target, plan_id: s.plan_id }
        }
        E::NamedArgumentExpression(_) => {
            return Err(crate::unsupported("named-arg", "named function argument"));
        }
        E::UnresolvedFunction(f) => {
            if f.is_user_defined_function {
                return Err(crate::unsupported(
                    "proto-option",
                    "expression UnresolvedFunction user-defined function",
                ));
            }
            Expr::Function {
                name: f.function_name.clone(),
                args: exprs(&f.arguments)?,
                distinct: f.is_distinct,
                filter: None,
            }
        }
        E::CallFunction(f) => Expr::Function {
            name: f.function_name.clone(),
            args: exprs(&f.arguments)?,
            distinct: false,
            filter: None,
        },
        E::Window(w) => Expr::Window {
            function: Box::new(expr(required(w.window_function.as_deref(), "window function")?)?),
            spec: Box::new(WindowSpec {
                partition: exprs(&w.partition_spec)?,
                order: w.order_spec.iter().map(sort_order).collect::<Result<_, _>>()?,
                frame: w.frame_spec.as_deref().map(window_frame).transpose()?,
            }),
            ignore_nulls: None,
        },
        E::ExpressionString(s) => from_sql::parse_expr(&s.expression)?,
        E::Alias(a) => alias(a)?,
        E::Cast(c) => {
            let to = match required(c.cast_to_type.as_ref(), "cast target")? {
                CastToType::Type(t) => data_type(t)?,
                CastToType::TypeStr(s) => parse_ddl(s)?,
            };
            let mode =
                EvalMode::try_from(c.eval_mode).map_err(|_| Status::invalid_argument("invalid cast mode"))?;
            Expr::Cast {
                expr: Box::new(expr(required(c.expr.as_deref(), "cast expression")?)?),
                to,
                mode: match mode {
                    EvalMode::Unspecified => crate::ir::EvalMode::Unspecified,
                    EvalMode::Legacy => crate::ir::EvalMode::Legacy,
                    EvalMode::Ansi => crate::ir::EvalMode::Ansi,
                    EvalMode::Try => crate::ir::EvalMode::Try,
                },
                keep_name: true,
            }
        }
        other => return Err(unknown_variant("expression", other)),
    })
}

fn window_frame(f: &expression::window::WindowFrame) -> Result<WindowFrame, Status> {
    use expression::window::window_frame::{FrameBoundary, FrameType, frame_boundary::Boundary};
    let bound = |b: Option<&FrameBoundary>| -> Result<FrameBound, Status> {
        Ok(match required(b.and_then(|b| b.boundary.as_ref()), "window frame boundary")? {
            Boundary::CurrentRow(_) => FrameBound::CurrentRow,
            Boundary::Unbounded(_) => FrameBound::Unbounded,
            Boundary::Value(v) => FrameBound::offset(expr(v)?, false)?,
        })
    };
    let range = match f.frame_type() {
        FrameType::Row => false,
        FrameType::Range => true,
        FrameType::Undefined => return Err(Status::invalid_argument("invalid window frame type")),
    };
    Ok(WindowFrame { range, lower: bound(f.lower.as_deref())?, upper: bound(f.upper.as_deref())? })
}

fn alias(a: &expression::Alias) -> Result<Expr, Status> {
    if a.metadata.is_some() {
        return Err(crate::unsupported("proto-option", "expression Alias with metadata"));
    }
    let expr = Box::new(expr(required(a.expr.as_deref(), "alias expression")?)?);
    Ok(match a.name.as_slice() {
        [] => return Err(Status::invalid_argument("alias without a name")),
        [name] => Expr::Alias { expr, name: name.clone() },
        _ => Expr::MultiAlias { expr, names: a.name.clone() },
    })
}

fn literal_expr(l: &expression::Literal) -> Result<Expr, Status> {
    let Some(expression::literal::LiteralType::Array(a)) = &l.literal_type else {
        return Ok(Expr::Literal(literal(l)?));
    };
    let args = a.elements.iter().map(literal_expr).collect::<Result<_, _>>()?;
    let expr = Box::new(Expr::Function { name: "array".into(), args, distinct: false, filter: None });
    #[allow(deprecated)]
    let to = match &l.data_type {
        Some(t) => data_type(t)?,
        None => DataType::Array(
            Box::new(data_type(required(a.element_type.as_ref(), "array element type")?)?),
            true,
        ),
    };
    Ok(Expr::Cast { expr, to, mode: crate::ir::EvalMode::Unspecified, keep_name: true })
}

fn sort_order(o: &expression::SortOrder) -> Result<SortOrder, Status> {
    use expression::sort_order::{NullOrdering, SortDirection};
    let direction = SortDirection::try_from(o.direction)
        .map_err(|_| Status::invalid_argument("invalid sort direction"))?;
    let nulls_first = match NullOrdering::try_from(o.null_ordering) {
        Ok(NullOrdering::SortNullsUnspecified) => None,
        Ok(NullOrdering::SortNullsFirst) => Some(true),
        Ok(NullOrdering::SortNullsLast) => Some(false),
        Err(_) => return Err(Status::invalid_argument("invalid null ordering")),
    };
    Ok(SortOrder {
        expr: expr(required(o.child.as_deref(), "sort expression")?)?,
        desc: direction == SortDirection::Descending,
        nulls_first,
    })
}

fn literal(l: &expression::Literal) -> Result<Literal, Status> {
    use expression::literal::LiteralType as L;
    Ok(match required(l.literal_type.as_ref(), "literal type")? {
        L::Null(t) => Literal::Null(data_type(l.data_type.as_ref().unwrap_or(t))?),
        L::Binary(v) => Literal::Binary(v.clone()),
        L::Boolean(v) => Literal::Boolean(*v),
        L::Byte(v) => {
            Literal::Byte((*v).try_into().map_err(|_| Status::invalid_argument("byte out of range"))?)
        }
        L::Short(v) => {
            Literal::Short((*v).try_into().map_err(|_| Status::invalid_argument("short out of range"))?)
        }
        L::Integer(v) => Literal::Int(*v),
        L::Long(v) => Literal::Long(*v),
        L::Float(v) => Literal::Float(*v),
        L::Double(v) => Literal::Double(*v),
        L::Decimal(d) => decimal(d)?,
        L::String(v) => Literal::String(v.clone()),
        L::Date(v) => Literal::Date(*v),
        L::Timestamp(v) => Literal::Timestamp(*v),
        L::TimestampNtz(v) => Literal::TimestampNtz(*v),
        other => return Err(unknown_variant("literal", other)),
    })
}

fn decimal_size(precision: i32, scale: i32) -> Result<(u8, i8), Status> {
    if !(1..=38).contains(&precision) || !(-38..=precision).contains(&scale) {
        return Err(Status::invalid_argument(format!("invalid decimal({precision},{scale})")));
    }
    Ok((precision as u8, scale as i8))
}

fn decimal(d: &expression::literal::Decimal) -> Result<Literal, Status> {
    let bad = || Status::invalid_argument("invalid decimal literal");
    let (mantissa, exponent) = match d.value.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().map_err(|_| bad())?),
        None => (d.value.as_str(), 0),
    };
    let unsigned = mantissa.strip_prefix(['+', '-']).unwrap_or(mantissa);
    let (whole, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    let digits = format!("{whole}{frac}");
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    let mut value = digits.parse::<i128>().map_err(|_| bad())?;
    let raw_scale = i32::try_from(frac.len()).map_err(|_| bad())?.checked_sub(exponent).ok_or_else(bad)?;
    // LiteralValueProtoConverter.getDataType: the wire dimensions are minima.
    // Normalize negative exponents of the scale before measuring precision.
    let scale = raw_scale.max(0).max(d.scale.unwrap_or(0));
    let shift = scale.checked_sub(raw_scale).ok_or_else(bad)?;
    let width = value.checked_ilog10().unwrap_or(0) as i32 + 1;
    let precision = width.checked_sub(raw_scale.min(0)).ok_or_else(bad)?;
    let (precision, scale) = decimal_size(precision.max(scale).max(d.precision.unwrap_or(0)), scale)?;
    if value != 0 {
        value = value.checked_mul(10_i128.checked_pow(shift as u32).ok_or_else(bad)?).ok_or_else(bad)?;
        if value >= 10_i128.pow(precision.into()) {
            return Err(bad());
        }
    }
    if mantissa.starts_with('-') {
        value = -value;
    }
    Ok(Literal::Decimal { value, precision, scale })
}

pub fn data_type(t: &pb::DataType) -> Result<DataType, Status> {
    use DataType as T;
    use pb::data_type::Kind as K;
    Ok(match required(t.kind.as_ref(), "data type")? {
        K::Null(_) => T::Null,
        K::Binary(_) => T::Binary,
        K::Boolean(_) => T::Boolean,
        K::Byte(_) => T::Byte,
        K::Short(_) => T::Short,
        K::Integer(_) => T::Int,
        K::Long(_) => T::Long,
        K::Float(_) => T::Float,
        K::Double(_) => T::Double,
        K::Decimal(d) => {
            let (p, s) = decimal_size(d.precision.unwrap_or(10), d.scale.unwrap_or(0))?;
            T::Decimal(p, s)
        }
        K::String(_) | K::Char(_) | K::VarChar(_) => T::String,
        K::Date(_) => T::Date,
        K::Timestamp(_) => T::Timestamp,
        K::TimestampNtz(_) => T::TimestampNtz,
        K::Array(a) => {
            let element = required(a.element_type.as_deref(), "array element type")?;
            T::Array(Box::new(data_type(element)?), a.contains_null)
        }
        K::Map(m) => T::Map(
            Box::new(data_type(required(m.key_type.as_deref(), "map key type")?)?),
            Box::new(data_type(required(m.value_type.as_deref(), "map value type")?)?),
            m.value_contains_null,
        ),
        K::Struct(s) => {
            let mut fields = Vec::with_capacity(s.fields.len());
            for f in &s.fields {
                let ty = data_type(required(f.data_type.as_ref(), "struct field type")?)?;
                fields.push(Field { name: f.name.clone(), ty, nullable: f.nullable });
            }
            T::Struct(fields)
        }
        K::Udt(u) => {
            let sql = u.sql_type.as_deref().ok_or_else(|| crate::unsupported("proto-option", "type Udt"))?;
            data_type(sql)?
        }
        other => return Err(unknown_variant("type", other)),
    })
}

fn schema(s: &str) -> Result<Vec<Field>, Status> {
    // LocalRelation alone permits a single primitive wrapped in a value column.
    Ok(match schema_type(s, None)? {
        DataType::Struct(fields) => fields,
        ty => vec![Field { name: "value".into(), ty, nullable: true }],
    })
}

fn schema_type(s: &str, provider: Option<&dyn Provider>) -> Result<DataType, Status> {
    // Spark's JSON for a simple type is a JSON string (`"string"`), for others an object.
    if s.trim_start().starts_with(['{', '"']) {
        let json = serde_json::from_str(s)
            .map_err(|e| Status::invalid_argument(format!("invalid JSON schema: {e}")))?;
        json_type(&json, provider)
    } else {
        ddl_type(s, provider)
    }
}

fn ddl_type(s: &str, provider: Option<&dyn Provider>) -> Result<DataType, Status> {
    let (ty, has_annotations) = crate::ir::parse_ddl_type(s)?;
    if has_annotations
        && let Some(error) = provider.and_then(|p| p.schema_error("CHAR, VARCHAR or field metadata"))
    {
        return Err(error);
    }
    Ok(ty)
}

fn json_type(v: &Value, provider: Option<&dyn Provider>) -> Result<DataType, Status> {
    if let Some(s) = v.as_str() {
        return ddl_type(s, provider);
    }
    Ok(match required(v["type"].as_str(), "schema type")? {
        "struct" => {
            let mut fields = vec![];
            for f in required(v["fields"].as_array(), "struct fields")? {
                if f.get("metadata").is_some_and(|m| !m.as_object().is_some_and(|o| o.is_empty()))
                    && let Some(error) = provider.and_then(|p| p.schema_error("explicit field metadata"))
                {
                    return Err(error);
                }
                fields.push(Field {
                    name: required(f["name"].as_str(), "field name")?.into(),
                    ty: json_type(&f["type"], provider)?,
                    nullable: required(f["nullable"].as_bool(), "field nullable")?,
                });
            }
            DataType::Struct(fields)
        }
        "array" => DataType::Array(
            Box::new(json_type(&v["elementType"], provider)?),
            required(v["containsNull"].as_bool(), "array containsNull")?,
        ),
        "map" => DataType::Map(
            Box::new(json_type(&v["keyType"], provider)?),
            Box::new(json_type(&v["valueType"], provider)?),
            required(v["valueContainsNull"].as_bool(), "map valueContainsNull")?,
        ),
        other => return Err(crate::unsupported("proto-option", format!("type {other}"))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use DataType as T;
    use expression::{ExprType as E, literal::LiteralType as L};
    use tonic::Code;

    fn plan(rel: &pb::Relation) -> Result<Plan, Status> {
        plan_with_default(rel, "parquet")
    }

    fn rel(id: i64, kind: R) -> pb::Relation {
        let common = pb::RelationCommon { plan_id: Some(id), ..Default::default() };
        pb::Relation { common: Some(common), rel_type: Some(kind) }
    }

    fn range(id: i64) -> Box<pb::Relation> {
        Box::new(rel(id, R::Range(pb::Range { end: 10, step: 1, ..Default::default() })))
    }

    fn e(kind: E) -> pb::Expression {
        pb::Expression { expr_type: Some(kind), ..Default::default() }
    }

    fn col(id: i64) -> pb::Expression {
        e(E::UnresolvedAttribute(expression::UnresolvedAttribute {
            unparsed_identifier: "id".into(),
            plan_id: Some(id),
            ..Default::default()
        }))
    }

    #[test]
    fn subquery_expressions_are_rejected_before_binding() {
        let status = expr(&e(E::SubqueryExpression(Default::default()))).unwrap_err();
        assert!(status.message().contains("[U-proto-option]"), "{status}");
        assert!(status.message().contains("SubqueryExpression"));
    }

    #[test]
    fn named_argument_is_numbered() {
        let named = e(E::NamedArgumentExpression(Box::new(pb::NamedArgumentExpression {
            key: "expr".into(),
            value: Some(Box::new(col(1))),
        })));
        assert!(expr(&named).unwrap_err().message().contains("[U-named-arg]"));
    }

    #[test]
    fn project_filter_sort() {
        use expression::sort_order::{NullOrdering, SortDirection};
        let project =
            rel(2, R::Project(Box::new(pb::Project { input: Some(range(1)), expressions: vec![col(1)] })));
        let zero =
            e(E::Literal(expression::Literal { literal_type: Some(L::Integer(0)), ..Default::default() }));
        let cond = e(E::UnresolvedFunction(expression::UnresolvedFunction {
            function_name: ">".into(),
            arguments: vec![col(2), zero],
            ..Default::default()
        }));
        let filter =
            rel(3, R::Filter(Box::new(pb::Filter { input: Some(Box::new(project)), condition: Some(cond) })));
        let sort = rel(
            4,
            R::Sort(Box::new(pb::Sort {
                input: Some(Box::new(filter)),
                order: vec![expression::SortOrder {
                    child: Some(Box::new(col(3))),
                    direction: SortDirection::Descending as i32,
                    null_ordering: NullOrdering::SortNullsFirst as i32,
                }],
                is_global: None,
            })),
        );

        let id = |p| Expr::Column { name: vec!["id".into()], plan_id: Some(p) };
        let at = |p, node| Box::new(Plan { plan_id: Some(p), node });
        let input = at(1, Node::Range { start: 0, end: 10, step: 1, partitions: None });
        let input = at(2, Node::Project { input: Some(input), exprs: vec![id(1)] });
        let cond = Expr::Function {
            name: ">".into(),
            args: vec![id(2), Expr::Literal(Literal::Int(0))],
            distinct: false,
            filter: None,
        };
        let input = at(3, Node::Filter { input, cond });
        let order = vec![SortOrder { expr: id(3), desc: true, nulls_first: Some(true) }];
        assert_eq!(
            plan(&sort).unwrap(),
            *at(4, Node::Sort { input, order, global: true, sql_ordinals: false })
        );
    }

    #[test]
    fn window_spec_and_boundaries() {
        use expression::window::{
            WindowFrame as ProtoFrame,
            window_frame::{FrameBoundary, FrameType, frame_boundary::Boundary},
        };
        let bound = |b| Some(Box::new(FrameBoundary { boundary: Some(b) }));
        let offset =
            e(E::Literal(expression::Literal { literal_type: Some(L::Long(-2)), ..Default::default() }));
        let mut w = expression::Window {
            window_function: Some(Box::new(e(E::UnresolvedFunction(expression::UnresolvedFunction {
                function_name: "sum".into(),
                arguments: vec![col(1)],
                ..Default::default()
            })))),
            partition_spec: vec![col(1)],
            order_spec: vec![expression::SortOrder { child: Some(Box::new(col(2))), ..Default::default() }],
            frame_spec: Some(Box::new(ProtoFrame {
                frame_type: FrameType::Range as i32,
                lower: bound(Boundary::Value(Box::new(offset))),
                upper: bound(Boundary::Unbounded(true)),
            })),
        };
        let Expr::Window { function, spec, .. } = expr(&e(E::Window(Box::new(w.clone())))).unwrap() else {
            panic!()
        };
        assert_eq!(*function, expr(w.window_function.as_deref().unwrap()).unwrap());
        assert_eq!(spec.partition, vec![expr(&col(1)).unwrap()]);
        assert_eq!(spec.order[0].expr, expr(&col(2)).unwrap());
        assert_eq!(
            spec.frame,
            Some(WindowFrame {
                range: true,
                lower: FrameBound::Offset { value: -2, scale: 0, preceding: false },
                upper: FrameBound::Unbounded,
            })
        );
        w.frame_spec.as_mut().unwrap().lower = None;
        assert_eq!(expr(&e(E::Window(Box::new(w)))).unwrap_err().code(), Code::InvalidArgument);
    }

    #[test]
    fn join_using() {
        let join = rel(
            3,
            R::Join(Box::new(pb::Join {
                left: Some(range(1)),
                right: Some(range(2)),
                join_type: pb::join::JoinType::LeftOuter as i32,
                using_columns: vec!["id".into()],
                ..Default::default()
            })),
        );
        assert_eq!(
            plan(&join).unwrap().node,
            Node::Join {
                left: Box::new(plan(&range(1)).unwrap()),
                right: Box::new(plan(&range(2)).unwrap()),
                kind: JoinKind::LeftOuter,
                on: None,
                using: vec!["id".into()],
                natural: false,
            }
        );
    }

    fn reader(format: &str, schema: &str, options: &[(&str, &str)]) -> Result<Node, Status> {
        data_source(
            &pb::read::DataSource {
                format: Some(format.into()),
                schema: Some(schema.into()),
                paths: vec!["data".into()],
                options: options.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
                ..Default::default()
            },
            "parquet",
        )
    }

    #[test]
    fn file_schemas_and_options() {
        let json = r#"{"type":"struct","fields":[{"name":"a","type":"integer","nullable":false}]}"#;
        let node = reader("csv", json, &[]).unwrap();
        assert_eq!(node, reader("CSV", "a INT", &[]).unwrap());
        let Node::Files(scan) = node else { panic!() };
        assert_eq!(scan.format, "csv");
        assert_eq!(scan.paths, ["data"]);
        assert_eq!(scan.schema, Some(vec![Field { name: "a".into(), ty: T::Int, nullable: true }]));
        let opts = [
            ("HEADER", "True"),
            ("inferSchema", "true"),
            ("delimiter", "|"),
            ("nullValue", "NA"),
            ("quote", "'"),
            ("escape", "!"),
        ];
        let Node::Files(scan) = reader("csv", "", &opts).unwrap() else { panic!() };
        assert!(scan.schema.is_none());
        assert_eq!(scan.options["delimiter"], "|");
        assert!(reader("json", "", &[("multiLine", "true")]).is_ok());
        assert_eq!(reader("csv", "", &[("header", "maybe")]).unwrap_err().code(), Code::InvalidArgument);
        assert_eq!(reader("csv", "", &[("sep", "::")]).unwrap_err().code(), Code::Unimplemented);
        assert_eq!(
            reader("csv", "", &[("lineSep", "|")]).unwrap_err().message(),
            "UNIMPLEMENTED [U-proto-option]: DataFrameReader option lineSep"
        );
        assert_eq!(reader("text", "x int", &[]).unwrap_err().code(), Code::InvalidArgument);
        assert_eq!(reader("text", "", &[("lineSep", "")]).unwrap_err().code(), Code::InvalidArgument);
        let annotated = "v varchar(4) COMMENT 'x'";
        assert!(reader("csv", annotated, &[]).is_ok());
        assert!(reader("parquet", annotated, &[]).unwrap_err().message().contains("[U-parquet-type]"));
        assert!(reader("csv", "int", &[]).unwrap_err().message().contains("[U-proto-option]"));
        // Duplicate detection follows path resolution during binding.
        assert!(reader("parquet", "id int, ID int", &[]).is_ok());
    }

    #[test]
    fn file_nested_nullability_and_parquet_options() {
        let json = r#"{"type":"struct","fields":[{"name":"a","nullable":false,"type":{
            "type":"array","containsNull":false,"elementType":{"type":"map","valueContainsNull":false,
            "keyType":"string","valueType":{"type":"struct","fields":[
                {"name":"x","nullable":false,"type":"integer"}]}}}}]}"#;
        let Node::Files(scan) = reader("", json, &[("mergeSchema", "true")]).unwrap() else { panic!() };
        assert_eq!(scan.format, "parquet");
        assert_eq!(scan.options["mergeSchema"], "true");
        let expected = parse_ddl("a array<map<string,struct<x:int>>>").unwrap();
        assert_eq!(T::Struct(scan.schema.clone().unwrap()), expected);
        for name in ["orc", "iceberg", "avro", "xml"] {
            assert!(reader(name, "", &[]).unwrap_err().message().contains("[U-format]"));
        }
    }

    #[test]
    fn local_schemas() {
        let local = |s: &str| {
            let l = pb::LocalRelation { data: None, schema: Some(s.into()) };
            plan(&rel(1, R::LocalRelation(l))).unwrap().into_node()
        };
        let field = |name: &str, ty, nullable| Field { name: name.into(), ty, nullable };
        let expected = |fields| Node::LocalRelation { data: None, schema: Some(fields) };
        assert_eq!(
            local("a INT NOT NULL, b STRING"),
            expected(vec![field("a", T::Int, false), field("b", T::String, true)])
        );
        assert_eq!(local("timestamp_ntz"), expected(vec![field("value", T::TimestampNtz, true)]));
        let json = r#"{"type":"struct","fields":[
            {"name":"a","type":"integer","nullable":false,"metadata":{}},
            {"name":"b","nullable":true,"metadata":{},"type":{
                "type":"array","containsNull":false,"elementType":{
                    "type":"map","keyType":"string","valueType":"decimal(10,2)","valueContainsNull":true
                }
            }}
        ]}"#;
        let map = T::Map(Box::new(T::String), Box::new(T::Decimal(10, 2)), true);
        assert_eq!(
            local(json),
            expected(vec![field("a", T::Int, false), field("b", T::Array(Box::new(map), false), true)])
        );
    }

    #[test]
    fn decimal_literals() {
        let parse = |s: &str, precision, scale| {
            let d = expression::literal::Decimal { value: s.into(), precision, scale };
            literal(&expression::Literal { literal_type: Some(L::Decimal(d)), ..Default::default() })
        };
        assert_eq!(
            parse("-12.3", Some(8), Some(2)).unwrap(),
            Literal::Decimal { value: -1230, precision: 8, scale: 2 }
        );
        assert_eq!(
            parse("0.0010", None, None).unwrap(),
            Literal::Decimal { value: 10, precision: 4, scale: 4 }
        );
        assert_eq!(
            parse("1.2E+3", None, None).unwrap(),
            Literal::Decimal { value: 1200, precision: 4, scale: 0 }
        );
        for s in ["", ".", "1.2.3", "--1", "1e", "1e9999", "1e-2147483648"] {
            assert_eq!(parse(s, None, None).unwrap_err().code(), Code::InvalidArgument);
        }
        assert_eq!(
            parse("1.23", None, Some(1)).unwrap(),
            Literal::Decimal { value: 123, precision: 3, scale: 2 }
        );
        assert_eq!(
            parse("0E-8", Some(10), Some(0)).unwrap(),
            Literal::Decimal { value: 0, precision: 10, scale: 8 }
        );
        assert_eq!(
            parse("1E-12", Some(10), Some(0)).unwrap(),
            Literal::Decimal { value: 1, precision: 12, scale: 12 }
        );
    }

    #[test]
    fn cast_type_str() {
        use expression::cast::{CastToType, EvalMode};
        let cast = e(E::Cast(Box::new(expression::Cast {
            expr: Some(Box::new(col(1))),
            eval_mode: EvalMode::Try as i32,
            cast_to_type: Some(CastToType::TypeStr("decimal(12,3)".into())),
        })));
        assert_eq!(
            expr(&cast).unwrap(),
            Expr::Cast {
                expr: Box::new(expr(&col(1)).unwrap()),
                to: T::Decimal(12, 3),
                mode: crate::ir::EvalMode::Try,
                keep_name: true,
            }
        );
    }

    #[test]
    fn nested_type_and_typed_null() {
        use pb::data_type::{self as dt, Kind as K};
        let ty = |kind| pb::DataType { kind: Some(kind) };
        let decimal = ty(K::Decimal(Default::default()));
        let array = ty(K::Array(Box::new(dt::Array {
            element_type: Some(Box::new(decimal)),
            contains_null: true,
            ..Default::default()
        })));
        let udt = ty(K::Udt(Box::new(dt::Udt { sql_type: Some(Box::new(array)), ..Default::default() })));
        let expected = T::Array(Box::new(T::Decimal(10, 0)), true);
        assert_eq!(data_type(&udt).unwrap(), expected);
        let null = expression::Literal {
            literal_type: Some(L::Null(ty(K::Null(Default::default())))),
            data_type: Some(udt),
        };
        assert_eq!(literal(&null).unwrap(), Literal::Null(expected));
        assert_eq!(data_type(&ty(K::Map(Box::default()))).unwrap_err().code(), Code::InvalidArgument);
        assert_eq!(
            data_type(&ty(K::Time(Default::default()))).unwrap_err().message(),
            "UNIMPLEMENTED [U-proto-option]: type Time"
        );
    }

    #[test]
    fn qualified_star_and_default_order() {
        let star = e(E::UnresolvedStar(expression::UnresolvedStar {
            unparsed_target: Some("`a.b`.*".into()),
            plan_id: None,
        }));
        assert_eq!(expr(&star).unwrap(), Expr::Star { target: Some(vec!["a.b".into()]), plan_id: None });
        let order = expression::SortOrder { child: Some(Box::new(col(1))), ..Default::default() };
        assert_eq!(
            sort_order(&order).unwrap(),
            SortOrder { expr: expr(&col(1)).unwrap(), desc: false, nulls_first: None }
        );
        assert_eq!(
            expr(&e(E::SortOrder(Box::new(order)))).unwrap_err().message(),
            "UNIMPLEMENTED [U-proto-option]: expression SortOrder"
        );
    }

    #[test]
    fn unsupported_partitioning_and_hints() {
        let non_column =
            e(E::Literal(expression::Literal { literal_type: Some(L::Integer(1)), ..Default::default() }));
        for (node, reason) in [
            (
                R::Repartition(Box::new(pb::Repartition {
                    input: Some(range(1)),
                    num_partitions: 4,
                    shuffle: None,
                })),
                "repartition",
            ),
            (
                R::RepartitionByExpression(Box::new(pb::RepartitionByExpression {
                    input: Some(range(1)),
                    partition_exprs: vec![col(1), non_column],
                    num_partitions: None,
                })),
                "repartition-expr",
            ),
            (R::Hint(Box::new(pb::Hint { input: Some(range(1)), ..Default::default() })), "hint"),
        ] {
            let err = plan(&rel(2, node)).unwrap_err();
            assert_eq!(err.code(), Code::Unimplemented);
            assert!(err.message().contains(&format!("[U-{reason}]")));
        }
    }

    #[test]
    fn unsupported_and_malformed() {
        let err = plan(&rel(1, R::Tail(Box::default()))).unwrap_err();
        assert_eq!(err.code(), Code::Unimplemented);
        assert_eq!(err.message(), "UNIMPLEMENTED [U-tail]: relation Tail");
        let err =
            plan(&rel(1, R::Sql(pb::Sql { pos_arguments: vec![col(1)], ..Default::default() }))).unwrap_err();
        assert_eq!(err.message(), "UNIMPLEMENTED [U-sql-parameters]: relation Sql with parameters");
        assert_eq!(plan(&rel(1, R::Filter(Box::default()))).unwrap_err().code(), Code::InvalidArgument);
        assert_eq!(
            plan(&rel(1, R::LocalRelation(Default::default()))).unwrap_err().code(),
            Code::InvalidArgument
        );
        assert_eq!(
            schema(r#"{"type":"array","containsNull":true}"#).unwrap_err().code(),
            Code::InvalidArgument
        );
        assert_eq!(
            schema(r#""string""#).unwrap(),
            vec![Field { name: "value".into(), ty: DataType::String, nullable: true }]
        );
        assert_eq!(expr(&e(E::Cast(Box::default()))).unwrap_err().code(), Code::InvalidArgument);
    }
}
