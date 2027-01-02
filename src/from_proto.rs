//! Spark Connect protos -> IR.

use std::fmt;

use serde_json::Value;
use tonic::Status;

use crate::from_sql;
use crate::ir::{
    DataType, DayTimeField, Expr, Field, JoinKind, Literal, Node, Plan, SetOpKind, SortOrder,
    YearMonthField, parse_ddl, split_name,
};
use crate::ir::{FrameBound, WindowFrame, WindowSpec};
use crate::pb::{self, expression, relation::RelType as R};
use crate::sources::Provider;

fn required<T>(value: Option<T>, field: &str) -> Result<T, Status> {
    value.ok_or_else(|| Status::invalid_argument(format!("missing {field}")))
}

// `SparkConnectPlanner.transformExpression` on an expression without a type.
fn expression_type_not_set() -> Status {
    crate::errors::invalid_plan(
        "CONNECT_INVALID_PLAN.INVALID_ONE_OF_FIELD_NOT_SET",
        ["spark.connect.Expression".into(), "EXPRTYPE_NOT_SET".into()],
    )
}

fn lambda_variable_without_name() -> Status {
    crate::errors::invalid_plan("CONNECT_INVALID_PLAN.UNRESOLVED_NAMED_LAMBDA_VARIABLE_REQUIRES_NAME_PART", [])
}

/// The name of a prost oneof variant, without its payload.
fn variant_name(prefix: String, variant: &impl fmt::Debug) -> String {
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
    let mut name = Name(prefix);
    // The formatter returns an error intentionally at the opening parenthesis.
    let _ = fmt::write(&mut name, format_args!("{variant:?}"));
    name.0
}

fn unknown_variant(what: &str, variant: &impl fmt::Debug) -> Status {
    crate::unsupported("proto-option", variant_name(format!("{what} "), variant))
}

/// Spark `LiteralValueProtoConverter.getProtoDataType`: a calendar interval literal takes no
/// other explicit `data_type`, no other non-null literal takes a calendar interval one, and
/// a string literal and a string one take only each other.
fn check_calendar_interval_literal(l: &expression::Literal) -> Result<(), Status> {
    use expression::literal::LiteralType as L;
    use pb::data_type::Kind as K;
    let (Some(literal), Some(ty)) = (&l.literal_type, &l.data_type) else {
        return Ok(());
    };
    // An explicit empty `data_type {}` has no kind (`KIND_NOT_SET`), which is not the
    // calendar interval one either; an omitted `data_type` is inferred from the literal.
    let kind = ty.kind.as_ref();
    let compatible = match literal {
        L::Null(_) => true,
        L::String(_) => matches!(kind, Some(K::String(_))),
        _ if matches!(kind, Some(K::String(_))) => false,
        _ => matches!(literal, L::CalendarInterval(_)) == matches!(kind, Some(K::CalendarInterval(_))),
    };
    if compatible {
        return Ok(());
    }
    // The protobuf case name of a variant: `CalendarInterval` is `CALENDAR_INTERVAL`.
    let case = |variant: &dyn fmt::Debug| {
        let mut out = String::new();
        for c in variant_name(String::new(), &variant).chars() {
            if c.is_ascii_uppercase() && !out.is_empty() {
                out.push('_');
            }
            out.push(c.to_ascii_uppercase());
        }
        out
    };
    Err(crate::errors::invalid_plan(
        "CONNECT_INVALID_PLAN.INCOMPATIBLE_LITERAL_DATA_TYPE",
        [kind.map_or("KIND_NOT_SET".to_string(), |k| case(k)), case(literal)],
    ))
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

const MAX_DECODE_NODES: usize = 8_192;
const MAX_DECODE_EXPRS: usize = 65_536;
const MAX_DECODE_LOCAL_BYTES: usize = 64 * 1024 * 1024;
const MAX_DECODE_PLAN_DEPTH: usize = 256;
const MAX_DECODE_EXPR_DEPTH: usize = 256;
const MAX_DECODE_REF_DEPTH: usize = 16;

#[derive(Default)]
struct DecodeBudget {
    nodes: usize,
    exprs: usize,
    local_bytes: usize,
    plan_depth: usize,
    expr_depth: usize,
    ref_depth: usize,
}

impl DecodeBudget {
    fn charge_node(&mut self) -> Result<(), Status> {
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > MAX_DECODE_NODES {
            return Err(crate::unsupported("expansion", "proto relation expansion budget"));
        }
        Ok(())
    }

    fn charge_expr(&mut self) -> Result<(), Status> {
        self.exprs = self.exprs.saturating_add(1);
        if self.exprs > MAX_DECODE_EXPRS {
            return Err(crate::unsupported("expansion", "proto expression expansion budget"));
        }
        Ok(())
    }

    fn charge_local_bytes(&mut self, bytes: usize) -> Result<(), Status> {
        self.local_bytes = self.local_bytes.saturating_add(bytes);
        if self.local_bytes > MAX_DECODE_LOCAL_BYTES {
            return Err(crate::unsupported("expansion", "proto local relation byte budget"));
        }
        Ok(())
    }

    fn enter_plan(&mut self) -> Result<(), Status> {
        self.charge_node()?;
        self.plan_depth += 1;
        if self.plan_depth > MAX_DECODE_PLAN_DEPTH {
            self.plan_depth -= 1;
            return Err(crate::unsupported("expansion", "proto relation depth budget"));
        }
        Ok(())
    }

    fn leave_plan(&mut self) {
        self.plan_depth -= 1;
    }

    fn enter_expr(&mut self) -> Result<(), Status> {
        self.charge_expr()?;
        self.expr_depth += 1;
        if self.expr_depth > MAX_DECODE_EXPR_DEPTH {
            self.expr_depth -= 1;
            return Err(crate::unsupported("expansion", "proto expression depth budget"));
        }
        Ok(())
    }

    fn leave_expr(&mut self) {
        self.expr_depth -= 1;
    }

    fn enter_ref(&mut self) -> Result<(), Status> {
        self.ref_depth += 1;
        if self.ref_depth > MAX_DECODE_REF_DEPTH {
            self.ref_depth -= 1;
            return Err(crate::unsupported("subquery", "subquery nesting depth exceeded"));
        }
        Ok(())
    }

    fn leave_ref(&mut self) {
        self.ref_depth -= 1;
    }
}

struct DecodeCtx<'a, 'b> {
    default_format: &'a str,
    refs: std::collections::HashMap<i64, &'a pb::Relation>,
    visiting: std::collections::HashSet<i64>,
    budget: &'b mut DecodeBudget,
    /// The lambda functions around the expression being decoded.
    lambdas: usize,
}

impl<'a, 'b> DecodeCtx<'a, 'b> {
    fn new(default_format: &'a str, budget: &'b mut DecodeBudget) -> Self {
        Self {
            default_format,
            refs: std::collections::HashMap::new(),
            visiting: std::collections::HashSet::new(),
            budget,
            lambdas: 0,
        }
    }

    fn plan(&mut self, rel: &'a pb::Relation) -> Result<Plan, Status> {
        self.budget.enter_plan()?;
        let res = self.plan_inner(rel);
        self.budget.leave_plan();
        res
    }

    fn plan_inner(&mut self, rel: &'a pb::Relation) -> Result<Plan, Status> {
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
                ReadType::DataSource(d) => data_source(d, self.default_format)?,
            },
            R::Project(p) => Node::Project {
                input: p.input.as_deref().map(|c| self.plan(c)).transpose()?.map(Box::new),
                exprs: self.exprs(&p.expressions)?,
            },
            R::Filter(f) => Node::Filter {
                input: self.input(&f.input)?,
                cond: self.expr(required(f.condition.as_ref(), "filter condition")?)?,
            },
            R::Limit(l) => Node::Limit { input: self.input(&l.input)?, limit: Some(l.limit.into()), offset: None },
            R::Offset(o) => Node::Limit { input: self.input(&o.input)?, limit: None, offset: Some(o.offset.into()) },
            R::Sort(s) => {
                if s.order.is_empty() {
                    return Err(Status::invalid_argument("missing sort order"));
                }
                Node::Sort {
                    global: s.is_global.unwrap_or(true),
                    sql_ordinals: false,
                    input: self.input(&s.input)?,
                    order: s.order.iter().map(|o| self.sort_order(o)).collect::<Result<_, _>>()?,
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
                    input: self.input(&a.input)?,
                    group: self.exprs(&a.grouping_expressions)?,
                    aggs: self.exprs(&a.aggregate_expressions)?,
                    keep_group: true,
                    having: None,
                    group_by_all: false,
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
                    left: self.input(&j.left)?,
                    right: self.input(&j.right)?,
                    kind,
                    on: j.join_condition.as_ref().map(|e| self.expr(e)).transpose()?,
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
                    left: self.input(&s.left_input)?,
                    right: self.input(&s.right_input)?,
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
                Node::Distinct { input: self.input(&d.input)?, columns: d.column_names.clone() }
            }
            R::SubqueryAlias(a) => {
                if !a.qualifier.is_empty() {
                    return Err(crate::unsupported("proto-option", "relation SubqueryAlias with qualifier"));
                }
                Node::Alias { input: self.input(&a.input)?, name: a.alias.clone(), columns: vec![] }
            }
            R::ToDf(t) => Node::ToDf { input: self.input(&t.input)?, names: t.column_names.clone() },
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
                Node::Rename { input: self.input(&r.input)?, pairs }
            }
            R::Drop(d) => {
                Node::Drop {
                    input: self.input(&d.input)?,
                    exprs: self.exprs(&d.columns)?,
                    names: d.column_names.clone(),
                }
            }
            R::WithColumns(w) => Node::WithColumns {
                input: self.input(&w.input)?,
                exprs: w.aliases.iter().map(|a| self.alias(a)).collect::<Result<_, _>>()?,
            },
            R::WithRelations(w) => {
                let root_rel = required(w.root.as_deref(), "WithRelations root")?;
                let is_sql_with_refs = matches!(root_rel.rel_type.as_ref(), Some(R::Sql(_)))
                    && !w.references.is_empty()
                    && w.references
                        .iter()
                        .all(|r| matches!(r.rel_type.as_ref(), Some(R::SubqueryAlias(_))));
                if is_sql_with_refs {
                    let mut ctes = Vec::with_capacity(w.references.len());
                    let mut seen_names = std::collections::HashSet::new();
                    for ref_rel in &w.references {
                        let Some(R::SubqueryAlias(a)) = ref_rel.rel_type.as_ref() else {
                            unreachable!()
                        };
                        if !a.qualifier.is_empty() {
                            return Err(crate::unsupported(
                                "proto-option",
                                "relation SubqueryAlias with qualifier",
                            ));
                        }
                        if !seen_names.insert(a.alias.to_ascii_lowercase()) {
                            return Err(crate::errors::frontend(
                                crate::errors::SparkExceptionKind::Parse,
                                "DUPLICATED_CTE_NAMES",
                                [a.alias.clone()],
                            ));
                        }
                        let body = *self.input(&a.input)?;
                        ctes.push((a.alias.clone(), body));
                    }
                    let root_plan = self.plan(root_rel)?;
                    Node::WithCtes { input: Box::new(root_plan), ctes }
                } else {
                    let mut child_ctx = DecodeCtx {
                        default_format: self.default_format,
                        refs: self.refs.clone(),
                        visiting: self.visiting.clone(),
                        budget: self.budget,
                        lambdas: self.lambdas,
                    };
                    for ref_rel in &w.references {
                        let pid = ref_rel.common.as_ref().and_then(|c| c.plan_id).ok_or_else(|| {
                            Status::invalid_argument("WithRelations reference missing plan_id")
                        })?;
                        if let Some(&existing) = child_ctx.refs.get(&pid) {
                            if existing != ref_rel {
                                return Err(Status::invalid_argument(format!(
                                    "conflicting WithRelations definition for plan_id {pid}"
                                )));
                            }
                        } else {
                            child_ctx.refs.insert(pid, ref_rel);
                        }
                    }
                    let root_plan = child_ctx.plan(root_rel)?;
                    if plan_id.is_some() && plan_id != root_plan.plan_id {
                        Node::Project {
                            input: Some(Box::new(root_plan)),
                            exprs: vec![Expr::Star { target: None, plan_id: None }],
                        }
                    } else {
                        return Ok(root_plan);
                    }
                }
            }
            R::LocalRelation(l) => {
                if l.data.is_none() && l.schema.is_none() {
                    return Err(Status::invalid_argument("local relation without data or schema"));
                }
                if let Some(data) = &l.data {
                    self.budget.charge_local_bytes(data.len())?;
                }
                Node::LocalRelation {
                    schema: l.schema.as_deref().map(schema).transpose()?,
                    data: l.data.clone().map(bytes::Bytes::from),
                }
            }
            R::UnresolvedTableValuedFunction(f) => {
                Node::TableFunction { name: f.function_name.clone(), args: self.exprs(&f.arguments)? }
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
                // In order, as Spark's planner converts them: an expression without a type
                // ahead of one that is refused is the error Spark reports.
                for e in &r.partition_exprs {
                    match &e.expr_type {
                        None => return Err(expression_type_not_set()),
                        Some(expression::ExprType::UnresolvedAttribute(a)) if !a.is_metadata_column() => {}
                        Some(_) => {
                            return Err(crate::unsupported("repartition-expr", "repartition requires plain columns"));
                        }
                    }
                }
                Node::RepartitionByColumn {
                    input: self.input(&r.input)?,
                    columns: self.exprs(&r.partition_exprs)?,
                }
            }
            R::Hint(h) => return Err(crate::unsupported("hint", &h.name)),
            R::Sample(_) => return Err(crate::unsupported("sample", "relation Sample")),
            R::Tail(_) => return Err(crate::unsupported("tail", "relation Tail")),
            R::ShowString(_) => return Err(crate::unsupported("show", "relation ShowString")),
            other => return Err(unknown_variant("relation", other)),
        };
        Ok(Plan { plan_id, node })
    }

    fn input(&mut self, child: &'a Option<Box<pb::Relation>>) -> Result<Box<Plan>, Status> {
        self.plan(required(child.as_deref(), "input relation")?).map(Box::new)
    }

    fn exprs(&mut self, es: &'a [pb::Expression]) -> Result<Vec<Expr>, Status> {
        es.iter().map(|e| self.expr(e)).collect()
    }

    fn expr(&mut self, e: &'a pb::Expression) -> Result<Expr, Status> {
        self.budget.enter_expr()?;
        let res = self.expr_inner(e);
        self.budget.leave_expr();
        res
    }

    fn expr_inner(&mut self, e: &'a pb::Expression) -> Result<Expr, Status> {
        use expression::ExprType as E;
        use expression::cast::{CastToType, EvalMode};
        use pb::subquery_expression::SubqueryType;
        Ok(match e.expr_type.as_ref().ok_or_else(expression_type_not_set)? {
            E::Literal(l) => literal_expr(l, self.budget)?,
            E::UnresolvedExtractValue(x) => Expr::Function {
                name: "[]".into(),
                args: vec![
                    self.expr(required(x.child.as_deref(), "extraction child")?)?,
                    self.expr(required(x.extraction.as_deref(), "extraction key")?)?,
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
                crate::analyze::check_routine(&f.function_name)?;
                Expr::Function {
                    name: f.function_name.clone(),
                    args: self.exprs(&f.arguments)?,
                    distinct: f.is_distinct,
                    filter: None,
                }
            }
            E::CallFunction(f) => {
                crate::analyze::check_routine(&f.function_name)?;
                Expr::Function {
                    name: f.function_name.clone(),
                    args: self.exprs(&f.arguments)?,
                    distinct: false,
                    filter: None,
                }
            }
            E::Window(w) => Expr::Window {
                function: Box::new(self.expr(required(w.window_function.as_deref(), "window function")?)?),
                spec: Box::new(WindowSpec {
                    partition: self.exprs(&w.partition_spec)?,
                    order: w.order_spec.iter().map(|o| self.sort_order(o)).collect::<Result<_, _>>()?,
                    frame: w.frame_spec.as_deref().map(|f| self.window_frame(f)).transpose()?,
                }),
                ignore_nulls: None,
            },
            E::SubqueryExpression(s) => {
                let sub_ty = SubqueryType::try_from(s.subquery_type)
                    .map_err(|_| Status::invalid_argument("invalid SubqueryExpression type"))?;
                match sub_ty {
                    SubqueryType::TableArg => {
                        return Err(crate::unsupported("proto-option", "SubqueryExpression TABLE_ARG"));
                    }
                    SubqueryType::Unknown => {
                        return Err(crate::unsupported("proto-option", "expression SubqueryExpression"));
                    }
                    SubqueryType::Scalar | SubqueryType::Exists | SubqueryType::In => {
                        let ref_rel = *self.refs.get(&s.plan_id).ok_or_else(|| {
                            Status::invalid_argument(format!(
                                "missing relation in WithRelations for plan_id {}",
                                s.plan_id
                            ))
                        })?;
                        if !self.visiting.insert(s.plan_id) {
                            return Err(Status::invalid_argument(format!(
                                "cyclic WithRelations reference for plan_id {}",
                                s.plan_id
                            )));
                        }
                        if let Err(err) = self.budget.enter_ref() {
                            self.visiting.remove(&s.plan_id);
                            return Err(err);
                        }
                        let subplan = self.plan(ref_rel);
                        self.budget.leave_ref();
                        self.visiting.remove(&s.plan_id);
                        let subplan = subplan?;
                        match sub_ty {
                            SubqueryType::Scalar => Expr::ScalarSubquery(Box::new(subplan)),
                            SubqueryType::Exists => Expr::Exists {
                                subquery: Box::new(subplan),
                                negated: false,
                            },
                            SubqueryType::In => {
                                if s.in_subquery_values.len() != 1 {
                                    return Err(crate::unsupported(
                                        "in-subquery",
                                        "multi-column IN subquery",
                                    ));
                                }
                                let lhs = self.expr(&s.in_subquery_values[0])?;
                                Expr::InSubquery {
                                    expr: Box::new(lhs),
                                    subquery: Box::new(subplan),
                                    negated: false,
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            E::ExpressionString(s) if self.lambdas > 0 => from_sql::parse_expr_in_lambda(&s.expression)?,
            E::ExpressionString(s) => from_sql::parse_expr(&s.expression)?,
            E::Alias(a) => self.alias(a)?,
            E::Cast(c) => {
                let to = match required(c.cast_to_type.as_ref(), "cast target")? {
                    CastToType::Type(t) => data_type(t)?,
                    CastToType::TypeStr(s) => parse_ddl(s)?,
                };
                let mode =
                    EvalMode::try_from(c.eval_mode).map_err(|_| Status::invalid_argument("invalid cast mode"))?;
                Expr::Cast {
                    expr: Box::new(self.expr(required(c.expr.as_deref(), "cast expression")?)?),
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
            // `SparkConnectPlanner.transformLambdaFunction` and
            // `transformUnresolvedNamedLambdaVariable` (Spark 4.3.0).
            E::LambdaFunction(l) => {
                // Spark checks the argument count, then the body, then the argument names.
                if !(1..=3).contains(&l.arguments.len()) {
                    return Err(crate::errors::invalid_plan(
                        "CONNECT_INVALID_PLAN.LAMBDA_FUNCTION_ARGUMENT_COUNT_INVALID",
                        [l.arguments.len().to_string()],
                    ));
                }
                self.lambdas += 1;
                let body = self.expr(l.function.as_deref().ok_or_else(expression_type_not_set)?);
                self.lambdas -= 1;
                let body = body?;
                if l.arguments.iter().any(|v| v.name_parts.is_empty()) {
                    return Err(lambda_variable_without_name());
                }
                let params = l
                    .arguments
                    .iter()
                    .map(|v| match v.name_parts.as_slice() {
                        [name] => Ok(name.clone()),
                        // Spark joins the parts into one name no reference can spell.
                        _ => Err(crate::unsupported("proto-option", "multi-part lambda argument name")),
                    })
                    .collect::<Result<_, _>>()?;
                Expr::Lambda { params, body: Box::new(body), connect: true }
            }
            E::UnresolvedNamedLambdaVariable(v) => {
                if v.name_parts.is_empty() {
                    return Err(lambda_variable_without_name());
                }
                Expr::LambdaVar(v.name_parts.clone())
            }
            other => return Err(unknown_variant("expression", other)),
        })
    }

    fn window_frame(&mut self, f: &'a expression::window::WindowFrame) -> Result<WindowFrame, Status> {
        use expression::window::window_frame::{FrameBoundary, FrameType, frame_boundary::Boundary};
        let mut bound = |b: Option<&'a FrameBoundary>| -> Result<FrameBound, Status> {
            Ok(match required(b.and_then(|b| b.boundary.as_ref()), "window frame boundary")? {
                Boundary::CurrentRow(_) => FrameBound::CurrentRow,
                Boundary::Unbounded(_) => FrameBound::Unbounded,
                Boundary::Value(v) => FrameBound::offset(self.expr(v)?, false)?,
            })
        };
        let range = match f.frame_type() {
            FrameType::Row => false,
            FrameType::Range => true,
            FrameType::Undefined => return Err(Status::invalid_argument("invalid window frame type")),
        };
        Ok(WindowFrame { range, lower: bound(f.lower.as_deref())?, upper: bound(f.upper.as_deref())? })
    }

    fn alias(&mut self, a: &'a expression::Alias) -> Result<Expr, Status> {
        if a.metadata.is_some() {
            return Err(crate::unsupported("proto-option", "expression Alias with metadata"));
        }
        let expr = Box::new(self.expr(required(a.expr.as_deref(), "alias expression")?)?);
        Ok(match a.name.as_slice() {
            [] => return Err(Status::invalid_argument("alias without a name")),
            [name] => Expr::Alias { expr, name: name.clone() },
            _ => Expr::MultiAlias { expr, names: a.name.clone() },
        })
    }

    fn sort_order(&mut self, o: &'a expression::SortOrder) -> Result<SortOrder, Status> {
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
            expr: self.expr(required(o.child.as_deref(), "sort expression")?)?,
            desc: direction == SortDirection::Descending,
            nulls_first,
        })
    }
}

pub fn plan_with_default(rel: &pb::Relation, default_format: &str) -> Result<Plan, Status> {
    let mut budget = DecodeBudget::default();
    DecodeCtx::new(default_format, &mut budget).plan(rel)
}

#[cfg(test)]
fn expr(e: &pb::Expression) -> Result<Expr, Status> {
    let mut budget = DecodeBudget::default();
    DecodeCtx::new("parquet", &mut budget).expr(e)
}

#[cfg(test)]
fn sort_order(o: &expression::SortOrder) -> Result<SortOrder, Status> {
    let mut budget = DecodeBudget::default();
    DecodeCtx::new("parquet", &mut budget).sort_order(o)
}

fn literal_expr(l: &expression::Literal, budget: &mut DecodeBudget) -> Result<Expr, Status> {
    use expression::literal::LiteralType as LT;
    check_calendar_interval_literal(l)?;
    match l.literal_type.as_ref() {
        Some(LT::Array(a)) => {
            let mut args = Vec::with_capacity(a.elements.len().min(1024));
            for elem in &a.elements {
                budget.enter_expr()?;
                let res = literal_expr(elem, budget);
                budget.leave_expr();
                args.push(res?);
            }
            let expr =
                Box::new(Expr::Function { name: "array".into(), args, distinct: false, filter: None });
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
        Some(LT::Map(m)) => {
            if m.keys.len() != m.values.len() {
                return Err(Status::invalid_argument("map literal keys/values length mismatch"));
            }
            let mut args = Vec::with_capacity((m.keys.len() * 2).min(1024));
            for (k, v) in m.keys.iter().zip(&m.values) {
                budget.enter_expr()?;
                let rk = literal_expr(k, budget);
                budget.leave_expr();
                args.push(rk?);
                budget.enter_expr()?;
                let rv = literal_expr(v, budget);
                budget.leave_expr();
                args.push(rv?);
            }
            let expr =
                Box::new(Expr::Function { name: "map".into(), args, distinct: false, filter: None });
            #[allow(deprecated)]
            let to = match &l.data_type {
                Some(t) => data_type(t)?,
                None => DataType::Map(
                    Box::new(data_type(required(m.key_type.as_ref(), "map key type")?)?),
                    Box::new(data_type(required(m.value_type.as_ref(), "map value type")?)?),
                    true,
                ),
            };
            Ok(Expr::Cast { expr, to, mode: crate::ir::EvalMode::Unspecified, keep_name: true })
        }
        Some(LT::Struct(s)) => {
            #[allow(deprecated)]
            let st = match &l.data_type {
                Some(t) => data_type(t)?,
                None => data_type(required(s.struct_type.as_ref(), "struct literal type")?)?,
            };
            let DataType::Struct(fields) = &st else {
                return Err(Status::invalid_argument("struct literal requires StructType"));
            };
            if fields.len() != s.elements.len() {
                return Err(Status::invalid_argument("struct literal field/element count mismatch"));
            }
            let mut args = Vec::with_capacity(s.elements.len().min(1024));
            for (f, elem) in fields.iter().zip(&s.elements) {
                budget.enter_expr()?;
                let res = literal_expr(elem, budget);
                budget.leave_expr();
                args.push(Expr::Alias { expr: Box::new(res?), name: f.name.clone() });
            }
            let expr =
                Box::new(Expr::Function { name: "struct".into(), args, distinct: false, filter: None });
            Ok(Expr::Cast { expr, to: st, mode: crate::ir::EvalMode::Unspecified, keep_name: true })
        }
        // Spark types a string literal as its `data_type` says, collation included.
        Some(LT::String(v)) => Ok(match string_literal_collation(l)? {
            None => Expr::Literal(Literal::String(v.clone())),
            Some(collation) => Expr::Function {
                name: crate::analyze::TYPED_LITERAL.into(),
                args: vec![Expr::Literal(Literal::String(v.clone())), Expr::Literal(Literal::String(collation.name()))],
                distinct: false,
                filter: None,
            },
        }),
        _ => Ok(Expr::Literal(literal(l)?)),
    }
}

/// The collation a string literal declares in its `data_type`: `None` is the default STRING.
fn string_literal_collation(l: &expression::Literal) -> Result<Option<crate::ir::Collation>, Status> {
    match l.data_type.as_ref().map(data_type).transpose()? {
        Some(DataType::CollatedString(collation)) => Ok(Some(collation)),
        _ => Ok(None),
    }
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
        // Only an expression carries a collated literal; see `literal_expr`.
        L::String(_) if string_literal_collation(l)?.is_some() => {
            return Err(crate::unsupported("collation", "collated string literal outside an expression"));
        }
        L::String(v) => Literal::String(v.clone()),
        L::Date(v) => Literal::Date(*v),
        L::Timestamp(v) => Literal::Timestamp(*v),
        L::TimestampNtz(v) => Literal::TimestampNtz(*v),
        L::YearMonthInterval(months) => {
            let (start, end) = match &l.data_type {
                Some(dt) => match data_type(dt)? {
                    DataType::YearMonthInterval(s, e) => (s, e),
                    _ => {
                        return Err(Status::invalid_argument(
                            "year_month_interval literal data_type mismatch",
                        ));
                    }
                },
                None => (YearMonthField::Year, YearMonthField::Month),
            };
            // Normalize by endField using signed remainder (truncating toward zero without
            // `.abs()`, so i32::MIN never overflows), matching Spark LiteralExpressionProtoConverter.
            let months = if end == YearMonthField::Year {
                months - (months % 12)
            } else {
                *months
            };
            Literal::YearMonthInterval { months, start, end }
        }
        L::DayTimeInterval(micros) => {
            let (start, end) = match &l.data_type {
                Some(dt) => match data_type(dt)? {
                    DataType::DayTimeInterval(s, e) => (s, e),
                    _ => {
                        return Err(Status::invalid_argument(
                            "day_time_interval literal data_type mismatch",
                        ));
                    }
                },
                None => (DayTimeField::Day, DayTimeField::Second),
            };
            const US_PER_MINUTE: i64 = 60_000_000;
            const US_PER_HOUR: i64 = 60 * US_PER_MINUTE;
            const US_PER_DAY: i64 = 24 * US_PER_HOUR;
            let unit = match end {
                DayTimeField::Day => US_PER_DAY,
                DayTimeField::Hour => US_PER_HOUR,
                DayTimeField::Minute => US_PER_MINUTE,
                DayTimeField::Second => 1,
            };
            // Normalize by endField using signed remainder (truncating toward zero without
            // `.abs()`, so i64::MIN never overflows), matching Spark LiteralExpressionProtoConverter.
            let micros = if unit > 1 { micros - (micros % unit) } else { *micros };
            Literal::DayTimeInterval { micros, start, end }
        }
        L::Time(t) => {
            const NANOS_PER_DAY: i64 = 86_400_000_000_000;
            if !(0..NANOS_PER_DAY).contains(&t.nano) {
                return Err(Status::invalid_argument(format!(
                    "time literal nano {} out of range [0, {NANOS_PER_DAY})",
                    t.nano
                )));
            }
            let precision = match &l.data_type {
                Some(dt) => match data_type(dt)? {
                    DataType::Time(p) => p,
                    _ => {
                        return Err(Status::invalid_argument("time literal data_type mismatch"));
                    }
                },
                None => validate_time_precision(t.precision.unwrap_or(6))?,
            };
            // Preserve raw nano without truncation on decode (Spark LiteralExpressionProtoConverter).
            Literal::Time { nanos: t.nano, precision }
        }
        L::CalendarInterval(i) => Literal::CalendarInterval {
            months: i.months,
            days: i.days,
            micros: i.microseconds,
        },
        other => return Err(unknown_variant("literal", other)),
    })
}

fn validate_time_precision(p: i32) -> Result<u8, Status> {
    if !(0..=9).contains(&p) {
        return Err(crate::errors::frontend(
            crate::errors::SparkExceptionKind::SparkException,
            "UNSUPPORTED_TIME_PRECISION",
            [p.to_string()],
        ));
    }
    Ok(p as u8)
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
        // Spark `DataTypeProtoConverter.toCatalystStringType`: only an empty name is the
        // default STRING. PySpark names UTF8_BINARY for every `StringType()`, and Spark then
        // answers with the explicit `string collate UTF8_BINARY` type.
        K::String(s) if !s.collation.is_empty() => T::CollatedString(crate::ir::Collation::by_name(&s.collation)?),
        K::String(_) | K::Char(_) | K::VarChar(_) => T::String,
        K::Date(_) => T::Date,
        K::Timestamp(_) => T::Timestamp,
        K::TimestampNtz(_) => T::TimestampNtz,
        K::YearMonthInterval(ym) => match (ym.start_field, ym.end_field) {
            (None, None) => T::YearMonthInterval(YearMonthField::Year, YearMonthField::Month),
            (Some(s), None) => {
                let sf = YearMonthField::from_proto(s).ok_or_else(|| {
                    Status::invalid_argument(format!("invalid year_month_interval start_field {s}"))
                })?;
                T::YearMonthInterval(sf, sf)
            }
            (None, Some(_)) => {
                return Err(Status::invalid_argument(
                    "year_month_interval end_field requires start_field",
                ));
            }
            (Some(s), Some(e)) => {
                let sf = YearMonthField::from_proto(s).ok_or_else(|| {
                    Status::invalid_argument(format!("invalid year_month_interval start_field {s}"))
                })?;
                let ef = YearMonthField::from_proto(e).ok_or_else(|| {
                    Status::invalid_argument(format!("invalid year_month_interval end_field {e}"))
                })?;
                if sf > ef {
                    return Err(Status::invalid_argument(format!(
                        "invalid year_month_interval field range {s}..{e}"
                    )));
                }
                T::YearMonthInterval(sf, ef)
            }
        },
        K::DayTimeInterval(dt) => match (dt.start_field, dt.end_field) {
            (None, None) => T::DayTimeInterval(DayTimeField::Day, DayTimeField::Second),
            (Some(s), None) => {
                let sf = DayTimeField::from_proto(s).ok_or_else(|| {
                    Status::invalid_argument(format!("invalid day_time_interval start_field {s}"))
                })?;
                T::DayTimeInterval(sf, sf)
            }
            (None, Some(_)) => {
                return Err(Status::invalid_argument(
                    "day_time_interval end_field requires start_field",
                ));
            }
            (Some(s), Some(e)) => {
                let sf = DayTimeField::from_proto(s).ok_or_else(|| {
                    Status::invalid_argument(format!("invalid day_time_interval start_field {s}"))
                })?;
                let ef = DayTimeField::from_proto(e).ok_or_else(|| {
                    Status::invalid_argument(format!("invalid day_time_interval end_field {e}"))
                })?;
                if sf > ef {
                    return Err(Status::invalid_argument(format!(
                        "invalid day_time_interval field range {s}..{e}"
                    )));
                }
                T::DayTimeInterval(sf, ef)
            }
        },
        K::Time(t) => T::Time(validate_time_precision(t.precision.unwrap_or(6))?),
        K::CalendarInterval(_) => T::CalendarInterval,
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
    let ty = if s.trim_start().starts_with(['{', '"']) {
        let json = serde_json::from_str(s)
            .map_err(|e| Status::invalid_argument(format!("invalid JSON schema: {e}")))?;
        json_type(&json, provider)?
    } else {
        ddl_type(s, provider)?
    };
    // No source or local relation is read under a collation.
    if crate::types::contains_collation(&ty) {
        return Err(crate::unsupported("collation", "collated string in a relation schema"));
    }
    Ok(ty)
}

fn ddl_type(s: &str, provider: Option<&dyn Provider>) -> Result<DataType, Status> {
    let (ty, has_annotations) = crate::ir::parse_ddl_type(s)?;
    // No source or local relation decodes nanosecond timestamps into the DECIMAL carrier.
    if crate::types::contains_timestamp_nanos(&ty) {
        return Err(crate::unsupported("type", "nanosecond timestamp in a schema"));
    }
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
                // Spark's own JSON names a field's collations in its metadata.
                if f.get("metadata").is_some_and(|m| m.get("__COLLATIONS").is_some()) {
                    return Err(crate::unsupported("collation", "collated string in a relation schema"));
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
                lower: FrameBound::Offset { value: -2, scale: 0, preceding: false, ty: crate::ir::FrameOffsetType::Long },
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
        assert_eq!(data_type(&ty(K::Time(Default::default()))).unwrap(), T::Time(6));
        assert_eq!(
            data_type(&ty(K::Time(dt::Time { precision: Some(0), type_variation_reference: 0 })))
                .unwrap(),
            T::Time(0)
        );
        assert_eq!(
            data_type(&ty(K::Time(dt::Time { precision: Some(9), type_variation_reference: 0 })))
                .unwrap(),
            T::Time(9)
        );
        assert!(
            data_type(&ty(K::Time(dt::Time { precision: Some(10), type_variation_reference: 0 })))
                .unwrap_err()
                .message()
                .contains("UNSUPPORTED_TIME_PRECISION")
        );
        assert_eq!(
            data_type(&ty(K::YearMonthInterval(Default::default()))).unwrap(),
            T::YearMonthInterval(YearMonthField::Year, YearMonthField::Month)
        );
        assert_eq!(
            data_type(&ty(K::YearMonthInterval(dt::YearMonthInterval {
                start_field: Some(1),
                end_field: None,
                type_variation_reference: 0,
            })))
            .unwrap(),
            T::YearMonthInterval(YearMonthField::Month, YearMonthField::Month)
        );
        assert_eq!(
            data_type(&ty(K::YearMonthInterval(dt::YearMonthInterval {
                start_field: None,
                end_field: Some(1),
                type_variation_reference: 0,
            })))
            .unwrap_err()
            .code(),
            Code::InvalidArgument
        );
        assert_eq!(
            data_type(&ty(K::DayTimeInterval(dt::DayTimeInterval {
                start_field: Some(1),
                end_field: Some(3),
                type_variation_reference: 0,
            })))
            .unwrap(),
            T::DayTimeInterval(DayTimeField::Hour, DayTimeField::Second)
        );
        assert_eq!(
            data_type(&ty(K::DayTimeInterval(dt::DayTimeInterval {
                start_field: Some(3),
                end_field: Some(1),
                type_variation_reference: 0,
            })))
            .unwrap_err()
            .code(),
            Code::InvalidArgument
        );
        assert_eq!(
            data_type(&ty(K::CalendarInterval(Default::default()))).unwrap(),
            T::CalendarInterval
        );
        let interval = expression::Literal {
            literal_type: Some(L::CalendarInterval(expression::literal::CalendarInterval {
                months: -14,
                days: 3,
                microseconds: i64::MIN,
            })),
            data_type: None,
        };
        assert_eq!(
            literal(&interval).unwrap(),
            Literal::CalendarInterval { months: -14, days: 3, micros: i64::MIN }
        );
        // `LiteralValueProtoConverter.getProtoDataType`: the explicit type must be compatible.
        let binary_type = ty(K::Binary(Default::default()));
        let interval_type = ty(K::CalendarInterval(Default::default()));
        let incompatible = |literal_type, data_type, parameters: &str| {
            let status = expr(&e(E::Literal(expression::Literal {
                literal_type: Some(literal_type),
                data_type: Some(data_type),
            })))
            .unwrap_err();
            assert_eq!(
                status.message(),
                format!(
                    "[CONNECT_INVALID_PLAN.INCOMPATIBLE_LITERAL_DATA_TYPE] The Spark Connect plan is invalid. {parameters}"
                )
            );
        };
        incompatible(
            interval.literal_type.clone().unwrap(),
            binary_type.clone(),
            "Incompatible data type BINARY for literal CALENDAR_INTERVAL",
        );
        // An explicit empty `data_type {}` is not an omitted one.
        incompatible(
            interval.literal_type.clone().unwrap(),
            pb::DataType { kind: None },
            "Incompatible data type KIND_NOT_SET for literal CALENDAR_INTERVAL",
        );
        incompatible(
            L::Binary(vec![0; 16]),
            interval_type.clone(),
            "Incompatible data type CALENDAR_INTERVAL for literal BINARY",
        );
        incompatible(
            L::YearMonthInterval(1),
            interval_type.clone(),
            "Incompatible data type CALENDAR_INTERVAL for literal YEAR_MONTH_INTERVAL",
        );
        // A matching explicit type and a typed NULL are unaffected.
        let typed = expression::Literal { data_type: Some(interval_type.clone()), ..interval.clone() };
        assert_eq!(
            expr(&e(E::Literal(typed))).unwrap(),
            Expr::Literal(Literal::CalendarInterval { months: -14, days: 3, micros: i64::MIN })
        );
        let typed_null = expression::Literal {
            literal_type: Some(L::Null(binary_type)),
            data_type: Some(interval_type),
        };
        assert_eq!(expr(&e(E::Literal(typed_null))).unwrap(), Expr::Literal(Literal::Null(T::CalendarInterval)));
        // Raw nano is preserved without truncation on decode
        let raw_time = expression::Literal {
            literal_type: Some(L::Time(expression::literal::Time {
                nano: 123_456_789,
                precision: Some(3),
            })),
            data_type: None,
        };
        assert_eq!(
            literal(&raw_time).unwrap(),
            Literal::Time { nanos: 123_456_789, precision: 3 }
        );
        // Out-of-range nano rejected
        let bad_time = expression::Literal {
            literal_type: Some(L::Time(expression::literal::Time {
                nano: 86_400_000_000_000,
                precision: Some(6),
            })),
            data_type: None,
        };
        assert_eq!(literal(&bad_time).unwrap_err().code(), Code::InvalidArgument);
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

    #[test]
    fn with_relations_diamond_dag_respects_decode_budget() {
        // Build a 14-layer diamond DAG (ref depth 14 < MAX_DECODE_REF_DEPTH=16) where each
        // level references the previous level twice via ScalarSubquery expressions.
        // Total expanded nodes = 3 * 2^13 - 2 = 24,574 > MAX_DECODE_NODES (8,192), so this
        // must trip `[U-expansion]` (node budget), NOT `[U-subquery]` (ref depth budget).
        let sub_expr = |pid: i64| {
            e(E::SubqueryExpression(pb::SubqueryExpression {
                plan_id: pid,
                subquery_type: pb::subquery_expression::SubqueryType::Scalar as i32,
                in_subquery_values: vec![],
                ..Default::default()
            }))
        };
        let mut refs = Vec::new();
        refs.push(*range(1));
        for level in 2..=14i64 {
            let prev = level - 1;
            let add = e(E::UnresolvedFunction(expression::UnresolvedFunction {
                function_name: "+".into(),
                arguments: vec![sub_expr(prev), sub_expr(prev)],
                ..Default::default()
            }));
            refs.push(rel(
                level,
                R::Project(Box::new(pb::Project {
                    input: Some(range(100 + level)),
                    expressions: vec![add],
                })),
            ));
        }
        let root = rel(
            200,
            R::Project(Box::new(pb::Project {
                input: Some(range(201)),
                expressions: vec![sub_expr(14)],
            })),
        );
        let with_rels = rel(
            202,
            R::WithRelations(Box::new(pb::WithRelations {
                root: Some(Box::new(root)),
                references: refs,
            })),
        );
        let err = plan(&with_rels).unwrap_err();
        assert_eq!(err.code(), Code::Unimplemented);
        assert!(
            err.message().contains("[U-expansion]"),
            "expected [U-expansion] for shallow diamond WithRelations DAG, got: {err}"
        );
        assert!(
            !err.message().contains("[U-subquery]"),
            "must hit expansion budget before ref-depth budget: {err}"
        );
    }

    #[test]
    fn local_relation_decode_byte_budget() {
        // A single 4 MiB LocalRelation referenced 17 times in one shallow Project (depth 1,
        // ~20 nodes) totals 68 MiB > MAX_DECODE_LOCAL_BYTES (64 MiB) and must be rejected
        // before cloning the 17th payload.
        let sub_expr = |pid: i64| {
            e(E::SubqueryExpression(pb::SubqueryExpression {
                plan_id: pid,
                subquery_type: pb::subquery_expression::SubqueryType::Scalar as i32,
                in_subquery_values: vec![],
                ..Default::default()
            }))
        };
        let payload = vec![0u8; 4 * 1024 * 1024];
        let local_ref = rel(
            1,
            R::LocalRelation(pb::LocalRelation {
                data: Some(payload),
                schema: None,
            }),
        );
        let root = rel(
            2,
            R::Project(Box::new(pb::Project {
                input: Some(range(3)),
                expressions: (0..17).map(|_| sub_expr(1)).collect(),
            })),
        );
        let with_rels = rel(
            4,
            R::WithRelations(Box::new(pb::WithRelations {
                root: Some(Box::new(root)),
                references: vec![local_ref],
            })),
        );
        let err = plan(&with_rels).unwrap_err();
        assert_eq!(err.code(), Code::Unimplemented);
        assert!(
            err.message().contains("[U-expansion]")
                && err.message().contains("local relation byte budget"),
            "expected [U-expansion] local relation byte budget error, got: {err}"
        );
    }

    #[test]
    #[allow(deprecated)]
    fn nested_array_literal_respects_expr_budget() {
        // Build a 2-level nested array literal with 260 * 260 = 67,600 leaf literals
        // (> MAX_DECODE_EXPRS = 65,536) inside a single pb::Expression.
        let int_ty = pb::DataType { kind: Some(pb::data_type::Kind::Integer(Default::default())) };
        let inner_arr_ty = pb::DataType {
            kind: Some(pb::data_type::Kind::Array(Box::new(pb::data_type::Array {
                element_type: Some(Box::new(int_ty.clone())),
                contains_null: true,
                ..Default::default()
            }))),
        };
        let leaf = expression::Literal {
            literal_type: Some(expression::literal::LiteralType::Integer(1)),
            ..Default::default()
        };
        let inner = expression::Literal {
            literal_type: Some(expression::literal::LiteralType::Array(
                expression::literal::Array {
                    element_type: Some(int_ty),
                    elements: vec![leaf; 260],
                },
            )),
            ..Default::default()
        };
        let outer = e(E::Literal(expression::Literal {
            literal_type: Some(expression::literal::LiteralType::Array(
                expression::literal::Array {
                    element_type: Some(inner_arr_ty),
                    elements: vec![inner; 260],
                },
            )),
            ..Default::default()
        }));
        let err = expr(&outer).unwrap_err();
        assert_eq!(err.code(), Code::Unimplemented);
        assert!(
            err.message().contains("[U-expansion]")
                && err.message().contains("expression expansion budget"),
            "expected [U-expansion] expression expansion budget error, got: {err}"
        );
    }
}
