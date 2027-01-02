//! Shared Spark read planning, preview and response streaming.
mod preview;
use super::*;
use crate::backend::{Operation, RunningRead};
use crate::logical::{Input, Leaf, Read};
use pb::execute_plan_response::{ArrowBatch, ResponseType, SqlCommandResult};
use tokio_stream::wrappers::ReceiverStream;

/// Runs `f`, a SQL parse or a Connect plan decode, with the session's nanosecond timestamp flag
/// known to the type parser, as Spark's parser knows it. The analyzer rejects a malformed value.
fn with_nanos_flag<R>(settings: &HashMap<String, String>, f: impl FnOnce() -> R) -> R {
    match settings.get("spark.sql.timestampNanosTypes.enabled").map(|v| v.to_ascii_lowercase()).as_deref() {
        Some("true") => ir::with_timestamp_nanos_flag(true, f),
        None | Some("false") => ir::with_timestamp_nanos_flag(false, f),
        Some(_) => f(),
    }
}

fn decode_plan(rel: &pb::Relation, settings: &HashMap<String, String>) -> Result<ir::Plan, Status> {
    let format = settings.get("spark.sql.sources.default").map_or("parquet", String::as_str);
    with_nanos_flag(settings, || from_proto::plan_with_default(rel, format))
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, Status> + Send + 'static,
) -> Result<T, Status> {
    tokio::task::spawn_blocking(work).await.map_err(err)?
}

pub async fn execute_plan(
    server: &Server,
    request: Request<pb::ExecutePlanRequest>,
) -> Result<Response<ResponseStream>, Status> {
    let req = request.into_inner();
    let sess = server.session(&req.session_id)?;
    let op_type = req.plan.and_then(|p| p.op_type).ok_or_else(|| Status::invalid_argument("missing plan"))?;
    // PySpark requests reattachable execution by default. Successful streams
    // always send ResultComplete, and no responses are retained for replay.
    let op = req.operation_id.unwrap_or_else(|| server.new_id());
    Ok(Response::new(stream(server.backend.clone(), sess, req.session_id, op, op_type)))
}

pub async fn analyze_plan(
    server: &Server,
    request: Request<pb::AnalyzePlanRequest>,
) -> Result<Response<pb::AnalyzePlanResponse>, Status> {
    let req = request.into_inner();
    let sess = server.session(&req.session_id)?;
    let analyze = req.analyze.ok_or_else(|| Status::invalid_argument("missing analyze"))?;
    let result = match analyze {
        areq::Analyze::Schema(schema) => {
            let Some(pb::plan::OpType::Root(rel)) = schema.plan.and_then(|p| p.op_type) else {
                return Err(unsupported("command", "non-read schema"));
            };
            let op = Operation::snapshot(&sess).map_err(numbered)?;
            self::analyze(&server.backend, &op, rel, |read, preview| {
                let schema = if preview.is_some() {
                    spark_struct(preview::schema().fields())?
                } else {
                    spark_struct_from_ir(&lower_plan::output_fields(&read))
                };
                Ok(aresp::Result::Schema(aresp::Schema { schema: Some(schema) }))
            })
            .await
            .map_err(numbered)?
        }
        areq::Analyze::SparkVersion(_) | areq::Analyze::DdlParse(_) => {
            // Protocol metadata does not resolve or execute a relation.
            let session = sess.clone();
            blocking(move || metadata(&session, analyze)).await.map_err(numbered)?
        }
        _ => return Err(unsupported("command", "unsupported AnalyzePlan operation")),
    };
    Ok(Response::new(pb::AnalyzePlanResponse {
        session_id: req.session_id,
        server_side_session_id: sess.server_id.clone(),
        result: Some(result),
    }))
}

pub fn numbered(s: Status) -> Status {
    if let Some(cause) = std::error::Error::source(&s).and_then(|e| e.downcast_ref::<errors::SparkError>()) {
        return cause.clone().into_status();
    }
    if !s.details().is_empty() {
        return s;
    }
    // The SQL parser accepts a different language. Only diagnostics
    // proved by Spark's grammar may escape as PARSE_SYNTAX_ERROR.
    if let Some(reason) = s.message().strip_prefix("[PARSE_SYNTAX_ERROR] ")
        && !matches!(
            reason,
            "LIMIT must precede OFFSET"
                | "ROW or ROWS after OFFSET"
                | "chained SQL predicates"
                | "fractional long suffix"
        )
    {
        return unsupported("sql-syntax", "syntax outside the verified Spark grammar");
    }
    if let Some(reason) = s.message().strip_prefix("[PARSE_SYNTAX_ERROR] ") {
        return errors::SparkErrorSite::new("PARSE_SYNTAX_ERROR", errors::SparkExceptionKind::Parse)
            .error(vec![reason.into(), String::new()])
            .into_status();
    }
    if s.code() == tonic::Code::Internal {
        return errors::SparkError::internal_error(s.message()).into_status();
    }
    s
}

pub fn metadata(_sess: &Sess, request: areq::Analyze) -> Result<aresp::Result, Status> {
    Ok(match request {
        areq::Analyze::DdlParse(d) => {
            let t = ir::parse_ddl(&d.ddl_string)?;
            // The answer depends on the session's nanosecond feature flag, and no client is
            // proven to read the nanosecond Connect types yet.
            if crate::types::contains_timestamp_nanos(&t) {
                return Err(crate::unsupported("type", "nanosecond timestamp DDL type"));
            }
            aresp::Result::DdlParse(aresp::DdlParse { parsed: Some(spark_type_from_ir(&t)) })
        }
        areq::Analyze::SparkVersion(_) => {
            aresp::Result::SparkVersion(aresp::SparkVersion { version: SPARK_VERSION.into() })
        }
        _ => return Err(Status::internal("non-metadata request")),
    })
}

/// Decode and analyze on the blocking pool. Only discovery crosses the
/// asynchronous boundary, with one immutable configuration for both stages.
async fn analyze<T: Send + 'static>(
    backend: &GooseBackend,
    op: &Operation,
    rel: pb::Relation,
    finish: impl FnOnce(Read, Option<preview::Preview>) -> Result<T, Status> + Send + 'static,
) -> Result<T, Status> {
    let conf = op.conf.clone();
    let views = op.views.clone();
    let (plan, show, requests) = blocking(move || {
        let (input, show) = match rel.rel_type {
            Some(pb::relation::RelType::ShowString(mut s)) => {
                let input =
                    s.input.take().ok_or_else(|| Status::invalid_argument("missing preview input"))?;
                (*input, Some(s))
            }
            _ => (rel, None),
        };
        let plan = decode_plan(&input, &conf.settings)?;
        let plan = resolve_views(plan, &views)?;
        let requests = sources::collect(&plan, &conf.settings);
        Ok((plan, show, requests))
    })
    .await?;
    let evidence = backend.discover(op, requests).await;
    let backend = backend.clone();
    let conf = op.conf.clone();
    blocking(move || {
        let mut read = analyze::analyze(plan, &conf, &evidence)?;
        for import in &read.imports {
            backend::validate_import(&backend, import)?;
        }
        let preview = if let Some(s) = show {
            if !matches!(read.plan.input, Input::Leaf(Leaf::Scan(_) | Leaf::Empty(_))) {
                return Err(unsupported("show", "relation ShowString"));
            }
            // Spark takes one extra row to decide whether to print a footer.
            read.plan.ops.push(logical::Op::Limit {
                count: Some(preview::count(&s) as u64 + 1),
                offset: 0,
                order: vec![],
            });
            Some(preview::Preview::new(&s, lower_plan::schema(&read)?.as_ref())?)
        } else {
            None
        };
        finish(read, preview)
    })
    .await
}

const MAX_VIEW_EXPANSION_NODES: usize = 65_536;
const MAX_VIEW_EXPANSION_DEPTH: usize = 64;

#[derive(Default)]
struct ExpansionBudget {
    nodes: usize,
    bytes: usize,
}

impl ExpansionBudget {
    fn charge_nodes(&mut self, count: usize) -> Result<(), Status> {
        self.nodes = self.nodes.saturating_add(count);
        if self.nodes > MAX_VIEW_EXPANSION_NODES {
            return Err(unsupported("expansion", "view expansion limit"));
        }
        Ok(())
    }

    fn charge_bytes(&mut self, bytes: usize) -> Result<(), Status> {
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes > crate::lower_plan::MAX_IMPORT_BYTES {
            return Err(unsupported("local", "LocalRelation inputs exceed 64 MiB"));
        }
        Ok(())
    }
}

fn literal_payload_bytes(lit: &ir::Literal) -> usize {
    match lit {
        ir::Literal::String(s) => s.len(),
        ir::Literal::Binary(b) => b.len(),
        _ => 0,
    }
}

fn plan_stats(plan: &ir::Plan) -> (usize, usize) {
    fn expr_stats(e: &ir::Expr, nodes: &mut usize, bytes: &mut usize) {
        use ir::Expr;
        match e {
            Expr::Literal(lit) => {
                *bytes = bytes.saturating_add(literal_payload_bytes(lit));
            }
            Expr::Interval(_) | Expr::Column { .. } | Expr::Star { .. } | Expr::LambdaVar(_) => {}
            Expr::Alias { expr, .. }
            | Expr::MultiAlias { expr, .. }
            | Expr::Cast { expr, .. }
            | Expr::Lambda { body: expr, .. } => expr_stats(expr, nodes, bytes),
            Expr::Function { args, filter, .. } => {
                for a in args {
                    expr_stats(a, nodes, bytes);
                }
                if let Some(f) = filter {
                    expr_stats(f, nodes, bytes);
                }
            }
            Expr::Window { function, spec, .. } => {
                expr_stats(function, nodes, bytes);
                for p in &spec.partition {
                    expr_stats(p, nodes, bytes);
                }
                for o in &spec.order {
                    expr_stats(&o.expr, nodes, bytes);
                }
            }
            Expr::ScalarSubquery(sub) | Expr::Exists { subquery: sub, .. } => {
                walk_plan(sub, nodes, bytes);
            }
            Expr::InSubquery { expr, subquery, .. } => {
                expr_stats(expr, nodes, bytes);
                walk_plan(subquery, nodes, bytes);
            }
            Expr::NamedArg { value, .. } => expr_stats(value, nodes, bytes),
        }
    }

    fn walk_plan(plan: &ir::Plan, nodes: &mut usize, bytes: &mut usize) {
        use ir::Node;
        *nodes = nodes.saturating_add(1);
        match &plan.node {
            Node::LocalRelation { data, .. } => {
                if let Some(d) = data {
                    *bytes = bytes.saturating_add(d.len());
                }
            }
            Node::WithCtes { input, ctes } => {
                for (_, c) in ctes {
                    walk_plan(c, nodes, bytes);
                }
                walk_plan(input, nodes, bytes);
            }
            Node::Join { left, right, on, .. } => {
                walk_plan(left, nodes, bytes);
                walk_plan(right, nodes, bytes);
                if let Some(c) = on {
                    expr_stats(c, nodes, bytes);
                }
            }
            Node::SetOp { left, right, .. } => {
                walk_plan(left, nodes, bytes);
                walk_plan(right, nodes, bytes);
            }
            Node::Project { input, exprs } => {
                if let Some(p) = input {
                    walk_plan(p, nodes, bytes);
                }
                for e in exprs {
                    expr_stats(e, nodes, bytes);
                }
            }
            Node::Filter { input, cond } | Node::Qualify { input, cond } => {
                walk_plan(input, nodes, bytes);
                expr_stats(cond, nodes, bytes);
            }
            Node::Sort { input, order, .. } => {
                walk_plan(input, nodes, bytes);
                for o in order {
                    expr_stats(&o.expr, nodes, bytes);
                }
            }
            Node::Aggregate { input, group, aggs, having, .. } => {
                walk_plan(input, nodes, bytes);
                for e in group.iter().chain(aggs).chain(having.as_ref()) {
                    expr_stats(e, nodes, bytes);
                }
            }
            Node::WithColumns { input, exprs } | Node::Drop { input, exprs, .. } => {
                walk_plan(input, nodes, bytes);
                for e in exprs {
                    expr_stats(e, nodes, bytes);
                }
            }
            Node::LateralView { input, generator, .. } => {
                walk_plan(input, nodes, bytes);
                expr_stats(generator, nodes, bytes);
            }
            Node::RepartitionByColumn { input, columns } => {
                walk_plan(input, nodes, bytes);
                for e in columns {
                    expr_stats(e, nodes, bytes);
                }
            }
            Node::Values(rows) => {
                for row in rows {
                    for e in row {
                        expr_stats(e, nodes, bytes);
                    }
                }
            }
            Node::TableFunction { args, .. } => {
                for e in args {
                    expr_stats(e, nodes, bytes);
                }
            }
            Node::Limit { input, .. }
            | Node::Distinct { input, .. }
            | Node::Alias { input, .. }
            | Node::View { input, .. }
            | Node::ToDf { input, .. }
            | Node::Rename { input, .. } => walk_plan(input, nodes, bytes),
            Node::Range { .. }
            | Node::Table { .. }
            | Node::Files(_)
            | Node::Empty { .. } => {}
        }
    }

    let (mut nodes, mut bytes) = (0usize, 0usize);
    walk_plan(plan, &mut nodes, &mut bytes);
    (nodes, bytes)
}

fn temp_view_lookup<'a>(
    parts: &'a [String],
    ctes: &std::collections::HashSet<String>,
) -> Option<(String, &'a str)> {
    match parts {
        [single] => {
            let key = single.to_ascii_lowercase();
            if ctes.contains(&key) { None } else { Some((key, single.as_str())) }
        }
        [schema, single] if schema.eq_ignore_ascii_case("session") => {
            Some((single.to_ascii_lowercase(), single.as_str()))
        }
        [cat, schema, single]
            if cat.eq_ignore_ascii_case("system") && schema.eq_ignore_ascii_case("session") =>
        {
            Some((single.to_ascii_lowercase(), single.as_str()))
        }
        _ => None,
    }
}

pub(crate) fn resolve_views(
    plan: ir::Plan,
    views: &HashMap<String, TempView>,
) -> Result<ir::Plan, Status> {
    resolve_views_with_expanding(plan, views, Vec::new())
}

fn resolve_views_with_expanding(
    plan: ir::Plan,
    views: &HashMap<String, TempView>,
    mut initial_expanding: Vec<String>,
) -> Result<ir::Plan, Status> {
    use std::collections::HashSet;

    if views.is_empty() {
        return Ok(plan);
    }

    fn expand_expr(
        expr: ir::Expr,
        ctes: &HashSet<String>,
        views: &HashMap<String, TempView>,
        expanding: &mut Vec<String>,
        budget: &mut ExpansionBudget,
    ) -> Result<ir::Expr, Status> {
        use ir::Expr;
        Ok(match expr {
            e @ (Expr::Literal(_)
            | Expr::Interval(_)
            | Expr::Column { .. }
            | Expr::Star { .. }
            | Expr::LambdaVar(_)) => e,
            Expr::Lambda { params, body, connect } => Expr::Lambda {
                params,
                connect,
                body: Box::new(expand_expr(*body, ctes, views, expanding, budget)?),
            },
            Expr::Alias { expr, name } => Expr::Alias {
                expr: Box::new(expand_expr(*expr, ctes, views, expanding, budget)?),
                name,
            },
            Expr::MultiAlias { expr, names } => Expr::MultiAlias {
                expr: Box::new(expand_expr(*expr, ctes, views, expanding, budget)?),
                names,
            },
            Expr::Cast { expr, to, mode, keep_name } => Expr::Cast {
                expr: Box::new(expand_expr(*expr, ctes, views, expanding, budget)?),
                to,
                mode,
                keep_name,
            },
            Expr::Function { name, args, distinct, filter } => Expr::Function {
                name,
                args: args
                    .into_iter()
                    .map(|a| expand_expr(a, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?,
                distinct,
                filter: filter
                    .map(|f| expand_expr(*f, ctes, views, expanding, budget).map(Box::new))
                    .transpose()?,
            },
            Expr::Window { function, mut spec, ignore_nulls } => {
                let function = Box::new(expand_expr(*function, ctes, views, expanding, budget)?);
                spec.partition = spec
                    .partition
                    .into_iter()
                    .map(|e| expand_expr(e, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?;
                for o in &mut spec.order {
                    let placeholder = Expr::Literal(ir::Literal::Null(ir::DataType::Null));
                    let inner = std::mem::replace(&mut o.expr, placeholder);
                    o.expr = expand_expr(inner, ctes, views, expanding, budget)?;
                }
                Expr::Window { function, spec, ignore_nulls }
            }
            Expr::ScalarSubquery(sub) => {
                Expr::ScalarSubquery(Box::new(expand_plan(*sub, ctes, views, expanding, budget)?))
            }
            Expr::Exists { subquery, negated } => Expr::Exists {
                subquery: Box::new(expand_plan(*subquery, ctes, views, expanding, budget)?),
                negated,
            },
            Expr::InSubquery { expr, subquery, negated } => Expr::InSubquery {
                expr: Box::new(expand_expr(*expr, ctes, views, expanding, budget)?),
                subquery: Box::new(expand_plan(*subquery, ctes, views, expanding, budget)?),
                negated,
            },
            Expr::NamedArg { name, value } => Expr::NamedArg {
                name,
                value: Box::new(expand_expr(*value, ctes, views, expanding, budget)?),
            },
        })
    }

    fn expand_plan(
        plan: ir::Plan,
        ctes: &HashSet<String>,
        views: &HashMap<String, TempView>,
        expanding: &mut Vec<String>,
        budget: &mut ExpansionBudget,
    ) -> Result<ir::Plan, Status> {
        use ir::Node;

        let plan_id = plan.plan_id;
        let node = match plan.into_node() {
            Node::LocalRelation { data, schema } => Node::LocalRelation { data, schema },
            Node::Table { name } => {
                if let Some((key, display)) = temp_view_lookup(&name, ctes)
                    && let Some(view) = views.get(&key)
                {
                    if let Some(pos) = expanding.iter().position(|v| v == &key) {
                        let cycle = expanding[pos..]
                            .iter()
                            .chain(std::iter::once(&key))
                            .map(|v| format!("`{v}`"))
                            .collect::<Vec<_>>()
                            .join(" -> ");
                        return Err(errors::analysis("RECURSIVE_VIEW", [format!("`{key}`"), cycle]));
                    }
                    if expanding.len() >= MAX_VIEW_EXPANSION_DEPTH {
                        return Err(unsupported("expansion", "view expansion depth limit"));
                    }
                    let display = display.to_string();
                    match view {
                        TempView::DataFrame { plan: df_plan, conf, node_count, payload_bytes } => {
                            budget.charge_nodes(*node_count)?;
                            budget.charge_bytes(*payload_bytes)?;
                            Node::View {
                                input: Box::new((**df_plan).clone()),
                                name: display,
                                schema: None,
                                conf: Arc::clone(conf),
                            }
                        }
                        TempView::Sql {
                            plan: view_plan,
                            schema,
                            conf,
                            node_count,
                            payload_bytes,
                        } => {
                            budget.charge_nodes(*node_count)?;
                            budget.charge_bytes(*payload_bytes)?;
                            expanding.push(key);
                            let expanded = expand_plan(
                                (**view_plan).clone(),
                                &HashSet::new(),
                                views,
                                expanding,
                                budget,
                            );
                            expanding.pop();
                            Node::View {
                                input: Box::new(expanded?),
                                name: display,
                                schema: Some(schema.to_vec()),
                                conf: Arc::clone(conf),
                            }
                        }
                    }
                } else {
                    Node::Table { name }
                }
            }
            Node::WithCtes { input, ctes: defs } => {
                let mut next_scope = ctes.clone();
                let mut new_defs = Vec::with_capacity(defs.len());
                for (name, child) in defs {
                    let child = expand_plan(child, &next_scope, views, expanding, budget)?;
                    next_scope.insert(name.to_ascii_lowercase());
                    new_defs.push((name, child));
                }
                let input = Box::new(expand_plan(*input, &next_scope, views, expanding, budget)?);
                Node::WithCtes { input, ctes: new_defs }
            }
            Node::Join { left, right, kind, on, using, natural } => Node::Join {
                left: Box::new(expand_plan(*left, ctes, views, expanding, budget)?),
                right: Box::new(expand_plan(*right, ctes, views, expanding, budget)?),
                kind,
                on: on
                    .map(|c| expand_expr(c, ctes, views, expanding, budget))
                    .transpose()?,
                using,
                natural,
            },
            Node::SetOp { left, right, op, all, by_name, allow_missing } => Node::SetOp {
                left: Box::new(expand_plan(*left, ctes, views, expanding, budget)?),
                right: Box::new(expand_plan(*right, ctes, views, expanding, budget)?),
                op,
                all,
                by_name,
                allow_missing,
            },
            Node::Project { input, exprs } => Node::Project {
                input: input
                    .map(|p| expand_plan(*p, ctes, views, expanding, budget).map(Box::new))
                    .transpose()?,
                exprs: exprs
                    .into_iter()
                    .map(|e| expand_expr(e, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?,
            },
            Node::Filter { input, cond } => Node::Filter {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                cond: expand_expr(cond, ctes, views, expanding, budget)?,
            },
            Node::Qualify { input, cond } => Node::Qualify {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                cond: expand_expr(cond, ctes, views, expanding, budget)?,
            },
            Node::Sort { input, mut order, global, sql_ordinals } => {
                let input = Box::new(expand_plan(*input, ctes, views, expanding, budget)?);
                for o in &mut order {
                    let placeholder = ir::Expr::Literal(ir::Literal::Null(ir::DataType::Null));
                    let inner = std::mem::replace(&mut o.expr, placeholder);
                    o.expr = expand_expr(inner, ctes, views, expanding, budget)?;
                }
                Node::Sort { input, order, global, sql_ordinals }
            }
            Node::Aggregate { input, group, aggs, keep_group, having, group_by_all } => Node::Aggregate {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                group: group
                    .into_iter()
                    .map(|e| expand_expr(e, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?,
                aggs: aggs
                    .into_iter()
                    .map(|e| expand_expr(e, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?,
                keep_group,
                having: having
                    .map(|h| expand_expr(h, ctes, views, expanding, budget))
                    .transpose()?,
                group_by_all,
            },
            Node::WithColumns { input, exprs } => Node::WithColumns {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                exprs: exprs
                    .into_iter()
                    .map(|e| expand_expr(e, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?,
            },
            Node::Drop { input, exprs, names } => Node::Drop {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                exprs: exprs
                    .into_iter()
                    .map(|e| expand_expr(e, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?,
                names,
            },
            Node::LateralView { input, generator, qualifier, aliases, outer } => Node::LateralView {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                generator: expand_expr(generator, ctes, views, expanding, budget)?,
                qualifier,
                aliases,
                outer,
            },
            Node::RepartitionByColumn { input, columns } => Node::RepartitionByColumn {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                columns: columns
                    .into_iter()
                    .map(|e| expand_expr(e, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?,
            },
            Node::Values(rows) => Node::Values(
                rows.into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|e| expand_expr(e, ctes, views, expanding, budget))
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            Node::TableFunction { name, args } => Node::TableFunction {
                name,
                args: args
                    .into_iter()
                    .map(|e| expand_expr(e, ctes, views, expanding, budget))
                    .collect::<Result<Vec<_>, _>>()?,
            },
            Node::Limit { input, limit, offset } => Node::Limit {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                limit,
                offset,
            },
            Node::Distinct { input, columns } => Node::Distinct {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                columns,
            },
            Node::Alias { input, name, columns } => Node::Alias {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                name,
                columns,
            },
            Node::View { input, name, schema, conf } => Node::View {
                input: Box::new(expand_plan(*input, &HashSet::new(), views, expanding, budget)?),
                name,
                schema,
                conf,
            },
            Node::ToDf { input, names } => Node::ToDf {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                names,
            },
            Node::Rename { input, pairs } => Node::Rename {
                input: Box::new(expand_plan(*input, ctes, views, expanding, budget)?),
                pairs,
            },
            leaf @ (Node::Range { .. } | Node::Files(_) | Node::Empty { .. }) => leaf,
        };
        Ok(ir::Plan { plan_id, node })
    }

    expand_plan(plan, &HashSet::new(), views, &mut initial_expanding, &mut ExpansionBudget::default())
}

fn normalize_temp_view_parts(parts: &[String]) -> Result<String, Status> {
    let single = match parts {
        [s] => s,
        [sc, s] if sc.eq_ignore_ascii_case("session") => s,
        [cat, sc, s]
            if cat.eq_ignore_ascii_case("system") && sc.eq_ignore_ascii_case("session") =>
        {
            s
        }
        _ => return Err(unsupported("command", "qualified temp view name")),
    };
    if single.is_empty() {
        return Err(Status::invalid_argument("empty view name"));
    }
    if !single.is_ascii() {
        return Err(unsupported("case-collision", "non-ASCII view name"));
    }
    Ok(single.clone())
}

fn empty_sql_command_result() -> Result<ResponseType, Status> {
    let schema = Arc::new(Schema::empty());
    let data = ipc(&schema, &[])?;
    let relation = pb::Relation {
        rel_type: Some(pb::relation::RelType::LocalRelation(pb::LocalRelation {
            data: Some(data),
            schema: None,
        })),
        ..Default::default()
    };
    Ok(ResponseType::SqlCommandResult(SqlCommandResult { relation: Some(relation) }))
}

async fn validate_resolved_ir_plan(
    backend: &GooseBackend,
    op: &Operation,
    resolved: ir::Plan,
) -> Result<Vec<ir::Field>, Status> {
    let conf = op.conf.clone();
    let (resolved, requests) = blocking(move || {
        let requests = sources::collect(&resolved, &conf.settings);
        Ok((resolved, requests))
    })
    .await?;
    let evidence = backend.discover(op, requests).await;
    let backend = backend.clone();
    let conf = op.conf.clone();
    blocking(move || {
        let read = analyze::analyze(resolved, &conf, &evidence)?;
        for import in &read.imports {
            backend::validate_import(&backend, import)?;
        }
        Ok(read
            .plan
            .output
            .iter()
            .map(|a| ir::Field { name: a.name.clone(), ty: a.ty.clone(), nullable: a.nullable })
            .collect())
    })
    .await
}

async fn execute_command<F: Future<Output = Result<(), Status>>>(
    sess: Arc<Sess>,
    backend: GooseBackend,
    cmd: pb::Command,
    mut send: impl FnMut(ResponseType) -> F,
) -> Result<(), Status> {
    use pb::command::CommandType;
    match cmd.command_type {
        Some(CommandType::CreateDataframeView(view_cmd)) => {
            if view_cmd.is_global {
                return Err(unsupported("command", "global temp view"));
            }
            let parts = ir::split_name(&view_cmd.name)?;
            let name = normalize_temp_view_parts(&parts)?;
            let key = name.to_ascii_lowercase();
            let input = view_cmd.input.ok_or_else(|| Status::invalid_argument("missing view input"))?;
            let op = Operation::snapshot(&sess)?;
            if !view_cmd.replace && op.views.contains_key(&key) {
                return Err(errors::analysis(
                    "TEMP_TABLE_OR_VIEW_ALREADY_EXISTS",
                    [format!("`{name}`")],
                ));
            }
            let conf = op.conf.clone();
            let views = op.views.clone();
            let resolved = blocking(move || {
                let plan = decode_plan(&input, &conf.settings)?;
                resolve_views(plan, &views)
            })
            .await?;
            // Validate the already-resolved snapshot plan eagerly, just like Spark.
            validate_resolved_ir_plan(&backend, &op, resolved.clone()).await?;
            let (node_count, payload_bytes) = plan_stats(&resolved);
            let captured_conf = Arc::new(op.conf.settings.clone());
            let mut guard = sess.views.lock().map_err(err)?;
            if !view_cmd.replace && guard.contains_key(&key) {
                return Err(errors::analysis(
                    "TEMP_TABLE_OR_VIEW_ALREADY_EXISTS",
                    [format!("`{name}`")],
                ));
            }
            guard.insert(
                key,
                TempView::DataFrame {
                    plan: Arc::new(resolved),
                    conf: captured_conf,
                    node_count,
                    payload_bytes,
                },
            );
            Ok(())
        }
        Some(CommandType::SqlCommand(c)) => {
            #[allow(deprecated)]
            let input = c.input.unwrap_or_else(|| pb::Relation {
                rel_type: Some(pb::relation::RelType::Sql(pb::Sql {
                    query: c.sql,
                    ..Default::default()
                })),
                ..Default::default()
            });
            let Some(pb::relation::RelType::Sql(sql)) = &input.rel_type else {
                return Err(unsupported("command", "SQL command input"));
            };
            let query_text = sql.query.clone();
            let settings = Operation::snapshot(&sess)?.conf.settings.clone();
            let stmt = blocking(move || with_nanos_flag(&settings, || from_sql::parse_statement(&query_text))).await?;
            match stmt {
                ir::Statement::Query(_) => {
                    send(ResponseType::SqlCommandResult(SqlCommandResult { relation: Some(input) }))
                        .await
                }
                ir::Statement::CreateTempView { name, global, replace, if_not_exists: _, query } => {
                    if global {
                        return Err(unsupported("command", "global temp view"));
                    }
                    let name = normalize_temp_view_parts(&name)?;
                    let key = name.to_ascii_lowercase();
                    let op = Operation::snapshot(&sess)?;
                    if !replace && op.views.contains_key(&key) {
                        return Err(errors::analysis(
                            "TEMP_TABLE_OR_VIEW_ALREADY_EXISTS",
                            [format!("`{name}`")],
                        ));
                    }
                    // Detect self-reference and indirect cycles at CREATE OR REPLACE time
                    // (Spark views.scala:581-607) without disturbing the existing view.
                    let initial_expanding =
                        if replace && op.views.contains_key(&key) { vec![key.clone()] } else { Vec::new() };
                    let views = op.views.clone();
                    let query_for_val = query.clone();
                    let resolved = blocking(move || {
                        resolve_views_with_expanding(query_for_val, &views, initial_expanding)
                    })
                    .await?;
                    let schema = validate_resolved_ir_plan(&backend, &op, resolved).await?;
                    // Reject case-insensitive duplicate output columns at creation time (Spark views.scala:520-522).
                    let mut seen_cols = std::collections::HashSet::with_capacity(schema.len());
                    for field in &schema {
                        let lower = field.name.to_ascii_lowercase();
                        if !seen_cols.insert(lower.clone()) {
                            return Err(errors::analysis(
                                "COLUMN_ALREADY_EXISTS",
                                [format!("`{lower}`")],
                            ));
                        }
                    }
                    let (node_count, payload_bytes) = plan_stats(&query);
                    let captured_conf = Arc::new(op.conf.settings.clone());
                    {
                        let mut guard = sess.views.lock().map_err(err)?;
                        if !replace && guard.contains_key(&key) {
                            return Err(errors::analysis(
                                "TEMP_TABLE_OR_VIEW_ALREADY_EXISTS",
                                [format!("`{name}`")],
                            ));
                        }
                        if replace && guard.contains_key(&key) {
                            resolve_views_with_expanding(query.clone(), &guard, vec![key.clone()])?;
                        }
                        guard.insert(
                            key,
                            TempView::Sql {
                                plan: Arc::new(query),
                                schema: Arc::from(schema),
                                conf: captured_conf,
                                node_count,
                                payload_bytes,
                            },
                        );
                    }
                    send(empty_sql_command_result()?).await
                }
                ir::Statement::DropView { name, if_exists } => {
                    let single = match name.as_slice() {
                        [s] => Some(s.as_str()),
                        [sc, s] if sc.eq_ignore_ascii_case("session") => Some(s.as_str()),
                        [cat, sc, s]
                            if cat.eq_ignore_ascii_case("system")
                                && sc.eq_ignore_ascii_case("session") =>
                        {
                            Some(s.as_str())
                        }
                        _ => None,
                    };
                    let Some(single) = single else {
                        return Err(unsupported("command", "qualified DROP VIEW"));
                    };
                    let removed = sess.views.lock().map_err(err)?.remove(&single.to_ascii_lowercase());
                    if removed.is_some() || if_exists {
                        send(empty_sql_command_result()?).await
                    } else {
                        Err(errors::table_not_found(&name))
                    }
                }
                _ => Err(unsupported("command", "non-query SQL")),
            }
        }
        _ => Err(unsupported("command", "non-read command")),
    }
}

async fn execute<F: Future<Output = Result<(), Status>>>(
    sess: Arc<Sess>,
    backend: GooseBackend,
    plan: pb::plan::OpType,
    mut send: impl FnMut(ResponseType, Option<pb::DataType>) -> F,
) -> Result<(), Status> {
    use pb::plan::OpType;
    let rel = match plan {
        OpType::Root(rel) => rel,
        OpType::Command(cmd) => {
            return execute_command(sess, backend, cmd, |r| send(r, None)).await;
        }
        _ => return Err(unsupported("command", "compressed operation")),
    };
    let op = Operation::snapshot(&sess)?;
    let target = backend.clone();
    let cancelled = op.cancelled.clone();
    let (q, preview) = analyze(&backend, &op, rel, move |read, preview| {
        Ok((target.compile(read, &cancelled)?, preview))
    })
    .await?;
    let running = backend.start(&op, sess, q).await?;
    stream_batches(running, preview, send).await
}

fn arrow_batch(b: RecordBatch) -> Result<ResponseType, Status> {
    let data = ipc(&b.schema(), std::slice::from_ref(&b))?;
    Ok(ResponseType::ArrowBatch(ArrowBatch { row_count: b.num_rows() as i64, data, ..Default::default() }))
}

pub(crate) async fn stream_batches<F: Future<Output = Result<(), Status>>>(
    mut running: RunningRead,
    mut preview: Option<preview::Preview>,
    mut send: impl FnMut(ResponseType, Option<pb::DataType>) -> F,
) -> Result<(), Status> {
    let mut sent = false;
    let mut pending_schema = if preview.is_none() {
        Some(spark_struct_from_ir(running.output_fields()))
    } else {
        None
    };
    while let Some(batch) = running.batches.recv().await {
        // A producer blocked on this bounded channel may own the last blocking
        // thread. Never queue work on that pool while draining its batches.
        let batch = spark_batch(batch.map_err(reject::runtime)?, running.schema())
            .map_err(|e| reject::runtime(running.conversion_error(e)))?;
        if let Some(table) = &mut preview {
            table.push(batch).map_err(reject::runtime)?;
        } else {
            send(arrow_batch(batch)?, pending_schema.take()).await?;
        }
        sent = true;
    }
    let schema = running.schema().clone();
    // The remote terminal status can carry a native SQL parser refusal.
    // Preserve the backend's phase even when it arrives after submission.
    running.finish().await?;
    if let Some(table) = preview {
        send(arrow_batch(table.finish().map_err(reject::runtime)?)?, None).await?;
    } else if !sent {
        send(arrow_batch(RecordBatch::new_empty(schema))?, pending_schema.take()).await?;
    }
    Ok(())
}

pub fn stream(
    backend: GooseBackend,
    sess: Arc<Sess>,
    session_id: String,
    op: String,
    plan: pb::plan::OpType,
) -> ResponseStream {
    let started = std::time::Instant::now();
    // A SQL command returns a lazy relation. Only its subsequent Root is a read.
    let is_read = matches!(plan, pb::plan::OpType::Root(_));
    let backend_kind = match &backend {
        GooseBackend::Embedded(_) => "embedded",
        GooseBackend::Remote(_) => "remote",
    };
    let rows = Arc::new(AtomicU64::new(0));
    let sent = rows.clone();
    let (tx, rx) = tokio::sync::mpsc::channel(2);
    let sink = tx.clone();
    let job = tokio::spawn(async move {
        let mut seq = 0;
        let server_id = sess.server_id.clone();
        let mut send = |r, schema: Option<pb::DataType>| {
            seq += 1;
            let count = match &r {
                ResponseType::ArrowBatch(batch) => batch.row_count as u64,
                _ => 0,
            };
            let response = pb::ExecutePlanResponse {
                session_id: session_id.clone(),
                server_side_session_id: server_id.clone(),
                operation_id: op.clone(),
                response_id: format!("{op}-{seq}"),
                schema,
                response_type: Some(r),
                ..Default::default()
            };
            let tx = &sink;
            let sent = &sent;
            async move {
                tx.send(Ok(response)).await.map_err(|_| Status::cancelled("client disconnected"))?;
                sent.fetch_add(count, Ordering::Relaxed);
                Ok(())
            }
        };
        tokio::select! {
            // Dropping the execution future cancels discovery or the active read.
            _ = sink.closed() => {
                log::debug!(target: "goose_connect", phase = "execute"; "response_channel_closed");
                return Ok(tonic::Code::Cancelled);
            }
            result = execute(sess, backend, plan, &mut send) => result?,
        }
        send(ResponseType::ResultComplete(Default::default()), None).await.map(|()| tonic::Code::Ok)
    });
    tokio::spawn(async move {
        let result = job.await.map_err(err).and_then(|r| r).map_err(numbered);
        if is_read {
            let code = result.as_ref().copied().unwrap_or_else(Status::code);
            log::info!(target: "goose_connect", backend = backend_kind, elapsed_ms = started.elapsed().as_millis(),
                rows = rows.load(Ordering::Relaxed), status_code = code as i32; "read_finished");
        }
        if let Err(status) = result {
            // A disconnected client cannot receive the terminal status.
            if tx.send(Err(status)).await.is_err() {
                log::debug!(target: "goose_connect", phase = "terminal_status"; "response_channel_closed");
            }
        }
    });
    Box::pin(ReceiverStream::new(rx))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tests::{block_on, sql_relation, test_server};
    use arrow_array::Int64Array;

    #[test]
    fn single_blocking_thread_drains_many_batches_for_ipc_and_preview() {
        use std::time::Duration;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_time()
            .build()
            .unwrap();
        runtime.block_on(async {
            let server = test_server();
            let sess = server.session("single-worker").unwrap();
            for show in [false, true] {
                let op = Operation::snapshot(&sess).unwrap();
                let plan = from_sql::parse_query("SELECT id AS user_id FROM range(1000000)").unwrap();
                let read = analyze::analyze(plan, &op.conf, &Default::default()).unwrap();
                let q = lower_plan::compile_embedded(read, &op.cancelled).unwrap();
                let preview = show.then(|| {
                    let request = pb::ShowString { num_rows: 2, ..Default::default() };
                    preview::Preview::new(&request, &q.schema).unwrap()
                });
                let running = server.backend.start(&op, sess.clone(), q).await.unwrap();
                assert_eq!(running.batches.max_capacity(), 2);
                let mut batches = vec![];
                let drain = stream_batches(running, preview, |response, _| {
                    std::future::ready(collect_batch(response, &mut batches))
                });
                tokio::time::timeout(Duration::from_secs(5), drain)
                    .await
                    .expect("consumer waited on the producer's only blocking thread")
                    .unwrap();
                if show {
                    assert_eq!(batches.len(), 1);
                    let text = batches[0].column(0).as_string::<i32>().value(0);
                    assert!(text.contains("user_id") && text.contains("only showing top 2 rows"));
                } else {
                    assert!(batches.len() >= 5);
                    assert_eq!(batches[0].schema().field(0).name(), "user_id");
                    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1_000_000);
                }
            }
        });
    }

    #[tokio::test]
    async fn reattachable_execute_completes_and_releases() {
        use pb::execute_plan_request::{RequestOption, request_option};
        use pb::release_execute_request::Release;
        use tokio_stream::StreamExt;

        let server = test_server();
        let mut responses = server
            .execute_plan(Request::new(pb::ExecutePlanRequest {
                session_id: "session".into(),
                operation_id: Some("operation".into()),
                plan: Some(pb::Plan { op_type: Some(pb::plan::OpType::Root(sql_relation("SELECT 1"))) }),
                request_options: vec![RequestOption {
                    request_option: Some(request_option::RequestOption::ReattachOptions(
                        pb::ReattachOptions { reattachable: true },
                    )),
                }],
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner();
        let first = responses.next().await.unwrap().unwrap();
        assert_eq!(first.session_id, "session");
        assert_eq!(first.operation_id, "operation");
        assert_eq!(first.response_id, "operation-1");
        assert!(!first.server_side_session_id.is_empty());
        let Some(ResponseType::ArrowBatch(batch)) = first.response_type else {
            panic!("expected Arrow batch");
        };
        assert_eq!(batch.row_count, 1);
        let end = responses.next().await.unwrap().unwrap();
        assert!(matches!(end.response_type, Some(ResponseType::ResultComplete(_))));
        assert_eq!(end.operation_id, first.operation_id);
        assert_eq!(end.response_id, "operation-2");
        assert_eq!(end.server_side_session_id, first.server_side_session_id);
        assert!(responses.next().await.is_none());

        let released = server
            .release_execute(Request::new(pb::ReleaseExecuteRequest {
                session_id: "session".into(),
                operation_id: "operation".into(),
                release: Some(Release::ReleaseAll(Default::default())),
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(released.session_id, first.session_id);
        assert_eq!(released.server_side_session_id, first.server_side_session_id);
        assert_eq!(released.operation_id, Some(first.operation_id));
    }

    #[tokio::test]
    async fn late_arrow_failure_is_terminal() {
        use tokio_stream::StreamExt;
        // A parallel scan can schedule the failing final morsel first.
        let server = crate::tests::test_server_with_options(DatabaseOptions::new().with_num_threads(1));
        let mut responses = stream(
            server.backend.clone(),
            server.session("late").unwrap(),
            "late".into(),
            server.new_id(),
            pb::plan::OpType::Root(sql_relation("SELECT 10 DIV (id-999999) FROM range(1000000)")),
        );
        let mut batches = 0;
        loop {
            match responses.next().await.expect("stream ended without an error") {
                Ok(response) => match response.response_type {
                    Some(ResponseType::ArrowBatch(batch)) if batch.row_count > 0 => batches += 1,
                    _ => panic!("unexpected response before terminal error"),
                },
                Err(error) => {
                    assert!(error.message().starts_with("[DIVIDE_BY_ZERO]"), "{error}");
                    break;
                }
            }
        }
        assert!(batches > 0);
        assert!(responses.next().await.is_none());
    }

    #[tokio::test]
    async fn zero_step_is_a_plain_jvm_exception_for_both_rpcs() {
        use tokio_stream::StreamExt;
        let server = test_server();
        let plan = pb::Plan {
            op_type: Some(pb::plan::OpType::Root(pb::Relation {
                rel_type: Some(pb::relation::RelType::Range(pb::Range { end: 5, ..Default::default() })),
                ..Default::default()
            })),
        };
        let analyze = analyze_plan(
            &server,
            Request::new(pb::AnalyzePlanRequest {
                session_id: "range".into(),
                analyze: Some(areq::Analyze::Schema(areq::Schema { plan: Some(plan.clone()) })),
                ..Default::default()
            }),
        )
        .await
        .unwrap_err();
        let mut responses = execute_plan(
            &server,
            Request::new(pb::ExecutePlanRequest {
                session_id: "range".into(),
                plan: Some(plan),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .into_inner();
        let execute = responses.next().await.unwrap().unwrap_err();
        assert!(responses.next().await.is_none());
        for error in [analyze, execute] {
            assert_eq!(error.message(), "requirement failed: step (0) cannot be 0");
            crate::errors::tests::assert_plain_argument(error);
        }
    }

    #[test]
    fn inferred_guards_and_null_conjuncts_ignore_codegen() {
        let sql = "SELECT id FROM (SELECT id, IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE 10 DIV id > 0 AND n>0";
        assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1);
        let b = run(sql, &[("spark.sql.codegen.wholeStage", "false")]).unwrap();
        assert_eq!(b[0].num_rows(), 1);
        let b = run("SELECT id FROM range(2) WHERE IF(id=0,NULL,true) AND 1 DIV id > 0", &[]).unwrap();
        assert_eq!(b[0].num_rows(), 1);
    }

    pub(crate) fn run(sql: &str, settings: &[(&str, &str)]) -> Result<Vec<RecordBatch>, Status> {
        let server = test_server();
        let sess = server.session("read")?;
        for (k, v) in settings {
            sess.conf.lock().map_err(err)?.insert(k.to_string(), v.to_string());
        }
        let mut batches = vec![];
        block_on(execute(
            sess,
            server.backend.clone(),
            pb::plan::OpType::Root(sql_relation(sql)),
            |response, _schema| std::future::ready(collect_batch(response, &mut batches)),
        ))?;
        Ok(batches)
    }

    fn collect_batch(response: ResponseType, batches: &mut Vec<RecordBatch>) -> Result<(), Status> {
        let ResponseType::ArrowBatch(b) = response else { panic!() };
        for row in StreamReader::try_new(b.data.as_slice(), None).map_err(err)? {
            batches.push(row.map_err(err)?);
        }
        Ok(())
    }

    pub(crate) fn run_query(q: lower_plan::CompiledPlan) -> Result<Vec<RecordBatch>, Status> {
        run_query_on(&test_server(), q)
    }

    pub(super) fn run_query_on(server: &Server, q: lower_plan::CompiledPlan) -> Result<Vec<RecordBatch>, Status> {
        let sess = server.session("file")?;
        let op = Operation::snapshot(&sess)?;
        block_on(async {
            let running = server.backend.start(&op, sess, q).await?;
            let mut batches = vec![];
            stream_batches(running, None, |response, _schema| {
                std::future::ready(collect_batch(response, &mut batches))
            })
            .await?;
            Ok(batches)
        })
    }

    pub(crate) fn bind(plan: ir::Plan, settings: &HashMap<String, String>) -> Result<Read, Status> {
        let op = Operation::new(settings.clone())?;
        let requests = sources::collect(&plan, settings);
        let evidence = block_on(backend::discover_embedded(&op, requests));
        analyze::analyze(plan, &op.conf, &evidence)
    }

    pub(crate) fn bind_relation(sess: &Sess, rel: pb::Relation) -> Result<Read, Status> {
        block_on(analyze(&test_server().backend, &Operation::snapshot(sess)?, rel, |read, _| Ok(read)))
    }

    #[test]
    fn repeated_operands_follow_root_and_condition_order_without_cse() {
        // Assert externally visible execution, independent of Bound::verify.
        let err = run("SELECT id+9223372036854775807, 1 DIV (id-1), 1 DIV (id-1) FROM range(1,2)", &[])
            .unwrap_err();
        assert!(err.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{err}");
        let b = run("SELECT id>5 AND (1 DIV id>0 OR 1 DIV id<0), IF(id>5,1 DIV id,7) FROM range(1)", &[])
            .unwrap();
        assert!(!b[0].column(0).as_any().downcast_ref::<arrow_array::BooleanArray>().unwrap().value(0));
        assert_eq!(b[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 7);
    }

    #[test]
    fn ansi_division_always_needs_dividend_for_non_null_divisor() {
        for input in [
            "n FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL",
            "n FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n >= 0",
            "pmod(4,2) FROM range(1,2)",
        ] {
            let sql = format!("SELECT (id+9223372036854775807) DIV {input}");
            let e = run(&sql, &[]).unwrap_err();
            assert!(e.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{sql}: {e}");
        }
        let b =
            run("SELECT n FROM (SELECT IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL", &[])
                .unwrap();
        assert!(b[0].schema().field(0).is_nullable());
    }

    #[test]
    fn case_keeps_later_conditions_live_only_on_the_unmatched_prefix() {
        let sql = "SELECT CASE WHEN id=0 THEN 7 WHEN 1 DIV id=1 THEN 9 ELSE 9 END FROM range(2)";
        let b = run(sql, &[]).unwrap();
        assert_eq!(
            b[0].column(0).as_any().downcast_ref::<arrow_array::Int32Array>().unwrap().values().as_ref(),
            &[7, 9]
        );
        // A trailing WHEN that agrees with ELSE still runs its fallible condition unless every
        // branch does (Spark `SimplifyConditionals`): ANSI fails for id = 0, legacy gives NULL there.
        let sql = "SELECT CASE WHEN id=1 THEN 7 WHEN 1 DIV id=1 THEN 9 ELSE 9 END FROM range(2)";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"));
        let b = run(sql, &[("spark.sql.ansi.enabled", "false")]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int32Type>().values().as_ref(), &[9, 7]);
        let err = run("SELECT CASE WHEN id=1 THEN 7 WHEN 1 DIV id=1 THEN 8 ELSE 9 END FROM range(2)", &[])
            .unwrap_err();
        assert!(err.message().starts_with("[DIVIDE_BY_ZERO]"), "{err}");
        let b = run("SELECT CASE WHEN id=0 THEN 1e0 WHEN id=1 THEN -0e0 ELSE 0e0 END FROM range(3)", &[])
            .unwrap();
        let v = b[0].column(0).as_any().downcast_ref::<arrow_array::Float64Array>().unwrap();
        assert!(v.value(1).is_sign_negative() && v.value(2).is_sign_positive());
    }

    #[test]
    fn conditional_rule_precedence_and_comparison_identity() {
        let b =
            run("SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN true THEN NULL ELSE 2 END FROM range(2)", &[])
                .unwrap();
        assert_eq!(b[0].column(0).null_count(), 2);
        let contradiction = "SELECT id FROM range(3) WHERE 1 DIV id>0 AND (id<=0 AND 0<id)";
        assert_eq!(run(contradiction, &[]).unwrap()[0].num_rows(), 0);
        for sql in [
            "SELECT (1 DIV id IS NULL) OR (1 DIV id IS NOT NULL) FROM range(2)",
            "SELECT id FROM range(2) WHERE 1 DIV id>0 AND (NOT(id BETWEEN 1 AND 2) AND (id BETWEEN 1 AND 2))",
        ] {
            assert!(run(sql, &[]).unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"), "{sql}");
        }
        for pred in ["pmod(1e0,2e0)=0", "1.0%2.0=0"] {
            let sql = format!("SELECT id FROM range(3) WHERE 1 DIV id>0 AND ({pred})");
            assert_eq!(run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"))[0].num_rows(), 0);
        }
    }

    #[test]
    fn predicate_contradictions_and_three_valued_complements() {
        for guard in [
            "id=0 AND id=1",
            "id>0 AND NOT(id>0)",
            "id>0 AND id<=0",
            "(id>0)=false AND id>0",
            "id+1<>1+id",
            "id*1<>id",
            "try_cast('1.5' AS INT) IS NOT NULL",
            "try_cast('2147483648' AS INT) IS NOT NULL",
        ] {
            let sql = format!("SELECT id FROM range(3) WHERE 1 DIV id>0 AND ({guard})");
            assert_eq!(run(&sql, &[]).unwrap()[0].num_rows(), 0, "{guard}");
        }
        for guard in ["id>0 OR NOT(id>0)", "id>0 OR 0>=id", "id=0 OR 0<>id"] {
            let sql = format!("SELECT id FROM range(3) WHERE 1 DIV id>0 OR ({guard})");
            assert_eq!(run(&sql, &[]).unwrap()[0].num_rows(), 3, "{guard}");
        }
        let b = run("SELECT p AND NOT p, p OR NOT p FROM (SELECT IF(id=0,NULL,true) p FROM range(2))", &[])
            .unwrap();
        for col in b[0].columns() {
            assert!(col.is_null(0));
        }
        for guard in [
            "NOT (n<=0 OR 10 DIV id<=0)",
            "NOT NOT (n>0 AND 10 DIV id>0)",
            "(n>0 AND 10 DIV id>0)=true",
            "(1 DIV id + n) IS NOT NULL",
        ] {
            let sql =
                format!("SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE {guard}");
            let b = run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
                &[1]
            );
        }
    }

    #[test]
    fn boolean_absorption_precedes_filter_splitting() {
        for (predicate, expected) in [
            ("(10 DIV id > 5 AND id <> 0) OR id <> 0", vec![1, 2]),
            ("id <> 0 OR (10 DIV id > 5 AND id <> 0)", vec![1, 2]),
            ("(10 DIV id > 5 OR id = 0) AND id = 0", vec![0]),
            ("id = 0 AND (10 DIV id > 5 OR id = 0)", vec![0]),
        ] {
            let sql = format!("SELECT id FROM range(3) WHERE {predicate} ORDER BY id");
            let b = run(&sql, &[]).unwrap();
            assert_eq!(
                b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
                expected
            );
        }
    }

    #[test]
    fn random_reference_does_not_pin_an_independent_failure() {
        let sql = "SELECT x FROM (SELECT id, (1 DIV id > 0 OR r >= 0e0) x \
                   FROM (SELECT id, rand() r FROM range(2))) WHERE id > 0";
        let b = run(sql, &[]).unwrap();
        assert_eq!(b[0].column(0).as_boolean().iter().collect::<Vec<_>>(), [Some(true)]);
    }

    #[test]
    fn commuted_filters_preserve_refinement_order() {
        let sql = "SELECT * FROM (SELECT * FROM (SELECT id FROM range(4) ORDER BY id) \
                   WHERE id<>0) WHERE 10 DIV id>0";
        let b = run(sql, &[]).unwrap();
        assert_eq!(
            b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
            &[1, 2, 3]
        );
    }

    #[test]
    fn filter_refines_lazy_sort_keys() {
        for guard in ["id <> 0", "id != 0", "id > 0", "id >= 1", "0 < id"] {
            let sql = format!("SELECT * FROM (SELECT id FROM range(4) ORDER BY 10 DIV id) WHERE {guard}");
            let b = run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
                &[3, 2, 1]
            );
        }
        assert_eq!(
            run("SELECT id FROM range(-3,2) WHERE id<0 ORDER BY 10 DIV id", &[]).unwrap()[0].num_rows(),
            3
        );
        assert_eq!(
            run("SELECT id FROM range(-1,2) WHERE id<>0 ORDER BY 10 DIV id", &[]).unwrap()[0].num_rows(),
            2
        );
    }

    #[test]
    fn sharing_preserves_filter_and_constant_context() {
        let sql = "SELECT id FROM range(2) WHERE id>=0 AND ((id+0) BETWEEN IF(id=0,NULL,0) AND (1 DIV id))";
        let b = run(sql, &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[1]);
        let b = run("SELECT id FROM (SELECT id, IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE NOT ((n+1) IS NOT NULL)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[0]);
        let b = run("SELECT round(1.234, IF(1 IN (1,2),1,2))", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Decimal128Type>().value(0), 12);
    }

    #[test]
    fn date32_wrap_and_decimal_modes() {
        let b = run("SELECT date_add(date_add(DATE '1970-01-02',2147483647),-2147483647)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Date32Type>().value(0), 1);
        let sql = "SELECT 1.5+2.25,1.5-2.25,1.5*2.25,1.5/2.25,1.5%2.25,pmod(1.5,2.25),try_add(1.5,2.25),try_multiply(1.5,2.25)";
        for ansi in [true, false] {
            let b = run(sql, &[("spark.sql.ansi.enabled", if ansi { "true" } else { "false" })]).unwrap();
            for (i, f) in b[0].schema().fields().iter().enumerate() {
                assert_eq!(f.is_nullable(), !ansi || i >= 3, "{f:?}");
            }
        }
    }

    #[test]
    fn null_condition_requires_boolean_type() {
        for (sql, condition) in [
            ("SELECT id FROM range(3) WHERE NULL", "DATATYPE_MISMATCH.FILTER_NOT_BOOLEAN"),
            ("SELECT id FROM range(3) WHERE 1", "DATATYPE_MISMATCH.FILTER_NOT_BOOLEAN"),
            ("SELECT CASE WHEN NULL THEN 1 ELSE 2 END", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
        ] {
            assert!(run(sql, &[]).unwrap_err().message().starts_with(&format!("[{condition}]")));
        }
        assert_eq!(run("SELECT id FROM range(3) WHERE CAST(NULL AS BOOLEAN)", &[]).unwrap()[0].num_rows(), 0);
        let b = run(
            "SELECT IF(NULL,1,2),IF(n,1,2),IF(CAST(NULL AS BOOLEAN),1,2),\
             CASE WHEN CAST(NULL AS BOOLEAN) THEN 1 ELSE 2 END FROM (SELECT NULL n)",
            &[],
        )
        .unwrap();
        for col in b[0].columns() {
            assert_eq!(col.as_primitive::<arrow_array::types::Int32Type>().value(0), 2);
        }
    }

    #[test]
    fn between_coerces_each_comparison_independently() {
        let sql = "SELECT id BETWEEN 9007199254740993 AND 1e20, id BETWEEN 0e0 AND 9007199254740992 \
                   FROM range(9007199254740992,9007199254740994)";
        let b = run(sql, &[]).unwrap();
        let values = |i| b[0].column(i).as_any().downcast_ref::<arrow_array::BooleanArray>().unwrap();
        assert_eq!(values(0).iter().collect::<Vec<_>>(), vec![Some(false), Some(true)]);
        assert_eq!(values(1).iter().collect::<Vec<_>>(), vec![Some(true), Some(false)]);
        let b = run("SELECT id BETWEEN 0.5e0 AND 1 DIV id FROM range(2)", &[]).unwrap();
        assert_eq!(b[0].num_rows(), 2);
    }

    #[test]
    fn between_keeps_non_atomic_keys_until_their_last_reference() {
        for sql in
            ["SELECT (1 DIV 0) BETWEEN 0 AND 2", "SELECT id FROM range(2) WHERE (1 DIV id) BETWEEN 0 AND 2"]
        {
            let error = run(sql, &[]).unwrap_err();
            assert!(error.message().starts_with("[DIVIDE_BY_ZERO]"), "{sql}: {error}");
        }
        let b = run("SELECT id FROM range(2) WHERE id<>0 AND (1 DIV id) BETWEEN 0 AND 2", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[1]);
    }

    #[test]
    fn shared_inputs_respect_first_use_guards() {
        for (sql, rows) in [
            ("SELECT a FROM VALUES (0),(1),(2) t(a) WHERE a <> 0 AND (10 DIV a) BETWEEN 1 AND 100", 2),
            ("SELECT id FROM range(3) ORDER BY id=0 OR (1 DIV id BETWEEN 0 AND 2),id", 3),
        ] {
            assert_eq!(
                run(sql, &[]).unwrap().iter().map(RecordBatch::num_rows).sum::<usize>(),
                rows,
                "{sql}"
            );
        }
        let b = run(
            "SELECT id BETWEEN 1.0 AND 1 DIV id, 1.5 BETWEEN id AND 3, \
                     IF((id*2) BETWEEN 0 AND 3,1,0) BETWEEN 0 AND 1 FROM range(3)",
            &[],
        )
        .unwrap();
        assert_eq!(
            b[0].column(0).as_boolean().iter().collect::<Vec<_>>(),
            vec![Some(false), Some(true), Some(false)]
        );
        assert!(b[0].schema().field(1).is_nullable());
        assert!(b[0].column(2).as_boolean().iter().all(|x| x == Some(true)));
        let b = run("SELECT id FROM range(3) WHERE id BETWEEN 0.0000000000000000001 AND 1", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[1]);
        assert_eq!(
            run("SELECT id FROM range(3) WHERE id BETWEEN NULL AND 1 DIV id", &[]).unwrap()[0].num_rows(),
            0
        );
    }

    #[test]
    fn between_has_one_draw_and_coalesce_stops_on_first_value() {
        let b = run(
            "SELECT rand() BETWEEN 0.55e0 AND 0.45e0, coalesce(NULL, NULL, id, 1 DIV id) FROM range(256)",
            &[],
        )
        .unwrap();
        for batch in b {
            let values = batch.column(0).as_any().downcast_ref::<arrow_array::BooleanArray>().unwrap();
            assert!(values.iter().all(|v| v == Some(false)));
        }
    }

    #[test]
    fn unwrap_cast_preserves_null_and_adjusts_rounded_bounds() {
        let sql = "SELECT CAST(CAST(id AS INT) AS BIGINT) > 2147483647, \
                   CAST(CAST(id AS INT) AS DOUBLE) < 1.5e0, \
                   1.5e0 < CAST(CAST(id AS INT) AS DOUBLE), \
                   CAST(IF(id=0,NULL,CAST(id AS INT)) AS BIGINT) < -2147483649 FROM range(3)";
        let b = run(sql, &[]).unwrap();
        let column = |i| b[0].column(i).as_any().downcast_ref::<arrow_array::BooleanArray>().unwrap();
        assert_eq!(column(0).iter().collect::<Vec<_>>(), vec![Some(false); 3]);
        assert_eq!(column(1).iter().collect::<Vec<_>>(), vec![Some(true), Some(true), Some(false)]);
        assert_eq!(column(2).iter().collect::<Vec<_>>(), vec![Some(false), Some(false), Some(true)]);
        assert_eq!(column(3).iter().collect::<Vec<_>>(), vec![None, Some(false), Some(false)]);
    }

    #[test]
    fn null_divisor_skips_constant_failure() {
        let sql = "SELECT (1/0)/CASE WHEN id>=0 THEN CAST(NULL AS DOUBLE) ELSE id END FROM range(2)";
        assert_eq!(run(sql, &[]).unwrap()[0].column(0).null_count(), 2);
    }

    #[test]
    fn division_error_priority() {
        let sql = "SELECT (id+9223372036854775807) DIV (id-1) FROM range(1,2)";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[ARITHMETIC_OVERFLOW]"));
        let interpreted = run(sql, &[("spark.sql.codegen.factoryMode", "NO_CODEGEN")]).unwrap_err();
        assert!(interpreted.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{interpreted}");
        let b = run(sql, &[("spark.sql.ansi.enabled", "false")]).unwrap();
        assert!(b[0].column(0).is_null(0));
    }
    #[test]
    fn extracted_arguments_cannot_overtake_an_earlier_failure() {
        for expr in [
            "(id+9223372036854775807) = ((1 DIV (id-1))+1)",
            "(id+9223372036854775807) <=> CAST((1 DIV (id-1)) AS INT)",
            "(id+9223372036854775807), (1 DIV (id-1))+1",
        ] {
            let err = run(&format!("SELECT {expr} FROM range(1,2)"), &[]).unwrap_err();
            assert!(err.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{expr}: {err}");
        }
        let sql = "SELECT (id+9223372036854775807) DIV CAST('0' AS BIGINT) FROM range(1,2)";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[ARITHMETIC_OVERFLOW]"));
    }

    #[test]
    fn foldable_values_have_no_unbound_keys_or_row_markers() {
        for sql in [
            "SELECT * FROM VALUES (1 IN (1,2)) t(x)",
            "SELECT * FROM VALUES (pmod(3,2)) t(x)",
            "SELECT * FROM VALUES (3L % 2L) t(x)",
        ] {
            let b = run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let column = b[0].column(0);
            assert_eq!(column.len(), 1);
            assert_eq!(column.null_count(), 0);
            match column.data_type() {
                arrow_schema::DataType::Boolean => assert!(column.as_boolean().value(0)),
                arrow_schema::DataType::Int32 => {
                    assert_eq!(column.as_primitive::<arrow_array::types::Int32Type>().value(0), 1)
                }
                arrow_schema::DataType::Int64 => {
                    assert_eq!(column.as_primitive::<arrow_array::types::Int64Type>().value(0), 1)
                }
                other => panic!("unexpected VALUES type {other:?}"),
            }
        }
    }

    #[test]
    fn values_extract_repeated_arguments_and_pmod_checks_the_adjusted_decimal() {
        let q = "SELECT * FROM VALUES (TRY_CAST(IF(false,'bad','1') AS INT)),(NULL) t(a)";
        let b = run(q, &[]).unwrap();
        assert_eq!(b.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        for q in ["SELECT pmod(-0.1,2.0)", "SELECT pmod(x,2) FROM VALUES (-0.1),(0.1) t(x)"] {
            let error = run(q, &[]).unwrap_err();
            assert!(error.message().contains("[NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION]"), "{error}");
        }
        run("SELECT pmod(0.1,2.0), pmod(-0.1,0.5)", &[]).unwrap();
    }

    #[test]
    fn expanded_projects_preserve_nested_and_direct_references() {
        for q in [
            "SELECT (id=0) BETWEEN false AND (id+1 BETWEEN 1 AND 2) FROM range(3)",
            "SELECT id FROM range(3) ORDER BY id+1 BETWEEN 1 AND 2,id+2 BETWEEN 2 AND 2,id",
            "SELECT * FROM (SELECT id+1 x FROM range(4)) WHERE x+1 BETWEEN 0 AND 2",
        ] {
            run(q, &[]).unwrap();
        }
        let q = "SELECT id FROM (SELECT id FROM range(3) LIMIT 2) WHERE id<>0 AND 1 DIV id BETWEEN 0 AND 3";
        let key = "spark.sql.codegen.maxFields";
        assert_eq!(run(q, &[(key, "1")]).unwrap()[0].num_rows(), 1);
        run(q, &[(key, "2")]).unwrap();
    }

    #[test]
    fn sort_cardinality_after_folding_and_filtering() {
        for (sql, rows) in [
            ("SELECT 1 x ORDER BY 10 DIV (x-1)", 1),
            ("SELECT 1 x FROM range(0) ORDER BY 10 DIV (x-1)", 0),
            ("SELECT x FROM (SELECT 1 x FROM range(3) ORDER BY 10 DIV (x-1)) ORDER BY x", 3),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
        for src in ["VALUES (0),(1) t(id)", "(SELECT * FROM VALUES (0),(1) t(id) OFFSET 0)"] {
            let q = format!("SELECT id FROM {src} WHERE id=0 ORDER BY 1 DIV id");
            for sql in [q.clone(), q.replace("id=0", "id>=0")] {
                assert!(run(&sql, &[]).unwrap_err().message().contains("U-sort-key-lazy"));
            }
        }
        for q in [
            "SELECT 1 DIV id FROM range(3) LIMIT 2 OFFSET 3",
            "SELECT id FROM range(3) ORDER BY 1 DIV id LIMIT 2 OFFSET 4",
        ] {
            assert_eq!(run(q, &[]).unwrap()[0].num_rows(), 0);
        }
    }

    #[test]
    fn shared_outputs_are_demanded_after_slicing() {
        for (sql, rows) in [
            (
                "SELECT * FROM (SELECT id,x,x+1 z FROM (SELECT id,10 DIV (id-2) x FROM range(5) LIMIT 3)) WHERE id<>2",
                2,
            ),
            ("SELECT id,x,x FROM (SELECT id,10 DIV (id-3) x FROM range(8) LIMIT 2) ORDER BY id DESC", 2),
            (
                "SELECT id,y FROM (SELECT id,x+x y FROM (SELECT id,10 DIV (id-3) x FROM range(8)) LIMIT 2) WHERE id>5",
                0,
            ),
            (
                "SELECT b FROM (SELECT id,10 DIV (id-3) BETWEEN 1 AND 2 b FROM range(8) LIMIT 2) ORDER BY id DESC",
                2,
            ),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
        for q in [
            "SELECT x FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id OFFSET 1) WHERE id=1",
            "SELECT id FROM (SELECT id FROM range(3) OFFSET 1) ORDER BY id,1 DIV id BETWEEN 0 AND 1 LIMIT 1",
        ] {
            assert_eq!(run(q, &[]).unwrap()[0].num_rows(), 1);
        }
    }

    #[test]
    fn valid_spark_syntax_stays_outside_analysis_errors() {
        for q in [
            "SELECT timestampdiff(MONTH, DATE '2023-01-01', DATE '2023-02-01')",
            "SELECT timediff(HOUR, DATE '2023-01-01', DATE '2023-02-01')",
        ] {
            assert_eq!(run(q, &[]).unwrap()[0].num_rows(), 1);
        }
        for (sql, reason) in [
            ("SELECT TIMESTAMP '+294247-01-10 04:00:54.775808'", "literal"),
            ("SELECT col.a FROM (SELECT NULL AS col) t", "field-extract"),
            ("SELECT explode(arr) AS col, explode(array(array(0))) AS arr", "generator"),
            ("SELECT col + 1 AS col2, explode(array(1,2,3)) AS col", "generator"),
        ] {
            let err = numbered(run(sql, &[]).unwrap_err());
            assert!(err.message().starts_with(&format!("UNIMPLEMENTED [U-{reason}]")), "{sql}: {err}");
        }
        let err = numbered(run("SELECT TIMESTAMP '4294967297'", &[]).unwrap_err());
        assert!(err.message().starts_with("[INVALID_TYPED_LITERAL]"));
    }

    #[test]
    fn unknown_syntax_is_a_numbered_rejection() {
        assert_eq!(
            run("SELECT 1 >> 2", &[]).unwrap()[0]
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>()
                .value(0),
            0
        );
        for q in [
            "FROM range(3) SELECT id",
            "SELECT 1 FROM",
            "SELECT id FROM IDENTIFIER('range')(3)",
        ] {
            assert!(numbered(run(q, &[]).unwrap_err()).message().contains("U-sql-syntax"), "{q}");
        }
        let q = "SELECT CASE WHEN offset+1=1 THEN 2 END FROM (SELECT 0 AS offset) LIMIT 1";
        assert!(numbered(run(q, &[]).unwrap_err()).message().contains("U-sql-syntax"));
        assert!(run("SET spark.sql.ansi.enabled", &[]).unwrap_err().message().contains("U-command"));
        let ts = "SELECT TIMESTAMP '2000-01-01 00:00:00.1234567891'";
        assert!(run(ts, &[]).unwrap_err().message().contains("U-timestamp-precision"));
    }

    #[test]
    fn np9_redundant_limit_does_not_mask_error() {
        let sql = "SELECT id FROM (SELECT id,CASE WHEN id>0 THEN id END n FROM range(3) LIMIT 3) WHERE (CASE WHEN n IS NULL THEN CAST('bad' AS INT) ELSE 1 END)>0 AND n IS NOT NULL";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[CAST_INVALID_INPUT]"));
    }

    #[test]
    fn nested_caps_have_identical_local_and_range_demand() {
        for (sql, expected) in [
            ("SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 5) LIMIT 2", &[1, 2][..]),
            ("SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) LIMIT 2", &[-5, -10]),
            ("SELECT x FROM (SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 5) LIMIT 2) WHERE x>1", &[2]),
            ("SELECT x FROM (SELECT 10 DIV id x FROM range(10) LIMIT 5) LIMIT 0", &[]),
        ] {
            let b = run(sql, &[]).unwrap();
            assert_eq!(
                b[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(),
                expected
            );
        }
        let failure =
            run("SELECT x FROM (SELECT 10 DIV (id-1) x FROM range(10) LIMIT 5) LIMIT 2", &[]).unwrap_err();
        assert!(failure.message().starts_with("[DIVIDE_BY_ZERO]"));
        for sql in [
            "SELECT x FROM (SELECT 10 DIV (id-2) x FROM VALUES (0),(1),(2) t(id) LIMIT 2) LIMIT 1",
            "SELECT x FROM (SELECT 10 DIV (id-1) x FROM (SELECT id FROM VALUES (0),(1),(2) t(id) LIMIT 2)) LIMIT 1",
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1, "{sql}");
        }
    }

    #[test]
    fn filtered_caps_require_proof_of_totality() {
        let total = "SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 5) WHERE x>1 LIMIT 2";
        assert_eq!(run(total, &[]).unwrap()[0].num_rows(), 2);
        let output_only =
            "SELECT x FROM (SELECT id,10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE id>0 LIMIT 2";
        assert!(run(output_only, &[]).unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"));
        for sql in [
            "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE x<0 LIMIT 2",
            "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(9,0,-1) LIMIT 8) WHERE x>0 LIMIT 3",
            "SELECT id FROM (SELECT id FROM range(10) LIMIT 5) WHERE id=0 OR 10 DIV (id-1)>0 LIMIT 1",
            "SELECT x FROM (SELECT x FROM (SELECT 10 DIV (id-3) x FROM range(10) LIMIT 7) WHERE x<0 LIMIT 3) WHERE x<-6 LIMIT 1",
            "SELECT x FROM (SELECT x FROM (SELECT 10 DIV (id-3) x FROM range(10) LIMIT 7) WHERE x<0 LIMIT 4) WHERE x<-4 LIMIT 1",
            "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE x<0 LIMIT 3",
            "SELECT id FROM (SELECT id FROM range(10) LIMIT 5) WHERE 10 DIV id>0 LIMIT 1",
            "SELECT x FROM (SELECT x FROM (SELECT 10 DIV (id-3) x FROM range(10) LIMIT 7) WHERE x<0 LIMIT 3) WHERE x>0 LIMIT 1",
        ] {
            assert!(run(sql, &[]).unwrap_err().message().contains("[U-limit-prefix]"), "{sql}");
        }
    }

    #[test]
    fn filtered_prefix_is_independent_of_batch_size() {
        let query = |i| {
            format!(
                "SELECT id FROM (SELECT id FROM (SELECT id,10 DIV (id-{i}) x FROM range(2000) LIMIT 1500) \
             WHERE x<1 LIMIT 3) WHERE id<>2"
            )
        };
        for i in [999, 1000] {
            for enabled in ["true", "false"] {
                let e = run(&query(i), &[("spark.sql.codegen.wholeStage", enabled)]).unwrap_err();
                assert!(e.message().contains("U-limit-prefix"), "{e}");
            }
        }
    }

    #[test]
    fn offsets_cross_deterministic_projects_but_respect_child_bounds() {
        for sql in [
            "SELECT 1 DIV id FROM (SELECT id FROM range(3) LIMIT 1) OFFSET 1",
            "SELECT 1 DIV 0 FROM (SELECT id FROM range(3) LIMIT 0)",
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 0);
        }
        for sql in [
            "SELECT 10 DIV id FROM (SELECT id FROM range(3) LIMIT 2 OFFSET 1)",
            "SELECT 10 DIV a FROM (SELECT a FROM VALUES (0),(1),(2) t(a) ORDER BY a LIMIT 5 OFFSET 1)",
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 2);
        }
        let sql = "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(5) LIMIT 4 OFFSET 1) LIMIT 1";
        assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1);
        for sql in [
            "SELECT x FROM (SELECT 10 DIV id x FROM range(5) LIMIT 3 OFFSET 1) LIMIT 1 OFFSET 1",
            "SELECT IF(a=0,0,x) FROM (SELECT a,10 DIV a x FROM (SELECT a FROM VALUES (0),(1),(2),(3),(4) t(a) LIMIT 3 OFFSET 1)) LIMIT 1",
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1);
        }
        let sql = "SELECT x FROM (SELECT 10 DIV id x FROM range(5) LIMIT 3 OFFSET 1) LIMIT 1";
        assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1);
    }

    #[test]
    fn sort_prefix_and_lazy_comparison_keys() {
        // This DOUBLE prefix is not unique, but the divisor is strictly positive.
        let total = "SELECT id FROM range(9007199254740992,9007199254740996) ORDER BY CAST(id AS DOUBLE), 10 DIV id LIMIT 2";
        assert_eq!(run(total, &[]).unwrap()[0].num_rows(), 2);
        assert_eq!(
            run("SELECT id FROM range(5) ORDER BY id DESC, 10 DIV id LIMIT 5", &[]).unwrap()[0].num_rows(),
            5
        );
        assert_eq!(
            run("SELECT id FROM range(5) ORDER BY id NULLS LAST, 10 DIV id", &[]).unwrap()[0].num_rows(),
            5
        );
        for sql in [
            "SELECT id FROM range(9007199254740992,9007199254740996) ORDER BY CAST(id AS DOUBLE), 10 DIV (id-9007199254740992) LIMIT 2",
            "SELECT id FROM range(5) ORDER BY id%3, 10 DIV id LIMIT 2",
            "SELECT id FROM range(5) WHERE id<2 ORDER BY 10 DIV id LIMIT 3",
            "SELECT id FROM VALUES (0),(0),(1) t(id) ORDER BY id, 10 DIV id LIMIT 2",
        ] {
            assert!(run(sql, &[]).unwrap_err().message().contains("U-sort-key-lazy"), "{sql}");
        }
        let sql = "SELECT id FROM range(5) WHERE id=0 ORDER BY 10 DIV id";
        assert!(run(sql, &[]).unwrap_err().message().contains("[U-sort-key-lazy]"));
        for key in ["+id", "id+0", "id*1"] {
            let sql =
                format!("SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY {key})");
            assert_eq!(run(&sql, &[]).unwrap()[0].num_rows(), 5);
        }
    }

    #[test]
    fn pure_pagination_uses_proven_arithmetic_bounds() {
        for (sql, ids) in [
            ("SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 3) OFFSET 2", &[3][..]),
            ("SELECT x FROM (SELECT id+1 x FROM range(10) OFFSET 1) LIMIT 2 OFFSET 1", &[3, 4]),
        ] {
            let b = run(sql, &[]).unwrap();
            assert_eq!(b[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), ids);
        }
    }

    #[test]
    fn unique_range_keys_skip_only_comparator_work() {
        assert!(
            run("SELECT id FROM range(5) WHERE id=0 ORDER BY 10 DIV id LIMIT 3", &[])
                .unwrap_err()
                .message()
                .contains("U-sort-key-lazy")
        );
        assert!(
            run("SELECT id FROM range(5) WHERE id+1=1 ORDER BY 10 DIV id LIMIT 2", &[])
                .unwrap_err()
                .message()
                .contains("U-sort-key-lazy")
        );
        for (sql, ids) in [
            ("SELECT id FROM range(5) ORDER BY id, 10 DIV id", &[0, 1, 2, 3, 4][..]),
            ("SELECT id FROM range(5) ORDER BY id, id+9223372036854775807", &[0, 1, 2, 3, 4]),
            ("SELECT id FROM range(5) ORDER BY -id, 10 DIV id LIMIT 2", &[4, 3]),
            ("SELECT id FROM range(5) ORDER BY id*2, 10 DIV id LIMIT 2", &[0, 1]),
            ("SELECT id FROM range(5) ORDER BY id DESC, 10 DIV id LIMIT 2", &[4, 3]),
            ("SELECT id FROM range(5) ORDER BY id, id+9223372036854775807 LIMIT 2", &[0, 1]),
            ("SELECT id FROM range(5) ORDER BY id%3, id, 10 DIV id LIMIT 2", &[0, 3]),
            ("SELECT id FROM range(0,5,1,1) ORDER BY id, 10 DIV id", &[0, 1, 2, 3, 4]),
            ("SELECT id FROM (SELECT id FROM range(5) LIMIT 4) ORDER BY id, 10 DIV id", &[0, 1, 2, 3]),
            ("SELECT x FROM (SELECT id x FROM range(5)) ORDER BY x, 10 DIV x LIMIT 2", &[0, 1]),
            ("SELECT id FROM range(5) ORDER BY id, id+1", &[0, 1, 2, 3, 4]),
        ] {
            let b = run(sql, &[]).unwrap();
            assert_eq!(b[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), ids);
        }
        // S7 removes the first key, making division the primary comparator.
        let constant = "SELECT id FROM range(5) ORDER BY id*0, 10 DIV id LIMIT 2";
        assert!(run(constant, &[]).unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"));
        for (sql, rows) in [
            ("SELECT id FROM range(5) ORDER BY id, id+(1 DIV 0) LIMIT 2", 2),
            ("SELECT id FROM range(5) ORDER BY id, (10 DIV id) BETWEEN 0 AND 5 LIMIT 2", 2),
            ("SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY id, id+1)", 5),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
    }

    #[test]
    fn volatile_projects_keep_independent_siblings_lazy() {
        for (sql, values) in [
            ("SELECT IF(id=0,0,x),r>=0 FROM (SELECT id,1 DIV id x,rand(3) r FROM range(2))", &[0, 1][..]),
            (
                "SELECT x,id FROM (SELECT id,rand(1) r,10 DIV id x FROM range(3)) WHERE id>0 AND r>=0",
                &[10, 5],
            ),
            ("SELECT x,r FROM (SELECT id,rand(1) r,10 DIV id x FROM range(3)) WHERE id>0", &[10, 5]),
        ] {
            let b = run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
                values
            );
        }
        // Under goose-plan placement, `id > 0` guards `x = 1 DIV id` left-to-right without
        // hoisting `IS NOT NULL(x)` ahead of `id > 0`, matching Spark 4.3.0 (`c_cr3_codex_a31`).
        let sql = "SELECT x,r>=0 FROM (SELECT id,1 DIV id x,rand(7) r FROM range(3)) WHERE id>0 AND x>0";
        let b = run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[1]);
        assert_eq!(b[0].column(1).as_boolean().value(0), true);
        for (sql, rows) in [
            ("SELECT * FROM (SELECT id,10 DIV (id-2) x FROM range(5) LIMIT 3) WHERE id<>2", 2),
            ("SELECT * FROM (SELECT id,10 DIV (id-1) x FROM range(3) OFFSET 2) WHERE id>0", 1),
            ("SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id)", 3),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
        for (sql, rows) in [
            ("SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id DESC)", 3),
            ("SELECT * FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id LIMIT 3) WHERE id<>2", 2),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
    }

    #[test]
    fn codegen_boundaries_and_literal_leaves() {
        let sql = "SELECT IF(id=0,0,x),r>=0 FROM (SELECT id,1 DIV id x,rand() r FROM range(2))";
        let off = &[("spark.sql.codegen.wholeStage", "false")];
        for conf in [&[][..], off, &[("spark.sql.codegen.maxFields", "2")]] {
            assert_eq!(run(sql, conf).unwrap()[0].num_rows(), 2);
        }
        let child = "(SELECT id,CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3)";
        let sql = format!("SELECT id FROM {child} WHERE (n>0 OR id>9) AND 10 DIV id>0");
        assert_eq!(run(&sql, off).unwrap()[0].num_rows(), 2);
        let sql = format!("SELECT id FROM {child} WHERE (n=1) IS NOT NULL AND 10 DIV id>0");
        assert_eq!(run(&sql, &[]).unwrap()[0].num_rows(), 2);
    }

    #[test]
    fn zero_does_not_execute_a_nonlocal_filter() {
        let sql = "SELECT id FROM range(2) WHERE 10 DIV id>1 LIMIT 0";
        assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 0);
    }

    #[test]
    fn same_project_seeds_have_equal_streams() {
        let sql = "SELECT r,rand(3) FROM (SELECT rand(3) r FROM range(200))";
        assert!(run(sql, &[]).unwrap_err().message().contains("U-seed-scope"));
        let b = run("SELECT rand(7), rand(7) FROM range(200)", &[]).unwrap();
        assert_eq!(b[0].column(0), b[0].column(1));
        let draws = b[0].column(0).as_primitive::<arrow_array::types::Float64Type>();
        assert_ne!(draws.value(0), draws.value(1));
        assert!(draws.values().iter().all(|v| (0.0..1.0).contains(v)));
    }

    #[test]
    fn explicit_proto_mode_wins_over_session() {
        use crate::ir::{DataType, EvalMode, Expr, Literal, Node, Plan};
        for (mode, ansi, expected) in [
            (EvalMode::Ansi, "false", true),
            (EvalMode::Legacy, "true", false),
            (EvalMode::Try, "true", false),
        ] {
            let conf = HashMap::from([("spark.sql.ansi.enabled".into(), ansi.into())]);
            let expr = Expr::Cast {
                expr: Box::new(Expr::Literal(Literal::String("bad".into()))),
                to: DataType::Int,
                mode,
                keep_name: true,
            };
            let p = bind(Plan::new(Node::Project { input: None, exprs: vec![expr] }), &conf).unwrap();
            assert_eq!(p.plan.ops.last().unwrap().fallible(), expected);
        }
    }

    #[test]
    fn nullable_operators_guard_failing_arguments() {
        for sql in [
            "SELECT (CASE WHEN id=0 THEN NULL ELSE id END) DIV id FROM range(2)",
            "SELECT CASE WHEN id=0 THEN NULL ELSE 1 END + (1 DIV id) FROM range(2)",
            "SELECT id=0 OR 1 DIV id>0, id<>0 AND 1 DIV id>0 FROM range(2)",
            "SELECT CASE WHEN id=0 THEN 0 ELSE 1 DIV id END,coalesce(id,1 DIV id) FROM range(2)",
            "SELECT 1 DIV (CASE WHEN id=0 THEN NULL ELSE 1 END) FROM range(2)",
            "SELECT (1 DIV id) DIV (CASE WHEN id=0 THEN NULL ELSE 1 END) FROM range(2)",
        ] {
            assert_eq!(run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"))[0].num_rows(), 2);
        }
    }
    #[test]
    fn result_stream_and_duplicate_positions() {
        let batches = run("SELECT id,id FROM range(120000)", &[]).unwrap();
        assert!(batches.len() > 1);
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 120000);
        for b in batches {
            assert_eq!(b.column(0), b.column(1));
        }
    }
    #[test]
    fn timestamp_saturates_and_floors_epoch_seconds() {
        let b=run("SELECT CAST(CAST(x AS TIMESTAMP) AS BIGINT) FROM VALUES (9223372036854775807),(-9223372036854775808),(-1),(NULL) t(x)",&[]).unwrap();
        let values =
            b.iter().flat_map(|batch| batch.column(0).as_primitive::<arrow_array::types::Int64Type>().iter());
        assert_eq!(
            values.collect::<Vec<_>>(),
            vec![Some(9223372036854), Some(-9223372036855), Some(-1), None]
        );
    }

    #[test]
    fn binary_contract_sentinels() {
        let left = "CASE WHEN id=0 THEN NULL ELSE 2 END";
        let bad = "CAST(CASE WHEN id=0 THEN 'bad' ELSE '1' END AS INT)";
        for op in ["+", "-", "*", "=", "<>", "<", "<=", ">", ">="] {
            let sql = format!("SELECT ({left}) {op} {bad} FROM range(2)");
            let b = run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert!(b[0].column(0).is_null(0));
            assert!(!b[0].column(0).is_null(1));
        }
        let sql = format!("SELECT ({left}) <=> {bad} FROM range(2)");
        assert!(run(&sql, &[]).unwrap_err().message().starts_with("[CAST_INVALID_INPUT]"));
        for op in ["/", "DIV", "%"] {
            let sql = format!("SELECT {bad} {op} ({left}) FROM range(2)");
            let b = run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert!(b[0].column(0).is_null(0));
        }
    }

    #[test]
    fn decimal_narrowing_and_float_zero() {
        // Spark gives 0 for a compact (row-materialized) value and 1 for a `BigDecimal`-backed
        // one, so narrowing this decimal below BIGINT is refused.
        let err = run("SELECT CAST(IF(id=0,0.99999999999999999,NULL) AS INT) FROM range(2)", &[]).unwrap_err();
        assert!(err.message().contains("[U-cast-pair]"), "{err}");
        let b = run("SELECT CAST(0.99999999999999999 AS BIGINT), CAST(-0e0 AS FLOAT) FROM range(2)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().value(0), 0);
        assert!(b[0].column(1).as_primitive::<arrow_array::types::Float32Type>().value(0).is_sign_negative());
    }
    #[test]
    fn integral_try_cast_literals_match_row_parsing() {
        for (text, ty, expected) in [
            (" 1 ", "INT", Some(1)),
            ("+7", "TINYINT", Some(7)),
            ("\t12\n", "SMALLINT", Some(12)),
            ("0012", "BIGINT", Some(12)),
            ("1.5", "INT", None),
            ("1e2", "INT", None),
            ("\u{1f}-128\u{7f}", "TINYINT", Some(-128)),
            ("128", "TINYINT", None),
            ("-32769", "SMALLINT", None),
            ("2147483648", "INT", None),
            ("-9223372036854775808", "BIGINT", Some(i64::MIN)),
            ("9223372036854775808", "BIGINT", None),
            ("+", "INT", None),
            ("\u{a0}1", "INT", None),
        ] {
            let sql = format!(
                "SELECT TRY_CAST('{text}' AS {ty}), TRY_CAST(s AS {ty}) \
                               FROM VALUES ('{text}') t(s)"
            );
            let b = run(&sql, &[]).unwrap_or_else(|err| panic!("{sql}: {err}"));
            for col in b[0].columns() {
                let v = arrow_cast::cast(col, &ArrowType::Int64).unwrap();
                assert_eq!(
                    v.as_primitive::<arrow_array::types::Int64Type>().iter().next(),
                    Some(expected),
                    "{sql}"
                );
            }
        }
    }

    #[test]
    fn try_only_recovers_body_errors() {
        for sql in ["SELECT try_add(CAST('x' AS INT),1)", "SELECT try_add('x'+1,1)"] {
            let err = run(sql, &[]).unwrap_err();
            assert!(err.message().starts_with("[CAST_INVALID_INPUT]"), "{sql}: {err}");
        }
        let b = run("SELECT try_add(2147483647,1),try_divide(1,0),try_multiply(2147483647,3)", &[]).unwrap();
        assert!(b[0].columns().iter().all(|v| v.is_null(0)));
        let b = run("SELECT try_add('bad',1)", &[]).unwrap();
        assert!(b[0].column(0).is_null(0));
        for (sql, id) in [
            ("SELECT try_add(true,1)", "try-eval"),
            ("SELECT id FROM range(0,9223372036854775807,9223372036854775806)", "range-overflow"),
        ] {
            let err = run(sql, &[]).unwrap_err();
            assert!(err.message().contains(&format!("[U-{id}]")), "{sql}: {err}");
        }
    }

    #[test]
    fn replacements_and_filter_sort_motion() {
        let b = run("SELECT nvl(null,2), ifnull(3,1 DIV 0), nullif(1,1)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int32Type>().value(0), 2);
        assert_eq!(b[0].column(1).as_primitive::<arrow_array::types::Int64Type>().value(0), 3);
        assert!(b[0].column(2).is_null(0));
        let b = run("SELECT id FROM (SELECT id FROM range(3) ORDER BY id DESC) WHERE id>0", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[2, 1]);
    }

    #[test]
    fn list_and_string_selection_only_demand_needed_arms() {
        let b = run(
            "SELECT id IN (0, 1 DIV id), id IN (0, NULL), elt(1,'ok',CAST(1 DIV 0 AS STRING)) FROM range(2)",
            &[],
        )
        .unwrap();
        assert_eq!(b[0].column(0).as_boolean().iter().collect::<Vec<_>>(), vec![Some(true), Some(true)]);
        assert_eq!(b[0].column(1).as_boolean().iter().collect::<Vec<_>>(), vec![Some(true), None]);
        assert_eq!(b[0].column(2).as_string::<i32>().value(0), "ok");
        let sql = "SELECT elt(2,'one')";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[INVALID_ARRAY_INDEX]"));
        assert!(run(sql, &[("spark.sql.ansi.enabled", "false")]).unwrap()[0].column(0).is_null(0));
        assert!(run("SELECT elt(NULL,'one')", &[]).unwrap()[0].column(0).is_null(0));
    }

    #[test]
    fn strict_right_stops_at_each_nullable_argument() {
        let b = run("SELECT substring(IF(id=0,NULL,'xyz'), IF(id=1,NULL,1), CAST(IF(id<2,'bad','2') AS INT)) FROM range(3)", &[]).unwrap();
        assert_eq!(
            b[0].column(0).as_string::<i32>().iter().collect::<Vec<_>>(),
            vec![None, None, Some("xy")]
        );
    }

    #[test]
    fn exact_boundaries() {
        let b=run("SELECT 9007199254740993L=CAST(9007199254740992L AS DOUBLE), 9223372036854775807L DIV 1, -7 DIV 2, -7 % 2, pmod(-7,2)",&[]).unwrap();
        assert!(b[0].column(0).as_boolean().value(0));
        assert_eq!(b[0].column(1).as_primitive::<arrow_array::types::Int64Type>().value(0), i64::MAX);
        assert_eq!(b[0].column(2).as_primitive::<arrow_array::types::Int64Type>().value(0), -3);
        for (i, v) in [(3, -1), (4, 1)] {
            assert_eq!(b[0].column(i).as_primitive::<arrow_array::types::Int32Type>().value(0), v);
        }
    }
}

#[cfg(test)]
mod aggregate_tests;
#[cfg(test)]
mod join_tests;
