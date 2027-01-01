//! Direct lowering from placed `goose-connect` logical plans ([`logical::Read`])
//! into versioned flat-indexed [`goose_plan::PlanEnvelope`] payloads.
//!
//! Preserves Spark demand-based guard semantics from [`crate::analyze::place`]
//! while emitting flat `goose-plan` IR and native Spark scalar/aggregate kernels.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::{Int64Array, RecordBatch};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema, SchemaRef};
use goose_plan::{
    ExpectedField, ExprId, ExprNode, MAX_PLAN_EXPRS, MAX_PLAN_NODES, MAX_PLAN_SCANS, NodeId,
    PLAN_PROTOCOL_VERSION, PlanAggExpr, PlanBinaryOp, PlanEnvelope, PlanField, PlanFloat32,
    PlanFloat64, PlanGroupExpr, PlanJoinKind, PlanLiteral, PlanNode, PlanOptions, PlanSortExpr,
    PlanType, PlanUnaryOp, ProjectItem, ScanBinding,
};
use tonic::Status;

use crate::backend::ExecutionGuard;
#[cfg(test)]
use crate::errors::SparkError;
use crate::errors::SparkErrorSite;
use crate::ir::{DataType as T, Literal as L};
use crate::logical::{
    self, AggCall, AggFunc, Attr, Binding, Budget, Expr, Id, Import, Input, JoinCond, JoinKind,
    Kind, Leaf, Mode, Op, Ordinal, Read, SetOp, SetOrder, SortKey, Stage,
};
use crate::scalar::{Func, Test, Tpl};
use crate::sources::{NativeFunction, RemoteTarget, Scan, ScanInput};
use crate::spark_kernels::{
    KERNEL_VERSION, RaiseErrorPayload, SPARK_NAMESPACE, SparkAggMode, SparkAggPayload,
    format_raise_param,
};
use crate::types::Phys;

/// Query-wide cap on `LocalRelation` raw Arrow IPC bytes, matching the per-upload cap.
pub(crate) const MAX_IMPORT_BYTES: usize = 64 << 20;

/// Row and encoded-byte bounds below which safe primitive remote `LocalRelation` imports
/// are inlined as `ScanBinding::InlineArrow` instead of staged via `/api/v1/uploads`.
const REMOTE_INLINE_MAX_ROWS: usize = 32;
const REMOTE_INLINE_MAX_BYTES: usize = 8192;

/// Target execution transport. A plan compiled for one transport cannot be executed
/// directly on the other when transport-specific upload staging applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    Embedded,
    Remote,
}

/// Reference linking a remote `TableScan` binding to its schema guard.
#[derive(Debug, Clone)]
pub struct RemoteScanRef {
    pub scan_id: u32,
    pub table_name: String,
    pub guard_index: usize,
}

/// Compiled `goose-plan` query ready for embedded or remote execution.
#[derive(Debug, Clone)]
pub struct CompiledPlan {
    pub envelope: PlanEnvelope,
    pub transport: Transport,
    pub schema: SchemaRef,
    pub physical: Vec<Phys>,
    pub guards: Vec<ExecutionGuard>,
    pub remote_scans: Vec<RemoteScanRef>,
    pub local_scans: usize,
    /// Remote `LocalRelation` imports that exceed the bounded inline policy (`<= 32` rows,
    /// `<= 8 KiB`, safe finite primitives) and are uploaded by `remote.rs` via
    /// `POST /api/v1/uploads` and patched into `ScanBinding::UploadRef { upload_id }` by `scan_id`.
    pub pending_uploads: Vec<(u32, Import)>,
}

/// Derives the Spark Arrow output schema for a resolved [`Read`].
pub fn schema(read: &Read) -> Result<SchemaRef, Status> {
    let fields = read
        .plan
        .output
        .iter()
        .map(|a| {
            Ok(ArrowField::new(
                &a.name,
                crate::types::to_arrow(&a.ty, &read.rules.ctx.tz)?,
                a.nullable,
            ))
        })
        .collect::<Result<Vec<_>, Status>>()?;
    Ok(Arc::new(ArrowSchema::new(fields)))
}

/// Maps a Spark logical type [`T`] to its GooseDB physical column type [`Phys`].
pub fn physical(ty: &T) -> Phys {
    match ty {
        T::Null | T::Int => Phys::Int32,
        T::Boolean => Phys::Boolean,
        T::Byte => Phys::Int8,
        T::Short => Phys::Int16,
        T::Long => Phys::Int64,
        T::Float => Phys::Float32,
        T::Double => Phys::Float64,
        T::Decimal(p, s) => Phys::Decimal(*p, *s),
        T::String => Phys::Utf8,
        T::Binary => Phys::Binary,
        T::Date => Phys::Date32,
        T::Timestamp | T::TimestampNtz => Phys::TimestampMicros,
        T::Array(..) | T::Map(..) | T::Struct(_) => Phys::Variant,
    }
}

/// Places and compiles a resolved [`Read`] directly into a [`CompiledPlan`].
pub fn compile(
    mut read: Read,
    transport: Transport,
    cancelled: &AtomicBool,
) -> Result<CompiledPlan, Status> {
    check_cancelled(cancelled)?;
    crate::analyze::place::place_for_plan(&mut read)?;
    check_cancelled(cancelled)?;

    let out_schema = schema(&read)?;
    for attr in &read.plan.output {
        if matches!(attr.ty, T::TimestampNtz | T::Map(..) | T::Struct(_)) {
            return Err(crate::unsupported("output-type", "unproved output type"));
        }
    }
    let out_physical = read.plan.output.iter().map(|a| physical(&a.ty)).collect();

    let ansi = read.rules.ctx.mode == Mode::Ansi;
    let session_timezone = goose_function::temporal::validate_time_zone(&read.rules.ctx.tz)
        .is_ok()
        .then(|| read.rules.ctx.tz.to_string());
    let statement_timestamp_micros = Some(read.rules.ctx.now);

    let mut builder = PlanBuilder {
        nodes: Vec::new(),
        exprs: Vec::new(),
        scans: Vec::new(),
        imports: read.imports.into_iter().map(Some).collect(),
        ansi,
        transport,
        cancelled,
        budget: read.budget,
        guards: Vec::new(),
        remote_scans: Vec::new(),
        local_scans: 0,
        pending_uploads: Vec::new(),
        import_bytes: 0,
        enforce_contract: false,
    };

    let (root, _) = builder.lower_stage(&read.plan, 1, StageTarget::Root)?;
    check_cancelled(cancelled)?;

    Ok(CompiledPlan {
        envelope: PlanEnvelope {
            protocol_version: PLAN_PROTOCOL_VERSION,
            root,
            nodes: builder.nodes,
            exprs: builder.exprs,
            scans: builder.scans,
            options: PlanOptions {
                statement_timestamp_micros,
                session_timezone,
            },
        },
        transport,
        schema: out_schema,
        physical: out_physical,
        guards: builder.guards,
        remote_scans: builder.remote_scans,
        local_scans: builder.local_scans,
        pending_uploads: builder.pending_uploads,
    })
}

/// Convenience wrapper compiling a [`Read`] for [`Transport::Embedded`].
pub fn compile_embedded(read: Read, cancelled: &AtomicBool) -> Result<CompiledPlan, Status> {
    compile(read, Transport::Embedded, cancelled)
}

/// Lowers a resolved [`logical::Read`] directly into a flat-indexed [`PlanEnvelope`].
///
/// Runs [`crate::analyze::place::place_for_plan`] first to preserve Spark demand-based guard
/// scheduling and dead-slot elimination before emitting `goose-plan` nodes.
#[cfg(test)]
pub fn lower_read_to_plan(read: &Read) -> Result<PlanEnvelope, SparkError> {
    let cancelled = AtomicBool::new(false);
    compile_embedded(read.clone(), &cancelled)
        .map(|compiled| compiled.envelope)
        .map_err(status_to_spark_error)
}

/// Validates and normalizes a [`logical::Import`] against `MAX_IMPORT_BYTES`,
/// `U-nested-nonfinite`, `U-signed-zero`, and cancellation.
#[cfg(test)]
pub(crate) fn normalize_import(import: &Import, cancelled: &AtomicBool) -> Result<Import, Status> {
    add_import_bytes(0, import)?;
    normalize_import_batches(import, cancelled)?;
    Ok(import.clone())
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<(), Status> {
    if cancelled.load(Ordering::Acquire) {
        return Err(Status::cancelled("client disconnected"));
    }
    Ok(())
}

fn add_import_bytes(total: usize, import: &Import) -> Result<usize, Status> {
    let total = total.saturating_add(import.data.as_ref().map_or(0, Vec::len));
    if total > MAX_IMPORT_BYTES {
        return Err(crate::unsupported("local", "LocalRelation inputs exceed 64 MiB"));
    }
    Ok(total)
}

#[cfg(test)]
fn status_to_spark_error(status: Status) -> SparkError {
    if let Some(cause) =
        std::error::Error::source(&status).and_then(|e| e.downcast_ref::<SparkError>())
    {
        return cause.clone();
    }
    SparkError::internal_error(status.message())
}

#[derive(Clone, Debug)]
struct SlotEntry {
    id: Id,
    name: String,
    ty: T,
}

#[derive(Clone, Copy)]
struct BranchTarget<'a> {
    columns: &'a [Attr],
    tag: u8,
    order: Option<SetOrder>,
}

#[derive(Clone, Copy)]
enum StageTarget<'a> {
    Root,
    UnionBranch(BranchTarget<'a>),
    JoinChild,
}

struct PlanBuilder<'a> {
    nodes: Vec<PlanNode>,
    exprs: Vec<ExprNode>,
    scans: Vec<ScanBinding>,
    imports: Vec<Option<Import>>,
    ansi: bool,
    transport: Transport,
    cancelled: &'a AtomicBool,
    budget: Budget,
    guards: Vec<ExecutionGuard>,
    remote_scans: Vec<RemoteScanRef>,
    local_scans: usize,
    pending_uploads: Vec<(u32, Import)>,
    import_bytes: usize,
    enforce_contract: bool,
}

impl PlanBuilder<'_> {
    fn push_node(&mut self, node: PlanNode) -> Result<NodeId, Status> {
        self.budget.charge(1)?;
        if self.nodes.len() >= MAX_PLAN_NODES {
            return Err(crate::unsupported("expansion", "plan node count budget"));
        }
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        Ok(id)
    }

    fn push_expr(&mut self, expr: ExprNode) -> Result<ExprId, Status> {
        self.budget.charge(1)?;
        if self.exprs.len() >= MAX_PLAN_EXPRS {
            return Err(crate::unsupported("expansion", "plan expression count budget"));
        }
        let id = ExprId(self.exprs.len() as u32);
        self.exprs.push(expr);
        Ok(id)
    }

    fn push_scan(&mut self, binding: ScanBinding) -> Result<u32, Status> {
        self.budget.charge(1)?;
        if self.scans.len() >= MAX_PLAN_SCANS {
            return Err(crate::unsupported("expansion", "plan scan count budget"));
        }
        let id = self.scans.len() as u32;
        self.scans.push(binding);
        Ok(id)
    }

    fn charge_literal(&mut self, lit: &PlanLiteral) -> Result<(), Status> {
        match lit {
            PlanLiteral::Utf8(s) | PlanLiteral::Variant(s) => self.budget.charge(s.len()),
            PlanLiteral::Binary(b) => self.budget.charge(b.len()),
            _ => Ok(()),
        }
    }

    fn push_lit(&mut self, lit: PlanLiteral) -> Result<ExprId, Status> {
        self.charge_literal(&lit)?;
        self.push_expr(ExprNode::Literal { value: lit })
    }

    fn push_col(&mut self, env: &[SlotEntry], id: Id) -> Result<ExprId, Status> {
        let idx = env
            .iter()
            .rposition(|slot| slot.id == id)
            .ok_or_else(|| Status::internal(format!("unresolved column id _{id}")))?;
        self.push_expr(ExprNode::Column { index: idx })
    }

    fn col_type<'a>(&self, env: &'a [SlotEntry], id: Id) -> Result<&'a T, Status> {
        env.iter()
            .rposition(|slot| slot.id == id)
            .map(|idx| &env[idx].ty)
            .ok_or_else(|| Status::internal(format!("unresolved column id _{id}")))
    }

    fn lower_stage(
        &mut self,
        root_stage: &Stage,
        root_depth: usize,
        root_target: StageTarget<'_>,
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {
        enum StageFrame<'s> {
            Enter {
                stage: &'s Stage,
                depth: usize,
                target: StageTarget<'s>,
            },
            AfterSetLeft {
                stage: &'s Stage,
                depth: usize,
                target: StageTarget<'s>,
                right: &'s Stage,
                right_target: StageTarget<'s>,
            },
            FinishSet {
                stage: &'s Stage,
                target: StageTarget<'s>,
                left_node: NodeId,
                left_env: Vec<SlotEntry>,
            },
            AfterJoinLeft {
                stage: &'s Stage,
                depth: usize,
                target: StageTarget<'s>,
                right: &'s Stage,
            },
            FinishJoin {
                stage: &'s Stage,
                target: StageTarget<'s>,
                left_node: NodeId,
                left_env: Vec<SlotEntry>,
            },
        }

        let mut frames = vec![StageFrame::Enter {
            stage: root_stage,
            depth: root_depth,
            target: root_target,
        }];
        let mut completed: Option<(NodeId, Vec<SlotEntry>)> = None;

        while let Some(frame) = frames.pop() {
            match frame {
                StageFrame::Enter {
                    stage,
                    depth,
                    target,
                } => {
                    check_cancelled(self.cancelled)?;
                    logical::check_stage_depth(depth)?;
                    match &stage.input {
                        Input::Leaf(leaf) => {
                            let (node, env, has_ordinal) = self.lower_leaf(leaf)?;
                            completed =
                                Some(self.finish_stage(stage, target, node, env, has_ordinal)?);
                        }
                        Input::Set {
                            op: SetOp::UnionAll,
                            left,
                            right,
                            columns,
                            order,
                            ..
                        } => {
                            let left_target = StageTarget::UnionBranch(BranchTarget {
                                columns,
                                tag: 0,
                                order: *order,
                            });
                            let right_target = StageTarget::UnionBranch(BranchTarget {
                                columns,
                                tag: 1,
                                order: *order,
                            });
                            frames.push(StageFrame::AfterSetLeft {
                                stage,
                                depth,
                                target,
                                right,
                                right_target,
                            });
                            frames.push(StageFrame::Enter {
                                stage: left,
                                depth: depth + 1,
                                target: left_target,
                            });
                        }
                        Input::Join { left, right, .. } => {
                            frames.push(StageFrame::AfterJoinLeft {
                                stage,
                                depth,
                                target,
                                right,
                            });
                            frames.push(StageFrame::Enter {
                                stage: left,
                                depth: depth + 1,
                                target: StageTarget::JoinChild,
                            });
                        }
                    }
                }
                StageFrame::AfterSetLeft {
                    stage,
                    depth,
                    target,
                    right,
                    right_target,
                } => {
                    let (left_node, left_env) = completed
                        .take()
                        .ok_or_else(|| Status::internal("missing left union stage result"))?;
                    frames.push(StageFrame::FinishSet {
                        stage,
                        target,
                        left_node,
                        left_env,
                    });
                    frames.push(StageFrame::Enter {
                        stage: right,
                        depth: depth + 1,
                        target: right_target,
                    });
                }
                StageFrame::FinishSet {
                    stage,
                    target,
                    left_node,
                    left_env,
                } => {
                    let (right_node, _) = completed
                        .take()
                        .ok_or_else(|| Status::internal("missing right union stage result"))?;
                    let union_node = self.push_node(PlanNode::Union {
                        inputs: vec![left_node, right_node],
                    })?;
                    completed = Some(self.finish_stage(
                        stage,
                        target,
                        union_node,
                        left_env,
                        false,
                    )?);
                }
                StageFrame::AfterJoinLeft {
                    stage,
                    depth,
                    target,
                    right,
                } => {
                    let (left_node, left_env) = completed
                        .take()
                        .ok_or_else(|| Status::internal("missing left join stage result"))?;
                    frames.push(StageFrame::FinishJoin {
                        stage,
                        target,
                        left_node,
                        left_env,
                    });
                    frames.push(StageFrame::Enter {
                        stage: right,
                        depth: depth + 1,
                        target: StageTarget::JoinChild,
                    });
                }
                StageFrame::FinishJoin {
                    stage,
                    target,
                    left_node,
                    left_env,
                } => {
                    let (right_node, right_env) = completed
                        .take()
                        .ok_or_else(|| Status::internal("missing right join stage result"))?;
                    let Input::Join {
                        kind,
                        on,
                        filter,
                        columns,
                        split,
                        ..
                    } = &stage.input
                    else {
                        return Err(Status::internal("expected join stage input"));
                    };
                    let (join_node, join_env) = self.finish_join(
                        *kind,
                        left_node,
                        left_env,
                        right_node,
                        right_env,
                        on,
                        filter.as_ref(),
                        columns,
                        *split,
                    )?;
                    completed = Some(self.finish_stage(
                        stage,
                        target,
                        join_node,
                        join_env,
                        false,
                    )?);
                }
            }
        }

        completed.ok_or_else(|| Status::internal("missing root stage result"))
    }

    fn finish_stage(
        &mut self,
        stage: &Stage,
        target: StageTarget<'_>,
        mut node: NodeId,
        mut env: Vec<SlotEntry>,
        mut has_ordinal: bool,
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {

        // Compute backward liveness across stage.ops so deep chained projections stay O(N)
        // instead of carrying dead columns quadratically.
        let live_after = compute_live_after(stage, target);

        let mut op_idx = 0usize;
        while op_idx < stage.ops.len() {
            // Fuse a pure, infallible single-use filter predicate slot directly into `Filter`
            // so GooseDB can push predicates like `l_shipdate <= DATE '1998-09-02'` down to
            // Parquet/Iceberg scans without changing fallible guard evaluation order.
            if let Some(Op::Let(Binding::Slot {
                id: slot_id,
                expr: slot_expr,
                materialize: false,
            })) = stage.ops.get(op_idx)
                && let Some(Op::Filter(cond)) = stage.ops.get(op_idx + 1)
                && cond.id() == Some(*slot_id)
                && !slot_expr.fallible()
                && !slot_expr.produces_draw()
                && !live_after[op_idx + 1].contains(slot_id)
            {
                let pred = self.lower_expr(slot_expr, &env)?;
                node = self.push_node(PlanNode::Filter {
                    input: node,
                    predicate: pred,
                })?;
                op_idx += 2;
                continue;
            }

            let op = &stage.ops[op_idx];
            match op {
                Op::Filter(cond) => {
                    let pred = self.lower_expr(cond, &env)?;
                    node = self.push_node(PlanNode::Filter {
                        input: node,
                        predicate: pred,
                    })?;
                }
                Op::Let(Binding::Slot { id, expr, .. }) => {
                    let live = &live_after[op_idx];
                    let mut items = Vec::new();
                    let mut next_env = Vec::new();
                    for (idx, slot) in env.iter().enumerate() {
                        if live.contains(&slot.id) {
                            let col_expr = self.push_expr(ExprNode::Column { index: idx })?;
                            items.push(ProjectItem {
                                expr: col_expr,
                                alias: slot.name.clone(),
                            });
                            next_env.push(slot.clone());
                        }
                    }
                    let expr_id = self.lower_expr(expr, &env)?;
                    let alias = format!("_{id}");
                    items.push(ProjectItem {
                        expr: expr_id,
                        alias: alias.clone(),
                    });
                    next_env.push(SlotEntry {
                        id: *id,
                        name: alias,
                        ty: expr.ty.clone(),
                    });
                    node = self.push_node(PlanNode::Project { input: node, items })?;
                    env = next_env;
                }
                Op::Let(Binding::Project(proj_items)) => {
                    let live = &live_after[op_idx];
                    let mut items = Vec::new();
                    let mut next_env = Vec::new();
                    for (idx, slot) in env.iter().enumerate() {
                        if live.contains(&slot.id) {
                            let col_expr = self.push_expr(ExprNode::Column { index: idx })?;
                            items.push(ProjectItem {
                                expr: col_expr,
                                alias: slot.name.clone(),
                            });
                            next_env.push(slot.clone());
                        }
                    }
                    for (id, expr) in proj_items {
                        let expr_id = self.lower_expr(expr, &env)?;
                        let alias = format!("_{id}");
                        items.push(ProjectItem {
                            expr: expr_id,
                            alias: alias.clone(),
                        });
                        next_env.push(SlotEntry {
                            id: *id,
                            name: alias,
                            ty: expr.ty.clone(),
                        });
                    }
                    if !items.is_empty() {
                        node = self.push_node(PlanNode::Project { input: node, items })?;
                        env = next_env;
                    }
                }
                Op::Sort(keys) => {
                    if !keys.is_empty() {
                        let exprs = self.lower_sort_keys(keys, &env)?;
                        node = self.push_node(PlanNode::Sort { input: node, exprs })?;
                    }
                }
                Op::Limit {
                    count,
                    offset,
                    order,
                } => {
                    if !order.is_empty() {
                        let exprs = self.lower_sort_keys(order, &env)?;
                        node = self.push_node(PlanNode::Sort { input: node, exprs })?;
                    }
                    let skip = usize::try_from(*offset)
                        .map_err(|_| Status::internal("Limit offset exceeds usize"))?;
                    let fetch = count
                        .map(usize::try_from)
                        .transpose()
                        .map_err(|_| Status::internal("Limit count exceeds usize"))?;
                    node = self.push_node(PlanNode::Limit {
                        input: node,
                        skip,
                        fetch,
                    })?;
                }
                Op::Aggregate { keys, calls } => {
                    let (agg_node, agg_env) = self.lower_aggregate(node, keys, calls, &env)?;
                    node = agg_node;
                    env = agg_env;
                    has_ordinal = false;
                }
            }
            op_idx += 1;
        }

        // Apply final stage ordering on the root stage before dropping private sort/ordinal keys.
        if matches!(target, StageTarget::Root) && !stage.order.is_empty() {
            let exprs = self.lower_sort_keys(&stage.order, &env)?;
            node = self.push_node(PlanNode::Sort { input: node, exprs })?;
        }

        // For an ordered UNION ALL branch with a non-empty child order, attach a monotonic
        // `ROW_NUMBER() OVER (ORDER BY ...)` column BEFORE the final branch projection drops
        // private sort/ordinal keys.
        let mut branch_row_number_idx: Option<usize> = None;
        if let StageTarget::UnionBranch(BranchTarget {
            order: Some(set_order),
            ..
        }) = target
            && !stage.order.is_empty()
        {
            let mut child_order = stage.order.clone();
            if has_ordinal && env.iter().any(|s| s.id == Ordinal.id()) {
                child_order.push(SortKey {
                    id: Ordinal.id(),
                    desc: false,
                    first: true,
                });
            }
            let order_by = self.lower_sort_keys(&child_order, &env)?;
            let mut rn_alias = format!("_rn_{}", set_order.position);
            while env.iter().any(|s| s.name == rn_alias) {
                rn_alias.push('_');
            }
            node = self.push_node(PlanNode::RowNumber {
                input: node,
                order_by,
                alias: rn_alias.clone(),
            })?;
            let col_index = env.len();
            env.push(SlotEntry {
                id: set_order.position,
                name: rn_alias,
                ty: T::Long,
            });
            branch_row_number_idx = Some(col_index);
        }

        // Emit final stage output projection.
        let mut items = Vec::with_capacity(stage.output.len() + 2);
        let mut out_env = Vec::with_capacity(stage.output.len() + 2);
        let mut seen_branch_ids = HashSet::new();

        for (pos, attr) in stage.output.iter().enumerate() {
            let col_expr = self.push_col(&env, attr.id)?;
            match target {
                StageTarget::UnionBranch(b) => {
                    if let Some(target_attr) = b.columns.get(pos) {
                        if seen_branch_ids.insert(target_attr.id) {
                            let alias = format!("_{}", target_attr.id);
                            items.push(ProjectItem {
                                expr: col_expr,
                                alias: alias.clone(),
                            });
                            out_env.push(SlotEntry {
                                id: target_attr.id,
                                name: alias,
                                ty: target_attr.ty.clone(),
                            });
                        }
                    } else {
                        items.push(ProjectItem {
                            expr: col_expr,
                            alias: attr.name.clone(),
                        });
                        out_env.push(SlotEntry {
                            id: attr.id,
                            name: attr.name.clone(),
                            ty: attr.ty.clone(),
                        });
                    }
                }
                StageTarget::JoinChild => {
                    let alias = format!("_j{pos}_{}", attr.id);
                    items.push(ProjectItem {
                        expr: col_expr,
                        alias: alias.clone(),
                    });
                    out_env.push(SlotEntry {
                        id: attr.id,
                        name: alias,
                        ty: attr.ty.clone(),
                    });
                }
                StageTarget::Root => {
                    // C Data Interface export forbids interior NUL bytes in Arrow schema field
                    // names; `backend` renames batches back to `CompiledPlan.schema` on output.
                    let alias = if attr.name.contains('\0') {
                        format!("_c{pos}")
                    } else {
                        attr.name.clone()
                    };
                    items.push(ProjectItem {
                        expr: col_expr,
                        alias: alias.clone(),
                    });
                    out_env.push(SlotEntry {
                        id: attr.id,
                        name: alias,
                        ty: attr.ty.clone(),
                    });
                }
            }
        }

        if let StageTarget::UnionBranch(BranchTarget {
            tag,
            order: Some(set_order),
            ..
        }) = target
        {
            let tag_expr = self.push_lit(PlanLiteral::Int64(i64::from(tag)))?;
            let tag_alias = format!("_{}", set_order.branch);
            items.push(ProjectItem {
                expr: tag_expr,
                alias: tag_alias.clone(),
            });
            out_env.push(SlotEntry {
                id: set_order.branch,
                name: tag_alias,
                ty: T::Long,
            });

            let pos_expr = if let Some(rn_idx) = branch_row_number_idx {
                self.push_expr(ExprNode::Column { index: rn_idx })?
            } else if has_ordinal && env.iter().any(|s| s.id == Ordinal.id()) {
                self.push_col(&env, Ordinal.id())?
            } else {
                self.push_lit(PlanLiteral::Int64(0))?
            };
            let pos_alias = format!("_{}", set_order.position);
            items.push(ProjectItem {
                expr: pos_expr,
                alias: pos_alias.clone(),
            });
            out_env.push(SlotEntry {
                id: set_order.position,
                name: pos_alias,
                ty: T::Long,
            });
        }

        if items.is_empty() {
            // Preserve valid non-empty project schema for zero-column empty relations.
            let dummy = self.push_lit(PlanLiteral::Int32(0))?;
            items.push(ProjectItem {
                expr: dummy,
                alias: "_empty".into(),
            });
        }

        let out_node = self.push_node(PlanNode::Project { input: node, items })?;
        Ok((out_node, out_env))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_join(
        &mut self,
        kind: JoinKind,
        mut left_node: NodeId,
        mut left_env: Vec<SlotEntry>,
        mut right_node: NodeId,
        mut right_env: Vec<SlotEntry>,
        on: &[JoinCond],
        filter: Option<&Expr>,
        columns: &[Attr],
        split: usize,
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {

        // Canonicalize floating-point equi-join keys on child projections so `HashJoin.on`
        // receives plain column references while matching Spark's `-0.0 == +0.0` and `NaN == NaN`
        // key semantics without mutating output column values.
        let mut left_key_indices = Vec::with_capacity(on.len());
        let mut right_key_indices = Vec::with_capacity(on.len());
        let mut left_canon_extra: Vec<(usize, T)> = Vec::new();
        let mut right_canon_extra: Vec<(usize, T)> = Vec::new();

        for c in on {
            let l_idx = left_env
                .iter()
                .rposition(|s| s.id == c.left)
                .ok_or_else(|| Status::internal(format!("unresolved left join key _{}", c.left)))?;
            let r_idx = right_env
                .iter()
                .rposition(|s| s.id == c.right)
                .ok_or_else(|| {
                    Status::internal(format!("unresolved right join key _{}", c.right))
                })?;
            if crate::types::is_fractional(&c.ty) {
                let l_new = left_env.len() + left_canon_extra.len();
                left_canon_extra.push((l_idx, c.ty.clone()));
                left_key_indices.push(l_new);

                let r_new = right_env.len() + right_canon_extra.len();
                right_canon_extra.push((r_idx, c.ty.clone()));
                right_key_indices.push(r_new);
            } else {
                left_key_indices.push(l_idx);
                right_key_indices.push(r_idx);
            }
        }

        if !left_canon_extra.is_empty() {
            left_node =
                self.append_canonical_float_keys(left_node, &mut left_env, &left_canon_extra)?;
        }
        if !right_canon_extra.is_empty() {
            right_node =
                self.append_canonical_float_keys(right_node, &mut right_env, &right_canon_extra)?;
        }

        let left_len = left_env.len();
        let right_len = right_env.len();

        // Build combined environment for join condition lowering:
        // left columns occupy `0..left_len`, right columns occupy `left_len..(left_len + right_len)`.
        let mut combined_env = Vec::with_capacity(left_len + right_len);
        combined_env.extend(left_env.iter().cloned());
        combined_env.extend(right_env.iter().cloned());

        // Emit equi-join predicates before any residual filter so GooseDB's
        // `split_join_condition_with` extracts all plain equi-keys into `HashJoin.on` while
        // keeping `ExternalScalar` and theta predicates in `HashJoin.filter`.
        let mut cond_parts = Vec::with_capacity(on.len() + usize::from(filter.is_some()));
        for (i, c) in on.iter().enumerate() {
            let l_col = self.push_expr(ExprNode::Column {
                index: left_key_indices[i],
            })?;
            let r_col = self.push_expr(ExprNode::Column {
                index: left_len + right_key_indices[i],
            })?;
            let op = if c.null_safe {
                PlanBinaryOp::IsNotDistinctFrom
            } else {
                PlanBinaryOp::Eq
            };
            cond_parts.push(self.push_expr(ExprNode::Binary {
                left: l_col,
                op,
                right: r_col,
            })?);
        }

        if let Some(f) = filter {
            let prev = self.enforce_contract;
            self.enforce_contract = true;
            let lowered = self.lower_expr(f, &combined_env);
            self.enforce_contract = prev;
            cond_parts.push(lowered?);
        }

        let combined_cond = if cond_parts.is_empty() {
            None
        } else {
            let mut acc = cond_parts[0];
            for &part in &cond_parts[1..] {
                acc = self.push_expr(ExprNode::Binary {
                    left: acc,
                    op: PlanBinaryOp::And,
                    right: part,
                })?;
            }
            Some(acc)
        };

        let (plan_kind, condition) = match kind {
            JoinKind::Cross => {
                if combined_cond.is_some() {
                    (PlanJoinKind::Inner, combined_cond)
                } else {
                    (PlanJoinKind::Cross, None)
                }
            }
            JoinKind::Inner => (PlanJoinKind::Inner, combined_cond),
            JoinKind::LeftOuter => (
                PlanJoinKind::Left,
                Some(match combined_cond {
                    Some(c) => c,
                    None => self.push_lit(PlanLiteral::Boolean(true))?,
                }),
            ),
            JoinKind::RightOuter => (
                PlanJoinKind::Right,
                Some(match combined_cond {
                    Some(c) => c,
                    None => self.push_lit(PlanLiteral::Boolean(true))?,
                }),
            ),
            JoinKind::FullOuter => (
                PlanJoinKind::Full,
                Some(match combined_cond {
                    Some(c) => c,
                    None => self.push_lit(PlanLiteral::Boolean(true))?,
                }),
            ),
            JoinKind::LeftSemi => (
                PlanJoinKind::LeftSemi,
                Some(match combined_cond {
                    Some(c) => c,
                    None => self.push_lit(PlanLiteral::Boolean(true))?,
                }),
            ),
            JoinKind::LeftAnti => (
                PlanJoinKind::LeftAnti,
                Some(match combined_cond {
                    Some(c) => c,
                    None => self.push_lit(PlanLiteral::Boolean(true))?,
                }),
            ),
        };

        let join_node = self.push_node(PlanNode::Join {
            left: left_node,
            right: right_node,
            kind: plan_kind,
            condition,
        })?;

        let right_visible = columns.len().saturating_sub(split);
        let has_private_keys =
            left_len > split || (!kind.drops_right() && right_len > right_visible);

        if !has_private_keys {
            let out_env: Vec<SlotEntry> = columns
                .iter()
                .map(|a| SlotEntry {
                    id: a.id,
                    name: format!("_{}", a.id),
                    ty: a.ty.clone(),
                })
                .collect();
            return Ok((join_node, out_env));
        }

        // Prune private equi-key suffix columns so downstream column indices align with `columns`.
        let mut items = Vec::with_capacity(columns.len());
        let mut out_env = Vec::with_capacity(columns.len());
        for (pos, attr) in columns[..split].iter().enumerate() {
            let expr = self.push_expr(ExprNode::Column { index: pos })?;
            let alias = format!("_{}", attr.id);
            items.push(ProjectItem {
                expr,
                alias: alias.clone(),
            });
            out_env.push(SlotEntry {
                id: attr.id,
                name: alias,
                ty: attr.ty.clone(),
            });
        }
        if !kind.drops_right() {
            for (pos, attr) in columns[split..].iter().enumerate() {
                let expr = self.push_expr(ExprNode::Column {
                    index: left_len + pos,
                })?;
                let alias = format!("_{}", attr.id);
                items.push(ProjectItem {
                    expr,
                    alias: alias.clone(),
                });
                out_env.push(SlotEntry {
                    id: attr.id,
                    name: alias,
                    ty: attr.ty.clone(),
                });
            }
        }
        let proj = self.push_node(PlanNode::Project {
            input: join_node,
            items,
        })?;
        Ok((proj, out_env))
    }

    fn append_canonical_float_keys(
        &mut self,
        input: NodeId,
        env: &mut Vec<SlotEntry>,
        extras: &[(usize, T)],
    ) -> Result<NodeId, Status> {
        let mut items = Vec::with_capacity(env.len() + extras.len());
        for (idx, slot) in env.iter().enumerate() {
            let expr = self.push_expr(ExprNode::Column { index: idx })?;
            items.push(ProjectItem {
                expr,
                alias: slot.name.clone(),
            });
        }
        for (extra_i, (col_idx, ty)) in extras.iter().enumerate() {
            let canon_expr = self.canonicalize_float_column(*col_idx, ty)?;
            let alias = format!("_jck{extra_i}");
            items.push(ProjectItem {
                expr: canon_expr,
                alias: alias.clone(),
            });
            env.push(SlotEntry {
                id: Id::MAX,
                name: alias,
                ty: ty.clone(),
            });
        }
        self.push_node(PlanNode::Project { input, items })
    }

    fn canonicalize_float_column(&mut self, col_idx: usize, ty: &T) -> Result<ExprId, Status> {
        let col0 = self.push_expr(ExprNode::Column { index: col_idx })?;
        let zero_lit = self.push_lit(zero_literal(ty)?)?;
        let is_zero = self.push_expr(ExprNode::Binary {
            left: col0,
            op: PlanBinaryOp::Eq,
            right: zero_lit,
        })?;
        let pos_zero = self.push_lit(zero_literal(ty)?)?;

        let col1 = self.push_expr(ExprNode::Column { index: col_idx })?;
        let is_nan = self.push_expr(ExprNode::ScalarFunction {
            name: "is_nan".into(),
            args: vec![col1],
        })?;
        let canon_nan = self.push_lit(canonical_nan_literal(ty)?)?;
        let col2 = self.push_expr(ExprNode::Column { index: col_idx })?;
        self.push_expr(ExprNode::Case {
            operand: None,
            when_then: vec![(is_zero, pos_zero), (is_nan, canon_nan)],
            else_expr: Some(col2),
        })
    }

    /// Lowers `expr` with Spark's floating-point key canonicalization (`-0.0 -> 0.0`,
    /// `-NaN -> NaN`) when `expr.ty` is `Float` or `Double`. Emits 3 fresh operand subtrees
    /// so `ExprId`s are never shared within one expression.
    fn lower_canonical_float(&mut self, expr: &Expr, env: &[SlotEntry]) -> Result<ExprId, Status> {
        if !crate::types::is_fractional(&expr.ty) {
            return self.lower_expr(expr, env);
        }
        let e0 = self.lower_expr(expr, env)?;
        let zero_lit = self.push_lit(zero_literal(&expr.ty)?)?;
        let is_zero = self.push_expr(ExprNode::Binary {
            left: e0,
            op: PlanBinaryOp::Eq,
            right: zero_lit,
        })?;
        let pos_zero = self.push_lit(zero_literal(&expr.ty)?)?;

        let e1 = self.lower_expr(expr, env)?;
        let is_nan = self.push_expr(ExprNode::ScalarFunction {
            name: "is_nan".into(),
            args: vec![e1],
        })?;
        let canon_nan = self.push_lit(canonical_nan_literal(&expr.ty)?)?;
        let e2 = self.lower_expr(expr, env)?;
        self.push_expr(ExprNode::Case {
            operand: None,
            when_then: vec![(is_zero, pos_zero), (is_nan, canon_nan)],
            else_expr: Some(e2),
        })
    }

    fn lower_sort_keys(
        &mut self,
        keys: &[SortKey],
        env: &[SlotEntry],
    ) -> Result<Vec<PlanSortExpr>, Status> {
        keys.iter()
            .map(|k| {
                Ok(PlanSortExpr {
                    expr: self.push_col(env, k.id)?,
                    asc: !k.desc,
                    nulls_first: k.first,
                })
            })
            .collect()
    }

    fn lower_leaf(&mut self, leaf: &Leaf) -> Result<(NodeId, Vec<SlotEntry>, bool), Status> {
        match leaf {
            Leaf::Range {
                id,
                start,
                end,
                step,
                ..
            } => {
                let scan_id = self.push_scan(ScanBinding::Range {
                    start: *start,
                    end: *end,
                    step: *step,
                })?;
                let scan = self.push_node(PlanNode::TableScan {
                    scan_id,
                    projection: None,
                    expected_schema: None,
                })?;
                let col_expr = self.push_expr(ExprNode::Column { index: 0 })?;
                let ord_expr = if *start == 0 && *step == 1 {
                    self.push_expr(ExprNode::Column { index: 0 })?
                } else {
                    let id_col = self.push_expr(ExprNode::Column { index: 0 })?;
                    let id_dec = self.push_expr(ExprNode::Cast {
                        expr: id_col,
                        data_type: PlanType::Decimal {
                            precision: 38,
                            scale: 0,
                        },
                        try_cast: false,
                    })?;
                    let start_lit = self.push_lit(PlanLiteral::Decimal128 {
                        value: start.to_string(),
                        precision: 38,
                        scale: 0,
                    })?;
                    let diff = self.push_expr(ExprNode::Binary {
                        left: id_dec,
                        op: PlanBinaryOp::Sub,
                        right: start_lit,
                    })?;
                    let step_lit = self.push_lit(PlanLiteral::Decimal128 {
                        value: step.to_string(),
                        precision: 38,
                        scale: 0,
                    })?;
                    let quot = self.push_expr(ExprNode::Binary {
                        left: diff,
                        op: PlanBinaryOp::IntDiv,
                        right: step_lit,
                    })?;
                    self.push_expr(ExprNode::Cast {
                        expr: quot,
                        data_type: PlanType::Int64,
                        try_cast: false,
                    })?
                };
                let alias = format!("_{id}");
                let proj = self.push_node(PlanNode::Project {
                    input: scan,
                    items: vec![
                        ProjectItem {
                            expr: col_expr,
                            alias: alias.clone(),
                        },
                        ProjectItem {
                            expr: ord_expr,
                            alias: format!("_{}", Ordinal.id()),
                        },
                    ],
                })?;
                let env = vec![
                    SlotEntry {
                        id: *id,
                        name: alias,
                        ty: T::Long,
                    },
                    SlotEntry {
                        id: Ordinal.id(),
                        name: format!("_{}", Ordinal.id()),
                        ty: T::Long,
                    },
                ];
                Ok((proj, env, true))
            }
            Leaf::One => {
                let ord_name = format!("_{}", Ordinal.id());
                let node = self.push_node(PlanNode::Values {
                    schema: vec![PlanField {
                        name: ord_name.clone(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    }],
                    rows: vec![vec![PlanLiteral::Int64(0)]],
                })?;
                let env = vec![SlotEntry {
                    id: Ordinal.id(),
                    name: ord_name,
                    ty: T::Long,
                }];
                Ok((node, env, true))
            }
            Leaf::Empty(cols) => {
                if cols.is_empty() {
                    let node = self.push_node(PlanNode::Values {
                        schema: vec![PlanField {
                            name: "_row".into(),
                            data_type: PlanType::Int32,
                            nullable: false,
                        }],
                        rows: Vec::new(),
                    })?;
                    Ok((node, Vec::new(), false))
                } else {
                    let mut schema = Vec::with_capacity(cols.len());
                    let mut env = Vec::with_capacity(cols.len());
                    for (id, ty) in cols {
                        let name = format!("_{id}");
                        schema.push(PlanField {
                            name: name.clone(),
                            data_type: lower_type(ty)?,
                            nullable: true,
                        });
                        env.push(SlotEntry {
                            id: *id,
                            name,
                            ty: ty.clone(),
                        });
                    }
                    let node = self.push_node(PlanNode::Values {
                        schema,
                        rows: Vec::new(),
                    })?;
                    Ok((node, env, false))
                }
            }
            Leaf::Values { columns, ord, rows } => self.lower_values_leaf(columns, *ord, rows),
            Leaf::Local {
                import,
                columns,
                ord,
                ..
            } => {
                check_cancelled(self.cancelled)?;
                let local = self
                    .imports
                    .get_mut(import.0)
                    .and_then(Option::take)
                    .ok_or_else(|| Status::internal("missing or reused LocalRelation import"))?;
                self.import_bytes = add_import_bytes(self.import_bytes, &local)?;

                let fields = local.fields.clone();
                let scan_id = if self.transport == Transport::Remote {
                    match try_inline_remote_import(&local, self.cancelled)? {
                        Some(arrow_ipc) => self.push_scan(ScanBinding::InlineArrow { arrow_ipc })?,
                        None => {
                            let id = self.push_scan(ScanBinding::UploadRef {
                                upload_id: String::new(),
                            })?;
                            self.pending_uploads.push((id, local));
                            id
                        }
                    }
                } else {
                    // Always validate & normalize (enforcing U-nested-nonfinite, U-signed-zero,
                    // and cancellation) before encoding into InlineArrow.
                    let (norm_schema, norm_batches) =
                        normalize_import_batches(&local, self.cancelled)?;
                    let arrow_ipc = encode_normalized_batches_ipc(&norm_schema, &norm_batches)?;
                    self.push_scan(ScanBinding::InlineArrow { arrow_ipc })?
                };

                let scan = self.push_node(PlanNode::TableScan {
                    scan_id,
                    projection: None,
                    expected_schema: None,
                })?;

                let mut items = Vec::with_capacity(columns.len() + 2);
                let mut env = Vec::with_capacity(columns.len() + 2);
                for (idx, (id, field)) in columns.iter().zip(&fields).enumerate() {
                    let col_expr = self.push_expr(ExprNode::Column { index: idx })?;
                    let alias = format!("_{id}");
                    items.push(ProjectItem {
                        expr: col_expr,
                        alias: alias.clone(),
                    });
                    env.push(SlotEntry {
                        id: *id,
                        name: alias,
                        ty: field.ty.clone(),
                    });
                }
                let ord_idx = fields.len();
                let ord_col = self.push_expr(ExprNode::Column { index: ord_idx })?;
                let ord_alias = format!("_{ord}");
                items.push(ProjectItem {
                    expr: ord_col,
                    alias: ord_alias.clone(),
                });
                env.push(SlotEntry {
                    id: *ord,
                    name: ord_alias,
                    ty: T::Long,
                });

                let ord0_col = self.push_expr(ExprNode::Column { index: ord_idx })?;
                let ord0_name = format!("_{}", Ordinal.id());
                items.push(ProjectItem {
                    expr: ord0_col,
                    alias: ord0_name.clone(),
                });
                env.push(SlotEntry {
                    id: Ordinal.id(),
                    name: ord0_name,
                    ty: T::Long,
                });

                let proj = self.push_node(PlanNode::Project { input: scan, items })?;
                Ok((proj, env, true))
            }
            Leaf::Scan(scan) => self.lower_scan(scan),
        }
    }

    fn lower_scan(&mut self, scan: &Scan) -> Result<(NodeId, Vec<SlotEntry>, bool), Status> {
        let guard_base = self.guards.len();
        self.guards.extend(scan.guards.iter().cloned());

        let remote_count = scan
            .inputs
            .iter()
            .filter(|inp| matches!(inp, ScanInput::Remote(_)))
            .count();
        self.local_scans += scan.inputs.len().saturating_sub(remote_count);

        if scan.inputs.is_empty() {
            return self.lower_empty_scan_columns(&scan.columns);
        }

        // Fast path: all inputs are local Parquet files.
        let all_parquet = scan.inputs.iter().all(|inp| {
            matches!(
                inp,
                ScanInput::NativeCall {
                    function: NativeFunction::ReadParquet,
                    ..
                }
            )
        });
        if all_parquet {
            return self.lower_parquet_scan(scan);
        }

        // Single or heterogeneous multi-input scans (Remote Managed/Iceberg/IcebergUri,
        // Parquet, NamedRelation) lowered per input and combined via `PlanNode::Union`.
        let multi = scan.inputs.len() > 1;
        let mut branches = Vec::with_capacity(scan.inputs.len());
        let mut out_env = Vec::new();
        for input_idx in 0..scan.inputs.len() {
            let (branch_node, branch_env) =
                self.lower_scan_input(scan, input_idx, guard_base, multi)?;
            if input_idx == 0 {
                out_env = branch_env;
            }
            branches.push(branch_node);
        }
        let node = if branches.len() == 1 {
            branches[0]
        } else {
            self.push_node(PlanNode::Union { inputs: branches })?
        };
        Ok((node, out_env, false))
    }

    fn lower_scan_input(
        &mut self,
        scan: &Scan,
        input_idx: usize,
        guard_base: usize,
        align_empty_row: bool,
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {
        match &scan.inputs[input_idx] {
            ScanInput::NativeCall {
                function: NativeFunction::ReadParquet,
                known_empty: true,
                ..
            } => {
                let (node, env, _) = self.lower_empty_scan_columns(&scan.columns)?;
                Ok((node, env))
            }
            ScanInput::NativeCall {
                function: NativeFunction::ReadParquet,
                path,
                known_empty: false,
            } => {
                let binding = ScanBinding::ParquetFiles {
                    locations: vec![path.clone()],
                };
                let (node, env, _) =
                    self.lower_single_table_scan(binding, scan, input_idx, align_empty_row)?;
                Ok((node, env))
            }
            ScanInput::Remote(target) => {
                validate_remote_guard(scan, input_idx, target)?;
                let (binding, table_name) = match target {
                    RemoteTarget::IcebergUri { uri, snapshot_id } => (
                        ScanBinding::IcebergTable {
                            location: uri.clone(),
                            snapshot_id: Some(*snapshot_id),
                        },
                        uri.clone(),
                    ),
                    RemoteTarget::Managed {
                        mount,
                        namespace,
                        table,
                    } => {
                        let name = qualified_remote_name(mount, namespace, table)?;
                        (
                            ScanBinding::CatalogTable {
                                name: name.clone(),
                                snapshot_id: None,
                            },
                            name,
                        )
                    }
                    RemoteTarget::Iceberg {
                        mount,
                        namespace,
                        table,
                        snapshot_id,
                    } => {
                        let name = qualified_remote_name(mount, namespace, table)?;
                        (
                            ScanBinding::CatalogTable {
                                name: name.clone(),
                                snapshot_id: Some(*snapshot_id),
                            },
                            name,
                        )
                    }
                };
                let (node, env, scan_id) =
                    self.lower_single_table_scan(binding, scan, input_idx, align_empty_row)?;
                self.remote_scans.push(RemoteScanRef {
                    scan_id,
                    table_name,
                    guard_index: guard_base + input_idx,
                });
                Ok((node, env))
            }
            #[cfg(test)]
            ScanInput::NamedRelation(parts) => {
                if parts.is_empty() || parts.iter().any(|p| p.is_empty() || p.contains('\0')) {
                    return Err(Status::invalid_argument(
                        "empty scan identifier or embedded NUL",
                    ));
                }
                let binding = ScanBinding::CatalogTable {
                    name: parts.join("."),
                    snapshot_id: None,
                };
                let (node, env, _) =
                    self.lower_single_table_scan(binding, scan, input_idx, align_empty_row)?;
                Ok((node, env))
            }
        }
    }

    fn lower_empty_scan_columns(
        &mut self,
        columns: &[crate::sources::ScanColumn],
    ) -> Result<(NodeId, Vec<SlotEntry>, bool), Status> {
        if columns.is_empty() {
            let node = self.push_node(PlanNode::Values {
                schema: vec![PlanField {
                    name: "_row".into(),
                    data_type: PlanType::Int32,
                    nullable: false,
                }],
                rows: Vec::new(),
            })?;
            return Ok((node, Vec::new(), false));
        }
        let mut schema = Vec::with_capacity(columns.len());
        let mut env = Vec::with_capacity(columns.len());
        for col in columns {
            let name = format!("_{}", col.id);
            schema.push(PlanField {
                name: name.clone(),
                data_type: lower_type(&col.ty)?,
                nullable: true,
            });
            env.push(SlotEntry {
                id: col.id,
                name,
                ty: col.ty.clone(),
            });
        }
        let node = self.push_node(PlanNode::Values {
            schema,
            rows: Vec::new(),
        })?;
        Ok((node, env, false))
    }

    fn lower_parquet_scan(
        &mut self,
        scan: &Scan,
    ) -> Result<(NodeId, Vec<SlotEntry>, bool), Status> {
        let non_empty: Vec<(usize, &str)> = scan
            .inputs
            .iter()
            .enumerate()
            .filter_map(|(idx, inp)| match inp {
                ScanInput::NativeCall {
                    function: NativeFunction::ReadParquet,
                    path,
                    known_empty: false,
                } => Some((idx, path.as_str())),
                _ => None,
            })
            .collect();

        if non_empty.is_empty() {
            return self.lower_empty_scan_columns(&scan.columns);
        }

        let first_idx = non_empty[0].0;
        let uniform_projection = scan.columns.iter().all(|col| {
            let Some(first_phys) = col.indices.get(first_idx).copied().flatten() else {
                return false;
            };
            let Some(first_name) = col.names.get(first_idx).and_then(|n| n.as_deref()) else {
                return false;
            };
            non_empty.iter().all(|&(i, _)| {
                col.indices.get(i).copied().flatten() == Some(first_phys)
                    && col.names.get(i).and_then(|n| n.as_deref()) == Some(first_name)
            })
        });

        if uniform_projection {
            let locations: Vec<String> = non_empty.iter().map(|(_, p)| (*p).to_owned()).collect();
            let scan_id = self.push_scan(ScanBinding::ParquetFiles { locations })?;
            if scan.columns.is_empty() {
                let node = self.push_node(PlanNode::TableScan {
                    scan_id,
                    projection: Some(vec![0]),
                    expected_schema: None,
                })?;
                return Ok((node, Vec::new(), false));
            }
            let mut projection = Vec::with_capacity(scan.columns.len());
            let mut expected = Vec::with_capacity(scan.columns.len());
            let mut env = Vec::with_capacity(scan.columns.len());
            for col in &scan.columns {
                let phys_idx = col.indices[first_idx].expect("verified uniform physical index");
                let phys_name = col.names[first_idx]
                    .clone()
                    .ok_or_else(|| Status::internal("missing physical Parquet column name"))?;
                projection.push(phys_idx);
                expected.push(ExpectedField {
                    name: phys_name,
                    data_type: lower_type(&col.ty)?,
                    nullable: true,
                });
                env.push(SlotEntry {
                    id: col.id,
                    name: format!("_{}", col.id),
                    ty: col.ty.clone(),
                });
            }
            let node = self.push_node(PlanNode::TableScan {
                scan_id,
                projection: Some(projection),
                expected_schema: Some(expected),
            })?;
            return Ok((node, env, false));
        }

        // Heterogeneous Parquet files (different column positions or missing columns under
        // user-specified schema): lower each file and combine with Union.
        let multi = non_empty.len() > 1;
        let mut branches = Vec::with_capacity(non_empty.len());
        let mut out_env = Vec::new();
        for (branch_pos, (file_idx, path)) in non_empty.into_iter().enumerate() {
            let binding = ScanBinding::ParquetFiles {
                locations: vec![path.to_owned()],
            };
            let (branch_node, branch_env, _) =
                self.lower_single_table_scan(binding, scan, file_idx, multi)?;
            if branch_pos == 0 {
                out_env = branch_env;
            }
            branches.push(branch_node);
        }
        let node = if branches.len() == 1 {
            branches[0]
        } else {
            self.push_node(PlanNode::Union { inputs: branches })?
        };
        Ok((node, out_env, false))
    }

    fn lower_single_table_scan(
        &mut self,
        binding: ScanBinding,
        scan: &Scan,
        input_idx: usize,
        align_empty_row: bool,
    ) -> Result<(NodeId, Vec<SlotEntry>, u32), Status> {
        let scan_id = self.push_scan(binding)?;
        if scan.columns.is_empty() {
            let mut node = self.push_node(PlanNode::TableScan {
                scan_id,
                projection: Some(vec![0]),
                expected_schema: None,
            })?;
            if align_empty_row {
                let one = self.push_lit(PlanLiteral::Int32(1))?;
                node = self.push_node(PlanNode::Project {
                    input: node,
                    items: vec![ProjectItem {
                        expr: one,
                        alias: "_row".into(),
                    }],
                })?;
            }
            return Ok((node, Vec::new(), scan_id));
        }

        let all_present = scan
            .columns
            .iter()
            .all(|c| c.indices.get(input_idx).copied().flatten().is_some());

        if all_present {
            let mut projection = Vec::with_capacity(scan.columns.len());
            let mut expected = Vec::with_capacity(scan.columns.len());
            let mut env = Vec::with_capacity(scan.columns.len());
            for col in &scan.columns {
                let phys_idx = col.indices[input_idx].expect("present column index");
                projection.push(phys_idx);
                if let Some(name) = col.names.get(input_idx).and_then(Option::as_ref) {
                    expected.push(ExpectedField {
                        name: name.clone(),
                        data_type: lower_type(&col.ty)?,
                        nullable: true,
                    });
                }
                env.push(SlotEntry {
                    id: col.id,
                    name: format!("_{}", col.id),
                    ty: col.ty.clone(),
                });
            }
            let expected_schema = (expected.len() == scan.columns.len()).then_some(expected);
            let node = self.push_node(PlanNode::TableScan {
                scan_id,
                projection: Some(projection),
                expected_schema,
            })?;
            return Ok((node, env, scan_id));
        }

        // Some columns are missing from this file -> project present columns, fill missing with NULL.
        let mut present_indices = Vec::new();
        let mut present_slot_map = Vec::with_capacity(scan.columns.len());
        for col in &scan.columns {
            if let Some(phys_idx) = col.indices.get(input_idx).copied().flatten() {
                let slot = present_indices.len();
                present_indices.push(phys_idx);
                present_slot_map.push(Some(slot));
            } else {
                present_slot_map.push(None);
            }
        }
        let scan_projection = if present_indices.is_empty() {
            Some(vec![0])
        } else {
            Some(present_indices)
        };
        let scan_node = self.push_node(PlanNode::TableScan {
            scan_id,
            projection: scan_projection,
            expected_schema: None,
        })?;
        let mut items = Vec::with_capacity(scan.columns.len());
        let mut env = Vec::with_capacity(scan.columns.len());
        for (col, mapped) in scan.columns.iter().zip(present_slot_map) {
            let expr = match mapped {
                Some(slot) => self.push_expr(ExprNode::Column { index: slot })?,
                None => self.push_lit(PlanLiteral::Null(lower_type(&col.ty)?))?,
            };
            let alias = format!("_{}", col.id);
            items.push(ProjectItem {
                expr,
                alias: alias.clone(),
            });
            env.push(SlotEntry {
                id: col.id,
                name: alias,
                ty: col.ty.clone(),
            });
        }
        let proj = self.push_node(PlanNode::Project {
            input: scan_node,
            items,
        })?;
        Ok((proj, env, scan_id))
    }

    fn lower_aggregate(
        &mut self,
        mut input: NodeId,
        keys: &[(Id, Expr)],
        calls: &[(Id, AggCall)],
        env: &[SlotEntry],
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {
        // Lower all group keys with floating-point canonicalization (`-0.0 -> 0.0`,
        // `-NaN -> NaN`) so grouping matches Spark.
        let mut lowered_keys = Vec::with_capacity(keys.len());
        for (id, expr) in keys {
            let key_expr = self.lower_canonical_float(expr, env)?;
            lowered_keys.push((*id, key_expr, expr.ty.clone()));
        }

        struct LoweredCall {
            id: Id,
            func: AggFunc,
            arg: Option<ExprId>,
            distinct: bool,
            filter: Option<ExprId>,
            ty: T,
            has_proof: bool,
            needs_output_cast: bool,
        }
        let mut lowered_calls = Vec::with_capacity(calls.len());
        for (id, call) in calls {
            let mut needs_output_cast = false;
            if call.distinct
                && matches!(
                    call.func,
                    AggFunc::Sum | AggFunc::Avg | AggFunc::TrySum | AggFunc::TryAvg
                )
            {
                if call.proof.is_none() || matches!(call.func, AggFunc::TrySum | AggFunc::TryAvg) {
                    return Err(crate::unsupported(
                        "aggregate-call",
                        "unproved DISTINCT aggregate",
                    ));
                }
                if call.func == AggFunc::Sum {
                    needs_output_cast = true;
                }
            }

            let arg = match &call.arg {
                Some(a) => {
                    // Canonicalize fractional DISTINCT aggregate args (leaving non-distinct
                    // MIN/MAX raw so original signed zeros / NaNs survive).
                    let mut expr_id = if call.distinct {
                        self.lower_canonical_float(a, env)?
                    } else {
                        self.lower_expr(a, env)?
                    };
                    // Match Spark widening for builtin DISTINCT SUM(Float) and AVG(non-Decimal),
                    // and Spark VOID -> DOUBLE widening for `try_sum(NULL)` / `try_avg(NULL)`.
                    if (call.distinct
                        && ((call.func == AggFunc::Avg && !matches!(a.ty, T::Decimal(..)))
                            || (call.func == AggFunc::Sum && a.ty == T::Float)))
                        || (!call.distinct
                            && matches!(call.func, AggFunc::TrySum | AggFunc::TryAvg)
                            && a.ty == T::Null)
                    {
                        expr_id = self.push_expr(ExprNode::Cast {
                            expr: expr_id,
                            data_type: PlanType::Float64,
                            try_cast: false,
                        })?;
                    }
                    Some(expr_id)
                }
                None => None,
            };
            let filter = call
                .filter
                .as_ref()
                .map(|f| self.lower_expr(f, env))
                .transpose()?;
            lowered_calls.push(LoweredCall {
                id: *id,
                func: call.func,
                arg,
                distinct: call.distinct,
                filter,
                ty: call.ty.clone(),
                has_proof: call.proof.is_some(),
                needs_output_cast,
            });
        }

        // Insert a child Project right below Aggregate whenever any group key, aggregate
        // argument, or FILTER predicate is not already a plain Column reference (for example
        // when it contains canonicalization, casts, ExternalScalar, or constant literals),
        // keeping Aggregate strictly column-indexed for HashAggExec and plan_codec validation.
        let needs_pre_project = lowered_keys
            .iter()
            .any(|(_, e, _)| !matches!(self.exprs[e.0 as usize], ExprNode::Column { .. }))
            || lowered_calls.iter().any(|c| {
                c.arg
                    .is_some_and(|e| !matches!(self.exprs[e.0 as usize], ExprNode::Column { .. }))
                    || c.filter.is_some_and(|e| {
                        !matches!(self.exprs[e.0 as usize], ExprNode::Column { .. })
                    })
            });

        if needs_pre_project {
            let mut proj_items = Vec::new();
            for (idx, (_, expr_id, _)) in lowered_keys.iter_mut().enumerate() {
                let col_idx = proj_items.len();
                proj_items.push(ProjectItem {
                    expr: *expr_id,
                    alias: format!("_agg_k{idx}"),
                });
                *expr_id = self.push_expr(ExprNode::Column { index: col_idx })?;
            }
            for (idx, call) in lowered_calls.iter_mut().enumerate() {
                if let Some(arg_id) = &mut call.arg {
                    let col_idx = proj_items.len();
                    proj_items.push(ProjectItem {
                        expr: *arg_id,
                        alias: format!("_agg_a{idx}"),
                    });
                    *arg_id = self.push_expr(ExprNode::Column { index: col_idx })?;
                }
                if let Some(flt_id) = &mut call.filter {
                    let col_idx = proj_items.len();
                    proj_items.push(ProjectItem {
                        expr: *flt_id,
                        alias: format!("_agg_f{idx}"),
                    });
                    *flt_id = self.push_expr(ExprNode::Column { index: col_idx })?;
                }
            }
            if !proj_items.is_empty() {
                input = self.push_node(PlanNode::Project {
                    input,
                    items: proj_items,
                })?;
            }
        }

        let mut group_exprs = Vec::with_capacity(lowered_keys.len());
        let mut aggr_exprs = Vec::with_capacity(lowered_calls.len());
        let mut out_env = Vec::with_capacity(lowered_keys.len() + lowered_calls.len());
        let mut post_casts: Vec<Option<T>> = Vec::with_capacity(lowered_keys.len() + lowered_calls.len());

        for (id, expr_id, ty) in lowered_keys {
            let alias = format!("_{id}");
            group_exprs.push(PlanGroupExpr {
                expr: expr_id,
                alias: alias.clone(),
            });
            out_env.push(SlotEntry {
                id,
                name: alias,
                ty,
            });
            post_casts.push(None);
        }

        for call in lowered_calls {
            let alias = format!("_{}", call.id);
            let plan_agg = match call.func {
                AggFunc::CountStar => PlanAggExpr::Builtin {
                    func: "COUNT".into(),
                    args: Vec::new(),
                    distinct: false,
                    filter: call.filter,
                    ignore_nulls: false,
                    alias: alias.clone(),
                },
                AggFunc::Count => PlanAggExpr::Builtin {
                    func: "COUNT".into(),
                    args: vec![call.arg.ok_or_else(|| {
                        Status::internal("COUNT aggregate missing argument")
                    })?],
                    distinct: call.distinct,
                    filter: call.filter,
                    ignore_nulls: false,
                    alias: alias.clone(),
                },
                AggFunc::Min => PlanAggExpr::Builtin {
                    func: "MIN".into(),
                    args: vec![call.arg.ok_or_else(|| {
                        Status::internal("MIN aggregate missing argument")
                    })?],
                    distinct: false,
                    filter: call.filter,
                    ignore_nulls: false,
                    alias: alias.clone(),
                },
                AggFunc::Max => PlanAggExpr::Builtin {
                    func: "MAX".into(),
                    args: vec![call.arg.ok_or_else(|| {
                        Status::internal("MAX aggregate missing argument")
                    })?],
                    distinct: false,
                    filter: call.filter,
                    ignore_nulls: false,
                    alias: alias.clone(),
                },
                AggFunc::Sum | AggFunc::Avg if call.distinct => {
                    if !call.has_proof {
                        return Err(crate::unsupported(
                            "aggregate-call",
                            "unproved DISTINCT aggregate",
                        ));
                    }
                    let arg_id = call.arg.ok_or_else(|| {
                        Status::internal("SUM/AVG aggregate missing argument")
                    })?;
                    let func = if call.func == AggFunc::Sum {
                        "SUM"
                    } else {
                        "AVG"
                    };
                    PlanAggExpr::Builtin {
                        func: func.into(),
                        args: vec![arg_id],
                        distinct: true,
                        filter: call.filter,
                        ignore_nulls: false,
                        alias: alias.clone(),
                    }
                }
                AggFunc::Sum | AggFunc::TrySum | AggFunc::Avg | AggFunc::TryAvg => {
                    if call.distinct {
                        return Err(crate::unsupported(
                            "aggregate-call",
                            "DISTINCT on TRY aggregate",
                        ));
                    }
                    let arg_id = call.arg.ok_or_else(|| {
                        Status::internal("SUM/AVG aggregate missing argument")
                    })?;
                    let (name, mode) = match call.func {
                        AggFunc::Sum => (
                            "sum",
                            if self.ansi {
                                SparkAggMode::Ansi
                            } else {
                                SparkAggMode::Legacy
                            },
                        ),
                        AggFunc::TrySum => ("sum", SparkAggMode::Try),
                        AggFunc::Avg => (
                            "avg",
                            if self.ansi {
                                SparkAggMode::Ansi
                            } else {
                                SparkAggMode::Legacy
                            },
                        ),
                        AggFunc::TryAvg => ("avg", SparkAggMode::Try),
                        _ => unreachable!(),
                    };
                    let (out_precision, out_scale) = match call.ty {
                        T::Decimal(p, s) => (Some(p), Some(s)),
                        _ => (None, None),
                    };
                    let payload = SparkAggPayload {
                        mode,
                        out_precision,
                        out_scale,
                    }
                    .encode()
                    .map_err(Status::internal)?;
                    PlanAggExpr::External {
                        namespace: SPARK_NAMESPACE.into(),
                        name: name.into(),
                        version: KERNEL_VERSION,
                        payload,
                        args: vec![arg_id],
                        distinct: false,
                        filter: call.filter,
                        alias: alias.clone(),
                    }
                }
            };
            aggr_exprs.push(plan_agg);
            post_casts.push(call.needs_output_cast.then(|| call.ty.clone()));
            out_env.push(SlotEntry {
                id: call.id,
                name: alias,
                ty: call.ty,
            });
        }

        let mut agg_node = self.push_node(PlanNode::Aggregate {
            input,
            group_exprs,
            aggr_exprs,
            grouping_sets: Vec::new(),
            default_groups: Vec::new(),
        })?;

        // Cast builtin `SUM(DISTINCT ...)` outputs to their exact Spark target type
        // (for example `Decimal(38, s)` -> `Decimal(min(p+10, 38), s)`).
        if post_casts.iter().any(Option::is_some) {
            let mut items = Vec::with_capacity(out_env.len());
            for (idx, (slot, cast_ty)) in out_env.iter().zip(post_casts).enumerate() {
                let mut expr = self.push_expr(ExprNode::Column { index: idx })?;
                if let Some(ty) = cast_ty {
                    expr = self.push_expr(ExprNode::Cast {
                        expr,
                        data_type: lower_type(&ty)?,
                        try_cast: false,
                    })?;
                }
                items.push(ProjectItem {
                    expr,
                    alias: slot.name.clone(),
                });
            }
            agg_node = self.push_node(PlanNode::Project {
                input: agg_node,
                items,
            })?;
        }

        Ok((agg_node, out_env))
    }

    fn lower_call_decimal_operand(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        idx: usize,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let expr = &args[idx];
        if matches!(expr.ty, T::Decimal(..)) {
            return self.lower_call_arg(bound, args, idx, env);
        }
        if let Some((p, s)) = crate::types::integral_decimal(&expr.ty) {
            if let Kind::Lit(lit) = &expr.kind {
                let val: Option<i128> = match lit {
                    L::Byte(v) => Some(i128::from(*v)),
                    L::Short(v) => Some(i128::from(*v)),
                    L::Int(v) => Some(i128::from(*v)),
                    L::Long(v) => Some(i128::from(*v)),
                    L::Null(_) => {
                        return self.push_lit(PlanLiteral::Null(PlanType::Decimal {
                            precision: p,
                            scale: s,
                        }));
                    }
                    _ => None,
                };
                if let Some(v) = val {
                    return self.push_lit(PlanLiteral::Decimal128 {
                        value: v.to_string(),
                        precision: p,
                        scale: s,
                    });
                }
            }
            let child = self.lower_call_arg(bound, args, idx, env)?;
            return self.push_expr(ExprNode::Cast {
                expr: child,
                data_type: PlanType::Decimal {
                    precision: p,
                    scale: s,
                },
                try_cast: false,
            });
        }
        self.lower_call_arg(bound, args, idx, env)
    }

    fn lower_values_leaf(
        &mut self,
        columns: &[Id],
        ord: Id,
        rows: &[Vec<Expr>],
    ) -> Result<(NodeId, Vec<SlotEntry>, bool), Status> {
        let all_literals = rows
            .iter()
            .all(|r| r.iter().all(|e| matches!(e.kind, Kind::Lit(_))));

        let col_types: Vec<T> = if let Some(first) = rows.first() {
            first.iter().map(|e| e.ty.clone()).collect()
        } else {
            vec![T::Int; columns.len()]
        };

        if all_literals {
            let mut schema = Vec::with_capacity(columns.len() + 2);
            let mut env = Vec::with_capacity(columns.len() + 2);
            for (c_idx, id) in columns.iter().enumerate() {
                let ty = &col_types[c_idx];
                let nullable = rows.iter().any(|r| {
                    r[c_idx].nullable || matches!(r[c_idx].kind, Kind::Lit(L::Null(_)))
                });
                let name = format!("_{id}");
                schema.push(PlanField {
                    name: name.clone(),
                    data_type: lower_type(ty)?,
                    nullable,
                });
                env.push(SlotEntry {
                    id: *id,
                    name,
                    ty: ty.clone(),
                });
            }
            let ord_name = format!("_{ord}");
            schema.push(PlanField {
                name: ord_name.clone(),
                data_type: PlanType::Int64,
                nullable: false,
            });
            env.push(SlotEntry {
                id: ord,
                name: ord_name,
                ty: T::Long,
            });
            let ord0_name = format!("_{}", Ordinal.id());
            schema.push(PlanField {
                name: ord0_name.clone(),
                data_type: PlanType::Int64,
                nullable: false,
            });
            env.push(SlotEntry {
                id: Ordinal.id(),
                name: ord0_name,
                ty: T::Long,
            });

            let mut wire_rows = Vec::with_capacity(rows.len());
            for (row_idx, row) in rows.iter().enumerate() {
                let mut cells = Vec::with_capacity(row.len() + 2);
                for (c_idx, cell) in row.iter().enumerate() {
                    let Kind::Lit(lit) = &cell.kind else {
                        unreachable!()
                    };
                    let plan_lit = lower_literal(lit, &col_types[c_idx])?;
                    self.charge_literal(&plan_lit)?;
                    cells.push(plan_lit);
                }
                cells.push(PlanLiteral::Int64(row_idx as i64));
                cells.push(PlanLiteral::Int64(row_idx as i64));
                wire_rows.push(cells);
            }
            let node = self.push_node(PlanNode::Values {
                schema,
                rows: wire_rows,
            })?;
            return Ok((node, env, true));
        }

        // General path: evaluate each row via a 1-row Values + Project, unioned together.
        let mut branch_nodes = Vec::with_capacity(rows.len());
        let mut env = Vec::new();
        for (row_idx, row) in rows.iter().enumerate() {
            let dummy = self.push_node(PlanNode::Values {
                schema: vec![PlanField {
                    name: "_seed".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(row_idx as i64)]],
            })?;
            let empty_env = Vec::new();
            let mut items = Vec::with_capacity(columns.len() + 2);
            if row_idx == 0 {
                env.clear();
            }
            for (c_idx, (id, cell)) in columns.iter().zip(row).enumerate() {
                let expr_id = self.lower_expr(cell, &empty_env)?;
                let alias = format!("_{id}");
                items.push(ProjectItem {
                    expr: expr_id,
                    alias: alias.clone(),
                });
                if row_idx == 0 {
                    env.push(SlotEntry {
                        id: *id,
                        name: alias,
                        ty: col_types[c_idx].clone(),
                    });
                }
            }
            let ord_expr = self.push_lit(PlanLiteral::Int64(row_idx as i64))?;
            let ord_alias = format!("_{ord}");
            items.push(ProjectItem {
                expr: ord_expr,
                alias: ord_alias.clone(),
            });
            let ord0_expr = self.push_lit(PlanLiteral::Int64(row_idx as i64))?;
            let ord0_name = format!("_{}", Ordinal.id());
            items.push(ProjectItem {
                expr: ord0_expr,
                alias: ord0_name.clone(),
            });
            if row_idx == 0 {
                env.push(SlotEntry {
                    id: ord,
                    name: ord_alias,
                    ty: T::Long,
                });
                env.push(SlotEntry {
                    id: Ordinal.id(),
                    name: ord0_name,
                    ty: T::Long,
                });
            }
            branch_nodes.push(self.push_node(PlanNode::Project {
                input: dummy,
                items,
            })?);
        }
        let node = if branch_nodes.len() == 1 {
            branch_nodes[0]
        } else {
            self.push_node(PlanNode::Union {
                inputs: branch_nodes,
            })?
        };
        Ok((node, env, true))
    }

    fn lower_test_cond(
        &mut self,
        atom: ExprId,
        atom_ty: &T,
        test: Test,
    ) -> Result<ExprId, Status> {
        match test {
            Test::NotNull => self.push_expr(ExprNode::IsNotNull { expr: atom }),
            Test::Null => self.push_expr(ExprNode::IsNull { expr: atom }),
            Test::NonZero => {
                let zero = zero_literal(atom_ty)?;
                let zero_id = self.push_lit(zero)?;
                self.push_expr(ExprNode::Binary {
                    left: atom,
                    op: PlanBinaryOp::NotEq,
                    right: zero_id,
                })
            }
            Test::True => {
                let t_lit = self.push_lit(PlanLiteral::Boolean(true))?;
                self.push_expr(ExprNode::Binary {
                    left: atom,
                    op: PlanBinaryOp::IsNotDistinctFrom,
                    right: t_lit,
                })
            }
            Test::NotTrue => {
                let t_lit = self.push_lit(PlanLiteral::Boolean(true))?;
                self.push_expr(ExprNode::Binary {
                    left: atom,
                    op: PlanBinaryOp::IsDistinctFrom,
                    right: t_lit,
                })
            }
            Test::NotFalse => {
                let f_lit = self.push_lit(PlanLiteral::Boolean(false))?;
                self.push_expr(ExprNode::Binary {
                    left: atom,
                    op: PlanBinaryOp::IsDistinctFrom,
                    right: f_lit,
                })
            }
        }
    }

    /// Returns `true` when `bound` is strictly NULL iff any operand is NULL (never produces
    /// NULL on non-NULL inputs — e.g. ANSI arithmetic/comparison).
    fn is_strict_non_null_on_non_null(&self, bound: &crate::scalar::Bound) -> bool {
        if bound.params.mode(&bound.ctx) != Mode::Ansi {
            return false;
        }
        matches!(
            bound.def.id,
            Func::Add
                | Func::Sub
                | Func::Mul
                | Func::Div
                | Func::Quotient
                | Func::Rem
                | Func::Pmod
                | Func::Negative
                | Func::Positive
                | Func::Abs
                | Func::Round
                | Func::Cast
                | Func::Eq
                | Func::Ne
                | Func::Lt
                | Func::Le
                | Func::Gt
                | Func::Ge
        ) && !matches!(bound.body, Tpl::Lit(L::Null(_)))
    }

    /// Collects the minimal set of unique nullable leaf/non-strict controlling expressions
    /// whose joint non-nullness is equivalent to `expr IS NOT NULL`, avoiding exponential
    /// duplication on nested left-deep ANSI arithmetic chains in join residuals.
    fn collect_not_null_atoms<'a>(
        &self,
        expr: &'a Expr,
        seen_refs: &mut std::collections::HashSet<u32>,
        out: &mut Vec<&'a Expr>,
    ) -> Result<(), Status> {
        if !expr.nullable {
            return Ok(());
        }
        match &expr.kind {
            Kind::Ref(id) => {
                if seen_refs.insert(*id) {
                    out.push(expr);
                }
                Ok(())
            }
            Kind::Lit(_) => {
                out.push(expr);
                Ok(())
            }
            Kind::Call(bound, args) if self.is_strict_non_null_on_non_null(bound) => {
                // Follow `bound.contract.args` evaluation order (e.g., `DivisorFirst` checks
                // divisor arg 1 before dividend arg 0) so short-circuit guards never evaluate
                // an inner fallible dividend ahead of a NULL divisor.
                let mut visited = vec![false; args.len()];
                for slot in &bound.contract.args {
                    if let Some(arg) = args.get(slot.arg) {
                        visited[slot.arg] = true;
                        self.collect_not_null_atoms(arg, seen_refs, out)?;
                    }
                }
                for (i, arg) in args.iter().enumerate() {
                    if !visited[i] {
                        self.collect_not_null_atoms(arg, seen_refs, out)?;
                    }
                }
                Ok(())
            }
            _ => {
                if expr.any(|b| b.occurrence_id.is_some()) {
                    return Err(crate::reject::unsupported(
                        "join",
                        "volatile nullable controlling operand in join residual",
                    ));
                }
                out.push(expr);
                Ok(())
            }
        }
    }

    /// Lowers a `Test` guard condition for a controlling operand in a join residual without
    /// duplicating nested strict ANSI arithmetic subtrees exponentially.
    fn lower_residual_guard(
        &mut self,
        ctrl: &Expr,
        test: Test,
        env: &[SlotEntry],
    ) -> Result<Option<ExprId>, Status> {
        if matches!(test, Test::NotNull) {
            if !ctrl.nullable {
                return Ok(None);
            }
            let mut seen_refs = std::collections::HashSet::new();
            let mut atoms = Vec::new();
            self.collect_not_null_atoms(ctrl, &mut seen_refs, &mut atoms)?;
            if atoms.is_empty() {
                return Ok(None);
            }
            let mut conj: Option<ExprId> = None;
            for atom in atoms {
                let lowered = self.lower_expr(atom, env)?;
                let cond = self.push_expr(ExprNode::IsNotNull { expr: lowered })?;
                conj = Some(match conj {
                    None => cond,
                    Some(prev) => self.push_expr(ExprNode::Binary {
                        left: prev,
                        op: PlanBinaryOp::And,
                        right: cond,
                    })?,
                });
            }
            return Ok(conj);
        }
        if ctrl.any(|b| b.occurrence_id.is_some()) {
            return Err(crate::reject::unsupported(
                "join",
                "volatile controlling operand in join residual",
            ));
        }
        let ctrl_expr = self.lower_expr(ctrl, env)?;
        Ok(Some(self.lower_test_cond(ctrl_expr, &ctrl.ty, test)?))
    }

    /// Lowers argument `idx` of a call, enforcing `bound.contract` short-circuit / strict-NULL
    /// guards via nested `ExprNode::Case` when lowering unplaced expressions (such as join
    /// residuals) where `place.rs` did not hoist `Kind::Guard` slots.
    fn lower_call_arg(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        idx: usize,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let raw = self.lower_expr(&args[idx], env)?;
        if !self.enforce_contract || matches!(bound.def.id, Func::If | Func::CaseWhen) {
            return Ok(raw);
        }
        let Some(slot) = bound.contract.args.iter().find(|s| s.arg == idx) else {
            return Ok(raw);
        };
        if slot.when.is_empty() || !args[idx].any(|b| b.fallible || b.body.has_raise()) {
            return Ok(raw);
        }
        let mut guarded = raw;
        for &(ctrl_idx, test) in slot.when.iter().rev() {
            let Some(when_expr) = self.lower_residual_guard(&args[ctrl_idx], test, env)? else {
                continue;
            };
            let else_expr = self.push_lit(PlanLiteral::Null(lower_type(&args[idx].ty)?))?;
            guarded = self.push_expr(ExprNode::Case {
                operand: None,
                when_then: vec![(when_expr, guarded)],
                else_expr: Some(else_expr),
            })?;
        }
        Ok(guarded)
    }

    fn lower_expr(&mut self, expr: &Expr, env: &[SlotEntry]) -> Result<ExprId, Status> {
        match &expr.kind {
            Kind::With(..) => Err(Status::internal("unplaced Kind::With survived placement")),
            Kind::Ref(id) => self.push_col(env, *id),
            Kind::Lit(lit) => {
                let value = lower_literal(lit, &expr.ty)?;
                self.push_lit(value)
            }
            Kind::Guard(cond_id, test, body) => {
                let cond_ty = self.col_type(env, *cond_id)?.clone();
                let atom = self.push_col(env, *cond_id)?;
                let when_expr = self.lower_test_cond(atom, &cond_ty, *test)?;
                let then_expr = self.lower_expr(body, env)?;
                let else_expr = self.push_lit(PlanLiteral::Null(lower_type(&expr.ty)?))?;
                self.push_expr(ExprNode::Case {
                    operand: None,
                    when_then: vec![(when_expr, then_expr)],
                    else_expr: Some(else_expr),
                })
            }
            Kind::Call(bound, args) => self.lower_call(bound, args, &expr.ty, env),
        }
    }

    fn lower_call(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        ret_ty: &T,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let mode = bound.params.mode(&bound.ctx);
        match bound.def.id {
            Func::RaiseError => self.lower_raise_error_call(&args[0], ret_ty, env),
            Func::Cast => {
                // Unwrap implicit cast over raise_error directly into spark.raise_error with the
                // target return type so CASE branches type-check without a redundant Cast node.
                if let [inner] = args
                    && let Kind::Call(inner_bound, inner_args) = &inner.kind
                    && inner_bound.def.id == Func::RaiseError
                {
                    return self.lower_raise_error_call(&inner_args[0], ret_ty, env);
                }
                // Only bypass `lower_tpl` for bare identity `Tpl::Arg(0)` or direct
                // `Tpl::Cast(Tpl::Arg(0), ..)`. Non-trivial Spark cast templates (e.g.,
                // Integral->Timestamp, Timestamp->Date/Long, Numeric->Boolean, Legacy/Try
                // String->Num/Bool, Try Float/Decimal->Int) MUST lower through `lower_tpl_as`.
                match &bound.body {
                    Tpl::Arg(0) => self.lower_expr(&args[0], env),
                    Tpl::Cast(inner, target, try_cast) if matches!(inner.as_ref(), Tpl::Arg(0)) => {
                        let child = self.lower_expr(&args[0], env)?;
                        let target_dt = lower_type(target)?;
                        let casted = self.push_expr(ExprNode::Cast {
                            expr: child,
                            data_type: target_dt.clone(),
                            try_cast: *try_cast,
                        })?;
                        if target != ret_ty && *ret_ty != T::Null {
                            let ret_dt = lower_type(ret_ty)?;
                            if ret_dt != target_dt {
                                return self.push_expr(ExprNode::Cast {
                                    expr: casted,
                                    data_type: ret_dt,
                                    try_cast: false,
                                });
                            }
                        }
                        Ok(casted)
                    }
                    _ => self.lower_tpl_as(bound, &bound.body, args, ret_ty, env),
                }
            }
            Func::Add | Func::Sub | Func::Mul | Func::Div | Func::Quotient | Func::Rem => {
                if let Some(kernel_name) = spark_arith_kernel(bound.def.id, mode, ret_ty, args) {
                    let (lhs, rhs) = if matches!(ret_ty, T::Decimal(..)) {
                        (
                            self.lower_call_decimal_operand(bound, args, 0, env)?,
                            self.lower_call_decimal_operand(bound, args, 1, env)?,
                        )
                    } else {
                        (
                            self.lower_call_arg(bound, args, 0, env)?,
                            self.lower_call_arg(bound, args, 1, env)?,
                        )
                    };
                    return self.push_expr(ExprNode::ExternalScalar {
                        namespace: SPARK_NAMESPACE.into(),
                        name: kernel_name.into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                        args: vec![lhs, rhs],
                    });
                }
                if matches!(ret_ty, T::Float | T::Double)
                    && matches!(bound.def.id, Func::Add | Func::Sub | Func::Mul)
                {
                    let lhs = self.lower_call_arg(bound, args, 0, env)?;
                    let rhs = self.lower_call_arg(bound, args, 1, env)?;
                    let op = match bound.def.id {
                        Func::Add => PlanBinaryOp::Add,
                        Func::Sub => PlanBinaryOp::Sub,
                        Func::Mul => PlanBinaryOp::Mul,
                        _ => unreachable!(),
                    };
                    return self.push_expr(ExprNode::Binary {
                        left: lhs,
                        op,
                        right: rhs,
                    });
                }
                self.lower_tpl_as(bound, &bound.body, args, ret_ty, env)
            }
            Func::Positive => self.lower_expr(&args[0], env),
            Func::Negative => {
                if mode == Mode::Ansi && matches!(ret_ty, T::Byte | T::Short | T::Int | T::Long) {
                    let child = self.lower_expr(&args[0], env)?;
                    return self.push_expr(ExprNode::ExternalScalar {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "neg".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                        args: vec![child],
                    });
                }
                if matches!(ret_ty, T::Float | T::Double | T::Decimal(..)) {
                    let child = self.lower_expr(&args[0], env)?;
                    return self.push_expr(ExprNode::Unary {
                        op: PlanUnaryOp::Neg,
                        expr: child,
                    });
                }
                self.lower_tpl_as(bound, &bound.body, args, ret_ty, env)
            }
            Func::Eq
            | Func::Ne
            | Func::Lt
            | Func::Le
            | Func::Gt
            | Func::Ge
            | Func::NullSafe => {
                let lhs = self.lower_call_arg(bound, args, 0, env)?;
                let rhs = self.lower_call_arg(bound, args, 1, env)?;
                let op = match bound.def.id {
                    Func::Eq => PlanBinaryOp::Eq,
                    Func::Ne => PlanBinaryOp::NotEq,
                    Func::Lt => PlanBinaryOp::Lt,
                    Func::Le => PlanBinaryOp::LtEq,
                    Func::Gt => PlanBinaryOp::Gt,
                    Func::Ge => PlanBinaryOp::GtEq,
                    Func::NullSafe => PlanBinaryOp::IsNotDistinctFrom,
                    _ => unreachable!(),
                };
                self.push_expr(ExprNode::Binary {
                    left: lhs,
                    op,
                    right: rhs,
                })
            }
            Func::And | Func::Or => {
                let lhs = self.lower_call_arg(bound, args, 0, env)?;
                let rhs = self.lower_call_arg(bound, args, 1, env)?;
                let op = if bound.def.id == Func::And {
                    PlanBinaryOp::And
                } else {
                    PlanBinaryOp::Or
                };
                self.push_expr(ExprNode::Binary {
                    left: lhs,
                    op,
                    right: rhs,
                })
            }
            Func::Not => {
                let child = self.lower_expr(&args[0], env)?;
                self.push_expr(ExprNode::Unary {
                    op: PlanUnaryOp::Not,
                    expr: child,
                })
            }
            Func::IsNull => {
                let child = self.lower_expr(&args[0], env)?;
                self.push_expr(ExprNode::IsNull { expr: child })
            }
            Func::IsNotNull => {
                let child = self.lower_expr(&args[0], env)?;
                self.push_expr(ExprNode::IsNotNull { expr: child })
            }
            Func::If | Func::CaseWhen => {
                let last = args.len() - 1;
                let mut when_then = Vec::with_capacity(last / 2);
                for pair in args[..last].chunks_exact(2) {
                    let w = self.lower_expr(&pair[0], env)?;
                    let t = self.lower_expr(&pair[1], env)?;
                    when_then.push((w, t));
                }
                let else_expr = self.lower_expr(&args[last], env)?;
                self.push_expr(ExprNode::Case {
                    operand: None,
                    when_then,
                    else_expr: Some(else_expr),
                })
            }
            Func::Coalesce => {
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ScalarFunction {
                    name: "coalesce".into(),
                    args: lowered,
                })
            }
            _ => self.lower_tpl_as(bound, &bound.body, args, ret_ty, env),
        }
    }

    fn emit_raise_udf(
        &mut self,
        mut payload: RaiseErrorPayload,
        call_args: Vec<ExprId>,
        ret_ty: &T,
    ) -> Result<ExprId, Status> {
        let target_ty = lower_type(ret_ty)?;
        let wrap_variant = target_ty == PlanType::Variant;
        payload.return_type = Some(if wrap_variant {
            PlanType::Int32
        } else {
            target_ty
        });
        let encoded = payload.encode().map_err(Status::internal)?;
        let call = self.push_expr(ExprNode::ExternalScalar {
            namespace: SPARK_NAMESPACE.into(),
            name: "raise_error".into(),
            version: KERNEL_VERSION,
            payload: encoded,
            args: call_args,
        })?;
        if wrap_variant {
            self.push_expr(ExprNode::Cast {
                expr: call,
                data_type: PlanType::Variant,
                try_cast: false,
            })
        } else {
            Ok(call)
        }
    }

    fn lower_raise_error_call(
        &mut self,
        msg_arg: &Expr,
        ret_ty: &T,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let (payload, call_args) = match &msg_arg.kind {
            Kind::Lit(L::String(s)) => {
                let formatted = format_raise_param("errorMessage", s, false);
                (
                    RaiseErrorPayload {
                        error_class: "USER_RAISED_EXCEPTION".into(),
                        sqlstate: Some("P0001".into()),
                        exception_kind: Some(
                            crate::errors::SparkExceptionKind::Runtime.wire_name().into(),
                        ),
                        message: formatted.clone(),
                        parameters: vec![("errorMessage".into(), formatted)],
                        dynamic_param_names: Vec::new(),
                        return_type: None,
                    },
                    Vec::new(),
                )
            }
            Kind::Lit(L::Null(_)) => (
                RaiseErrorPayload {
                    error_class: "USER_RAISED_EXCEPTION".into(),
                    sqlstate: Some("P0001".into()),
                    exception_kind: Some(
                        crate::errors::SparkExceptionKind::Runtime.wire_name().into(),
                    ),
                    message: "NULL".into(),
                    parameters: vec![("errorMessage".into(), "NULL".into())],
                    dynamic_param_names: Vec::new(),
                    return_type: None,
                },
                Vec::new(),
            ),
            _ => {
                let arg_id = self.lower_expr(msg_arg, env)?;
                (
                    RaiseErrorPayload {
                        error_class: "USER_RAISED_EXCEPTION".into(),
                        sqlstate: Some("P0001".into()),
                        exception_kind: Some(
                            crate::errors::SparkExceptionKind::Runtime.wire_name().into(),
                        ),
                        message: "<errorMessage>".into(),
                        parameters: Vec::new(),
                        dynamic_param_names: vec!["errorMessage".into()],
                        return_type: None,
                    },
                    vec![arg_id],
                )
            }
        };
        self.emit_raise_udf(payload, call_args, ret_ty)
    }

    /// Lowers a scalar template and applies the final Spark result type cast whenever
    /// `ret_ty != T::Null`, matching Spark template semantics (e.g., `size` -> `Int32`,
    /// legacy `wrap` -> `Int8`/`16`/`32`/`64`, `round`, `pmod`, `Timestamp->Long`, `Decimal DIV`).
    fn lower_tpl_as(
        &mut self,
        bound: &crate::scalar::Bound,
        tpl: &Tpl,
        args: &[Expr],
        ret_ty: &T,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let expr = self.lower_tpl(bound, tpl, args, ret_ty, env)?;
        if *ret_ty == T::Null {
            return Ok(expr);
        }
        let data_type = lower_type(ret_ty)?;
        if let ExprNode::Cast {
            data_type: existing,
            try_cast: false,
            ..
        } = &self.exprs[expr.0 as usize]
            && *existing == data_type
        {
            return Ok(expr);
        }
        self.push_expr(ExprNode::Cast {
            expr,
            data_type,
            try_cast: false,
        })
    }

    fn lower_tpl(
        &mut self,
        bound: &crate::scalar::Bound,
        tpl: &Tpl,
        args: &[Expr],
        ret_ty: &T,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        match tpl {
            Tpl::Arg(i) => self.lower_call_arg(bound, args, *i, env),
            Tpl::Lit(l) => {
                let value = lower_literal(l, &literal_spark_type(l))?;
                self.push_lit(value)
            }
            Tpl::Op("||", a, b) => {
                let left = self.lower_tpl(bound, a, args, ret_ty, env)?;
                let right = self.lower_tpl(bound, b, args, ret_ty, env)?;
                self.push_expr(ExprNode::ScalarFunction {
                    name: "||".into(),
                    args: vec![left, right],
                })
            }
            Tpl::Op(op_str, a, b) => {
                let left = self.lower_tpl(bound, a, args, ret_ty, env)?;
                let right = self.lower_tpl(bound, b, args, ret_ty, env)?;
                let op = match *op_str {
                    "+" => PlanBinaryOp::Add,
                    "-" => PlanBinaryOp::Sub,
                    "*" => PlanBinaryOp::Mul,
                    "/" => PlanBinaryOp::Div,
                    "DIV" => PlanBinaryOp::IntDiv,
                    "%" => PlanBinaryOp::Mod,
                    "=" => PlanBinaryOp::Eq,
                    "!=" | "<>" => PlanBinaryOp::NotEq,
                    "<" => PlanBinaryOp::Lt,
                    "<=" => PlanBinaryOp::LtEq,
                    ">" => PlanBinaryOp::Gt,
                    ">=" => PlanBinaryOp::GtEq,
                    "IS NOT DISTINCT FROM" => PlanBinaryOp::IsNotDistinctFrom,
                    "IS DISTINCT FROM" => PlanBinaryOp::IsDistinctFrom,
                    "and" | "AND" => PlanBinaryOp::And,
                    "or" | "OR" => PlanBinaryOp::Or,
                    other => {
                        return Err(Status::internal(format!(
                            "template binary operator {other}"
                        )));
                    }
                };
                self.push_expr(ExprNode::Binary { left, op, right })
            }
            Tpl::Neg(inner) => {
                let expr = self.lower_tpl(bound, inner, args, ret_ty, env)?;
                self.push_expr(ExprNode::Unary {
                    op: PlanUnaryOp::Neg,
                    expr,
                })
            }
            Tpl::Post(inner, test) => {
                let expr = self.lower_tpl(bound, inner, args, ret_ty, env)?;
                match *test {
                    "IS NULL" => self.push_expr(ExprNode::IsNull { expr }),
                    "IS NOT NULL" => self.push_expr(ExprNode::IsNotNull { expr }),
                    other => Err(Status::internal(format!("template postfix test {other}"))),
                }
            }
            Tpl::Cast(inner, target, try_cast) => {
                let expr = self.lower_tpl(bound, inner, args, target, env)?;
                let data_type = lower_type(target)?;
                self.push_expr(ExprNode::Cast {
                    expr,
                    data_type,
                    try_cast: *try_cast,
                })
            }
            Tpl::Case(cond, then_tpl, else_tpl) => {
                let w = self.lower_tpl(bound, cond, args, &T::Boolean, env)?;
                let t = self.lower_tpl(bound, then_tpl, args, ret_ty, env)?;
                let e = self.lower_tpl(bound, else_tpl, args, ret_ty, env)?;
                self.push_expr(ExprNode::Case {
                    operand: None,
                    when_then: vec![(w, t)],
                    else_expr: Some(e),
                })
            }
            Tpl::Fn(name, fn_args) => {
                let lowered = fn_args
                    .iter()
                    .map(|a| self.lower_tpl(bound, a, args, ret_ty, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ScalarFunction {
                    name: (*name).to_owned(),
                    args: lowered,
                })
            }
            Tpl::Raise(site, param_tpls) => {
                self.lower_raise_site(Some(bound), *site, param_tpls, args, ret_ty, env)
            }
            Tpl::Seeded(seed) => {
                let seed_lit = self.push_lit(PlanLiteral::Int64(*seed))?;
                let ord_col = self.push_col(env, Ordinal.id())?;
                let hash = self.push_expr(ExprNode::ScalarFunction {
                    name: "XXHASH64".into(),
                    args: vec![seed_lit, ord_col],
                })?;
                let modulus = self.push_lit(PlanLiteral::Int64(9_007_199_254_740_992))?;
                let rem = self.push_expr(ExprNode::Binary {
                    left: hash,
                    op: PlanBinaryOp::Mod,
                    right: modulus,
                })?;
                let abs_rem = self.push_expr(ExprNode::ScalarFunction {
                    name: "abs".into(),
                    args: vec![rem],
                })?;
                let as_f64 = self.push_expr(ExprNode::Cast {
                    expr: abs_rem,
                    data_type: PlanType::Float64,
                    try_cast: false,
                })?;
                let denom = self.push_lit(PlanLiteral::Float64(PlanFloat64::Finite(
                    9_007_199_254_740_992.0,
                )))?;
                self.push_expr(ExprNode::Binary {
                    left: as_f64,
                    op: PlanBinaryOp::Div,
                    right: denom,
                })
            }
        }
    }

    fn lower_raise_site(
        &mut self,
        bound: Option<&crate::scalar::Bound>,
        site: SparkErrorSite,
        param_tpls: &[Tpl],
        args: &[Expr],
        ret_ty: &T,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let mut static_params = Vec::new();
        let mut dynamic_param_names = Vec::new();
        let mut call_args = Vec::new();

        for (name, param_tpl) in site.param_names.iter().zip(param_tpls) {
            match param_tpl {
                Tpl::Lit(L::String(s)) => {
                    let val = format_raise_param(name, s, false);
                    static_params.push(((*name).to_owned(), val));
                }
                Tpl::Lit(L::Null(_)) => {
                    static_params.push(((*name).to_owned(), "NULL".into()));
                }
                Tpl::Lit(lit) => {
                    let rendered = crate::types::literal(lit)?.name;
                    let val = format_raise_param(name, &rendered, false);
                    static_params.push(((*name).to_owned(), val));
                }
                Tpl::Arg(i) if matches!(args[*i].kind, Kind::Lit(_)) => {
                    let Kind::Lit(lit) = &args[*i].kind else {
                        unreachable!()
                    };
                    let val = match lit {
                        L::Null(_) => "NULL".into(),
                        L::String(s) => format_raise_param(name, s, false),
                        other => {
                            let rendered = crate::types::literal(other)?.name;
                            format_raise_param(name, &rendered, false)
                        }
                    };
                    static_params.push(((*name).to_owned(), val));
                }
                _ => {
                    let expr_id = match bound {
                        Some(b) => self.lower_tpl(b, param_tpl, args, &T::String, env)?,
                        None => return Err(Status::internal("dynamic raise param without bound call")),
                    };
                    dynamic_param_names.push((*name).to_owned());
                    call_args.push(expr_id);
                }
            }
        }

        let is_rejection = site.condition.starts_with("U-");
        let template = if is_rejection {
            site.condition
        } else {
            site.template().unwrap_or(site.condition)
        };
        let message = crate::errors::substitute_template(template, &static_params);
        let sqlstate = if is_rejection {
            None
        } else {
            site.sql_state().map(str::to_owned)
        };

        let payload = RaiseErrorPayload {
            error_class: site.condition.to_owned(),
            sqlstate,
            exception_kind: Some(site.exception_kind.wire_name().to_owned()),
            message,
            parameters: static_params,
            dynamic_param_names,
            return_type: None,
        };
        self.emit_raise_udf(payload, call_args, ret_ty)
    }
}

fn validate_remote_guard(
    scan: &Scan,
    input_idx: usize,
    target: &RemoteTarget,
) -> Result<(), Status> {
    let Some(guard) = scan.guards.get(input_idx) else {
        return Err(Status::internal("missing remote schema guard"));
    };
    let fields = match guard {
        ExecutionGuard::RemoteSchema(guard) if &guard.target == target => &guard.fields,
        ExecutionGuard::RemoteSchema(_) | ExecutionGuard::LocalFileFingerprint(_) => {
            return Err(Status::internal("wrong remote schema guard"));
        }
    };
    // Placement may prune columns, but must preserve their original order and types.
    let mut remaining = fields.iter();
    for column in &scan.columns {
        let name = column.names.get(input_idx).and_then(Option::as_ref);
        if !remaining.any(|f| name == Some(&f.name) && column.ty == f.ty) {
            return Err(Status::internal(
                "projection disagrees with remote schema guard",
            ));
        }
    }
    Ok(())
}

fn qualified_remote_name(
    mount: &str,
    namespace: &[String],
    table: &str,
) -> Result<String, Status> {
    let mut parts = Vec::with_capacity(namespace.len() + 2);
    for part in std::iter::once(mount)
        .chain(namespace.iter().map(String::as_str))
        .chain(std::iter::once(table))
    {
        if part.is_empty() || part.contains('\0') {
            return Err(Status::invalid_argument(
                "empty scan identifier or embedded NUL",
            ));
        }
        parts.push(part);
    }
    Ok(parts.join("."))
}

fn spark_arith_kernel(func: Func, mode: Mode, ret_ty: &T, args: &[Expr]) -> Option<&'static str> {
    match (mode, func, ret_ty) {
        (Mode::Ansi, Func::Add, T::Int | T::Long | T::Decimal(..)) => Some("add"),
        (Mode::Ansi, Func::Sub, T::Int | T::Long | T::Decimal(..)) => Some("sub"),
        (Mode::Ansi, Func::Mul, T::Int | T::Long | T::Decimal(..)) => Some("mul"),
        (Mode::Ansi, Func::Div, T::Int | T::Long | T::Float | T::Double | T::Decimal(..)) => {
            Some("div")
        }
        (Mode::Ansi, Func::Quotient, T::Int | T::Long)
            if args.len() == 2
                && matches!(args[0].ty, T::Int | T::Long)
                && matches!(args[1].ty, T::Int | T::Long) =>
        {
            Some("int_div")
        }
        (Mode::Ansi, Func::Rem, T::Int | T::Long | T::Decimal(..)) => Some("mod"),
        (Mode::Try, Func::Add, T::Int | T::Long | T::Decimal(..))
        | (Mode::Legacy, Func::Add, T::Decimal(..)) => Some("try_add"),
        (Mode::Try, Func::Sub, T::Int | T::Long | T::Decimal(..))
        | (Mode::Legacy, Func::Sub, T::Decimal(..)) => Some("try_sub"),
        (Mode::Try, Func::Mul, T::Int | T::Long | T::Decimal(..))
        | (Mode::Legacy, Func::Mul, T::Decimal(..)) => Some("try_mul"),
        (Mode::Try, Func::Div, T::Int | T::Long | T::Float | T::Double | T::Decimal(..))
        | (Mode::Legacy, Func::Div, T::Decimal(..)) => Some("try_div"),
        (Mode::Try, Func::Quotient, T::Int | T::Long)
            if args.len() == 2
                && matches!(args[0].ty, T::Int | T::Long)
                && matches!(args[1].ty, T::Int | T::Long) =>
        {
            Some("try_int_div")
        }
        (Mode::Try, Func::Rem, T::Int | T::Long | T::Decimal(..))
        | (Mode::Legacy, Func::Rem, T::Decimal(..)) => Some("try_mod"),
        _ => None,
    }
}

fn expr_uses_seeded(expr: &Expr) -> bool {
    expr.any(|b| b.body.any(|t| matches!(t, Tpl::Seeded(_))))
}

fn compute_live_after(stage: &Stage, target: StageTarget<'_>) -> Vec<HashSet<Id>> {
    let mut live: HashSet<Id> = stage.output.iter().map(|a| a.id).collect();
    if !matches!(target, StageTarget::JoinChild) {
        for key in &stage.order {
            live.insert(key.id);
        }
    }
    if matches!(
        target,
        StageTarget::UnionBranch(BranchTarget { order: Some(_), .. })
    ) {
        live.insert(Ordinal.id());
    }

    let mut live_after = vec![HashSet::new(); stage.ops.len()];
    for (idx, op) in stage.ops.iter().enumerate().rev() {
        live_after[idx] = live.clone();
        match op {
            Op::Let(Binding::Slot { id, expr, .. }) => {
                live.remove(id);
                expr.refs(&mut live);
                if expr_uses_seeded(expr) {
                    live.insert(Ordinal.id());
                }
            }
            Op::Let(Binding::Project(items)) => {
                for (id, _) in items {
                    live.remove(id);
                }
                for (_, expr) in items {
                    expr.refs(&mut live);
                    if expr_uses_seeded(expr) {
                        live.insert(Ordinal.id());
                    }
                }
            }
            Op::Filter(cond) => {
                cond.refs(&mut live);
                if expr_uses_seeded(cond) {
                    live.insert(Ordinal.id());
                }
            }
            Op::Sort(keys) => {
                for k in keys {
                    live.insert(k.id);
                }
            }
            Op::Limit { order, .. } => {
                for k in order {
                    live.insert(k.id);
                }
            }
            Op::Aggregate { keys, calls } => {
                live.clear();
                for (_, expr) in keys {
                    expr.refs(&mut live);
                    if expr_uses_seeded(expr) {
                        live.insert(Ordinal.id());
                    }
                }
                for (_, call) in calls {
                    if let Some(arg) = &call.arg {
                        arg.refs(&mut live);
                        if expr_uses_seeded(arg) {
                            live.insert(Ordinal.id());
                        }
                    }
                    if let Some(filter) = &call.filter {
                        filter.refs(&mut live);
                        if expr_uses_seeded(filter) {
                            live.insert(Ordinal.id());
                        }
                    }
                }
            }
        }
    }
    live_after
}

fn lower_type(ty: &T) -> Result<PlanType, Status> {
    Ok(match ty {
        // Untyped NULL uses Int32 in GooseDB physical plans.
        T::Null => PlanType::Int32,
        T::Boolean => PlanType::Boolean,
        T::Byte => PlanType::Int8,
        T::Short => PlanType::Int16,
        T::Int => PlanType::Int32,
        T::Long => PlanType::Int64,
        T::Float => PlanType::Float32,
        T::Double => PlanType::Float64,
        T::Decimal(precision, scale) => PlanType::Decimal {
            precision: *precision,
            scale: *scale,
        },
        T::String => PlanType::Utf8,
        T::Binary => PlanType::Binary,
        T::Date => PlanType::Date32,
        T::Timestamp | T::TimestampNtz => PlanType::TimestampMicros,
        T::Array(..) | T::Map(..) | T::Struct(_) => PlanType::Variant,
    })
}

fn literal_spark_type(lit: &L) -> T {
    match lit {
        L::Null(t) => t.clone(),
        L::Boolean(_) => T::Boolean,
        L::Byte(_) => T::Byte,
        L::Short(_) => T::Short,
        L::Int(_) => T::Int,
        L::Long(_) => T::Long,
        L::Float(_) => T::Float,
        L::Double(_) => T::Double,
        L::Decimal {
            precision, scale, ..
        } => T::Decimal(*precision, *scale),
        L::String(_) => T::String,
        L::Binary(_) => T::Binary,
        L::Date(_) => T::Date,
        L::Timestamp(_) | L::LocalTimestamp(_) => T::Timestamp,
        L::TimestampNtz(_) => T::TimestampNtz,
    }
}

fn lower_literal(lit: &L, expected_ty: &T) -> Result<PlanLiteral, Status> {
    Ok(match lit {
        L::Null(t) => {
            let target = if *t == T::Null { expected_ty } else { t };
            PlanLiteral::Null(lower_type(target)?)
        }
        L::Boolean(v) => PlanLiteral::Boolean(*v),
        L::Byte(v) => PlanLiteral::Int8(*v),
        L::Short(v) => PlanLiteral::Int16(*v),
        L::Int(v) => PlanLiteral::Int32(*v),
        L::Long(v) => PlanLiteral::Int64(*v),
        L::Float(v) => PlanLiteral::Float32(PlanFloat32::from_f32(*v)),
        L::Double(v) => PlanLiteral::Float64(PlanFloat64::from_f64(*v)),
        L::Decimal {
            value,
            precision,
            scale,
        } => PlanLiteral::Decimal128 {
            value: value.to_string(),
            precision: *precision,
            scale: *scale,
        },
        L::String(s) => PlanLiteral::Utf8(s.clone()),
        L::Binary(b) => PlanLiteral::Binary(b.clone()),
        L::Date(d) => PlanLiteral::Date32(*d),
        L::Timestamp(ts) | L::LocalTimestamp(ts) | L::TimestampNtz(ts) => {
            PlanLiteral::TimestampMicros(*ts)
        }
    })
}

fn zero_literal(ty: &T) -> Result<PlanLiteral, Status> {
    Ok(match ty {
        T::Byte => PlanLiteral::Int8(0),
        T::Short => PlanLiteral::Int16(0),
        T::Int => PlanLiteral::Int32(0),
        T::Long => PlanLiteral::Int64(0),
        T::Float => PlanLiteral::Float32(PlanFloat32::Finite(0.0)),
        T::Double => PlanLiteral::Float64(PlanFloat64::Finite(0.0)),
        T::Decimal(p, s) => PlanLiteral::Decimal128 {
            value: "0".into(),
            precision: *p,
            scale: *s,
        },
        other => return Err(Status::internal(format!("zero literal for type {other:?}"))),
    })
}

fn canonical_nan_literal(ty: &T) -> Result<PlanLiteral, Status> {
    match ty {
        T::Float => Ok(PlanLiteral::Float32(PlanFloat32::NaN)),
        T::Double => Ok(PlanLiteral::Float64(PlanFloat64::NaN)),
        other => Err(Status::internal(format!(
            "unexpected non-fractional key type {other:?}"
        ))),
    }
}

fn import_schema(import: &Import) -> Result<SchemaRef, Status> {
    let mut fields = import
        .fields
        .iter()
        .enumerate()
        .map(|(i, f)| {
            Ok(ArrowField::new(
                format!("v{i}"),
                crate::types::to_arrow(&f.ty, "UTC")?,
                f.nullable,
            ))
        })
        .collect::<Result<Vec<_>, Status>>()?;
    fields.push(ArrowField::new("__ord", ArrowType::Int64, false));
    Ok(Arc::new(ArrowSchema::new(fields)))
}

fn normalize_import_batch(
    batch: &RecordBatch,
    schema: &SchemaRef,
    total: i64,
    cancelled: &AtomicBool,
) -> Result<RecordBatch, Status> {
    let mut cols = Vec::with_capacity(schema.fields().len());
    for (col, field) in batch.columns().iter().zip(schema.fields()) {
        check_cancelled(cancelled)?;
        // Normalize LargeList and FixedSizeList to the declared Arrow List before checking
        // lossy VARIANT inputs.
        let col = arrow_cast::cast(col, field.data_type())
            .map_err(|e| Status::internal(format!("cast local column: {e}")))?;
        if let ArrowType::List(_) = col.data_type() {
            for list in col.as_list::<i32>().iter().flatten() {
                check_cancelled(cancelled)?;
                let check = |v: f64| {
                    if !v.is_finite() {
                        Err(crate::reject::runtime(crate::unsupported(
                            "nested-nonfinite",
                            "nonfinite float in nested value",
                        )))
                    } else if v == 0.0 && v.is_sign_negative() {
                        Err(crate::reject::runtime(crate::unsupported(
                            "signed-zero",
                            "signed zero in nested value",
                        )))
                    } else {
                        Ok(())
                    }
                };
                match list.data_type() {
                    ArrowType::Float64 => list
                        .as_primitive::<arrow_array::types::Float64Type>()
                        .iter()
                        .flatten()
                        .try_for_each(check)?,
                    ArrowType::Float32 => list
                        .as_primitive::<arrow_array::types::Float32Type>()
                        .iter()
                        .flatten()
                        .map(f64::from)
                        .try_for_each(check)?,
                    _ => {}
                }
            }
        }
        cols.push(col);
    }
    let next = total + batch.num_rows() as i64;
    cols.push(Arc::new(Int64Array::from_iter_values(total..next)));
    RecordBatch::try_new(schema.clone(), cols)
        .map_err(|e| Status::internal(format!("build local batch: {e}")))
}

fn normalize_import_batches(
    import: &Import,
    cancelled: &AtomicBool,
) -> Result<(SchemaRef, Vec<RecordBatch>), Status> {
    let schema = import_schema(import)?;
    let mut batches = Vec::new();
    let mut total = 0i64;
    if let Some(raw_ipc) = &import.data {
        let mut reader = StreamReader::try_new(std::io::Cursor::new(raw_ipc.as_slice()), None)
            .map_err(|e| Status::internal(format!("decode local IPC: {e}")))?;
        loop {
            check_cancelled(cancelled)?;
            let Some(batch) = reader.next() else {
                break;
            };
            let batch = batch.map_err(|e| Status::internal(format!("read local IPC batch: {e}")))?;
            batches.push(normalize_import_batch(&batch, &schema, total, cancelled)?);
            total += batch.num_rows() as i64;
        }
    }
    check_cancelled(cancelled)?;
    if batches.is_empty() {
        batches.push(RecordBatch::new_empty(schema.clone()));
    }
    Ok((schema, batches))
}

/// Checks whether a remote `LocalRelation` qualifies for bounded inline embedding
/// (`<= 32` rows, `<= 8 KiB` encoded Arrow IPC, only Boolean/Int/Long/Float/Double columns,
/// and finite floating-point values). Returns `Ok(None)` without normalizing or encoding
/// oversized batches so `remote::local::prepare` enforces row and physical-byte caps
/// before any upload request.
fn try_inline_remote_import(
    import: &Import,
    cancelled: &AtomicBool,
) -> Result<Option<Vec<u8>>, Status> {
    if !import.fields.iter().all(|f| {
        matches!(
            f.ty,
            T::Boolean | T::Int | T::Long | T::Float | T::Double
        )
    }) {
        return Ok(None);
    }
    let schema = import_schema(import)?;
    let mut batches = Vec::new();
    let mut total_rows = 0usize;
    if let Some(raw_ipc) = &import.data {
        let mut reader = StreamReader::try_new(std::io::Cursor::new(raw_ipc.as_slice()), None)
            .map_err(|e| Status::internal(format!("decode local IPC: {e}")))?;
        loop {
            check_cancelled(cancelled)?;
            let Some(batch) = reader.next() else {
                break;
            };
            let batch = batch.map_err(|e| Status::internal(format!("read local IPC batch: {e}")))?;
            let rows = batch.num_rows();
            if total_rows.saturating_add(rows) > REMOTE_INLINE_MAX_ROWS {
                return Ok(None);
            }
            let norm = normalize_import_batch(&batch, &schema, total_rows as i64, cancelled)?;
            for col in norm.columns() {
                match col.data_type() {
                    ArrowType::Float32 => {
                        if !col
                            .as_primitive::<arrow_array::types::Float32Type>()
                            .iter()
                            .flatten()
                            .all(|v| v.is_finite())
                        {
                            return Ok(None);
                        }
                    }
                    ArrowType::Float64 => {
                        if !col
                            .as_primitive::<arrow_array::types::Float64Type>()
                            .iter()
                            .flatten()
                            .all(|v| v.is_finite())
                        {
                            return Ok(None);
                        }
                    }
                    _ => {}
                }
            }
            total_rows += rows;
            batches.push(norm);
        }
    }
    check_cancelled(cancelled)?;
    if batches.is_empty() {
        batches.push(RecordBatch::new_empty(schema.clone()));
    }
    let arrow_ipc = encode_normalized_batches_ipc(&schema, &batches)?;
    Ok((total_rows == 0 || arrow_ipc.len() <= REMOTE_INLINE_MAX_BYTES).then_some(arrow_ipc))
}

/// Encodes already-normalized Arrow batches into GooseDB's canonical Arrow IPC format
/// suitable for [`ScanBinding::InlineArrow`].
fn encode_normalized_batches_ipc(
    schema: &SchemaRef,
    batches: &[RecordBatch],
) -> Result<Vec<u8>, Status> {
    let mut arrow_buf = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut arrow_buf, schema)
            .map_err(|e| Status::internal(format!("init Arrow IPC writer: {e}")))?;
        for batch in batches {
            writer
                .write(batch)
                .map_err(|e| Status::internal(format!("write Arrow IPC batch: {e}")))?;
        }
        writer
            .finish()
            .map_err(|e| Status::internal(format!("finish Arrow IPC stream: {e}")))?;
    }
    let (goose_schema, mut goose_batches) =
        goose_dataframe::internal::decode_batches_from_arrow_ipc(std::io::Cursor::new(&arrow_buf))
            .map_err(|e| Status::internal(format!("decode GooseDB batches: {e}")))?;
    let total_rows: usize = goose_batches.iter().map(|b| b.num_rows).sum();
    if goose_batches.len() > 1 && total_rows <= 2048 {
        let combined = goose_vector::RowVector::concat(
            Arc::new(goose_schema.clone()),
            &goose_batches,
        )
        .map_err(|e| Status::internal(format!("coalesce InlineArrow batches: {e}")))?;
        goose_batches = vec![combined];
    }
    goose_dataframe::internal::encode_batches_to_arrow_ipc(&goose_schema, &goose_batches)
        .map_err(|e| Status::internal(format!("encode InlineArrow IPC: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashMap};

    use arrow_array::{
        Array, Int64Array,
        builder::{Float64Builder, Int32Builder, ListBuilder},
        types::{Date32Type, Decimal128Type, Float64Type, Int8Type, Int32Type, Int64Type},
    };
    use goose_dataframe::{Database, DatabaseOptions, SessionOptions};

    use crate::backend::{Evidence, RemoteSchemaGuard};
    use crate::errors::{ANSI, SparkExceptionKind};
    use crate::ir::{DataType as SparkType, Expr as IrExpr, Field as IrField, Literal as IrLit, Node, Plan};
    use crate::logical::Snapshot;
    use crate::plan_backend::execute_plan_embedded;
    use crate::sources::{EvidenceMap, RemoteRequest, Scan, ScanColumn};
    use crate::spark_kernels::spark_udf_registry;

    fn open_db() -> Arc<Database> {
        Database::open(
            ":memory:",
            DatabaseOptions::new()
                .with_num_threads(2)
                .with_udf_registry(spark_udf_registry()),
        )
        .expect("open test Database")
    }

    fn analyze_with_conf(sql: &str, conf: &[(&str, &str)]) -> Read {
        let plan = crate::from_sql::parse_query(sql).unwrap_or_else(|e| panic!("parse {sql}: {e}"));
        let settings: HashMap<String, String> = conf
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        let snap = Snapshot { settings, now: 1_700_000_000_000_000 };
        crate::analyze::analyze(plan, &snap, &HashMap::new())
            .unwrap_or_else(|e| panic!("analyze {sql}: {e}"))
    }

    fn run_plan_sql(sql: &str, conf: &[(&str, &str)]) -> Result<Vec<RecordBatch>, SparkError> {
        let read = analyze_with_conf(sql, conf);
        let compiled = compile_embedded(read, &AtomicBool::new(false))
            .map_err(status_to_spark_error)?;
        let db = open_db();
        let session = db.session(SessionOptions::new()).unwrap();
        execute_plan_embedded(&session, &compiled.envelope)
    }

    fn compile_sql(sql: &str, conf: &[(&str, &str)]) -> Result<CompiledPlan, Status> {
        let read = analyze_with_conf(sql, conf);
        compile_embedded(read, &AtomicBool::new(false))
    }

    fn collect_i64(batches: &[RecordBatch]) -> Vec<Option<i64>> {
        let mut out = Vec::new();
        for b in batches {
            let col = b.column(0);
            for r in 0..b.num_rows() {
                if col.is_null(r) {
                    out.push(None);
                } else {
                    out.push(Some(col.as_primitive::<Int64Type>().value(r)));
                }
            }
        }
        out
    }

    #[test]
    fn bug1_nontrivial_spark_casts_lower_through_templates() {
        // Integral -> Timestamp (epoch seconds -> microseconds, not raw microseconds).
        let batches = run_plan_sql("SELECT CAST(1000L AS TIMESTAMP)", &[]).unwrap();
        assert_eq!(
            batches[0]
                .column(0)
                .as_primitive::<arrow_array::types::TimestampMicrosecondType>()
                .value(0),
            1_000_000_000
        );

        // Timestamp -> Long (seconds, negative timestamps floor toward -inf).
        let batches =
            run_plan_sql("SELECT CAST(TIMESTAMP '1969-12-31 23:59:59.500000' AS BIGINT)", &[])
                .unwrap();
        assert_eq!(collect_i64(&batches), vec![Some(-1)]);

        // Timestamp -> Date respects session timezone (2020-01-01 02:00:00 UTC -> 2019-12-31 EST).
        let batches = run_plan_sql(
            "SELECT CAST(CAST(1577844000L AS TIMESTAMP) AS DATE)",
            &[("spark.sql.session.timeZone", "America/New_York")],
        )
        .unwrap();
        let expected_days = chrono::NaiveDate::from_ymd_opt(2019, 12, 31)
            .unwrap()
            .signed_duration_since(chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap())
            .num_days() as i32;
        assert_eq!(
            batches[0].column(0).as_primitive::<Date32Type>().value(0),
            expected_days
        );

        // Numeric -> Boolean.
        let batches = run_plan_sql(
            "SELECT CAST(0 AS BOOLEAN), CAST(5 AS BOOLEAN), CAST(-0.0e0 AS BOOLEAN)",
            &[],
        )
        .unwrap();
        assert!(!batches[0].column(0).as_boolean().value(0));
        assert!(batches[0].column(1).as_boolean().value(0));
        assert!(!batches[0].column(2).as_boolean().value(0));

        // Legacy String -> Integral/Boolean.
        let batches = run_plan_sql(
            "SELECT CAST('12.9' AS INT), CAST('bad' AS INT), CAST('yes' AS BOOLEAN)",
            &[("spark.sql.ansi.enabled", "false")],
        )
        .unwrap();
        assert_eq!(batches[0].column(0).as_primitive::<Int32Type>().value(0), 12);
        assert!(batches[0].column(1).is_null(0));
        assert!(batches[0].column(2).as_boolean().value(0));

        // TRY_CAST Float/String -> Int/Double.
        let batches = run_plan_sql(
            "SELECT try_cast(1.9e0 AS INT), try_cast(1e30 AS INT), try_cast('abc' AS DOUBLE)",
            &[],
        )
        .unwrap();
        assert_eq!(batches[0].column(0).as_primitive::<Int32Type>().value(0), 1);
        assert!(batches[0].column(1).is_null(0));
        assert!(batches[0].column(2).is_null(0));
    }

    #[test]
    fn bug2_decimal_integer_div_lowers_via_template_not_int_div_kernel() {
        let batches = run_plan_sql(
            "SELECT CAST(10.50 AS DECIMAL(10, 2)) DIV CAST(3.00 AS DECIMAL(10, 2)), \
                    CAST(-10.50 AS DECIMAL(10, 2)) DIV CAST(3.00 AS DECIMAL(10, 2))",
            &[],
        )
        .unwrap();
        assert_eq!(batches[0].column(0).as_primitive::<Int64Type>().value(0), 3);
        assert_eq!(batches[0].column(1).as_primitive::<Int64Type>().value(0), -3);

        let err = run_plan_sql(
            "SELECT CAST(10.50 AS DECIMAL(10, 2)) DIV CAST(0.00 AS DECIMAL(10, 2))",
            &[],
        )
        .unwrap_err();
        assert_eq!(err.condition, "DIVIDE_BY_ZERO");
        assert_eq!(err.sql_state.as_deref(), Some("22012"));
    }

    #[test]
    fn bug3_unary_minus_ansi_overflow_has_empty_alternative() {
        for sql in [
            "SELECT -CAST(-128 AS TINYINT)",
            "SELECT -CAST(-32768 AS SMALLINT)",
            "SELECT -CAST(-2147483648 AS INT)",
            "SELECT -id FROM range(-9223372036854775808, -9223372036854775807)",
        ] {
            let err = run_plan_sql(sql, &[]).expect_err(sql);
            assert_eq!(err.condition, "ARITHMETIC_OVERFLOW", "{sql}: {err:?}");
            assert_eq!(err.sql_state.as_deref(), Some("22003"), "{sql}: {err:?}");
            assert_eq!(err.exception_kind, SparkExceptionKind::Arithmetic, "{sql}");
            assert!(
                err.params.iter().any(|(k, v)| k == "alternative" && v.is_empty()),
                "{sql}: expected empty alternative param, got {:?}",
                err.params
            );
            assert!(
                err.params.iter().any(|(k, v)| k == "config" && v == ANSI),
                "{sql}: missing ANSI config param, got {:?}",
                err.params
            );
        }

        let ok = run_plan_sql("SELECT -CAST(5 AS TINYINT), -CAST(42 AS INT)", &[]).unwrap();
        assert_eq!(ok[0].column(0).as_primitive::<Int8Type>().value(0), -5);
        assert_eq!(ok[0].column(1).as_primitive::<Int32Type>().value(0), -42);

        // Legacy mode wraps instead of throwing.
        let legacy = run_plan_sql(
            "SELECT -CAST('-128' AS TINYINT)",
            &[("spark.sql.ansi.enabled", "false")],
        )
        .unwrap();
        assert_eq!(legacy[0].column(0).as_primitive::<Int8Type>().value(0), -128);
    }

    #[test]
    fn bug4_lower_tpl_applies_final_return_type_cast() {
        // size(NULL) with legacy.sizeOfNull=true returns Int32(-1), not Int64.
        let batches = run_plan_sql(
            "SELECT size(NULL)",
            &[
                ("spark.sql.ansi.enabled", "false"),
                ("spark.sql.legacy.sizeOfNull", "true"),
            ],
        )
        .unwrap();
        assert_eq!(batches[0].schema().field(0).data_type(), &ArrowType::Int32);
        assert_eq!(batches[0].column(0).as_primitive::<Int32Type>().value(0), -1);

        // Legacy wrapping addition narrows back to Int8.
        let batches = run_plan_sql(
            "SELECT CAST('127' AS TINYINT) + CAST('1' AS TINYINT)",
            &[("spark.sql.ansi.enabled", "false")],
        )
        .unwrap();
        assert_eq!(batches[0].schema().field(0).data_type(), &ArrowType::Int8);
        assert_eq!(batches[0].column(0).as_primitive::<Int8Type>().value(0), -128);

        // pmod on TINYINT returns Int8.
        let batches =
            run_plan_sql("SELECT pmod(CAST(-5 AS TINYINT), CAST(3 AS TINYINT))", &[]).unwrap();
        assert_eq!(batches[0].schema().field(0).data_type(), &ArrowType::Int8);
        assert_eq!(batches[0].column(0).as_primitive::<Int8Type>().value(0), 1);

        // round(BIGINT, -1) returns Int64.
        let batches = run_plan_sql("SELECT round(125L, -1)", &[]).unwrap();
        assert_eq!(batches[0].schema().field(0).data_type(), &ArrowType::Int64);
        assert_eq!(batches[0].column(0).as_primitive::<Int64Type>().value(0), 130);
    }

    #[test]
    fn bug5_concat_op_seeded_rand_and_volatile_single_eval() {
        // `to_date` without year uses `Tpl::Op("||", text("1970 "), Arg(0))`.
        let batches = run_plan_sql("SELECT to_date('03-15', 'MM-dd')", &[]).unwrap();
        let expected_days = chrono::NaiveDate::from_ymd_opt(1970, 3, 15)
            .unwrap()
            .signed_duration_since(chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap())
            .num_days() as i32;
        assert_eq!(
            batches[0].column(0).as_primitive::<Date32Type>().value(0),
            expected_days
        );

        // `rand(7)` lowers via `Tpl::Seeded` keeping `_0` live across intermediate slots.
        let sql = "SELECT x, rand(7) FROM (SELECT id + 10 AS x FROM range(5))";
        let run1 = run_plan_sql(sql, &[]).unwrap();
        let run2 = run_plan_sql(sql, &[]).unwrap();
        let vals1: Vec<f64> = run1
            .iter()
            .flat_map(|b| b.column(1).as_primitive::<Float64Type>().values().iter().copied())
            .collect();
        let vals2: Vec<f64> = run2
            .iter()
            .flat_map(|b| b.column(1).as_primitive::<Float64Type>().values().iter().copied())
            .collect();
        assert_eq!(vals1.len(), 5);
        assert_eq!(vals1, vals2);
        assert!(vals1.iter().all(|&v| (0.0..1.0).contains(&v)));

        // Volatile single-eval: `x <> x` over `rand()` MUST return 0 rows!
        let batches =
            run_plan_sql("SELECT x FROM (SELECT rand() x FROM range(100)) WHERE x <> x", &[])
                .unwrap();
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 0, "volatile rand() must not be re-evaluated across x <> x");

        // Volatile single-eval: `x - x` over `rand()` MUST be 0.0 for every row!
        let batches = run_plan_sql("SELECT x - x FROM (SELECT rand() x FROM range(100))", &[])
            .unwrap();
        let diffs: Vec<f64> = batches
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Float64Type>().values().iter().copied())
            .collect();
        assert_eq!(diffs.len(), 100);
        assert!(diffs.iter().all(|&d| d == 0.0));
    }

    #[test]
    fn bug6_runtime_error_fidelity_quoting_utf8_truncation_rejections_and_variant() {
        // Static CAST_INVALID_INPUT quotes `"expression"`.
        let err = run_plan_sql("SELECT CAST('a:!|#' AS INT)", &[]).unwrap_err();
        assert_eq!(err.condition, "CAST_INVALID_INPUT");
        assert_eq!(err.sql_state.as_deref(), Some("22018"));
        assert_eq!(err.exception_kind, SparkExceptionKind::NumberFormat);
        assert!(
            err.params.iter().any(|(k, v)| k == "expression" && v == "'a:!|#'"),
            "got params {:?}",
            err.params
        );

        // Dynamic CAST_INVALID_INPUT quotes `"expression"` (distinguishing 'NULL' string from NULL).
        let err = run_plan_sql(
            "SELECT CAST(IF(id = 0, 'NULL', '1') AS INT) FROM range(2)",
            &[],
        )
        .unwrap_err();
        assert_eq!(err.condition, "CAST_INVALID_INPUT");
        assert!(
            err.params.iter().any(|(k, v)| k == "expression" && v == "'NULL'"),
            "got params {:?}",
            err.params
        );

        // Long dynamic 500 4-byte emoji string truncates safely on UTF-8 char boundary.
        let emojis = "\u{1f340}".repeat(500);
        let dyn_sql = format!("SELECT CAST(IF(id = 0, '{emojis}', '1') AS INT) FROM range(2)");
        let err = run_plan_sql(&dyn_sql, &[]).unwrap_err();
        assert_eq!(err.condition, "CAST_INVALID_INPUT");
        let expr_val = err
            .params
            .iter()
            .find(|(k, _)| k == "expression")
            .map(|(_, v)| v.as_str())
            .unwrap();
        assert!(expr_val.len() <= 512, "len={}", expr_val.len());
        assert!(expr_val.starts_with('\'') && expr_val.ends_with("...'"), "{expr_val}");
        assert!(expr_val.contains('\u{1f340}'));

        // Long static 500 4-byte emoji string also succeeds without validation failure.
        let static_sql = format!("SELECT CAST('{emojis}' AS INT)");
        let err = run_plan_sql(&static_sql, &[]).unwrap_err();
        assert_eq!(err.condition, "CAST_INVALID_INPUT");
        let status = err.into_status();
        assert_eq!(status.code(), tonic::Code::Internal);

        // Runtime `U-...` rejection maps to Code::Unimplemented + goose-phase=runtime.
        let err = run_plan_sql("SELECT CAST('0x1.0p0' AS DOUBLE)", &[]).unwrap_err();
        assert_eq!(err.condition, "U-hex-float");
        let status = err.into_status();
        assert_eq!(status.code(), tonic::Code::Unimplemented);
        assert!(status.message().contains("[U-hex-float]"), "{status}");
        assert_eq!(
            status.metadata().get("goose-phase").and_then(|v| v.to_str().ok()),
            Some("runtime")
        );

        // `element_at` over `ARRAY<INT>` raises exact Spark out-of-bounds and index-zero errors.
        let mut list_builder = ListBuilder::new(Int32Builder::new());
        list_builder.values().append_value(10);
        list_builder.values().append_value(20);
        list_builder.append(true);
        let list_arr = list_builder.finish();
        let local_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "arr",
            list_arr.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(local_schema.clone(), vec![Arc::new(list_arr)]).unwrap();
        let mut ipc_bytes = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut ipc_bytes, &local_schema).unwrap();
            w.write(&batch).unwrap();
            w.finish().unwrap();
        }
        let local = Plan::new(Node::LocalRelation {
            data: Some(ipc_bytes),
            schema: Some(vec![IrField {
                name: "arr".into(),
                ty: SparkType::Array(Box::new(SparkType::Int), true),
                nullable: true,
            }]),
        });
        let proj = Plan::new(Node::Project {
            input: Some(Box::new(local)),
            exprs: vec![IrExpr::Function {
                name: "element_at".into(),
                args: vec![
                    IrExpr::Column {
                        name: vec!["arr".into()],
                        plan_id: None,
                    },
                    IrExpr::Literal(IrLit::Int(5)),
                ],
                distinct: false,
                filter: None,
            }],
        });
        let read = crate::analyze::analyze(proj, &Snapshot::default(), &HashMap::new()).unwrap();
        let compiled = compile_embedded(read, &AtomicBool::new(false)).unwrap();
        let db = open_db();
        let session = db.session(SessionOptions::new()).unwrap();
        let err = execute_plan_embedded(&session, &compiled.envelope).unwrap_err();
        assert_eq!(err.condition, "INVALID_ARRAY_INDEX_IN_ELEMENT_AT");
        assert_eq!(err.exception_kind, SparkExceptionKind::ArrayIndexOutOfBounds);

        // Variant return type on `lower_raise_site` emits `RaiseErrorUdf` with `PlanType::Int32`
        // wrapped in `ExprNode::Cast { data_type: PlanType::Variant, try_cast: false }` and binds
        // cleanly through GooseDB without rejecting non-primitive UDF return types.
        let cancelled = AtomicBool::new(false);
        let mut builder = PlanBuilder {
            nodes: Vec::new(),
            exprs: Vec::new(),
            scans: Vec::new(),
            imports: Vec::new(),
            ansi: true,
            transport: Transport::Embedded,
            cancelled: &cancelled,
            budget: Budget::default(),
            guards: Vec::new(),
            remote_scans: Vec::new(),
            local_scans: 0,
            pending_uploads: Vec::new(),
            import_bytes: 0,
            enforce_contract: false,
        };
        let leaf = builder
            .push_node(PlanNode::Values {
                schema: vec![PlanField {
                    name: "_0".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(0)]],
            })
            .unwrap();
        let site = SparkErrorSite::new("INVALID_INDEX_OF_ZERO", SparkExceptionKind::Runtime);
        let variant_ty = T::Array(Box::new(T::Int), true);
        let expr_id = builder
            .lower_raise_site(None, site, &[], &[], &variant_ty, &[])
            .unwrap();
        assert!(matches!(
            builder.exprs[expr_id.0 as usize],
            ExprNode::Cast {
                data_type: PlanType::Variant,
                try_cast: false,
                ..
            }
        ));
        let root = builder
            .push_node(PlanNode::Project {
                input: leaf,
                items: vec![ProjectItem {
                    expr: expr_id,
                    alias: "v".into(),
                }],
            })
            .unwrap();
        let env = PlanEnvelope {
            protocol_version: PLAN_PROTOCOL_VERSION,
            root,
            nodes: builder.nodes,
            exprs: builder.exprs,
            scans: Vec::new(),
            options: PlanOptions::default(),
        };
        let err = execute_plan_embedded(&session, &env).unwrap_err();
        assert_eq!(err.condition, "INVALID_INDEX_OF_ZERO");
        assert_eq!(err.sql_state.as_deref(), Some("22003"));
    }

    #[test]
    fn bug7_float_canonicalization_and_distinct_aggregates() {
        // GROUP BY canonicalizes -0.0 and +0.0 into a single +0.0 group.
        let batches = run_plan_sql(
            "SELECT k, COUNT(*) FROM VALUES (-0.0e0), (0.0e0) t(k) GROUP BY k",
            &[],
        )
        .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 1);
        let key_bits = batches[0]
            .column(0)
            .as_primitive::<Float64Type>()
            .value(0)
            .to_bits();
        assert_eq!(key_bits, 0.0f64.to_bits());
        assert_eq!(batches[0].column(1).as_primitive::<Int64Type>().value(0), 2);

        // UNION DISTINCT deduplicates -0.0 and +0.0 into +0.0.
        let batches = run_plan_sql("SELECT -0.0e0 x UNION SELECT 0.0e0", &[]).unwrap();
        assert_eq!(batches[0].num_rows(), 1);
        assert_eq!(
            batches[0].column(0).as_primitive::<Float64Type>().value(0).to_bits(),
            0.0f64.to_bits()
        );

        // COUNT(DISTINCT) over -0.0 and +0.0 counts 1 distinct value.
        let batches =
            run_plan_sql("SELECT COUNT(DISTINCT k) FROM VALUES (-0.0e0), (0.0e0) t(k)", &[])
                .unwrap();
        assert_eq!(collect_i64(&batches), vec![Some(1)]);

        // Proven SUM(DISTINCT) and AVG(DISTINCT) lower to Builtin DISTINCT with exact output types.
        let batches = run_plan_sql(
            "SELECT SUM(DISTINCT x), AVG(DISTINCT x), SUM(DISTINCT d) \
             FROM VALUES (1L, CAST(1.50 AS DECIMAL(10, 2))), \
                         (1L, CAST(1.50 AS DECIMAL(10, 2))), \
                         (3L, CAST(2.50 AS DECIMAL(10, 2))) t(x, d)",
            &[],
        )
        .unwrap();
        assert_eq!(batches[0].column(0).as_primitive::<Int64Type>().value(0), 4);
        assert_eq!(batches[0].column(1).as_primitive::<Float64Type>().value(0), 2.0);
        assert_eq!(
            batches[0].schema().field(2).data_type(),
            &ArrowType::Decimal128(20, 2)
        );
        assert_eq!(
            batches[0].column(2).as_primitive::<Decimal128Type>().value(0),
            400
        );

        // Unproved DISTINCT SUM/AVG over unbounded scan must be rejected with U-aggregate-call.
        let mut read = analyze_with_conf("SELECT SUM(DISTINCT id) FROM range(2)", &[]);
        read.plan.input = Input::Leaf(Leaf::Scan(Scan {
            inputs: vec![ScanInput::NamedRelation(vec!["t".into()])].into(),
            guards: Default::default(),
            columns: vec![ScanColumn {
                id: 1,
                ty: T::Long,
                names: vec![Some("id".into())].into(),
                indices: vec![Some(0)].into(),
            }],
            row_anchor: None,
            bounds: None,
        }));
        let err = compile_embedded(read, &AtomicBool::new(false)).unwrap_err();
        assert_eq!(err.code(), tonic::Code::Unimplemented);
        assert!(err.message().contains("[U-aggregate-call]"), "{err}");

        // Unproved float MIN/MAX with possible -0.0 must still be rejected with U-aggregate-call.
        let err = compile_sql("SELECT MIN(x) FROM VALUES (-0.0e0), (0.0e0) t(x)", &[]).unwrap_err();
        assert!(err.message().contains("[U-aggregate-call]"), "{err}");
    }

    #[test]
    fn bug8_union_order_via_row_number_preserves_exact_rows() {
        for (sql, expected) in [
            (
                "SELECT id FROM range(3) UNION ALL SELECT id FROM range(5,0,-1) LIMIT 4 OFFSET 1",
                vec![1, 2, 5, 4],
            ),
            (
                "SELECT id FROM range(1) UNION ALL SELECT v FROM \
                 (SELECT CAST(id AS STRING) v FROM range(8,12) ORDER BY v) LIMIT 4",
                vec![0, 10, 11, 8],
            ),
            (
                "SELECT id FROM (SELECT id FROM range(4) ORDER BY id DESC LIMIT 2) \
                 UNION ALL SELECT id FROM range(1,3) UNION ALL SELECT id FROM range(2) LIMIT 5",
                vec![3, 2, 1, 2, 0],
            ),
            (
                "SELECT id FROM (SELECT id FROM range(2) UNION ALL SELECT id FROM range(4,6)) ORDER BY id % 2 LIMIT 3",
                vec![0, 4, 1],
            ),
            (
                "SELECT id FROM ((SELECT id FROM range(2) UNION ALL SELECT id FROM range(2)) ORDER BY id < 5) \
                 UNION ALL SELECT 9L",
                vec![0, 1, 0, 1, 9],
            ),
        ] {
            let batches = run_plan_sql(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let actual: Vec<i64> = batches
                .iter()
                .flat_map(|b| {
                    let col = arrow_cast::cast(b.column(0), &ArrowType::Int64).unwrap();
                    col.as_primitive::<Int64Type>().values().to_vec()
                })
                .collect();
            assert_eq!(actual, expected, "{sql}");
        }

        // Grouped and ordered branch keeps its order in a UNION ALL via PlanNode::RowNumber.
        let sql = "(SELECT id, count(*) AS c FROM range(3) GROUP BY id ORDER BY id DESC) UNION ALL (SELECT 10L, 1L)";
        let compiled = compile_sql(sql, &[]).unwrap();
        assert!(
            compiled
                .envelope
                .nodes
                .iter()
                .any(|n| matches!(n, PlanNode::RowNumber { .. })),
            "expected PlanNode::RowNumber for sorted UNION ALL branch"
        );
        let db = open_db();
        let session = db.session(SessionOptions::new()).unwrap();
        let batches = execute_plan_embedded(&session, &compiled.envelope).unwrap();
        let col0: Vec<i64> = batches
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
            .collect();
        let col1: Vec<i64> = batches
            .iter()
            .flat_map(|b| b.column(1).as_primitive::<Int64Type>().values().to_vec())
            .collect();
        assert_eq!(col0, vec![2, 1, 0, 10]);
        assert_eq!(col1, vec![1, 1, 1, 1]);
    }

    #[test]
    fn bug8_catalog_time_travel_heterogeneous_scans_and_options() {
        // Named Iceberg time-travel emits ScanBinding::CatalogTable { name, snapshot_id: Some(42) }
        // and populates remote_scans + guards + PlanOptions.
        let raw = Arc::new(crate::ir::RawScan {
            format: "iceberg",
            paths: vec!["lake.db.events".into()],
            options: BTreeMap::from([("snapshot-id".into(), "42".into())]),
            schema: None,
        });
        let req = RemoteRequest::Named {
            parts: vec!["lake".into(), "db".into(), "events".into()],
            snapshot_id: Some(42),
        };
        let target = RemoteTarget::Iceberg {
            mount: "lake_mount".into(),
            namespace: vec!["db".into()],
            table: "events".into(),
            snapshot_id: 42,
        };
        let guard = RemoteSchemaGuard::for_test(
            req,
            target.clone(),
            vec![IrField {
                name: "id".into(),
                ty: SparkType::Long,
                nullable: true,
            }],
        );
        let mut evidence = EvidenceMap::new();
        evidence.insert(
            crate::sources::ScanKey::Files(Arc::clone(&raw)),
            Ok(Evidence::RemoteSchema(guard.clone())),
        );
        let snap = Snapshot {
            settings: HashMap::from([("spark.sql.session.timeZone".into(), "America/New_York".into())]),
            now: 1_712_345_678_000_000,
        };
        let read = crate::analyze::analyze(Plan::new(Node::Files(raw)), &snap, &evidence).unwrap();
        let compiled = compile(read, Transport::Remote, &AtomicBool::new(false)).unwrap();
        assert_eq!(compiled.transport, Transport::Remote);
        assert_eq!(compiled.local_scans, 0);
        assert_eq!(compiled.guards.len(), 1);
        assert_eq!(compiled.remote_scans.len(), 1);
        assert_eq!(compiled.remote_scans[0].scan_id, 0);
        assert_eq!(compiled.remote_scans[0].table_name, "lake_mount.db.events");
        assert_eq!(compiled.remote_scans[0].guard_index, 0);
        assert_eq!(
            compiled.envelope.scans[0],
            ScanBinding::CatalogTable {
                name: "lake_mount.db.events".into(),
                snapshot_id: Some(42),
            }
        );
        assert_eq!(
            compiled.envelope.options.statement_timestamp_micros,
            Some(1_712_345_678_000_000)
        );
        assert_eq!(
            compiled.envelope.options.session_timezone.as_deref(),
            Some("America/New_York")
        );

        // Heterogeneous multi-input scan (Parquet + Remote) lowers via PlanNode::Union.
        let mut read = analyze_with_conf("SELECT id FROM range(1)", &[]);
        read.plan.input = Input::Leaf(Leaf::Scan(Scan {
            inputs: vec![
                ScanInput::NativeCall {
                    function: NativeFunction::ReadParquet,
                    path: "/tmp/a.parquet".into(),
                    known_empty: false,
                },
                ScanInput::Remote(target),
            ]
            .into(),
            guards: vec![
                ExecutionGuard::RemoteSchema(guard.clone()),
                ExecutionGuard::RemoteSchema(guard),
            ]
            .into(),
            columns: vec![ScanColumn {
                id: 1,
                ty: T::Long,
                names: vec![Some("id".into()), Some("id".into())].into(),
                indices: vec![Some(0), Some(0)].into(),
            }],
            row_anchor: None,
            bounds: None,
        }));
        read.plan.output[0].nullable = true;
        let compiled = compile_embedded(read, &AtomicBool::new(false)).unwrap();
        assert_eq!(compiled.local_scans, 1);
        assert_eq!(compiled.remote_scans.len(), 1);
        assert_eq!(compiled.remote_scans[0].guard_index, 1);
        assert!(
            compiled
                .envelope
                .nodes
                .iter()
                .any(|n| matches!(n, PlanNode::Union { inputs } if inputs.len() == 2))
        );
    }

    #[test]
    fn bug8_local_import_normalization_and_remote_upload_staging() {
        let make_nested_float_ipc = |vals: Vec<f64>| -> Vec<u8> {
            let mut builder = ListBuilder::new(Float64Builder::new());
            for v in vals {
                builder.values().append_value(v);
            }
            builder.append(true);
            let list = builder.finish();
            let s = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "a",
                list.data_type().clone(),
                true,
            )]));
            let batch = RecordBatch::try_new(s.clone(), vec![Arc::new(list)]).unwrap();
            let mut bytes = Vec::new();
            let mut w = StreamWriter::try_new(&mut bytes, &s).unwrap();
            w.write(&batch).unwrap();
            w.finish().unwrap();
            bytes
        };

        // Nested NaN -> U-nested-nonfinite.
        let nan_import = Import {
            data: Some(make_nested_float_ipc(vec![f64::NAN])),
            fields: vec![IrField {
                name: "a".into(),
                ty: SparkType::Array(Box::new(SparkType::Double), true),
                nullable: true,
            }],
        };
        let err = normalize_import(&nan_import, &AtomicBool::new(false)).unwrap_err();
        assert!(err.message().contains("[U-nested-nonfinite]"), "{err}");

        // Nested -0.0 -> U-signed-zero.
        let neg_zero_import = Import {
            data: Some(make_nested_float_ipc(vec![-0.0])),
            fields: vec![IrField {
                name: "a".into(),
                ty: SparkType::Array(Box::new(SparkType::Double), true),
                nullable: true,
            }],
        };
        let err = normalize_import(&neg_zero_import, &AtomicBool::new(false)).unwrap_err();
        assert!(err.message().contains("[U-signed-zero]"), "{err}");

        // Pre-cancelled flag returns Code::Cancelled.
        let err = normalize_import(&neg_zero_import, &AtomicBool::new(true)).unwrap_err();
        assert_eq!(err.code(), tonic::Code::Cancelled);

        // Query-wide > 64 MiB raw import cap.
        let half = add_import_bytes(
            0,
            &Import {
                data: Some(vec![0u8; MAX_IMPORT_BYTES / 2]),
                fields: vec![],
            },
        )
        .unwrap();
        let full = add_import_bytes(
            half,
            &Import {
                data: Some(vec![0u8; MAX_IMPORT_BYTES / 2]),
                fields: vec![],
            },
        )
        .unwrap();
        let err = add_import_bytes(
            full,
            &Import {
                data: Some(vec![0u8; 1]),
                fields: vec![],
            },
        )
        .unwrap_err();
        assert!(err.message().contains("[U-local]"), "{err}");

        // Large (> 10 MiB) remote LocalRelation stages into `pending_uploads` with `UploadRef`,
        // while Embedded uses `InlineArrow` directly.
        let big_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "v",
            ArrowType::Int64,
            false,
        )]));
        // 1,400,000 * 8 bytes = 11.2 MiB > 10 MiB threshold.
        let big_batch = RecordBatch::try_new(
            big_schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values(0..1_400_000i64))],
        )
        .unwrap();
        let mut big_ipc = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut big_ipc, &big_schema).unwrap();
            w.write(&big_batch).unwrap();
            w.finish().unwrap();
        }
        assert!(big_ipc.len() > REMOTE_INLINE_MAX_BYTES);
        let local_plan = Plan::new(Node::LocalRelation {
            data: Some(big_ipc),
            schema: Some(vec![IrField {
                name: "v".into(),
                ty: SparkType::Long,
                nullable: false,
            }]),
        });
        let read =
            crate::analyze::analyze(local_plan, &Snapshot::default(), &HashMap::new()).unwrap();

        let remote_compiled =
            compile(read.clone(), Transport::Remote, &AtomicBool::new(false)).unwrap();
        assert_eq!(remote_compiled.pending_uploads.len(), 1);
        assert_eq!(remote_compiled.pending_uploads[0].0, 0);
        assert_eq!(
            remote_compiled.envelope.scans[0],
            ScanBinding::UploadRef {
                upload_id: String::new()
            }
        );

        let embedded_compiled = compile_embedded(read, &AtomicBool::new(false)).unwrap();
        assert!(embedded_compiled.pending_uploads.is_empty());
        assert!(matches!(
            embedded_compiled.envelope.scans[0],
            ScanBinding::InlineArrow { .. }
        ));
    }

    #[test]
    fn budget_linear_chains_deep_trees_and_nested_filter_order() {
        // Oversized literal hits U-expansion before execution.
        let sql = format!("SELECT '{}'", "x".repeat(1 << 20));
        let err = compile_sql(&sql, &[]).unwrap_err();
        assert!(err.message().contains("[U-expansion]"), "{err}");

        // Shared alias chains stay linear in node/expr count.
        for mut seed in 1..=8u32 {
            let mut sql = "SELECT id AS x FROM range(1,3)".to_string();
            for _ in 0..12 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let op = ["+", "-", "*", "DIV"][(seed >> 30) as usize];
                sql = format!("SELECT x {op} x AS x FROM ({sql})");
            }
            let compiled = compile_sql(&sql, &[]).unwrap();
            assert!(
                compiled.envelope.nodes.len() < 128 && compiled.envelope.exprs.len() < 512,
                "nodes={} exprs={}",
                compiled.envelope.nodes.len(),
                compiled.envelope.exprs.len()
            );
        }

        // CASE prefixes stay linear in relational nodes and non-passthrough expressions.
        let count_for = |n: usize| {
            let cases = (0..n)
                .map(|i| format!("WHEN id={i} THEN 1 DIV (id+1) "))
                .collect::<String>();
            let sql = format!("SELECT CASE {cases} ELSE 0 END FROM range(2)");
            let c = compile_sql(&sql, &[]).unwrap();
            let non_col_exprs = c
                .envelope
                .exprs
                .iter()
                .filter(|e| !matches!(e, ExprNode::Column { .. }))
                .count();
            (c.envelope.nodes.len(), non_col_exprs)
        };
        let (n8, e8) = count_for(8);
        let (n32, e32) = count_for(32);
        assert!(n32 < 5 * n8 && e32 < 5 * e8, "({n8},{e8}) vs ({n32},{e32})");

        // Nested fallible filter order preserved (inner fallible filter runs before outer filter).
        for sql in [
            "SELECT id FROM (SELECT id FROM range(4) WHERE 10 DIV id > 3) WHERE id > 0",
            "SELECT id FROM (SELECT id FROM range(4) WHERE 10 DIV id > 3 ORDER BY id) WHERE id > 0",
        ] {
            let err = run_plan_sql(sql, &[]).expect_err(sql);
            assert_eq!(err.condition, "DIVIDE_BY_ZERO", "{sql}: {err:?}");
        }

        // Physical & schema helpers and CompiledPlan fields match every Spark type cleanly.
        assert_eq!(physical(&T::Null), Phys::Int32);
        assert_eq!(physical(&T::Long), Phys::Int64);
        assert_eq!(physical(&T::Decimal(10, 2)), Phys::Decimal(10, 2));
        assert_eq!(physical(&T::Array(Box::new(T::Int), true)), Phys::Variant);
        let read = analyze_with_conf("SELECT id, CAST(id AS STRING) s FROM range(1)", &[]);
        let s = schema(&read).unwrap();
        assert_eq!(s.fields().len(), 2);
        assert_eq!(s.field(0).name(), "id");
        assert_eq!(s.field(1).name(), "s");
        let compiled = compile_embedded(read, &AtomicBool::new(false)).unwrap();
        assert_eq!(compiled.schema, s);
        assert_eq!(compiled.physical, vec![Phys::Int64, Phys::Utf8]);
    }
}
