//! Direct lowering from placed `goose-connect` logical plans ([`logical::Read`])
//! into versioned flat-indexed [`goose_plan::PlanEnvelope`] payloads.
//!
//! Preserves Spark demand-based guard semantics from [`crate::analyze::place`]
//! while emitting flat `goose-plan` IR and native Spark scalar/aggregate kernels.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::{Int64Array, RecordBatch};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema, SchemaRef};
use goose_plan::{
    ExprId, ExprNode, MAX_PLAN_EXPRS, MAX_PLAN_NODES, MAX_PLAN_SCANS, NodeId,
    PLAN_PROTOCOL_VERSION, PlanAggExpr, PlanBinaryOp, PlanCteDef, PlanCteId, PlanEnvelope,
    PlanExternalFunc, PlanField, PlanFloat32, PlanFloat64, PlanGroupExpr, PlanJoinKind,
    PlanLiteral, PlanNode, PlanOptions, PlanRangeFrameBound, PlanRangeOffset, PlanRowFrameBound,
    PlanSortExpr, PlanType, PlanUnaryOp, PlanWindowExpr, PlanWindowFrame, ProjectItem,
    ScanBinding,
};
use tonic::Status;

use crate::backend::ExecutionGuard;
#[cfg(test)]
use crate::errors::SparkError;
use crate::errors::SparkErrorSite;
use crate::ir::{DataType as T, Literal as L};
use crate::logical::{
    self, AggCall, AggFunc, Attr, Binding, Budget, CteId, Expr, Id, Import, Input, JoinCond,
    JoinKind, Kind, Leaf, Mode, Op, Ordinal, RangeBound, RangeOffset, Read, RowBound, SetOp,
    SetOrder, SortKey, Stage, WindowCall, WindowFrame, WindowFunc, WindowSortKey,
};
use crate::scalar::{Func, Test, Tpl};
use crate::sources::{NativeFunction, RemoteTarget, Scan, ScanInput};
use crate::spark_kernels::{
    AnsiPayload, ArrayExtractMode, ArrayExtractPayload, ArrayInsertPayload,
    ArrayStructExtractPayload, BRoundPayload, BarrierPayload, BitGetPayload, CaseConvertPayload,
    CastDateTsPayload, CastIntervalToNumPayload, CastNumToIntervalPayload, CastStrDecPayload,
    CastStrIntervalPayload, CastStrTimePayload, CastStrTsPayload, CastTimeDecimalPayload,
    CastTimeIntPayload, CastTimeTsPayload, CastTsTimePayload, CastTsTzPayload, CeilFloorPayload,
    CollectionSizePayload, ComplexWidenPayload, ConvPayload, CreateMapPayload, DateFormatPayload,
    DatePartField, DatePartPayload, ILikePayload, IntervalArithPayload, IntervalEndPayload,
    IntervalFamily, IntervalFamilyPayload, IntervalIntDivPayload, IntervalNumTarget,
    IntervalRangePayload, KERNEL_VERSION, LegacyNarrowPayload, LikePayload, MakeTimePayload,
    MakeTimestampDateTimePayload, MakeTimestampPayload, MapExtractPayload, MapSortPayload,
    MaskPayload, ParseDtPatternPayload, ParseDtReturnKind, PhysTypeTag, RaiseErrorPayload,
    Draw, Layout, RandomPayload, SPARK_NAMESPACE, SortArrayPayload, SparkAggMode, SparkAggPayload,
    SparkFirstLastPayload, SparkIntervalAggPayload, StrLenMode, StrLenPayload,
    StructExtractPayload, TimeFormatPayload, TimeFromUnit, TimeFromUnitsPayload, TimePartField, TimePartPayload, TimeToUnit, TimeToUnitsPayload, TimestampUnitPayload,
    ToBinaryPayload, ToCharNumPayload, ToTimePayload, TrimMode, TrimPayload, TryPayload,
    FromJsonPayload, JsonInferOptions, JsonScannerOpts, SchemaOfJsonPayload, ToJsonPayload,
    UnixEpochPayload, UnixEpochUnit, format_raise_param, resolve_spark_zone,
};
use crate::spark_kernels::{CollationKeyPayload, KeyCollation};
use crate::types::Phys;

/// Query-wide cap on `LocalRelation` raw Arrow IPC bytes, matching the per-upload cap.
pub(crate) const MAX_IMPORT_BYTES: usize = 64 << 20;

/// Row and encoded-byte bounds below which safe primitive remote `LocalRelation` imports
/// are inlined as `ScanBinding::InlineArrow` instead of staged via `/api/v1/uploads`.
use crate::spark_kernels::NANOS_CARRIER_PRECISION;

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
    /// Deduplicated Arrow physical output schema (nested duplicate struct field names suffixed `_0, _1`).
    pub schema: SchemaRef,
    /// Spark Connect logical output schema (preserving original duplicate struct field names).
    #[cfg_attr(not(test), allow(dead_code))]
    pub logical_schema: SchemaRef,
    /// Resolved Spark IR output fields (source of truth for Connect protobuf schema).
    pub output_fields: Vec<crate::ir::Field>,
    pub physical: Vec<Phys>,
    pub guards: Vec<ExecutionGuard>,
    pub remote_scans: Vec<RemoteScanRef>,
    pub local_scans: usize,
    /// Remote `LocalRelation` imports that exceed the bounded inline policy (`<= 32` rows,
    /// `<= 8 KiB`, safe finite primitives) and are uploaded by `remote.rs` via
    /// `POST /api/v1/uploads` and patched into `ScanBinding::UploadRef { upload_id }` by `scan_id`.
    pub pending_uploads: Vec<(u32, Import)>,
}

/// Returns the resolved Spark IR output fields for a [`Read`].
pub fn output_fields(read: &Read) -> Vec<crate::ir::Field> {
    read.plan
        .output
        .iter()
        .map(|a| crate::ir::Field {
            name: a.name.clone(),
            ty: a.ty.clone(),
            nullable: a.nullable,
        })
        .collect()
}

/// Derives the Spark Connect logical output schema for a resolved [`Read`].
pub fn schema(read: &Read) -> Result<SchemaRef, Status> {
    let fields = read
        .plan
        .output
        .iter()
        .map(|a| crate::types::to_arrow_field(&a.name, &a.ty, a.nullable, &read.rules.ctx.tz))
        .collect::<Result<Vec<_>, Status>>()?;
    Ok(Arc::new(ArrowSchema::new(fields)))
}

/// Derives the deduplicated Arrow physical output schema for a resolved [`Read`].
pub fn physical_schema(read: &Read) -> Result<SchemaRef, Status> {
    let fields = read
        .plan
        .output
        .iter()
        .map(|a| crate::types::to_arrow_field_physical(&a.name, &a.ty, a.nullable, &read.rules.ctx.tz))
        .collect::<Result<Vec<_>, Status>>()?;
    Ok(Arc::new(ArrowSchema::new(fields)))
}

fn phys_type_tag(ty: &T) -> PhysTypeTag {
    match ty {
        T::Null => PhysTypeTag::Null,
        T::Boolean => PhysTypeTag::Boolean,
        T::Byte => PhysTypeTag::Int8,
        T::Short => PhysTypeTag::Int16,
        T::Int | T::YearMonthInterval(..) => PhysTypeTag::Int32,
        T::Long | T::DayTimeInterval(..) | T::Time(..) => PhysTypeTag::Int64,
        T::TimestampNanos { .. } => PhysTypeTag::Decimal(NANOS_CARRIER_PRECISION, 0),
        T::Float => PhysTypeTag::Float32,
        T::Double => PhysTypeTag::Float64,
        T::Decimal(p, s) => PhysTypeTag::Decimal(*p, *s),
        T::String | T::CollatedString(_) => PhysTypeTag::Utf8,
        T::Binary | T::CalendarInterval => PhysTypeTag::Binary,
        T::Date => PhysTypeTag::Date32,
        T::Timestamp | T::TimestampNtz => PhysTypeTag::TimestampMicros,
        T::Array(..) | T::Map(..) | T::Struct(_) => PhysTypeTag::Variant,
    }
}

/// Maps a Spark logical type [`T`] to its GooseDB physical column type [`Phys`].
pub fn physical(ty: &T) -> Phys {
    match ty {
        T::Null | T::Int | T::YearMonthInterval(..) => Phys::Int32,
        T::Boolean => Phys::Boolean,
        T::Byte => Phys::Int8,
        T::Short => Phys::Int16,
        T::Long | T::DayTimeInterval(..) | T::Time(..) => Phys::Int64,
        T::TimestampNanos { .. } => Phys::Decimal(NANOS_CARRIER_PRECISION, 0),
        T::Float => Phys::Float32,
        T::Double => Phys::Float64,
        T::Decimal(p, s) => Phys::Decimal(*p, *s),
        T::String | T::CollatedString(_) => Phys::Utf8,
        T::Binary | T::CalendarInterval => Phys::Binary,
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

    let logical_schema = schema(&read)?;
    let out_schema = physical_schema(&read)?;
    let out_fields = output_fields(&read);
    let out_physical: Vec<Phys> = read.plan.output.iter().map(|a| physical(&a.ty)).collect();
    let variant_wire_format = out_physical
        .contains(&Phys::Variant)
        .then_some(goose_plan::PlanVariantWireFormat::Binary);

    let session_timezone = goose_function::temporal::validate_time_zone(&read.rules.ctx.tz)
        .is_ok()
        .then(|| read.rules.ctx.tz.to_string());
    let statement_timestamp_micros = Some(read.rules.ctx.now);

    let insert_map_sort_in_distinct = read.rules.ctx.insert_map_sort_in_distinct_aggregates;
    let mut builder = PlanBuilder {
        nodes: Vec::new(),
        exprs: Vec::new(),
        scans: Vec::new(),
        imports: read.imports.into_iter().map(Some).collect(),
        transport,
        cancelled,
        budget: read.budget,
        guards: Vec::new(),
        remote_scans: Vec::new(),
        local_scans: 0,
        pending_uploads: Vec::new(),
        import_bytes: 0,
        insert_map_sort_in_distinct,
        enforce_contract: false,
        outer_envs: Vec::new(),
        guard_aliases: HashMap::new(),
        true_guards_of: HashMap::new(),
        inlined_guards: HashMap::new(),
        fallible_ids: HashSet::new(),
        cte_fallible_cols: HashMap::new(),
        next_hoist_id: DUMMY_ROW_ID - 1,
        single_row_draws: false,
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
                variant_wire_format,
            },
        },
        transport,
        schema: out_schema,
        logical_schema,
        output_fields: out_fields,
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

/// Internal sentinel slot ID reserved for the dummy row-count column emitted by
/// zero-column scans and empty leaves so `env.len()` always matches the exact
/// physical column width of the underlying `PlanNode`.
const DUMMY_ROW_ID: Id = u32::MAX;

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
    CteDef,
    Subquery,
}

struct PlanBuilder<'a> {
    nodes: Vec<PlanNode>,
    exprs: Vec<ExprNode>,
    scans: Vec<ScanBinding>,
    imports: Vec<Option<Import>>,
    transport: Transport,
    cancelled: &'a AtomicBool,
    budget: Budget,
    guards: Vec<ExecutionGuard>,
    remote_scans: Vec<RemoteScanRef>,
    local_scans: usize,
    pending_uploads: Vec<(u32, Import)>,
    import_bytes: usize,
    insert_map_sort_in_distinct: bool,
    enforce_contract: bool,
    /// Stack of enclosing operator schemas for lowering `Kind::OuterRef`.
    outer_envs: Vec<Vec<SlotEntry>>,
    /// Elided `Test::True` guard-prefix slots (`p_id -> target_id`) for the current stage.
    guard_aliases: HashMap<Id, Id>,
    /// Transitive `Test::True` guards guaranteed by each slot in the current stage.
    true_guards_of: HashMap<Id, HashSet<Id>>,
    /// Single-use infallible `Test::True` guard slots inlined into their immediate consumer.
    inlined_guards: HashMap<Id, Expr>,
    /// Globally unique column `Id`s whose values come from a non-subquery fallible expression
    /// or potentially overflowing ANSI aggregate (propagated across CTE/Set/Join boundaries).
    fallible_ids: HashSet<Id>,
    /// Per-CTE output fallibility bitmap (`cte_id -> vec![col_is_fallible]`) for inlined CTEs.
    cte_fallible_cols: HashMap<CteId, Vec<bool>>,
    /// Descending synthetic slot IDs for hoisted `InSubquery` LHS projections.
    next_hoist_id: Id,
    /// The op being lowered sees at most one row of a `OneRowRelation`, a one-row `VALUES` or
    /// a global aggregate (followed only by projections and filters).
    single_row_draws: bool,
}

impl PlanBuilder<'_> {
    fn alloc_hoist_id(&mut self) -> Id {
        let id = self.next_hoist_id;
        self.next_hoist_id = self.next_hoist_id.saturating_sub(1);
        id
    }

    /// Materializes non-column `Kind::InSubquery` LHS expressions (such as `spark.map_keys@1(m)`)
    /// into a pre-`Project` on `node` so GooseDB's decorrelator sees a plain `Column` as the
    /// `HashJoin`/`LeftMarkJoin` equi-join key (GooseDB forbids `ExternalScalar` in join keys).
    fn hoist_in_subquery_lhs(
        &mut self,
        node: &mut NodeId,
        env: &mut Vec<SlotEntry>,
        expr: &Expr,
    ) -> Result<Option<Expr>, Status> {
        fn has_hoistable(e: &Expr, bound: &mut Vec<Id>) -> bool {
            match &e.kind {
                Kind::InSubquery { expr: lhs, .. } => {
                    let mut refs = HashSet::new();
                    lhs.refs(&mut refs);
                    let uses_bound = bound.iter().any(|b| refs.contains(b));
                    (!matches!(lhs.kind, Kind::Ref(_) | Kind::Lit(_))
                        && !lhs.fallible()
                        && !uses_bound)
                        || has_hoistable(lhs, bound)
                }
                Kind::Call(_, args) => args.iter().any(|a| has_hoistable(a, bound)),
                Kind::Guard(_, _, body) => has_hoistable(body, bound),
                Kind::With(id, val, body) => {
                    if has_hoistable(val, bound) {
                        return true;
                    }
                    bound.push(*id);
                    let r = has_hoistable(body, bound);
                    bound.pop();
                    r
                }
                _ => false,
            }
        }
        if !has_hoistable(expr, &mut Vec::new()) {
            return Ok(None);
        }
        fn hoist_one(
            pb: &mut PlanBuilder<'_>,
            node: &mut NodeId,
            env: &mut Vec<SlotEntry>,
            lexpr: Expr,
        ) -> Result<Expr, Status> {
            let id = pb.alloc_hoist_id();
            if expr_refs_any(&lexpr, &pb.fallible_ids) {
                pb.fallible_ids.insert(id);
            }
            let mut items = Vec::with_capacity(env.len() + 1);
            let mut next_env = Vec::with_capacity(env.len() + 1);
            for (idx, slot) in env.iter().enumerate() {
                let col_expr = pb.push_col_index(idx)?;
                items.push(ProjectItem {
                    expr: col_expr,
                    alias: slot.name.clone(),
                });
                next_env.push(slot.clone());
            }
            let expr_id = pb.lower_expr(&lexpr, env)?;
            let alias = format!("_insub_lhs_{id}");
            items.push(ProjectItem {
                expr: expr_id,
                alias: alias.clone(),
            });
            let ty = lexpr.ty.clone();
            let nullable = lexpr.nullable;
            next_env.push(SlotEntry {
                id,
                name: alias,
                ty: ty.clone(),
            });
            *node = pb.push_node(PlanNode::Project { input: *node, items })?;
            *env = next_env;
            Ok(Expr {
                kind: Kind::Ref(id),
                ty,
                nullable,
            })
        }
        fn rewrite(
            pb: &mut PlanBuilder<'_>,
            node: &mut NodeId,
            env: &mut Vec<SlotEntry>,
            e: &Expr,
            bound: &mut Vec<Id>,
            did_hoist: &mut bool,
        ) -> Result<Expr, Status> {
            match &e.kind {
                Kind::InSubquery {
                    expr: lhs,
                    subquery,
                    negated,
                    outer_refs,
                    body_fallible,
                } => {
                    let lhs_rw = rewrite(pb, node, env, lhs, bound, did_hoist)?;
                    let mut refs = HashSet::new();
                    lhs_rw.refs(&mut refs);
                    let uses_bound = bound.iter().any(|b| refs.contains(b));
                    let new_lhs = if !matches!(lhs_rw.kind, Kind::Ref(_) | Kind::Lit(_))
                        && !lhs_rw.fallible()
                        && !uses_bound
                    {
                        *did_hoist = true;
                        hoist_one(pb, node, env, lhs_rw)?
                    } else {
                        lhs_rw
                    };
                    Ok(Expr {
                        kind: Kind::InSubquery {
                            expr: Box::new(new_lhs),
                            subquery: subquery.clone(),
                            negated: *negated,
                            outer_refs: outer_refs.clone(),
                            body_fallible: *body_fallible,
                        },
                        ty: e.ty.clone(),
                        nullable: e.nullable,
                    })
                }
                Kind::Call(b, args) => {
                    let mut new_args = Vec::with_capacity(args.len());
                    for a in args {
                        new_args.push(rewrite(pb, node, env, a, bound, did_hoist)?);
                    }
                    Ok(Expr {
                        kind: Kind::Call(b.clone(), new_args),
                        ty: e.ty.clone(),
                        nullable: e.nullable,
                    })
                }
                Kind::Guard(gid, test, body) => {
                    let b = rewrite(pb, node, env, body, bound, did_hoist)?;
                    Ok(Expr {
                        kind: Kind::Guard(*gid, *test, Box::new(b)),
                        ty: e.ty.clone(),
                        nullable: e.nullable,
                    })
                }
                Kind::With(wid, val, body) => {
                    let v = rewrite(pb, node, env, val, bound, did_hoist)?;
                    bound.push(*wid);
                    let b = rewrite(pb, node, env, body, bound, did_hoist)?;
                    bound.pop();
                    Ok(Expr {
                        kind: Kind::With(*wid, Box::new(v), Box::new(b)),
                        ty: e.ty.clone(),
                        nullable: e.nullable,
                    })
                }
                _ => Ok(e.clone()),
            }
        }
        let mut did_hoist = false;
        let rewritten = rewrite(self, node, env, expr, &mut Vec::new(), &mut did_hoist)?;
        Ok(did_hoist.then_some(rewritten))
    }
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

    fn build_balanced_and(&mut self, exprs: &[ExprId]) -> Result<ExprId, Status> {
        match exprs {
            [] => Err(Status::internal("empty fused filter conjunct list")),
            [single] => Ok(*single),
            _ => {
                let mid = exprs.len() / 2;
                let left = self.build_balanced_and(&exprs[..mid])?;
                let right = self.build_balanced_and(&exprs[mid..])?;
                self.push_expr(ExprNode::Binary {
                    left,
                    op: PlanBinaryOp::And,
                    right,
                })
            }
        }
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

    fn push_col_index(&mut self, index: usize) -> Result<ExprId, Status> {
        let index = u32::try_from(index)
            .map_err(|_| Status::internal("column index exceeds u32"))?;
        self.push_expr(ExprNode::Column { index })
    }

    fn push_col(&mut self, env: &[SlotEntry], id: Id) -> Result<ExprId, Status> {
        let idx = env
            .iter()
            .rposition(|slot| slot.id == id)
            .ok_or_else(|| Status::internal(format!("unresolved column id _{id}")))?;
        self.push_col_index(idx)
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
                        Input::WithCtes {
                            ctes,
                            body,
                            columns,
                            ..
                        } => {
                            let prev_cte_fallible = self.cte_fallible_cols.clone();
                            let mut lowered_ctes = Vec::with_capacity(ctes.len());
                            for cte in ctes {
                                let (cte_node, _) =
                                    self.lower_stage(&cte.plan, depth + 1, StageTarget::CteDef)?;
                                let flags: Vec<bool> = cte
                                    .plan
                                    .output
                                    .iter()
                                    .map(|a| self.fallible_ids.contains(&a.id))
                                    .collect();
                                self.cte_fallible_cols.insert(cte.id, flags);
                                lowered_ctes.push(PlanCteDef {
                                    id: PlanCteId(cte.id),
                                    plan: cte_node,
                                    materialized: cte.materialized,
                                });
                            }
                            let (body_node, body_env) =
                                self.lower_stage(body, depth + 1, StageTarget::CteDef)?;
                            self.cte_fallible_cols = prev_cte_fallible;
                            for (attr, body_attr) in columns.iter().zip(&body.output) {
                                if self.fallible_ids.contains(&body_attr.id) {
                                    self.fallible_ids.insert(attr.id);
                                }
                            }
                            let with_node = self.push_node(PlanNode::WithCtes {
                                ctes: lowered_ctes,
                                body: body_node,
                            })?;
                            let mapped_env: Vec<SlotEntry> = columns
                                .iter()
                                .zip(body_env)
                                .map(|(attr, slot)| SlotEntry {
                                    id: attr.id,
                                    name: slot.name,
                                    ty: attr.ty.clone(),
                                })
                                .collect();
                            completed = Some(self.finish_stage(
                                stage,
                                target,
                                with_node,
                                mapped_env,
                                false,
                            )?);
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
                    if let Input::Set {
                        left,
                        right,
                        columns,
                        ..
                    } = &stage.input
                    {
                        for (col, (la, ra)) in
                            columns.iter().zip(left.output.iter().zip(&right.output))
                        {
                            if self.fallible_ids.contains(&la.id)
                                || self.fallible_ids.contains(&ra.id)
                            {
                                self.fallible_ids.insert(col.id);
                            }
                        }
                    }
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
                        left,
                        right,
                        on,
                        filter,
                        columns,
                        split,
                        ..
                    } = &stage.input
                    else {
                        return Err(Status::internal("expected join stage input"));
                    };
                    for (col, la) in columns[..*split].iter().zip(&left.output) {
                        if self.fallible_ids.contains(&la.id) {
                            self.fallible_ids.insert(col.id);
                        }
                    }
                    for (col, ra) in columns[*split..].iter().zip(&right.output) {
                        if self.fallible_ids.contains(&ra.id) {
                            self.fallible_ids.insert(col.id);
                        }
                    }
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
        node: NodeId,
        env: Vec<SlotEntry>,
        has_ordinal: bool,
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {
        let opt = compute_redundant_guard_aliases(stage);
        let prev_aliases = std::mem::replace(&mut self.guard_aliases, opt.aliases);
        let prev_true_guards = std::mem::replace(&mut self.true_guards_of, opt.true_guards_of);
        let prev_inlined = std::mem::replace(&mut self.inlined_guards, opt.inlined_guards);
        let prev_single_row = self.single_row_draws;
        let result = self.finish_stage_inner(stage, target, node, env, has_ordinal);
        self.single_row_draws = prev_single_row;
        self.guard_aliases = prev_aliases;
        self.true_guards_of = prev_true_guards;
        self.inlined_guards = prev_inlined;
        result
    }

    fn finish_stage_inner(
        &mut self,
        stage: &Stage,
        target: StageTarget<'_>,
        mut node: NodeId,
        mut env: Vec<SlotEntry>,
        mut has_ordinal: bool,
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {

        // Compute backward liveness across stage.ops so deep chained projections stay O(N)
        // instead of carrying dead columns quadratically.
        let mut live_after = compute_live_after(stage, target);
        if !self.guard_aliases.is_empty() || !self.inlined_guards.is_empty() {
            for live in &mut live_after {
                let mut extra = HashSet::new();
                for id in live.iter() {
                    if let Some(&t) = self.guard_aliases.get(id) {
                        extra.insert(t);
                    }
                    if let Some(inlined) = self.inlined_guards.get(id) {
                        inlined.refs(&mut extra);
                    }
                }
                // Also resolve any guard alias inside inlined refs.
                let extra_aliases: Vec<Id> = extra
                    .iter()
                    .filter_map(|id| self.guard_aliases.get(id).copied())
                    .collect();
                live.extend(extra);
                live.extend(extra_aliases);
            }
        }

        let mut seen_fallible_slot = false;
        let mut barrier_filter_col: Option<Id> = None;
        let mut barrier_seq: u32 = 0;
        let mut agg_group_key_ids: HashSet<Id> = HashSet::new();
        let mut agg_stages = stage.aggregates.iter();
        let has_later_filter_in_segment = |start: usize| -> bool {
            for op in &stage.ops[start..] {
                match op {
                    Op::Filter(_) => return true,
                    Op::Aggregate { .. } | Op::Window { .. } | Op::Limit { .. } => return false,
                    _ => {}
                }
            }
            false
        };
        let is_pure_group_key_expr = |expr: &Expr, gk: &HashSet<Id>| -> bool {
            if gk.is_empty()
                || expr.fallible()
                || expr.has_subquery()
                || expr.produces_draw()
                || !crate::analyze::place::is_native_pushable_over(expr, gk)
            {
                return false;
            }
            let mut refs = HashSet::new();
            expr.refs(&mut refs);
            !refs.is_empty() && refs.iter().all(|id| gk.contains(id))
        };
        // Spark evaluates a one-row source in partition 0; only rows before any
        // Aggregate/Window/Sort/Limit (which may repartition) keep that guarantee.
        // A global aggregate's single row is in partition 0 too.
        let single_row_source = match &stage.input {
            Input::Leaf(Leaf::One) => true,
            Input::Leaf(Leaf::Values { rows, .. }) => rows.len() == 1,
            _ => false,
        };
        let mut op_idx = 0usize;
        while op_idx < stage.ops.len() {
            self.single_row_draws = single_row_source
                && stage.ops[..op_idx].iter().all(|op| matches!(op, Op::Let(_) | Op::Filter(_)))
                || crate::analyze::place::after_global_aggregate(&stage.ops[..op_idx]);
            if let Op::Let(Binding::Slot { id, .. }) = &stage.ops[op_idx]
                && (self.guard_aliases.contains_key(id) || self.inlined_guards.contains_key(id))
            {
                op_idx += 1;
                continue;
            }
            // Fuse a contiguous run of pure, infallible single-use filter predicate slots
            // (including `Kind::Guard(prev, Test::True, body)` chains emitted by `place.rs` for
            // multi-conjunct `WHERE` clauses) into batched helper `Project`s + a single
            // `PlanNode::Filter`. This keeps wide `WHERE` chains well under `MAX_PLAN_DEPTH`.
            //
            // Before any fallible slot or fallible input column reference (e.g. an inlined CTE's
            // fallible output), emit a flat balanced `AND` tree so GooseDB can push leading
            // predicates down and decorrelate subqueries. Directly after `Op::Aggregate`,
            // partition pure grouping-key `HAVING` conjuncts first (matching Spark
            // `PushPredicateThroughAggregate`) so GooseDB `push.rs:607-639` pushes them below
            // `Aggregate`. Starting at the first conjunct after `seen_fallible_slot` OR the first
            // conjunct that references a fallible column, preserve left-to-right short-circuit
            // order via `CASE WHEN head THEN tail ELSE FALSE END` so GooseDB `push.rs:248` /
            // `inline_cte.rs` can never hoist a later conjunct ahead of an earlier fallible eval.
            if let Some(fused) = try_fuse_infallible_filter_chain(
                &stage.ops,
                op_idx,
                &live_after,
                &self.guard_aliases,
                &self.inlined_guards,
            ) {
                let had_helper_batches = !fused.helper_batches.is_empty();
                let was_seen_fallible = seen_fallible_slot;
                for batch in fused.helper_batches {
                    let mut items = Vec::with_capacity(env.len() + batch.len());
                    let mut next_env = Vec::with_capacity(env.len() + batch.len());
                    for (idx, slot) in env.iter().enumerate() {
                        let col_expr = self.push_col_index(idx)?;
                        items.push(ProjectItem {
                            expr: col_expr,
                            alias: slot.name.clone(),
                        });
                        next_env.push(slot.clone());
                    }
                    for (id, expr) in batch {
                        if (expr.fallible() && !expr.has_subquery())
                            || expr_refs_any(expr, &self.fallible_ids)
                        {
                            self.fallible_ids.insert(id);
                        } else if is_pure_group_key_expr(expr, &agg_group_key_ids) {
                            agg_group_key_ids.insert(id);
                        }
                        let expr_id = self.lower_expr(expr, &env)?;
                        let alias = format!("_{id}");
                        items.push(ProjectItem {
                            expr: expr_id,
                            alias: alias.clone(),
                        });
                        next_env.push(SlotEntry {
                            id,
                            name: alias,
                            ty: expr.ty.clone(),
                        });
                    }
                    node = self.push_node(PlanNode::Project { input: node, items })?;
                    env = next_env;
                }
                let mut raw_conjs = Vec::with_capacity(fused.conjuncts.len());
                for conj in fused.conjuncts {
                    let touches = match &conj {
                        FusedConjunct::Col(id) => self.fallible_ids.contains(id),
                        FusedConjunct::Expr(expr) => expr_refs_any(expr, &self.fallible_ids),
                    };
                    let is_group_key_only = !touches
                        && !agg_group_key_ids.is_empty()
                        && match &conj {
                            FusedConjunct::Col(id) => agg_group_key_ids.contains(id),
                            FusedConjunct::Expr(expr) => {
                                is_pure_group_key_expr(expr, &agg_group_key_ids)
                            }
                        };
                    let eid = match conj {
                        FusedConjunct::Col(id) => self.push_col(&env, id)?,
                        FusedConjunct::Expr(expr) => self.lower_expr(expr, &env)?,
                    };
                    raw_conjs.push((eid, touches, is_group_key_only));
                }
                // Directly over `Op::Aggregate` (across any number of post-agg filters and
                // pure infallible projections, until a fallible `Let`, `Sort`, `Limit`, or
                // `Window` clears `agg_group_key_ids`), keep pure grouping-key predicates
                // pushable below `Aggregate` just like Spark `CombineFilters` +
                // `PushPredicateThroughAggregate` (`Optimizer.scala:2338, 2587`).
                let mut stacked_gk_pred: Option<ExprId> = None;
                if was_seen_fallible && raw_conjs.iter().any(|&(_, _, gk)| gk) {
                    let gk_ids: Vec<ExprId> = raw_conjs
                        .iter()
                        .filter(|&&(_, _, gk)| gk)
                        .map(|&(e, _, _)| e)
                        .collect();
                    let gk_pred = self.build_balanced_and(&gk_ids)?;
                    raw_conjs.retain(|&(_, _, gk)| !gk);
                    if raw_conjs.is_empty() {
                        node = self.push_node(PlanNode::Filter {
                            input: node,
                            predicate: gk_pred,
                        })?;
                        op_idx = fused.next_idx;
                        continue;
                    }
                    stacked_gk_pred = Some(gk_pred);
                } else if !was_seen_fallible && raw_conjs.iter().any(|&(_, _, gk)| gk) {
                    let mut ordered = Vec::with_capacity(raw_conjs.len());
                    ordered.extend(raw_conjs.iter().copied().filter(|&(_, _, gk)| gk));
                    ordered.extend(raw_conjs.iter().copied().filter(|&(_, _, gk)| !gk));
                    raw_conjs = ordered;
                }
                let conj_ids: Vec<ExprId> = raw_conjs.iter().map(|&(e, _, _)| e).collect();
                let conj_fallible: Vec<bool> = raw_conjs.iter().map(|&(_, f, _)| f).collect();
                let first_fallible_pos = if was_seen_fallible {
                    Some(0)
                } else {
                    conj_fallible.iter().position(|&f| f)
                };
                let (leading_prefix, tail_pred) = if let Some(first_pos) = first_fallible_pos {
                    // Build right-to-left ordered `CASE` groups starting at `first_pos`
                    // (splitting at each fallible-referencing conjunct so no later conjunct
                    // can jump ahead of any earlier fallible conjunct while keeping depth
                    // bounded on wide non-fallible tails).
                    let mut group_starts = vec![first_pos];
                    for (i, &f) in conj_fallible.iter().enumerate().skip(first_pos + 1) {
                        if f {
                            group_starts.push(i);
                        }
                    }
                    let mut tail_expr: Option<ExprId> = None;
                    for g_idx in (0..group_starts.len()).rev() {
                        let start = group_starts[g_idx];
                        let end = group_starts.get(g_idx + 1).copied().unwrap_or(conj_ids.len());
                        let head = conj_ids[start];
                        let rest_non_fallible = if start + 1 < end {
                            Some(self.build_balanced_and(&conj_ids[start + 1..end])?)
                        } else {
                            None
                        };
                        let after_head = match (rest_non_fallible, tail_expr) {
                            (Some(r), Some(next_g)) => {
                                let false_lit = self.push_lit(PlanLiteral::Boolean(false))?;
                                Some(self.push_expr(ExprNode::Case {
                                    operand: None,
                                    when_then: vec![(r, next_g)],
                                    else_expr: Some(false_lit),
                                })?)
                            }
                            (Some(r), None) => Some(r),
                            (None, Some(next_g)) => Some(next_g),
                            (None, None) => None,
                        };
                        tail_expr = Some(if let Some(then_e) = after_head {
                            let false_lit = self.push_lit(PlanLiteral::Boolean(false))?;
                            self.push_expr(ExprNode::Case {
                                operand: None,
                                when_then: vec![(head, then_e)],
                                else_expr: Some(false_lit),
                            })?
                        } else {
                            head
                        });
                    }
                    let tail = tail_expr.expect("non-empty fused conjunct tail");
                    let prefix = if first_pos > 0 {
                        Some(self.build_balanced_and(&conj_ids[..first_pos])?)
                    } else {
                        None
                    };
                    (prefix, tail)
                } else {
                    (None, self.build_balanced_and(&conj_ids)?)
                };
                let mut pred = if let Some(prefix) = leading_prefix {
                    self.push_expr(ExprNode::Binary {
                        left: prefix,
                        op: PlanBinaryOp::And,
                        right: tail_pred,
                    })?
                } else {
                    tail_pred
                };
                // P1-1: If a prior fallible filter already sits directly below us without a
                // materialized barrier column, fold this stacked filter directly into
                // `CASE WHEN prev THEN pred ELSE FALSE END` so GooseDB `push.rs:437` cannot
                // merge and reorder conjuncts ahead of it. When `barrier_filter_col` is
                // already set, wrapping `pred` in `CASE WHEN barrier_col THEN pred ELSE FALSE`
                // below preserves ordering with O(1) expression depth on deep chains.
                if was_seen_fallible
                    && !had_helper_batches
                    && barrier_filter_col.is_none()
                    && let PlanNode::Filter {
                        predicate: prev_pred,
                        ..
                    } = &self.nodes[node.0 as usize]
                {
                    let prev_pred = *prev_pred;
                    let false_lit = self.push_lit(PlanLiteral::Boolean(false))?;
                    let guarded = self.push_expr(ExprNode::Case {
                        operand: None,
                        when_then: vec![(prev_pred, pred)],
                        else_expr: Some(false_lit),
                    })?;
                    if let PlanNode::Filter { predicate, .. } = &mut self.nodes[node.0 as usize] {
                        *predicate = guarded;
                    }
                    if let Some(gk_pred) = stacked_gk_pred {
                        node = self.push_node(PlanNode::Filter {
                            input: node,
                            predicate: gk_pred,
                        })?;
                    }
                    op_idx = fused.next_idx;
                    continue;
                }
                if was_seen_fallible && let Some(barrier_id) = barrier_filter_col {
                    let barrier_col = self.push_col(&env, barrier_id)?;
                    let false_lit = self.push_lit(PlanLiteral::Boolean(false))?;
                    pred = self.push_expr(ExprNode::Case {
                        operand: None,
                        when_then: vec![(barrier_col, pred)],
                        else_expr: Some(false_lit),
                    })?;
                }
                if first_fallible_pos.is_some() {
                    seen_fallible_slot = true;
                    // If another `Op::Filter` follows later in this segment (possibly across
                    // an intervening `Project`), materialize the fallible tail predicate as
                    // a barrier column so later stacked filters stay ordered via `CASE`.
                    if barrier_filter_col.is_none()
                        && has_later_filter_in_segment(fused.next_idx)
                    {
                        if let Some(prefix) = leading_prefix {
                            node = self.push_node(PlanNode::Filter {
                                input: node,
                                predicate: prefix,
                            })?;
                        }
                        barrier_seq = barrier_seq.saturating_add(1);
                        let barrier_id = DUMMY_ROW_ID.saturating_sub(barrier_seq);
                        let barrier_alias = format!("_bar_{barrier_seq}");
                        let mut items = Vec::with_capacity(env.len() + 1);
                        let mut next_env = Vec::with_capacity(env.len() + 1);
                        for (idx, slot) in env.iter().enumerate() {
                            let col_expr = self.push_col_index(idx)?;
                            items.push(ProjectItem {
                                expr: col_expr,
                                alias: slot.name.clone(),
                            });
                            next_env.push(slot.clone());
                        }
                        items.push(ProjectItem {
                            expr: tail_pred,
                            alias: barrier_alias.clone(),
                        });
                        next_env.push(SlotEntry {
                            id: barrier_id,
                            name: barrier_alias,
                            ty: T::Boolean,
                        });
                        node = self.push_node(PlanNode::Project { input: node, items })?;
                        env = next_env;
                        let barrier_col = self.push_col(&env, barrier_id)?;
                        node = self.push_node(PlanNode::Filter {
                            input: node,
                            predicate: barrier_col,
                        })?;
                        barrier_filter_col = Some(barrier_id);
                        if let Some(gk_pred) = stacked_gk_pred {
                            node = self.push_node(PlanNode::Filter {
                                input: node,
                                predicate: gk_pred,
                            })?;
                        }
                        op_idx = fused.next_idx;
                        continue;
                    }
                }
                node = self.push_node(PlanNode::Filter {
                    input: node,
                    predicate: pred,
                })?;
                if let Some(gk_pred) = stacked_gk_pred {
                    node = self.push_node(PlanNode::Filter {
                        input: node,
                        predicate: gk_pred,
                    })?;
                }
                op_idx = fused.next_idx;
                continue;
            }

            let op = &stage.ops[op_idx];
            match op {
                Op::Filter(cond) => {
                    let hoisted_cond = self.hoist_in_subquery_lhs(&mut node, &mut env, cond)?;
                    let cond = hoisted_cond.as_ref().unwrap_or(cond);
                    let mut pred = self.lower_expr(cond, &env)?;
                    let cond_touches_fallible = expr_refs_any(cond, &self.fallible_ids)
                        || (cond.fallible() && !cond.has_subquery());
                    let is_group_key_only = !cond_touches_fallible
                        && !agg_group_key_ids.is_empty()
                        && is_pure_group_key_expr(cond, &agg_group_key_ids);
                    if seen_fallible_slot && !is_group_key_only {
                        if let PlanNode::Filter {
                            predicate: prev_pred,
                            ..
                        } = &self.nodes[node.0 as usize]
                        {
                            let prev_pred = *prev_pred;
                            let false_lit = self.push_lit(PlanLiteral::Boolean(false))?;
                            let guarded = self.push_expr(ExprNode::Case {
                                operand: None,
                                when_then: vec![(prev_pred, pred)],
                                else_expr: Some(false_lit),
                            })?;
                            if let PlanNode::Filter { predicate, .. } =
                                &mut self.nodes[node.0 as usize]
                            {
                                *predicate = guarded;
                            }
                            op_idx += 1;
                            continue;
                        }
                        if let Some(barrier_id) = barrier_filter_col {
                            let barrier_col = self.push_col(&env, barrier_id)?;
                            let false_lit = self.push_lit(PlanLiteral::Boolean(false))?;
                            pred = self.push_expr(ExprNode::Case {
                                operand: None,
                                when_then: vec![(barrier_col, pred)],
                                else_expr: Some(false_lit),
                            })?;
                        } else if let Some(ref_id) = cond.id()
                            && env.iter().any(|s| s.id == ref_id)
                        {
                            barrier_filter_col = Some(ref_id);
                        }
                    } else if cond_touches_fallible {
                        seen_fallible_slot = true;
                        if let Some(ref_id) = cond.id()
                            && env.iter().any(|s| s.id == ref_id)
                        {
                            barrier_filter_col = Some(ref_id);
                        }
                    }
                    node = self.push_node(PlanNode::Filter {
                        input: node,
                        predicate: pred,
                    })?;
                }
                Op::Let(Binding::Slot {
                    id,
                    expr,
                    materialize,
                }) => {
                    let hoisted_expr = self.hoist_in_subquery_lhs(&mut node, &mut env, expr)?;
                    let expr = hoisted_expr.as_ref().unwrap_or(expr);
                    let live = &live_after[op_idx];
                    let mut items = Vec::new();
                    let mut next_env = Vec::new();
                    for (idx, slot) in env.iter().enumerate() {
                        if live.contains(&slot.id) || barrier_filter_col == Some(slot.id) {
                            let col_expr = self.push_col_index(idx)?;
                            items.push(ProjectItem {
                                expr: col_expr,
                                alias: slot.name.clone(),
                            });
                            next_env.push(slot.clone());
                        }
                    }
                    let mut expr_id = self.lower_expr(expr, &env)?;
                    if *materialize {
                        // Wrap the closing slot of a Spark volatile `Project` in our stateless
                        // `Volatility::Volatile` identity barrier (`spark.volatile_barrier@1`)
                        // so GooseDB's `project_exprs_non_volatile` (`push.rs:463`) and
                        // `must_retain_expr` (`projection_pruning.rs:270`) never push a
                        // downstream filter past the volatile projection — without moving,
                        // duplicating, or reordering any RNG draw.
                        let payload = BarrierPayload {
                            nullable: expr.nullable,
                        }
                        .encode()
                        .map_err(Status::internal)?;
                        expr_id = self.push_expr(ExprNode::ExternalScalar {
                            func: PlanExternalFunc {
                                namespace: SPARK_NAMESPACE.into(),
                                name: "volatile_barrier".into(),
                                version: KERNEL_VERSION,
                                payload,
                            },
                            args: vec![expr_id],
                        })?;
                    }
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
                    let slot_fallible = (expr.fallible() && !expr.has_subquery())
                        || expr_refs_any(expr, &self.fallible_ids);
                    if slot_fallible {
                        self.fallible_ids.insert(*id);
                    } else if is_pure_group_key_expr(expr, &agg_group_key_ids) {
                        agg_group_key_ids.insert(*id);
                    }
                    if expr.fallible() && !expr.has_subquery() {
                        seen_fallible_slot = true;
                        agg_group_key_ids.clear();
                    }
                    if *materialize {
                        agg_group_key_ids.clear();
                    }
                }
                Op::Let(Binding::Project(proj_items)) => {
                    let mut hoisted_items: Vec<Option<Expr>> = Vec::with_capacity(proj_items.len());
                    for (_, expr) in proj_items {
                        hoisted_items.push(self.hoist_in_subquery_lhs(&mut node, &mut env, expr)?);
                    }
                    let live = &live_after[op_idx];
                    let mut items = Vec::new();
                    let mut next_env = Vec::new();
                    for (idx, slot) in env.iter().enumerate() {
                        if live.contains(&slot.id) || barrier_filter_col == Some(slot.id) {
                            let col_expr = self.push_col_index(idx)?;
                            items.push(ProjectItem {
                                expr: col_expr,
                                alias: slot.name.clone(),
                            });
                            next_env.push(slot.clone());
                        }
                    }
                    let mut proj_fallible = false;
                    for ((id, raw_expr), hoisted_expr) in proj_items.iter().zip(hoisted_items.iter()) {
                        let expr = hoisted_expr.as_ref().unwrap_or(raw_expr);
                        let own_f = expr.fallible() && !expr.has_subquery();
                        proj_fallible |= own_f;
                        if own_f || expr_refs_any(expr, &self.fallible_ids) {
                            self.fallible_ids.insert(*id);
                        } else if is_pure_group_key_expr(expr, &agg_group_key_ids) {
                            agg_group_key_ids.insert(*id);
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
                    }
                    if !items.is_empty() {
                        node = self.push_node(PlanNode::Project { input: node, items })?;
                        env = next_env;
                    }
                    if proj_fallible {
                        seen_fallible_slot = true;
                        agg_group_key_ids.clear();
                    }
                }
                Op::Sort(keys) => {
                    // Intentionally conservative: keep `seen_fallible_slot` across `Op::Sort`
                    // so post-sort filters still preserve left-to-right CASE ordering, and
                    // stop treating downstream filters as direct post-agg group-key filters.
                    agg_group_key_ids.clear();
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
                    node = self.push_node(PlanNode::Limit {
                        input: node,
                        skip: *offset,
                        fetch: *count,
                    })?;
                    seen_fallible_slot = false;
                    barrier_filter_col = None;
                    agg_group_key_ids.clear();
                }
                Op::Aggregate { keys, calls } => {
                    for (id, x) in keys {
                        if expr_refs_any(x, &self.fallible_ids) {
                            self.fallible_ids.insert(*id);
                        }
                    }
                    for (id, call) in calls {
                        // Shared type-conservative check (`place::agg_call_type_can_overflow`)
                        // keeping `lower_plan.rs`'s `self.fallible_ids` barrier closure 1-to-1
                        // with `place.rs`'s `col_lower_barrier` tracking.
                        let agg_overflow = crate::analyze::place::agg_call_type_can_overflow(call);
                        if agg_overflow
                            || call
                                .arg
                                .as_ref()
                                .is_some_and(|a| expr_refs_any(a, &self.fallible_ids))
                            || call
                                .filter
                                .as_ref()
                                .is_some_and(|f| expr_refs_any(f, &self.fallible_ids))
                        {
                            self.fallible_ids.insert(*id);
                        }
                    }
                    let tuple_keys = agg_stages
                        .next()
                        .ok_or_else(|| Status::internal("missing aggregate stage metadata"))?
                        .tuple_keys;
                    let (agg_node, agg_env) =
                        self.lower_aggregate(node, keys, calls, tuple_keys, &env)?;
                    node = agg_node;
                    env = agg_env;
                    has_ordinal = false;
                    seen_fallible_slot = false;
                    barrier_filter_col = None;
                    agg_group_key_ids = keys
                        .iter()
                        .map(|(id, _)| *id)
                        .filter(|id| !self.fallible_ids.contains(id))
                        .collect();
                }
                Op::Window {
                    partition,
                    order,
                    calls,
                } => {
                    let (win_node, win_env) =
                        self.lower_window(node, partition, order, calls, &env)?;
                    node = win_node;
                    env = win_env;
                    has_ordinal = false;
                    seen_fallible_slot = false;
                    barrier_filter_col = None;
                    agg_group_key_ids.clear();
                }
            }
            op_idx += 1;
        }

        // Apply final stage ordering on the root or subquery stage before dropping private keys.
        if matches!(target, StageTarget::Root | StageTarget::Subquery | StageTarget::CteDef)
            && !stage.order.is_empty()
        {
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
            node = self.push_node(PlanNode::Window {
                input: node,
                partition_by: Vec::new(),
                order_by,
                window_exprs: vec![PlanWindowExpr {
                    func: "row_number".into(),
                    args: Vec::new(),
                    frame: None,
                    filter: None,
                    ignore_nulls: false,
                    alias: rn_alias.clone(),
                }],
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
                StageTarget::JoinChild | StageTarget::CteDef | StageTarget::Subquery => {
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
                self.push_col_index(rn_idx)?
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
            let l_col = self.push_col_index(left_key_indices[i])?;
            let r_col = self.push_col_index(left_len + right_key_indices[i])?;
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
            let expr = self.push_col_index(pos)?;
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
                let expr = self.push_col_index(left_len + pos)?;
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
            let expr = self.push_col_index(idx)?;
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
        let col0 = self.push_col_index(col_idx)?;
        let zero_lit = self.push_lit(zero_literal(ty)?)?;
        let is_zero = self.push_expr(ExprNode::Binary {
            left: col0,
            op: PlanBinaryOp::Eq,
            right: zero_lit,
        })?;
        let pos_zero = self.push_lit(zero_literal(ty)?)?;

        let col1 = self.push_col_index(col_idx)?;
        let is_nan = self.push_expr(ExprNode::ScalarFunction {
            name: "is_nan".into(),
            args: vec![col1],
        })?;
        let canon_nan = self.push_lit(canonical_nan_literal(ty)?)?;
        let col2 = self.push_col_index(col_idx)?;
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
                    Ok((
                        node,
                        vec![SlotEntry {
                            id: DUMMY_ROW_ID,
                            name: "_row".into(),
                            ty: T::Int,
                        }],
                        false,
                    ))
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
                    let col_expr = self.push_col_index(idx)?;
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
                let ord_col = self.push_col_index(ord_idx)?;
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

                let ord0_col = self.push_col_index(ord_idx)?;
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
            Leaf::CteRef { id, columns } => {
                if let Some(flags) = self.cte_fallible_cols.get(id) {
                    for (col, &is_f) in columns.iter().zip(flags) {
                        if is_f {
                            self.fallible_ids.insert(col.id);
                        }
                    }
                }
                let node = self.push_node(PlanNode::CteRef {
                    id: PlanCteId(*id),
                })?;
                let env = columns
                    .iter()
                    .map(|c| SlotEntry {
                        id: c.id,
                        name: format!("_{}", c.id),
                        ty: c.ty.clone(),
                    })
                    .collect();
                Ok((node, env, false))
            }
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
            return Ok((
                node,
                vec![SlotEntry {
                    id: DUMMY_ROW_ID,
                    name: "_row".into(),
                    ty: T::Int,
                }],
                false,
            ));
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
        let uniform_projection = if scan.columns.is_empty() {
            let first_field = scan.first_fields.get(first_idx).and_then(|f| f.as_ref());
            first_field.is_some()
                && non_empty
                    .iter()
                    .all(|&(i, _)| scan.first_fields.get(i).and_then(|f| f.as_ref()) == first_field)
        } else {
            scan.columns.iter().all(|col| {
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
            })
        };

        if uniform_projection {
            let locations: Vec<String> = non_empty.iter().map(|(_, p)| (*p).to_owned()).collect();
            let scan_id = self.push_scan(ScanBinding::ParquetFiles { locations })?;
            if scan.columns.is_empty() {
                let (name, ty) = scan
                    .first_fields
                    .get(first_idx)
                    .and_then(|f| f.as_ref())
                    .ok_or_else(|| Status::internal("missing column 0 metadata for expected_schema"))?;
                let node = self.push_node(PlanNode::TableScan {
                    scan_id,
                    projection: Some(vec![0]),
                    expected_schema: Some(vec![PlanField {
                        name: name.clone(),
                        data_type: lower_type(ty)?,
                        nullable: true,
                    }]),
                })?;
                return Ok((
                    node,
                    vec![SlotEntry {
                        id: DUMMY_ROW_ID,
                        name: name.clone(),
                        ty: ty.clone(),
                    }],
                    false,
                ));
            }
            let mut projection = Vec::with_capacity(scan.columns.len());
            let mut expected = Vec::with_capacity(scan.columns.len());
            let mut env = Vec::with_capacity(scan.columns.len());
            for col in &scan.columns {
                let phys_idx = col.indices[first_idx].expect("verified uniform physical index");
                let phys_u32 = u32::try_from(phys_idx)
                    .map_err(|_| Status::internal("physical projection index exceeds u32"))?;
                let phys_name = col.names[first_idx]
                    .clone()
                    .ok_or_else(|| Status::internal("missing physical Parquet column name"))?;
                projection.push(phys_u32);
                expected.push(PlanField {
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
        let first_field_guard = |scan: &Scan, idx: usize| -> Result<Vec<PlanField>, Status> {
            let (name, ty) = scan
                .first_fields
                .get(idx)
                .and_then(|f| f.as_ref())
                .ok_or_else(|| {
                    Status::internal("missing physical column 0 metadata for expected_schema")
                })?;
            Ok(vec![PlanField {
                name: name.clone(),
                data_type: lower_type(ty)?,
                nullable: true,
            }])
        };
        if scan.columns.is_empty() {
            let expected = first_field_guard(scan, input_idx)?;
            let (first_name, first_ty) = scan
                .first_fields
                .get(input_idx)
                .and_then(|f| f.as_ref())
                .ok_or_else(|| {
                    Status::internal("missing physical column 0 metadata for expected_schema")
                })?;
            let mut node = self.push_node(PlanNode::TableScan {
                scan_id,
                projection: Some(vec![0]),
                expected_schema: Some(expected),
            })?;
            let dummy = if align_empty_row {
                let one = self.push_lit(PlanLiteral::Int32(1))?;
                node = self.push_node(PlanNode::Project {
                    input: node,
                    items: vec![ProjectItem {
                        expr: one,
                        alias: "_row".into(),
                    }],
                })?;
                SlotEntry {
                    id: DUMMY_ROW_ID,
                    name: "_row".into(),
                    ty: T::Int,
                }
            } else {
                SlotEntry {
                    id: DUMMY_ROW_ID,
                    name: first_name.clone(),
                    ty: first_ty.clone(),
                }
            };
            return Ok((node, vec![dummy], scan_id));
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
                let phys_u32 = u32::try_from(phys_idx)
                    .map_err(|_| Status::internal("physical projection index exceeds u32"))?;
                let name = col
                    .names
                    .get(input_idx)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        Status::internal("missing physical column name for expected_schema")
                    })?;
                projection.push(phys_u32);
                expected.push(PlanField {
                    name: name.clone(),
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
            return Ok((node, env, scan_id));
        }

        // Some columns are missing from this file -> project present columns, fill missing with NULL.
        let mut present_indices = Vec::new();
        let mut present_expected = Vec::new();
        let mut present_slot_map = Vec::with_capacity(scan.columns.len());
        for col in &scan.columns {
            if let Some(phys_idx) = col.indices.get(input_idx).copied().flatten() {
                let phys_u32 = u32::try_from(phys_idx)
                    .map_err(|_| Status::internal("physical projection index exceeds u32"))?;
                let name = col
                    .names
                    .get(input_idx)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        Status::internal("missing physical column name for expected_schema")
                    })?;
                let slot = present_indices.len();
                present_indices.push(phys_u32);
                present_expected.push(PlanField {
                    name: name.clone(),
                    data_type: lower_type(&col.ty)?,
                    nullable: true,
                });
                present_slot_map.push(Some(slot));
            } else {
                present_slot_map.push(None);
            }
        }
        let (scan_projection, scan_expected) = if present_indices.is_empty() {
            (Some(vec![0]), Some(first_field_guard(scan, input_idx)?))
        } else {
            (Some(present_indices), Some(present_expected))
        };
        let scan_node = self.push_node(PlanNode::TableScan {
            scan_id,
            projection: scan_projection,
            expected_schema: scan_expected,
        })?;
        let mut items = Vec::with_capacity(scan.columns.len());
        let mut env = Vec::with_capacity(scan.columns.len());
        for (col, mapped) in scan.columns.iter().zip(present_slot_map) {
            let expr = match mapped {
                Some(slot) => self.push_col_index(slot)?,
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

    fn wrap_map_sort(&mut self, expr_id: ExprId, ty: &T) -> Result<ExprId, Status> {
        if !crate::types::contains_map(ty) {
            return Ok(expr_id);
        }
        let payload = MapSortPayload {
            tree: crate::types::map_sort_node(ty),
        }
        .encode()
        .map_err(Status::internal)?;
        if payload.len() > goose_ir::ExternalScalarRef::MAX_PAYLOAD_BYTES {
            return Err(crate::unsupported(
                "expansion",
                "map_sort type descriptor exceeds ExternalScalar payload limit",
            ));
        }
        self.push_expr(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: SPARK_NAMESPACE.into(),
                name: "map_sort".into(),
                version: KERNEL_VERSION,
                payload,
            },
            args: vec![expr_id],
        })
    }

    fn lower_aggregate(
        &mut self,
        mut input: NodeId,
        keys: &[(Id, Expr)],
        calls: &[(Id, AggCall)],
        tuple_keys: usize,
        env: &[SlotEntry],
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {
        // Lower all group keys with floating-point canonicalization (`-0.0 -> 0.0`,
        // `-NaN -> NaN`) so grouping matches Spark. Regular GROUP BY keys containing MAP
        // are already normalized by logical `Func::MapSort` in `analyze/aggregate.rs`
        // (so aggregate arguments and FILTERs observe the same sorted map). Tuple DISTINCT
        // keys (`idx >= group_key_count`) are sorted here when
        // `insertMapSortInDistinctAggregates.enabled` is true.
        let mut env_owned = env.to_vec();
        let mut hoisted_args: Vec<Option<Expr>> = Vec::with_capacity(calls.len());
        let mut hoisted_filters: Vec<Option<Expr>> = Vec::with_capacity(calls.len());
        for (_, call) in calls {
            let ha = match &call.arg {
                Some(a) => self.hoist_in_subquery_lhs(&mut input, &mut env_owned, a)?,
                None => None,
            };
            let hf = match &call.filter {
                Some(f) => self.hoist_in_subquery_lhs(&mut input, &mut env_owned, f)?,
                None => None,
            };
            hoisted_args.push(ha);
            hoisted_filters.push(hf);
        }
        let env: &[SlotEntry] = &env_owned;
        let group_key_count = keys.len().saturating_sub(tuple_keys);
        let mut lowered_keys = Vec::with_capacity(keys.len());
        for (idx, (id, expr)) in keys.iter().enumerate() {
            let mut key_expr = self.lower_canonical_float(expr, env)?;
            let is_tuple_key = idx >= group_key_count;
            if is_tuple_key
                && self.insert_map_sort_in_distinct
                && crate::types::contains_map(&expr.ty)
            {
                key_expr = self.wrap_map_sort(key_expr, &expr.ty)?;
            }
            lowered_keys.push((*id, key_expr, expr.ty.clone()));
        }

        struct LoweredCall {
            id: Id,
            func: AggFunc,
            arg: Option<ExprId>,
            distinct: bool,
            filter: Option<ExprId>,
            ty: T,
            ansi: bool,
            unwrap_struct0: bool,
        }
        let is_var_width = |t: &T| {
            matches!(t, T::String | T::Binary | T::Array(..) | T::Struct(_) | T::Map(..))
        };
        let mut lowered_calls = Vec::with_capacity(calls.len());
        for (call_idx, (id, call)) in calls.iter().enumerate() {
            let mut unwrap_struct0 = false;
            let is_first_last = matches!(call.func, AggFunc::First { .. } | AggFunc::Last { .. });
            let arg = match hoisted_args[call_idx].as_ref().or(call.arg.as_ref()) {
                Some(a) => {
                    // Canonicalize fractional DISTINCT aggregate args, EXCEPT on FIRST/LAST/ANY_VALUE
                    // (Spark Optimizer.scala:603-621 strips DISTINCT from FIRST/LAST so `-0.0` is
                    // preserved rather than canonicalized!).
                    let mut expr_id = if call.distinct && !is_first_last {
                        self.lower_canonical_float(a, env)?
                    } else {
                        self.lower_expr(a, env)?
                    };
                    if call.distinct
                        && self.insert_map_sort_in_distinct
                        && crate::types::contains_map(&a.ty)
                    {
                        expr_id = self.wrap_map_sort(expr_id, &a.ty)?;
                    }
                    // GooseDB `ExternalAggregateRef::valid` restricts state fields to fixed-width
                    // primitives. For variable-width / complex types (`String`, `Binary`, `Variant`),
                    // lower `FIRST`/`ANY_VALUE` in O(1) via native GooseDB `any_value`:
                    // - `FIRST(..., ignore_nulls=true)`  -> `any_value(x)`
                    // - `FIRST(..., ignore_nulls=false)` -> `any_value(make_array(x))` + unwrap[0]
                    if is_var_width(&call.ty)
                        && matches!(call.func, AggFunc::First { ignore_nulls: false })
                    {
                        expr_id = self.push_expr(ExprNode::ScalarFunction {
                            name: "make_array".into(),
                            args: vec![expr_id],
                        })?;
                        unwrap_struct0 = true;
                    }
                    // Match Spark VOID -> DOUBLE widening for `sum(NULL)` / `avg(NULL)` /
                    // `try_sum(NULL)` / `try_avg(NULL)`.
                    if matches!(
                        call.func,
                        AggFunc::Sum | AggFunc::Avg | AggFunc::TrySum | AggFunc::TryAvg
                    ) && a.ty == T::Null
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
            let filter = hoisted_filters[call_idx]
                .as_ref()
                .or(call.filter.as_ref())
                .map(|f| self.lower_expr(f, env))
                .transpose()?;
            lowered_calls.push(LoweredCall {
                id: *id,
                func: call.func,
                arg,
                distinct: call.distinct,
                filter,
                ty: call.ty.clone(),
                ansi: call.ansi,
                unwrap_struct0,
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
                *expr_id = self.push_col_index(col_idx)?;
            }
            for (idx, call) in lowered_calls.iter_mut().enumerate() {
                if let Some(arg_id) = &mut call.arg {
                    let col_idx = proj_items.len();
                    proj_items.push(ProjectItem {
                        expr: *arg_id,
                        alias: format!("_agg_a{idx}"),
                    });
                    *arg_id = self.push_col_index(col_idx)?;
                }
                if let Some(flt_id) = &mut call.filter {
                    let col_idx = proj_items.len();
                    proj_items.push(ProjectItem {
                        expr: *flt_id,
                        alias: format!("_agg_f{idx}"),
                    });
                    *flt_id = self.push_col_index(col_idx)?;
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
        }

        let mut post_unwraps: Vec<(usize, T)> = Vec::new();
        for call in lowered_calls {
            let alias = format!("_{}", call.id);
            let out_col_idx = out_env.len();
            if call.unwrap_struct0 {
                post_unwraps.push((out_col_idx, call.ty.clone()));
            }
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
                AggFunc::Sum | AggFunc::TrySum | AggFunc::Avg | AggFunc::TryAvg => {
                    let arg_id = call.arg.ok_or_else(|| {
                        Status::internal("SUM/AVG aggregate missing argument")
                    })?;
                    let (is_avg, mode) = match call.func {
                        AggFunc::Sum => (
                            false,
                            if call.ansi {
                                SparkAggMode::Ansi
                            } else {
                                SparkAggMode::Legacy
                            },
                        ),
                        AggFunc::TrySum => (false, SparkAggMode::Try),
                        AggFunc::Avg => (
                            true,
                            if call.ansi {
                                SparkAggMode::Ansi
                            } else {
                                SparkAggMode::Legacy
                            },
                        ),
                        AggFunc::TryAvg => (true, SparkAggMode::Try),
                        _ => unreachable!(),
                    };
                    if let Some(family) = match call.ty {
                        T::YearMonthInterval(..) => Some(IntervalFamily::YearMonth),
                        T::DayTimeInterval(..) => Some(IntervalFamily::DayTime),
                        _ => None,
                    } {
                        let name = if is_avg { "interval_avg" } else { "interval_sum" };
                        let payload = SparkIntervalAggPayload { mode, family }
                            .encode()
                            .map_err(Status::internal)?;
                        PlanAggExpr::External {
                            func: PlanExternalFunc {
                                namespace: SPARK_NAMESPACE.into(),
                                name: name.into(),
                                version: KERNEL_VERSION,
                                payload,
                            },
                            args: vec![arg_id],
                            distinct: call.distinct,
                            filter: call.filter,
                            alias: alias.clone(),
                        }
                    } else {
                        let name = if is_avg { "avg" } else { "sum" };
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
                            func: PlanExternalFunc {
                                namespace: SPARK_NAMESPACE.into(),
                                name: name.into(),
                                version: KERNEL_VERSION,
                                payload,
                            },
                            args: vec![arg_id],
                            distinct: call.distinct,
                            filter: call.filter,
                            alias: alias.clone(),
                        }
                    }
                }
                AggFunc::First { ignore_nulls } | AggFunc::Last { ignore_nulls } => {
                    let arg_id = call.arg.ok_or_else(|| {
                        Status::internal("FIRST/LAST aggregate missing argument")
                    })?;
                    if is_var_width(&call.ty) {
                        match call.func {
                            AggFunc::First { .. } => PlanAggExpr::Builtin {
                                func: "any_value".into(),
                                args: vec![arg_id],
                                // Spark Optimizer.scala:603-621 strips DISTINCT from FIRST/LAST
                                // (map_sort already ran in pre-Project when enabled).
                                distinct: false,
                                filter: call.filter,
                                ignore_nulls: false,
                                alias: alias.clone(),
                            },
                            AggFunc::Last { .. } => {
                                return Err(crate::unsupported(
                                    "aggregate-call",
                                    "LAST on variable-width or complex type",
                                ));
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        let name = if matches!(call.func, AggFunc::Last { .. }) {
                            "last"
                        } else {
                            "first"
                        };
                        let payload = SparkFirstLastPayload { ignore_nulls }
                            .encode()
                            .map_err(Status::internal)?;
                        PlanAggExpr::External {
                            func: PlanExternalFunc {
                                namespace: SPARK_NAMESPACE.into(),
                                name: name.into(),
                                version: KERNEL_VERSION,
                                payload,
                            },
                            args: vec![arg_id],
                            // Spark Optimizer.scala:603-621: FIRST/LAST are duplicate-insensitive,
                            // so physical DISTINCT is always false (preserving order for LAST).
                            distinct: false,
                            filter: call.filter,
                            alias: alias.clone(),
                        }
                    }
                }
            };
            aggr_exprs.push(plan_agg);
            out_env.push(SlotEntry {
                id: call.id,
                name: alias,
                ty: call.ty,
            });
        }

        let agg_node = self.push_node(PlanNode::Aggregate {
            input,
            group_exprs,
            aggr_exprs,
            grouping_sets: Vec::new(),
            default_groups: Vec::new(),
        })?;

        if post_unwraps.is_empty() {
            return Ok((agg_node, out_env));
        }

        let mut items = Vec::with_capacity(out_env.len());
        for (idx, slot) in out_env.iter().enumerate() {
            let col_ref = self.push_col_index(idx)?;
            let expr = if let Some((_, ty)) = post_unwraps.iter().find(|(i, _)| *i == idx) {
                let ret_type = phys_type_tag(ty);
                let payload = StructExtractPayload { ordinal: 0, ret_type }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "struct_extract".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![col_ref],
                })?
            } else {
                col_ref
            };
            items.push(ProjectItem {
                expr,
                alias: slot.name.clone(),
            });
        }
        let proj = self.push_node(PlanNode::Project {
            input: agg_node,
            items,
        })?;
        Ok((proj, out_env))
    }

    fn lower_window(
        &mut self,
        mut input: NodeId,
        partition: &[Expr],
        order: &[WindowSortKey],
        calls: &[(Id, WindowCall)],
        env: &[SlotEntry],
    ) -> Result<(NodeId, Vec<SlotEntry>), Status> {
        let mut lowered_part = Vec::with_capacity(partition.len());
        for p in partition {
            lowered_part.push(self.lower_canonical_float(p, env)?);
        }
        let mut lowered_order = Vec::with_capacity(order.len());
        for o in order {
            let expr = self.lower_canonical_float(&o.expr, env)?;
            lowered_order.push(PlanSortExpr {
                expr,
                asc: !o.desc,
                nulls_first: o.first,
            });
        }

        struct LoweredWin {
            id: Id,
            func: WindowFunc,
            args: Vec<ExprId>,
            keep_literal_arg_idx: Option<usize>,
            frame: Option<PlanWindowFrame>,
            filter: Option<ExprId>,
            ignore_nulls: bool,
            empty_frame: bool,
            ty: T,
        }

        let mut lowered_calls = Vec::with_capacity(calls.len());
        for (id, call) in calls {
            let empty_frame = is_empty_window_frame(call.frame.as_ref());
            if empty_frame {
                lowered_calls.push(LoweredWin {
                    id: *id,
                    func: call.func,
                    args: Vec::new(),
                    keep_literal_arg_idx: None,
                    frame: None,
                    filter: None,
                    ignore_nulls: false,
                    empty_frame: true,
                    ty: call.ty.clone(),
                });
                continue;
            }
            let keep_literal_arg_idx = match call.func {
                WindowFunc::Ntile => Some(0),
                WindowFunc::Lag | WindowFunc::Lead => Some(1),
                _ => None,
            };
            let mut lowered_args = Vec::with_capacity(call.args.len());
            for (arg_idx, arg) in call.args.iter().enumerate() {
                let mut expr_id = self.lower_expr(arg, env)?;
                if arg_idx == 0
                    && ((call.func == WindowFunc::Sum && arg.ty == T::Float)
                        || (call.func == WindowFunc::Avg
                            && (crate::types::is_integral(&arg.ty) || arg.ty == T::Float)))
                {
                    expr_id = self.push_expr(ExprNode::Cast {
                        expr: expr_id,
                        data_type: PlanType::Float64,
                        try_cast: false,
                    })?;
                }
                lowered_args.push(expr_id);
            }
            let filter = call
                .filter
                .as_ref()
                .map(|f| self.lower_expr(f, env))
                .transpose()?;
            let frame = call.frame.as_ref().map(lower_window_frame);
            lowered_calls.push(LoweredWin {
                id: *id,
                func: call.func,
                args: lowered_args,
                keep_literal_arg_idx,
                frame,
                filter,
                ignore_nulls: call.ignore_nulls,
                empty_frame: false,
                ty: call.ty.clone(),
            });
        }

        let has_real_window = lowered_calls.iter().any(|c| !c.empty_frame);
        let has_empty_frame = lowered_calls.iter().any(|c| c.empty_frame);

        let orig_env_len = env.len();
        if !has_real_window {
            let mut items = Vec::with_capacity(orig_env_len + lowered_calls.len());
            let mut out_env = Vec::with_capacity(orig_env_len + lowered_calls.len());
            for (idx, slot) in env.iter().enumerate() {
                let col_expr = self.push_col_index(idx)?;
                items.push(ProjectItem {
                    expr: col_expr,
                    alias: slot.name.clone(),
                });
                out_env.push(slot.clone());
            }
            for c in lowered_calls {
                let lit = if matches!(c.func, WindowFunc::CountStar | WindowFunc::Count) {
                    PlanLiteral::Int64(0)
                } else {
                    PlanLiteral::Null(lower_type(&c.ty)?)
                };
                let expr = self.push_lit(lit)?;
                let alias = format!("_{}", c.id);
                items.push(ProjectItem {
                    expr,
                    alias: alias.clone(),
                });
                out_env.push(SlotEntry {
                    id: c.id,
                    name: alias,
                    ty: c.ty,
                });
            }
            let proj = self.push_node(PlanNode::Project { input, items })?;
            return Ok((proj, out_env));
        }

        let is_col = |exprs: &[ExprNode], eid: ExprId| {
            matches!(exprs[eid.0 as usize], ExprNode::Column { .. })
        };
        let needs_pre_project = lowered_part.iter().any(|&e| !is_col(&self.exprs, e))
            || lowered_order.iter().any(|o| !is_col(&self.exprs, o.expr))
            || lowered_calls.iter().any(|c| {
                !c.empty_frame
                    && (c.filter.is_some_and(|e| !is_col(&self.exprs, e))
                        || c.args.iter().enumerate().any(|(idx, &e)| {
                            c.keep_literal_arg_idx != Some(idx) && !is_col(&self.exprs, e)
                        }))
            });

        let mut used_names: HashSet<String> = env.iter().map(|s| s.name.clone()).collect();
        let mut temp_count = 0usize;
        if needs_pre_project {
            let mut proj_items = Vec::with_capacity(orig_env_len + 8);
            for (idx, slot) in env.iter().enumerate() {
                let col_expr = self.push_col_index(idx)?;
                proj_items.push(ProjectItem {
                    expr: col_expr,
                    alias: slot.name.clone(),
                });
            }
            let mut add_temp = |this: &mut Self, expr_id: &mut ExprId, prefix: &str| -> Result<(), Status> {
                if matches!(this.exprs[expr_id.0 as usize], ExprNode::Column { .. }) {
                    return Ok(());
                }
                let col_idx = proj_items.len();
                let mut alias = format!("_wtmp_{prefix}_{temp_count}");
                while !used_names.insert(alias.clone()) {
                    alias.push('_');
                }
                temp_count += 1;
                proj_items.push(ProjectItem {
                    expr: *expr_id,
                    alias,
                });
                *expr_id = this.push_col_index(col_idx)?;
                Ok(())
            };
            for p in &mut lowered_part {
                add_temp(self, p, "p")?;
            }
            for o in &mut lowered_order {
                add_temp(self, &mut o.expr, "o")?;
            }
            for c in &mut lowered_calls {
                if c.empty_frame {
                    continue;
                }
                if let Some(f) = &mut c.filter {
                    add_temp(self, f, "f")?;
                }
                for (idx, a) in c.args.iter_mut().enumerate() {
                    if c.keep_literal_arg_idx != Some(idx) {
                        add_temp(self, a, "a")?;
                    }
                }
            }
            input = self.push_node(PlanNode::Project {
                input,
                items: proj_items,
            })?;
        }

        let mut window_exprs = Vec::with_capacity(lowered_calls.len());
        let mut out_plan: Vec<(Option<usize>, bool, WindowFunc)> =
            Vec::with_capacity(lowered_calls.len());
        let mut win_aliases: Vec<String> = Vec::with_capacity(lowered_calls.len());
        let mut out_env = env.to_vec();
        for c in lowered_calls {
            if c.empty_frame {
                out_plan.push((None, false, c.func));
                win_aliases.push(format!("_{}", c.id));
                out_env.push(SlotEntry {
                    id: c.id,
                    name: format!("_{}", c.id),
                    ty: c.ty,
                });
                continue;
            }
            let func_name = match c.func {
                WindowFunc::RowNumber => "row_number",
                WindowFunc::Rank => "rank",
                WindowFunc::DenseRank => "dense_rank",
                WindowFunc::Ntile => "ntile",
                WindowFunc::PercentRank => "percent_rank",
                WindowFunc::CumeDist => "cume_dist",
                WindowFunc::Lag => "lag",
                WindowFunc::Lead => "lead",
                WindowFunc::FirstValue => "first_value",
                WindowFunc::LastValue => "last_value",
                WindowFunc::CountStar | WindowFunc::Count => "count",
                WindowFunc::Min => "min",
                WindowFunc::Max => "max",
                WindowFunc::Sum => "sum",
                WindowFunc::Avg => "avg",
            };
            let mut alias = format!("_w_{}", c.id);
            while !used_names.insert(alias.clone()) {
                alias.push('_');
            }
            let needs_int32_cast = matches!(
                c.func,
                WindowFunc::RowNumber | WindowFunc::Rank | WindowFunc::DenseRank | WindowFunc::Ntile
            );
            let win_idx = window_exprs.len();
            out_plan.push((Some(win_idx), needs_int32_cast, c.func));
            win_aliases.push(alias.clone());
            window_exprs.push(PlanWindowExpr {
                func: func_name.into(),
                args: c.args,
                frame: c.frame,
                filter: c.filter,
                ignore_nulls: c.ignore_nulls,
                alias,
            });
            out_env.push(SlotEntry {
                id: c.id,
                name: format!("_{}", c.id),
                ty: c.ty,
            });
        }

        let mut win_node = self.push_node(PlanNode::Window {
            input,
            partition_by: lowered_part,
            order_by: lowered_order,
            window_exprs,
        })?;

        let needs_post_project =
            temp_count > 0 || has_empty_frame || out_plan.iter().any(|&(_, cast, _)| cast);
        if needs_post_project {
            let mut items = Vec::with_capacity(out_env.len());
            for (idx, slot) in env.iter().enumerate() {
                let expr = self.push_col_index(idx)?;
                items.push(ProjectItem {
                    expr,
                    alias: slot.name.clone(),
                });
            }
            let win_col_base = orig_env_len + temp_count;
            for (slot, (win_idx, needs_int32, func)) in
                out_env[orig_env_len..].iter().zip(out_plan)
            {
                let mut expr = match win_idx {
                    Some(i) => self.push_col_index(win_col_base + i)?,
                    None => {
                        let lit = if matches!(func, WindowFunc::CountStar | WindowFunc::Count) {
                            PlanLiteral::Int64(0)
                        } else {
                            PlanLiteral::Null(lower_type(&slot.ty)?)
                        };
                        self.push_lit(lit)?
                    }
                };
                if needs_int32 {
                    expr = self.push_expr(ExprNode::Cast {
                        expr,
                        data_type: PlanType::Int32,
                        try_cast: false,
                    })?;
                }
                items.push(ProjectItem {
                    expr,
                    alias: slot.name.clone(),
                });
            }
            win_node = self.push_node(PlanNode::Project {
                input: win_node,
                items,
            })?;
        } else {
            // Preserve the exact window aliases on `out_env`.
            for (slot, alias) in out_env[orig_env_len..].iter_mut().zip(win_aliases) {
                slot.name = alias;
            }
        }

        Ok((win_node, out_env))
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
            Kind::OuterRef { depth, id } => {
                let idx = self
                    .outer_envs
                    .len()
                    .checked_sub(*depth as usize)
                    .ok_or_else(|| Status::internal(format!("outer reference depth {depth} out of range")))?;
                let col_idx = self.outer_envs[idx]
                    .iter()
                    .rposition(|slot| slot.id == *id)
                    .ok_or_else(|| {
                        Status::internal(format!("unresolved outer column id _{id} at depth {depth}"))
                    })?;
                let col_u32 = u32::try_from(col_idx)
                    .map_err(|_| Status::internal("outer column index exceeds u32"))?;
                self.push_expr(ExprNode::OuterColumn {
                    depth: *depth,
                    index: col_u32,
                })
            }
            Kind::ScalarSubquery { subquery, .. } => {
                self.outer_envs.push(env.to_vec());
                let res = self.lower_stage(subquery, 1, StageTarget::Subquery);
                self.outer_envs.pop();
                let (sub_node, _) = res?;
                self.push_expr(ExprNode::ScalarSubquery { subquery: sub_node })
            }
            Kind::Exists { subquery, negated, .. } => {
                self.outer_envs.push(env.to_vec());
                let res = self.lower_stage(subquery, 1, StageTarget::Subquery);
                self.outer_envs.pop();
                let (sub_node, _) = res?;
                self.push_expr(ExprNode::Exists {
                    subquery: sub_node,
                    negated: *negated,
                })
            }
            Kind::InSubquery {
                expr: lhs,
                subquery,
                negated,
                ..
            } => {
                let lhs_id = self.lower_expr(lhs, env)?;
                self.outer_envs.push(env.to_vec());
                let res = self.lower_stage(subquery, 1, StageTarget::Subquery);
                self.outer_envs.pop();
                let (sub_node, _) = res?;
                let raw = self.push_expr(ExprNode::InSubquery {
                    expr: lhs_id,
                    subquery: sub_node,
                    negated: *negated,
                })?;
                // Spark 4.3.0 ExistenceJoin semantics: `NOT` was already pushed via
                // De Morgan during analysis; each resulting IN / NOT IN yields
                // `COALESCE(SQL_3VL, false)`.
                let false_lit = self.push_lit(PlanLiteral::Boolean(false))?;
                self.push_expr(ExprNode::ScalarFunction {
                    name: "coalesce".into(),
                    args: vec![raw, false_lit],
                })
            }
            Kind::Lit(lit) => {
                let value = lower_literal(lit, &expr.ty)?;
                self.push_lit(value)
            }
            Kind::Guard(cond_id, test, body) => {
                if matches!(test, Test::True) {
                    let ra = self.guard_aliases.get(cond_id).copied().unwrap_or(*cond_id);
                    if let Kind::Guard(inner_g, Test::True, _) = &body.kind {
                        let rb = self.guard_aliases.get(inner_g).copied().unwrap_or(*inner_g);
                        if self.true_guards_of.get(&rb).is_some_and(|s| s.contains(&ra)) {
                            return self.lower_expr(body, env);
                        }
                    }
                    let (atom, cond_ty) = if let Some(inlined) = self.inlined_guards.get(&ra).cloned() {
                        let e = self.lower_expr(&inlined, env)?;
                        (e, inlined.ty)
                    } else {
                        let ty = self.col_type(env, ra)?.clone();
                        let e = self.push_col(env, ra)?;
                        (e, ty)
                    };
                    let when_expr = self.lower_test_cond(atom, &cond_ty, Test::True)?;
                    let then_expr = self.lower_expr(body, env)?;
                    let else_expr = self.push_lit(PlanLiteral::Null(lower_type(&expr.ty)?))?;
                    self.push_expr(ExprNode::Case {
                        operand: None,
                        when_then: vec![(when_expr, then_expr)],
                        else_expr: Some(else_expr),
                    })
                } else {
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
            }
            Kind::Call(bound, args) => self.lower_call(bound, args, &expr.ty, env),
        }
    }

    #[inline(never)]
    fn lower_cast_call(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        ret_ty: &T,
        mode: Mode,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        // Unwrap implicit cast over raise_error directly into spark.raise_error with the
        // target return type so CASE branches type-check without a redundant Cast node.
        if let [inner] = args
            && let Kind::Call(inner_bound, inner_args) = &inner.kind
            && inner_bound.def.id == Func::RaiseError
        {
            return self.lower_raise_error_call(&inner_args[0], ret_ty, env);
        }
        if let Tpl::Fn(kname, _) = &bound.body {
            if *kname == "spark_cast_date_to_timestamp"
                && let Kind::Lit(L::Date(d)) = args[0].kind
                && let Some(us) = crate::spark_kernels::safe_date_literal_to_fixed_ts_micros(
                    d,
                    &bound.ctx.tz,
                    *ret_ty == T::TimestampNtz,
                )
            {
                return self.push_expr(ExprNode::Literal {
                    value: PlanLiteral::TimestampMicros(us),
                });
            }
            let arg0 = self.lower_call_arg(bound, args, 0, env)?;
            let ansi = mode == Mode::Ansi;
            let (kernel, payload) = self.lower_cast_kernel_payload(kname, bound, args, ret_ty, mode, ansi)?;
            if !kernel.is_empty() {
                return self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: kernel.into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![arg0],
                });
            }
        }
        // Spark `Cast(Time(p1), Time(p2))`: when `p1 != p2` and `p2 < 9`, truncate
        // nanoseconds to `p2` fractional digits (`(nanos / factor) * factor`) so raw
        // sub-precision nanos carried on a proto literal cannot leak past a cast.
        if let (T::Time(p1), T::Time(p2)) = (&args[0].ty, ret_ty)
            && p1 != p2
            && *p2 < 9
        {
            let child = self.lower_expr(&args[0], env)?;
            let factor = 10_i64.pow(u32::from(9 - *p2));
            let f_lit =
                self.push_expr(ExprNode::Literal { value: PlanLiteral::Int64(factor) })?;
            let q = self.push_expr(ExprNode::Binary {
                op: PlanBinaryOp::IntDiv,
                left: child,
                right: f_lit,
            })?;
            let f_lit2 =
                self.push_expr(ExprNode::Literal { value: PlanLiteral::Int64(factor) })?;
            return self.push_expr(ExprNode::Binary {
                op: PlanBinaryOp::Mul,
                left: q,
                right: f_lit2,
            });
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

    #[inline(never)]
    fn lower_cast_kernel_payload(
        &self,
        kname: &str,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        ret_ty: &T,
        mode: Mode,
        ansi: bool,
    ) -> Result<(&'static str, Vec<u8>), Status> {
        let out = match kname {
            "spark_cast_to_binary" => ("cast_to_binary", Vec::new()),
                        "spark_complex_widen" => {
                            let tree = crate::types::complex_widen_node(&args[0].ty, ret_ty, false)
                                .ok_or_else(|| {
                                    Status::internal(format!(
                                        "invalid spark_complex_widen {:?} -> {ret_ty:?}",
                                        args[0].ty
                                    ))
                                })?;
                            let p = ComplexWidenPayload { tree }
                                .encode()
                                .map_err(Status::internal)?;
                            if p.len() > goose_ir::ExternalScalarRef::MAX_PAYLOAD_BYTES {
                                return Err(crate::unsupported(
                                    "expansion",
                                    "complex_widen type descriptor exceeds ExternalScalar payload limit",
                                ));
                            }
                            ("complex_widen", p)
                        }
                        "spark_cast_bool_to_str" => ("cast_bool_to_str", Vec::new()),
                        "spark_cast_str_to_date" => (
                            "cast_str_to_date",
                            AnsiPayload { ansi }.encode().map_err(Status::internal)?,
                        ),
                        "spark_cast_str_to_timestamp" => {
                            let zone = resolve_spark_zone(&bound.ctx.tz)
                                .unwrap_or(crate::spark_kernels::SparkZone::Fixed(0));
                            let now_days = zone.utc_micros_to_days(bound.ctx.now);
                            let p = CastStrTsPayload {
                                ansi,
                                tz: bound.ctx.tz.to_string(),
                                ntz: *ret_ty == T::TimestampNtz,
                                now_days,
                                now_micros: Some(bound.ctx.now),
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_str_to_timestamp", p)
                        }
                        "spark_cast_str_to_decimal" => {
                            let T::Decimal(precision, scale) = *ret_ty else {
                                return Err(Status::internal("cast_str_to_decimal non-decimal ret_ty"));
                            };
                            let p = CastStrDecPayload { ansi, precision, scale }
                                .encode()
                                .map_err(Status::internal)?;
                            ("cast_str_to_decimal", p)
                        }
                        "spark_cast_float_to_timestamp" => (
                            "cast_float_to_timestamp",
                            AnsiPayload { ansi }.encode().map_err(Status::internal)?,
                        ),
                        "spark_cast_date_to_timestamp" => {
                            let can_overflow = !matches!(
                                args[0].kind,
                                Kind::Lit(L::Date(d)) if crate::spark_kernels::is_safe_date_to_ts_day(d)
                            );
                            let p = CastDateTsPayload {
                                tz: bound.ctx.tz.to_string(),
                                ntz: *ret_ty == T::TimestampNtz,
                                try_mode: mode == Mode::Try && can_overflow,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_date_to_timestamp", p)
                        }
                        "spark_cast_ts_tz_convert" => {
                            let is_utc = matches!(
                                resolve_spark_zone(&bound.ctx.tz),
                                Some(crate::spark_kernels::SparkZone::Fixed(0))
                            );
                            let p = CastTsTzPayload {
                                tz: bound.ctx.tz.to_string(),
                                to_ntz: *ret_ty == T::TimestampNtz,
                                try_mode: mode == Mode::Try && !is_utc,
                                wall_clock: false,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_ts_tz_convert", p)
                        }
                        "spark_ts_local_wall" => {
                            let p = CastTsTzPayload {
                                tz: bound.ctx.tz.to_string(),
                                to_ntz: true,
                                try_mode: false,
                                wall_clock: true,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_ts_tz_convert", p)
                        }
                        "spark_cast_legacy_narrow" => {
                            let target_bits = match ret_ty {
                                T::Byte => 8,
                                T::Short => 16,
                                T::Int => 32,
                                _ => {
                                    return Err(Status::internal(
                                        "cast_legacy_narrow unexpected target type",
                                    ));
                                }
                            };
                            let p = LegacyNarrowPayload { target_bits }
                                .encode()
                                .map_err(Status::internal)?;
                            ("cast_legacy_narrow", p)
                        }
                        "spark_cast_ym_to_ym" => {
                            let T::YearMonthInterval(_, end) = *ret_ty else {
                                return Err(Status::internal("cast_ym_to_ym non-YM ret_ty"));
                            };
                            let p = IntervalEndPayload { end: end as u8 }
                                .encode()
                                .map_err(Status::internal)?;
                            ("cast_ym_to_ym", p)
                        }
                        "spark_cast_dt_to_dt" => {
                            let T::DayTimeInterval(_, end) = *ret_ty else {
                                return Err(Status::internal("cast_dt_to_dt non-DT ret_ty"));
                            };
                            let p = IntervalEndPayload { end: end as u8 }
                                .encode()
                                .map_err(Status::internal)?;
                            ("cast_dt_to_dt", p)
                        }
                        "spark_cast_ym_to_str" => {
                            let T::YearMonthInterval(start, end) = args[0].ty else {
                                return Err(Status::internal("cast_ym_to_str non-YM input"));
                            };
                            let p = IntervalRangePayload {
                                start: start as u8,
                                end: end as u8,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_ym_to_str", p)
                        }
                        "spark_cast_dt_to_str" => {
                            let T::DayTimeInterval(start, end) = args[0].ty else {
                                return Err(Status::internal("cast_dt_to_str non-DT input"));
                            };
                            let p = IntervalRangePayload {
                                start: start as u8,
                                end: end as u8,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_dt_to_str", p)
                        }
                        "spark_cast_str_to_ym" => {
                            let T::YearMonthInterval(start, end) = *ret_ty else {
                                return Err(Status::internal("cast_str_to_ym non-YM ret_ty"));
                            };
                            let p = CastStrIntervalPayload {
                                start: start as u8,
                                end: end as u8,
                                try_mode: mode == Mode::Try,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_str_to_ym", p)
                        }
                        "spark_cast_str_to_dt" => {
                            let T::DayTimeInterval(start, end) = *ret_ty else {
                                return Err(Status::internal("cast_str_to_dt non-DT ret_ty"));
                            };
                            let p = CastStrIntervalPayload {
                                start: start as u8,
                                end: end as u8,
                                try_mode: mode == Mode::Try,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_str_to_dt", p)
                        }
                        "spark_cast_num_to_interval" => {
                            let (family, start, end) = match *ret_ty {
                                T::YearMonthInterval(s, e) => {
                                    (IntervalFamily::YearMonth, s as u8, e as u8)
                                }
                                T::DayTimeInterval(s, e) => {
                                    (IntervalFamily::DayTime, s as u8, e as u8)
                                }
                                _ => {
                                    return Err(Status::internal(
                                        "cast_num_to_interval non-interval ret_ty",
                                    ));
                                }
                            };
                            let p = CastNumToIntervalPayload {
                                family,
                                start,
                                end,
                                try_mode: mode == Mode::Try,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_num_to_interval", p)
                        }
                        "spark_cast_interval_to_num" => {
                            let (family, start, end) = match args[0].ty {
                                T::YearMonthInterval(s, e) => {
                                    (IntervalFamily::YearMonth, s as u8, e as u8)
                                }
                                T::DayTimeInterval(s, e) => {
                                    (IntervalFamily::DayTime, s as u8, e as u8)
                                }
                                _ => {
                                    return Err(Status::internal(
                                        "cast_interval_to_num non-interval input",
                                    ));
                                }
                            };
                            let target = match *ret_ty {
                                T::Byte => IntervalNumTarget::Byte {},
                                T::Short => IntervalNumTarget::Short {},
                                T::Int => IntervalNumTarget::Int {},
                                T::Long => IntervalNumTarget::Long {},
                                T::Decimal(precision, scale) => {
                                    IntervalNumTarget::Decimal { precision, scale }
                                }
                                _ => {
                                    return Err(Status::internal(
                                        "cast_interval_to_num unsupported target",
                                    ));
                                }
                            };
                            let p = CastIntervalToNumPayload {
                                family,
                                start,
                                end,
                                target,
                                try_mode: mode == Mode::Try,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_interval_to_num", p)
                        }
                        "spark_cast_str_to_calendar_interval" => {
                            ("cast_str_to_calendar_interval", Vec::new())
                        }
                        "spark_cast_calendar_interval_to_str" => {
                            ("cast_calendar_interval_to_str", Vec::new())
                        }
                        "spark_cast_str_to_time" => {
                            let T::Time(precision) = *ret_ty else {
                                return Err(Status::internal("cast_str_to_time non-time ret_ty"));
                            };
                            let p = CastStrTimePayload { ansi, precision }
                                .encode()
                                .map_err(Status::internal)?;
                            ("cast_str_to_time", p)
                        }
                        "spark_cast_time_to_str" => ("cast_time_to_str", Vec::new()),
                        "spark_cast_time_to_int" => {
                            let T::Time(src_precision) = args[0].ty else {
                                return Err(Status::internal("cast_time_to_int non-time arg"));
                            };
                            let target_bits = match ret_ty {
                                T::Byte => 8,
                                T::Short => 16,
                                T::Int => 32,
                                T::Long => 64,
                                _ => {
                                    return Err(Status::internal(
                                        "cast_time_to_int unexpected target type",
                                    ));
                                }
                            };
                            let p = CastTimeIntPayload {
                                ansi,
                                src_precision,
                                target_bits,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_time_to_int", p)
                        }
                        "spark_cast_time_to_decimal" => {
                            let T::Decimal(precision, scale) = *ret_ty else {
                                return Err(Status::internal(
                                    "cast_time_to_decimal non-decimal ret_ty",
                                ));
                            };
                            let p = CastTimeDecimalPayload { ansi, precision, scale }
                                .encode()
                                .map_err(Status::internal)?;
                            ("cast_time_to_decimal", p)
                        }
                        "spark_cast_ts_to_time" => {
                            let T::Time(precision) = *ret_ty else {
                                return Err(Status::internal("cast_ts_to_time non-time ret_ty"));
                            };
                            let p = CastTsTimePayload {
                                tz: bound.ctx.tz.to_string(),
                                ntz: args[0].ty == T::TimestampNtz,
                                precision,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_ts_to_time", p)
                        }
                        "spark_cast_time_to_ts" => {
                            let zone = resolve_spark_zone(&bound.ctx.tz).ok_or_else(|| {
                                crate::unsupported(
                                    "literal-zone",
                                    format!("unsupported session timezone {}", bound.ctx.tz),
                                )
                            })?;
                            let (y, mo, d, _, _, _, _) = zone
                                .utc_micros_to_local_checked(bound.ctx.now)
                                .map_err(|_| {
                                    crate::unsupported(
                                        "literal-zone",
                                        format!("session date outside IANA horizon for {}", bound.ctx.tz),
                                    )
                                })?;
                            let current_date_days =
                                crate::spark_kernels::days_from_civil(y, mo, d) as i32;
                            if *ret_ty != T::TimestampNtz {
                                zone.local_to_utc_micros_checked(y, mo, d, 0, 0, 0, 0)
                                    .and_then(|_| {
                                        zone.local_to_utc_micros_checked(y, mo, d, 23, 59, 59, 999_999)
                                    })
                                    .map_err(|_| {
                                        crate::unsupported(
                                            "literal-zone",
                                            format!("session date outside safe range for {}", bound.ctx.tz),
                                        )
                                    })?;
                            }
                            let p = CastTimeTsPayload {
                                tz: bound.ctx.tz.to_string(),
                                ntz: *ret_ty == T::TimestampNtz,
                                current_date_days,
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("cast_time_to_ts", p)
                        }
                        "spark_ts_nanos_cast" => {
                            use crate::spark_kernels::{TsNanosCastPayload, TsNanosEnd};
                            let end = |t: &T| match t {
                                T::String => Ok(TsNanosEnd::String),
                                T::Date => Ok(TsNanosEnd::Date),
                                T::Time(precision) => Ok(TsNanosEnd::Time { precision: *precision }),
                                T::Timestamp => Ok(TsNanosEnd::Timestamp { precision: 6, ntz: false }),
                                T::TimestampNtz => Ok(TsNanosEnd::Timestamp { precision: 6, ntz: true }),
                                T::TimestampNanos { precision, ntz } => {
                                    Ok(TsNanosEnd::Timestamp { precision: *precision, ntz: *ntz })
                                }
                                other => Err(Status::internal(format!("ts_nanos_cast endpoint {other:?}"))),
                            };
                            let (from, to) = (end(&args[0].ty)?, end(ret_ty)?);
                            let zone = resolve_spark_zone(&bound.ctx.tz).ok_or_else(|| {
                                crate::unsupported(
                                    "literal-zone",
                                    format!("unsupported session timezone {}", bound.ctx.tz),
                                )
                            })?;
                            let current_date_days = match from {
                                TsNanosEnd::Time { .. } => {
                                    let (y, mo, d, _, _, _, _) =
                                        zone.utc_micros_to_local_checked(bound.ctx.now).map_err(|_| {
                                            crate::unsupported(
                                                "literal-zone",
                                                format!("session date outside IANA horizon for {}", bound.ctx.tz),
                                            )
                                        })?;
                                    if matches!(to, TsNanosEnd::Timestamp { ntz: false, .. }) {
                                        zone.local_to_utc_micros_checked(y, mo, d, 0, 0, 0, 0)
                                            .and_then(|_| zone.local_to_utc_micros_checked(y, mo, d, 23, 59, 59, 999_999))
                                            .map_err(|_| {
                                                crate::unsupported(
                                                    "literal-zone",
                                                    format!("session date outside safe range for {}", bound.ctx.tz),
                                                )
                                            })?;
                                    }
                                    Some(crate::spark_kernels::days_from_civil(y, mo, d) as i32)
                                }
                                _ => None,
                            };
                            let to_ltz = matches!(to, TsNanosEnd::Timestamp { ntz: false, .. });
                            let p = TsNanosCastPayload {
                                from,
                                to,
                                tz: bound.ctx.tz.to_string(),
                                ansi: ansi && from == TsNanosEnd::String,
                                try_mode: mode == Mode::Try,
                                current_date_days,
                                now_micros: (from == TsNanosEnd::String && to_ltz).then_some(bound.ctx.now),
                            }
                            .encode()
                            .map_err(Status::internal)?;
                            ("ts_nanos_cast", p)
                        }
                        _ => ("", Vec::new()),
                    };
        Ok(out)
    }

    #[inline(never)]
    fn lower_date_format_call(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let a0 = self.lower_call_arg(bound, args, 0, env)?;
        let pattern = bound
            .params
            .literals
            .iter()
            .find_map(|(pos, lit)| {
                if *pos == 1 {
                    if let L::String(s) = lit { Some(s.clone()) } else { None }
                } else {
                    None
                }
            })
            .ok_or_else(|| Status::internal("missing date_format pattern literal"))?;
        if matches!(args[0].ty, T::Time(..)) {
            let compiled = crate::spark_kernels::compile_dt_pattern(&pattern, false);
            let trunc_utf8 = |s: &str, max: usize| -> String {
                if s.len() <= max {
                    return s.to_owned();
                }
                let mut end = max;
                while end > 0 && !s.is_char_boundary(end) {
                    end -= 1;
                }
                s[..end].to_owned()
            };
            let err_for_payload = compiled.as_ref().err().cloned().map(|e| e.truncated());
            let mut budget = if compiled.is_ok() { pattern.len() } else { pattern.len().min(3072) };
            let mut payload = TimeFormatPayload {
                pattern: if compiled.is_ok() {
                    pattern.clone()
                } else {
                    trunc_utf8(&pattern, budget)
                },
                err: err_for_payload.clone(),
            }
            .encode()
            .map_err(Status::internal)?;
            // Control characters expand up to 6x in JSON (`\u0001`), so shrink the error
            // pattern preview UTF-8-safely until the serialized JSON fits within GooseDB's
            // 4096-byte payload cap.
            while payload.len() > 4096 && compiled.is_err() && budget > 0 {
                budget /= 2;
                payload = TimeFormatPayload {
                    pattern: trunc_utf8(&pattern, budget),
                    err: err_for_payload.clone(),
                }
                .encode()
                .map_err(Status::internal)?;
            }
            if payload.len() > 4096 {
                payload = TimeFormatPayload {
                    pattern: String::new(),
                    err: err_for_payload
                        .or(Some(crate::spark_kernels::PatternError::UnsupportedLength)),
                }
                .encode()
                .map_err(Status::internal)?;
            }
            return self.push_expr(ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: SPARK_NAMESPACE.into(),
                    name: "time_format".into(),
                    version: KERNEL_VERSION,
                    payload,
                },
                args: vec![a0],
            });
        }
        let mut payload = DateFormatPayload {
            pattern: pattern.clone(),
            tz: bound.ctx.tz.to_string(),
            ntz: args[0].ty == T::TimestampNtz,
            err: None,
        }
        .encode()
        .map_err(Status::internal)?;
        // Check serialized JSON payload length against GooseDB's 4096-byte MAX_PAYLOAD_BYTES.
        if payload.len() > 4096 {
            let err = match crate::spark_kernels::compile_dt_pattern(&pattern, false) {
                Ok(_) => {
                    return Err(crate::reject::unsupported(
                        "datetime-pattern",
                        "date_format serialized payload exceeds 4096 bytes",
                    ));
                }
                Err(e) => e.truncated(),
            };
            payload = DateFormatPayload {
                pattern: String::new(),
                tz: bound.ctx.tz.to_string(),
                ntz: args[0].ty == T::TimestampNtz,
                err: Some(err),
            }
            .encode()
            .map_err(Status::internal)?;
            if payload.len() > 4096 {
                return Err(crate::reject::unsupported(
                    "datetime-pattern",
                    "date_format serialized payload exceeds 4096 bytes",
                ));
            }
        }
        self.push_expr(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: SPARK_NAMESPACE.into(),
                name: "date_format".into(),
                version: KERNEL_VERSION,
                payload,
            },
            args: vec![a0],
        })
    }

    #[inline(never)]
    fn lower_make_timestamp_call(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let mut lowered = (0..args.len())
            .map(|i| self.lower_call_arg(bound, args, i, env))
            .collect::<Result<Vec<_>, _>>()?;
        if args.len() <= 3 {
            if args.len() == 1 {
                let midnight =
                    self.push_expr(ExprNode::Literal { value: PlanLiteral::Int64(0) })?;
                lowered.push(midnight);
            }
            let payload = MakeTimestampDateTimePayload {
                tz: bound.ctx.tz.to_string(),
            }
            .encode()
            .map_err(Status::internal)?;
            return self.push_expr(ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: SPARK_NAMESPACE.into(),
                    name: "make_timestamp_date_time".into(),
                    version: KERNEL_VERSION,
                    payload,
                },
                args: lowered,
            });
        }
        let ansi = bound.ctx.mode == Mode::Ansi && bound.def.id == Func::MakeTimestamp;
        let payload = MakeTimestampPayload {
            ansi,
            tz: bound.ctx.tz.to_string(),
        }
        .encode()
        .map_err(Status::internal)?;
        self.push_expr(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: SPARK_NAMESPACE.into(),
                name: "make_timestamp".into(),
                version: KERNEL_VERSION,
                payload,
            },
            args: lowered,
        })
    }

    #[inline(never)]
    fn lower_time_call(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        match bound.def.id {
            Func::MakeTime => {
                let lowered = (0..3)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let payload = MakeTimePayload {
                    ansi: bound.ctx.mode == Mode::Ansi,
                }
                .encode()
                .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "make_time".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: lowered,
                })
            }
            Func::TimeTrunc => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "time_trunc".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1],
                })
            }
            Func::TimeDiff => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "time_diff".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1, a2],
                })
            }
            Func::TimeFromSeconds | Func::TimeFromMillis | Func::TimeFromMicros => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let unit = match bound.def.id {
                    Func::TimeFromSeconds => TimeFromUnit::Seconds,
                    Func::TimeFromMillis => TimeFromUnit::Millis,
                    Func::TimeFromMicros => TimeFromUnit::Micros,
                    _ => unreachable!(),
                };
                let payload = TimeFromUnitsPayload { unit }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "time_from_units".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::TimeToSeconds => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "time_to_seconds".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::TimeToMillis | Func::TimeToMicros => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let unit = if bound.def.id == Func::TimeToMillis {
                    TimeToUnit::Millis
                } else {
                    TimeToUnit::Micros
                };
                let payload = TimeToUnitsPayload { unit }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "time_to_units".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::ToTime | Func::TryToTime => {
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let pattern = bound
                    .params
                    .options
                    .iter()
                    .find_map(|(k, v)| (k == "pattern").then(|| v.clone()));
                let payload = ToTimePayload {
                    pattern,
                    is_try: bound.def.id == Func::TryToTime,
                }
                .encode()
                .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "to_time".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: lowered,
                })
            }
            Func::Hour | Func::Minute | Func::Second => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let field = match bound.def.id {
                    Func::Hour => TimePartField::Hour,
                    Func::Minute => TimePartField::Minute,
                    Func::Second => TimePartField::Second,
                    _ => unreachable!(),
                };
                let payload = TimePartPayload { field }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "time_part".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::TimeExtract => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let T::Time(p) = args[0].ty else {
                    return Err(Status::internal("time_extract expected TIME arg"));
                };
                let field_str = bound
                    .params
                    .options
                    .iter()
                    .find_map(|(k, v)| (k == "field").then_some(v.as_str()))
                    .ok_or_else(|| Status::internal("missing time_extract field"))?;
                let field = match field_str {
                    "HOUR" => TimePartField::Hour,
                    "MINUTE" => TimePartField::Minute,
                    "SECOND" => TimePartField::SecondWithFraction(p),
                    _ => return Err(Status::internal("invalid time_extract field")),
                };
                let payload = TimePartPayload { field }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "time_part".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::SubtractTimes => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "subtract_times".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1],
                })
            }
            _ => Err(Status::internal("unexpected non-TIME func in lower_time_call")),
        }
    }

    /// `spark.random_stream@1`: one `XORShiftRandom(seed + partitionIndex)` stream per
    /// occurrence and driver. A draw on a single-row source uses Spark's partition 0.
    fn lower_random_stream(&mut self, bound: &crate::scalar::Bound) -> Result<ExprId, Status> {
        let internal = |what: &str| Status::internal(format!("random_stream {what}"));
        let draw = match bound.def.id {
            Func::Rand => Draw::Rand {},
            Func::Randn => Draw::Randn {},
            Func::RandStr => match bound.params.literals.as_slice() {
                [(0, L::Int(n))] => Draw::RandStr {
                    length: u32::try_from(*n).map_err(|_| internal("length"))?,
                },
                _ => return Err(internal("length")),
            },
            Func::Uniform => match crate::scalar::uniform_endpoints(&bound.params) {
                Some((min, max)) => Draw::Uniform { min, max, ansi: bound.params.mode(&bound.ctx) == Mode::Ansi },
                // A NULL endpoint: Spark's replacement `Literal(null)`, after every analysis check.
                None => return self.push_lit(PlanLiteral::Null(lower_type(&bound.ret)?)),
            },
            _ => return Err(internal("function")),
        };
        let layout = if self.single_row_draws { Layout::SingleRow {} } else { Layout::Driver {} };
        let payload = RandomPayload { seed: bound.params.seed, layout, draw };
        // Re-derive the kernel's result type so a plan never disagrees with `restore()`.
        payload.return_type().map_err(Status::internal)?;
        self.push_expr(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: SPARK_NAMESPACE.into(),
                name: "random_stream".into(),
                version: KERNEL_VERSION,
                payload: payload.encode().map_err(Status::internal)?,
            },
            args: Vec::new(),
        })
    }

    // Out of line: `lower_call` recurses once per nesting level.
    #[inline(never)]
    fn lower_collation_key(&mut self, arg: ExprId, ty: &T) -> Result<ExprId, Status> {
        let collation = match ty {
            T::CollatedString(crate::ir::Collation::Utf8BinaryRtrim) => KeyCollation::Utf8BinaryRtrim,
            other => return Err(Status::internal(format!("no collation key for {other:?}"))),
        };
        self.push_expr(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: SPARK_NAMESPACE.into(),
                name: "collation_key".into(),
                version: KERNEL_VERSION,
                payload: CollationKeyPayload { collation }.encode().map_err(Status::internal)?,
            },
            args: vec![arg],
        })
    }

    #[inline(never)]
    fn lower_call(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        ret_ty: &T,
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        if crate::scalar::lowers_by_template(bound) {
            return self.lower_tpl_as(bound, &bound.body, args, ret_ty, env);
        }
        let mode = bound.params.mode(&bound.ctx);
        match bound.def.id {
            Func::RaiseError => self.lower_raise_error_call(&args[0], ret_ty, env),
            Func::Cast => self.lower_cast_call(bound, args, ret_ty, mode, env),
            Func::Add | Func::Sub | Func::Mul | Func::Div | Func::Quotient | Func::Rem => {
                if let Tpl::Fn(kname, _) = &bound.body
                    && matches!(
                        *kname,
                        "spark_interval_add"
                            | "spark_interval_sub"
                            | "spark_interval_mul"
                            | "spark_interval_div"
                            | "spark_interval_int_div"
                    )
                {
                    let family = match args[0].ty {
                        T::YearMonthInterval(..) => IntervalFamily::YearMonth,
                        T::DayTimeInterval(..) => IntervalFamily::DayTime,
                        _ => {
                            return Err(Status::internal(format!(
                                "{kname} expected interval lhs, got {:?}",
                                args[0].ty
                            )));
                        }
                    };
                    let lhs = self.lower_call_arg(bound, args, 0, env)?;
                    let rhs = self.lower_call_arg(bound, args, 1, env)?;
                    let (name, payload) = if *kname == "spark_interval_int_div" {
                        (
                            "interval_int_div",
                            IntervalIntDivPayload {
                                family,
                                ansi: mode == Mode::Ansi,
                            }
                            .encode()
                            .map_err(Status::internal)?,
                        )
                    } else {
                        let name = match *kname {
                            "spark_interval_add" => "interval_add",
                            "spark_interval_sub" => "interval_sub",
                            "spark_interval_mul" => "interval_mul",
                            "spark_interval_div" => "interval_div",
                            _ => unreachable!(),
                        };
                        (
                            name,
                            IntervalArithPayload {
                                family,
                                try_mode: mode == Mode::Try,
                            }
                            .encode()
                            .map_err(Status::internal)?,
                        )
                    };
                    return self.push_expr(ExprNode::ExternalScalar {
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: name.into(),
                            version: KERNEL_VERSION,
                            payload,
                        },
                        args: vec![lhs, rhs],
                    });
                }
                if let Tpl::Fn("spark_datetime_interval", _) = &bound.body {
                    use crate::ir::DayTimeField::Day;
                    use crate::spark_kernels::DatetimeIntervalOp as Op;
                    // `x - interval` is Spark's `x + UnaryMinus(interval)`.
                    let negate = bound.def.id == Func::Sub;
                    let zone = |t: &T| if *t == T::TimestampNtz { "UTC".into() } else { bound.ctx.tz.to_string() };
                    let op = match (&args[0].ty, &args[1].ty) {
                        (T::Date, T::YearMonthInterval(..)) => Op::DateAddYm { negate },
                        (T::Date, T::DayTimeInterval(Day, Day)) => Op::DateAddDays { negate },
                        (T::Date, T::DayTimeInterval(..)) => Op::DateAddDt { negate, tz: zone(&T::Timestamp) },
                        (t @ (T::Timestamp | T::TimestampNtz), T::YearMonthInterval(..)) => {
                            Op::TimestampAddYm { negate, tz: zone(t) }
                        }
                        (t @ (T::Timestamp | T::TimestampNtz), T::DayTimeInterval(..)) => {
                            Op::TimestampAddDt { negate, tz: zone(t) }
                        }
                        (T::Date, T::Date) if negate => Op::SubtractDates {},
                        // Mixed operands reach the common timestamp type inside the kernel.
                        (
                            l @ (T::Date | T::Timestamp | T::TimestampNtz),
                            r @ (T::Date | T::Timestamp | T::TimestampNtz),
                        ) if negate => {
                            use crate::spark_kernels::TsSource;
                            let src = |t: &T| match t {
                                T::Date => TsSource::Date,
                                T::Timestamp => TsSource::Ltz,
                                _ => TsSource::Ntz,
                            };
                            let ltz = *l == T::Timestamp || *r == T::Timestamp;
                            Op::SubtractTimestamps {
                                tz: zone(if ltz { &T::Timestamp } else { &T::TimestampNtz }),
                                left: src(l),
                                right: src(r),
                            }
                        }
                        (T::Time(p), T::DayTimeInterval(_, end)) => {
                            Op::TimeAddDt { negate, precision: *p, end: *end as u8 }
                        }
                        (l, r) => {
                            return Err(Status::internal(format!("datetime_interval operands {l:?}, {r:?}")));
                        }
                    };
                    let payload = crate::spark_kernels::DatetimeIntervalPayload { op, try_mode: mode == Mode::Try }
                        .encode()
                        .map_err(Status::internal)?;
                    let lhs = self.lower_call_arg(bound, args, 0, env)?;
                    let rhs = self.lower_call_arg(bound, args, 1, env)?;
                    return self.push_expr(ExprNode::ExternalScalar {
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: "datetime_interval".into(),
                            version: KERNEL_VERSION,
                            payload,
                        },
                        args: vec![lhs, rhs],
                    });
                }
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
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: kernel_name.into(),
                            version: KERNEL_VERSION,
                            payload: Vec::new(),
                        },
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
            Func::Abs if matches!(ret_ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) => {
                let family = match ret_ty {
                    T::YearMonthInterval(..) => IntervalFamily::YearMonth,
                    T::DayTimeInterval(..) => IntervalFamily::DayTime,
                    _ => unreachable!(),
                };
                let child = self.lower_expr(&args[0], env)?;
                let payload = IntervalFamilyPayload { family }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "interval_abs".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![child],
                })
            }
            Func::Positive => self.lower_expr(&args[0], env),
            Func::Negative => {
                if matches!(ret_ty, T::YearMonthInterval(..) | T::DayTimeInterval(..)) {
                    let child = self.lower_expr(&args[0], env)?;
                    let kname = if matches!(ret_ty, T::YearMonthInterval(..)) {
                        "negate_ym_interval"
                    } else {
                        "negate_dt_interval"
                    };
                    return self.push_expr(ExprNode::ExternalScalar {
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: kname.into(),
                            version: KERNEL_VERSION,
                            payload: Vec::new(),
                        },
                        args: vec![child],
                    });
                }
                if mode == Mode::Ansi && matches!(ret_ty, T::Byte | T::Short | T::Int | T::Long) {
                    let child = self.lower_expr(&args[0], env)?;
                    return self.push_expr(ExprNode::ExternalScalar {
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: "neg".into(),
                            version: KERNEL_VERSION,
                            payload: Vec::new(),
                        },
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
            Func::BitCount => {
                let child = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "bit_count".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![child],
                })
            }
            Func::BitGet => {
                let target = self.lower_call_arg(bound, args, 0, env)?;
                let pos = self.lower_call_arg(bound, args, 1, env)?;
                let func_name = bound
                    .params
                    .options
                    .iter()
                    .find(|(k, _)| k == "alias")
                    .map_or("bit_get", |(_, v)| v.as_str())
                    .to_owned();
                let payload = BitGetPayload { func_name }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "bit_get".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![target, pos],
                })
            }
            Func::ShiftLeft | Func::ShiftRight | Func::ShiftRightUnsigned => {
                let lhs = self.lower_call_arg(bound, args, 0, env)?;
                let rhs = self.lower_call_arg(bound, args, 1, env)?;
                let name = match bound.def.id {
                    Func::ShiftLeft => "shift_left",
                    Func::ShiftRight => "shift_right",
                    Func::ShiftRightUnsigned => "shift_right_unsigned",
                    _ => unreachable!(),
                };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: name.into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![lhs, rhs],
                })
            }
            Func::BRound => {
                let child = self.lower_call_arg(bound, args, 0, env)?;
                let scale = match bound.params.literals.first().map(|(_, l)| l) {
                    Some(L::Byte(n)) => i32::from(*n),
                    Some(L::Short(n)) => i32::from(*n),
                    Some(L::Int(n)) => *n,
                    Some(L::Long(n)) => *n as i32,
                    _ => 0,
                };
                let (out_p, out_s) = match ret_ty {
                    T::Decimal(p, s) => (Some(*p), Some(*s)),
                    _ => (None, None),
                };
                let payload = BRoundPayload {
                    scale,
                    ansi: bound.ctx.mode == Mode::Ansi,
                    out_p,
                    out_s,
                }
                .encode()
                .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "bround".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![child],
                })
            }
            Func::Ceil | Func::Floor => {
                let child = self.lower_call_arg(bound, args, 0, env)?;
                let scale = bound.params.literals.first().and_then(|(_, l)| match l {
                    L::Int(n) => Some(*n),
                    _ => None,
                });
                let (out_p, out_s) = match ret_ty {
                    T::Decimal(p, s) => (Some(*p), Some(*s)),
                    _ => (None, None),
                };
                let payload = CeilFloorPayload {
                    scale,
                    ansi: bound.ctx.mode == Mode::Ansi,
                    out_p,
                    out_s,
                }
                .encode()
                .map_err(Status::internal)?;
                let name = if bound.def.id == Func::Ceil { "ceil" } else { "floor" };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: name.into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![child],
                })
            }
            Func::Bin => {
                let child = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "bin".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![child],
                })
            }
            Func::Conv => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                let payload = ConvPayload { ansi: bound.ctx.mode == Mode::Ansi }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "conv".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0, a1, a2],
                })
            }
            Func::WidthBucket => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                let a3 = self.lower_call_arg(bound, args, 3, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "width_bucket".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1, a2, a3],
                })
            }
            Func::Sec | Func::Csc | Func::Cot | Func::Signum => {
                let child = self.lower_call_arg(bound, args, 0, env)?;
                let name = match bound.def.id {
                    Func::Signum => "signum",
                    Func::Sec => "sec",
                    Func::Csc => "csc",
                    Func::Cot => "cot",
                    _ => unreachable!(),
                };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: name.into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![child],
                })
            }
            Func::Mask => {
                let child = self.lower_call_arg(bound, args, 0, env)?;
                let opt_char = |key: &str| {
                    bound
                        .params
                        .options
                        .iter()
                        .find(|(k, _)| k == key)
                        .and_then(|(_, v)| v.chars().next())
                };
                let payload = MaskPayload {
                    upper: opt_char("upper"),
                    lower: opt_char("lower"),
                    digit: opt_char("digit"),
                    other: opt_char("other"),
                }
                .encode()
                .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "mask".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![child],
                })
            }
            Func::Unhex | Func::Hex => {
                let child = self.lower_call_arg(bound, args, 0, env)?;
                let name = if bound.def.id == Func::Unhex { "unhex" } else { "hex" };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: name.into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![child],
                })
            }
            Func::LPad | Func::RPad => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                let name = if bound.def.id == Func::LPad { "lpad" } else { "rpad" };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: name.into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1, a2],
                })
            }
            Func::Like => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let escape = bound
                    .params
                    .options
                    .iter()
                    .find(|(k, _)| k == "escape")
                    .and_then(|(_, v)| v.chars().next())
                    .unwrap_or('\\');
                let payload = LikePayload { escape }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "like".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0, a1],
                })
            }
            Func::ILike => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let escape = bound
                    .params
                    .options
                    .iter()
                    .find(|(k, _)| k == "escape")
                    .and_then(|(_, v)| v.chars().next())
                    .unwrap_or('\\');
                let payload = ILikePayload { escape }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "ilike".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0, a1],
                })
            }
            Func::SplitPart => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "split_part".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1, a2],
                })
            }
            Func::Left | Func::Right => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let name = if bound.def.id == Func::Left { "left" } else { "right" };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: name.into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1],
                })
            }
            Func::Replace => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "replace".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1, a2],
                })
            }
            Func::Concat => {
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let kernel_name = if matches!(ret_ty, T::Array(..)) {
                    "array_concat"
                } else {
                    "concat"
                };
                // GooseDB's ExternalScalar ABI caps arguments at 16; chunk left-to-right
                // while preserving strict NULL propagation and evaluation order.
                if lowered.len() <= 16 {
                    self.push_expr(ExprNode::ExternalScalar {
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: kernel_name.into(),
                            version: KERNEL_VERSION,
                            payload: Vec::new(),
                        },
                        args: lowered,
                    })
                } else {
                    let mut acc = self.push_expr(ExprNode::ExternalScalar {
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: kernel_name.into(),
                            version: KERNEL_VERSION,
                            payload: Vec::new(),
                        },
                        args: lowered[..16].to_vec(),
                    })?;
                    for chunk in lowered[16..].chunks(15) {
                        let mut step = Vec::with_capacity(1 + chunk.len());
                        step.push(acc);
                        step.extend_from_slice(chunk);
                        acc = self.push_expr(ExprNode::ExternalScalar {
                            func: PlanExternalFunc {
                                namespace: SPARK_NAMESPACE.into(),
                                name: kernel_name.into(),
                                version: KERNEL_VERSION,
                                payload: Vec::new(),
                            },
                            args: step,
                        })?;
                    }
                    Ok(acc)
                }
            }
            Func::Trim | Func::BTrim | Func::LTrim | Func::RTrim => {
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let mode = match bound.def.id {
                    Func::Trim | Func::BTrim => TrimMode::Both,
                    Func::LTrim => TrimMode::Left,
                    Func::RTrim => TrimMode::Right,
                    _ => unreachable!(),
                };
                let payload = TrimPayload { mode }.encode().map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "trim".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: lowered,
                })
            }
            Func::BitLength | Func::OctetLength | Func::CharLength => {
                let child = self.lower_call_arg(bound, args, 0, env)?;
                let mode = match bound.def.id {
                    Func::BitLength => StrLenMode::Bits,
                    Func::OctetLength => StrLenMode::Bytes,
                    Func::CharLength => StrLenMode::Chars,
                    _ => unreachable!(),
                };
                let payload = StrLenPayload { mode }.encode().map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "str_len".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![child],
                })
            }
            Func::DateAddMonths => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "date_add_months".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1],
                })
            }
            Func::Year
            | Func::Month
            | Func::DayOfMonth
            | Func::Quarter
            | Func::DayOfWeek
            | Func::DayOfYear
            | Func::WeekOfYear => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let field = match bound.def.id {
                    Func::Year => DatePartField::Year,
                    Func::Month => DatePartField::Month,
                    Func::DayOfMonth => DatePartField::DayOfMonth,
                    Func::Quarter => DatePartField::Quarter,
                    Func::DayOfWeek => DatePartField::DayOfWeek,
                    Func::DayOfYear => DatePartField::DayOfYear,
                    Func::WeekOfYear => DatePartField::WeekOfYear,
                    _ => unreachable!(),
                };
                let payload = DatePartPayload { field }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "date_part".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::MakeDate => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                let payload = AnsiPayload { ansi: bound.ctx.mode == Mode::Ansi }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "make_date".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0, a1, a2],
                })
            }
            Func::DateFromUnixDate => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "date_from_unix_date".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::UnixDate => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "unix_date".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::Weekday => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "weekday".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::ToDate
            | Func::ToTimestamp
            | Func::TryToTimestamp
            | Func::UnixTimestamp
            | Func::ToUnixTimestamp => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                if matches!(bound.def.id, Func::UnixTimestamp | Func::ToUnixTimestamp)
                    && matches!(args[0].ty, T::Timestamp | T::TimestampNtz)
                {
                    let payload = UnixEpochPayload { unit: UnixEpochUnit::TruncSeconds }
                        .encode()
                        .map_err(Status::internal)?;
                    return self.push_expr(ExprNode::ExternalScalar {
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: "unix_epoch".into(),
                            version: KERNEL_VERSION,
                            payload,
                        },
                        args: vec![a0],
                    });
                }
                let pattern = bound
                    .params
                    .literals
                    .iter()
                    .find_map(|(pos, lit)| {
                        if *pos == 1 {
                            if let L::String(s) = lit { Some(s.clone()) } else { None }
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| Status::internal("missing datetime pattern literal"))?;
                let (return_kind, suggestion_func, ansi) = match bound.def.id {
                    Func::ToDate => (
                        ParseDtReturnKind::Date,
                        "`try_to_date`",
                        bound.ctx.mode == Mode::Ansi,
                    ),
                    Func::ToTimestamp => (
                        ParseDtReturnKind::Timestamp,
                        "`try_to_timestamp`",
                        bound.ctx.mode == Mode::Ansi,
                    ),
                    Func::TryToTimestamp => {
                        (ParseDtReturnKind::Timestamp, "`try_to_timestamp`", false)
                    }
                    Func::UnixTimestamp | Func::ToUnixTimestamp => (
                        ParseDtReturnKind::UnixSeconds,
                        "`try_to_timestamp`",
                        bound.ctx.mode == Mode::Ansi,
                    ),
                    _ => unreachable!(),
                };
                let payload = ParseDtPatternPayload {
                    pattern,
                    ansi,
                    is_try: bound.def.id == Func::TryToTimestamp,
                    tz: bound.ctx.tz.to_string(),
                    return_kind,
                    suggestion_func: suggestion_func.into(),
                }
                .encode()
                .map_err(Status::internal)?;
                if payload.len() > 4096 {
                    return Err(crate::reject::unsupported(
                        "datetime-pattern",
                        "parse datetime pattern serialized payload exceeds 4096 bytes",
                    ));
                }
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "parse_dt_pattern".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::DateFormat => self.lower_date_format_call(bound, args, env),
            Func::RegexpExtract => {
                let lowered = (0..3)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "regexp_extract".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::Split
            | Func::RegexpExtractAll
            | Func::ToBinary
            | Func::TryToBinary
            | Func::ToCharNum
            | Func::VectorNorm
            | Func::VectorNormalize
            | Func::VectorCosineSimilarity
            | Func::VectorInnerProduct
            | Func::VectorL2Distance
            | Func::JsonArrayLength
            | Func::JsonObjectKeys
            | Func::ToJson
            | Func::FromJson
            | Func::SchemaOfJson
            | Func::Ascii => self.lower_wave3_scalar(bound, args, env),
            Func::RegexpReplace => {
                let mut lowered = (0..3)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let pos = match bound.params.literals.iter().find(|(idx, _)| *idx == 3) {
                    Some((_, lit)) => crate::scalar::eval_regexp_replace_pos(
                        lit,
                        bound.ctx.mode == Mode::Ansi,
                    )?
                    .unwrap_or(1),
                    None => 1,
                };
                let pos_expr =
                    self.push_expr(ExprNode::Literal { value: PlanLiteral::Int32(pos) })?;
                lowered.push(pos_expr);
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "regexp_replace".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::RegexpLike => {
                let lowered = (0..2)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "regexp_like".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::RegexpCount => {
                let lowered = (0..2)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "regexp_count".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::RegexpSubstr => {
                let lowered = (0..2)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "regexp_substr".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::RegexpInstr => {
                let lowered = (0..3)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "regexp_instr".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::ParseUrl => {
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let payload = AnsiPayload { ansi: bound.ctx.mode == Mode::Ansi }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "parse_url".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: lowered,
                })
            }
            Func::UrlEncode => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "url_encode".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::UrlDecode | Func::TryUrlDecode => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let payload = TryPayload { try_mode: bound.def.id == Func::TryUrlDecode }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "url_decode".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::Encode => {
                let lowered = (0..2)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "encode".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::Locate => {
                let lowered = (0..3)
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "locate".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::Lower | Func::Upper => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let payload = CaseConvertPayload { upper: bound.def.id == Func::Upper }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "case_convert".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::Uuid => self.push_expr(ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: SPARK_NAMESPACE.into(),
                    name: "uuid".into(),
                    version: KERNEL_VERSION,
                    payload: Vec::new(),
                },
                args: Vec::new(),
            }),
            Func::Randn | Func::Uniform | Func::RandStr => self.lower_random_stream(bound),
            Func::Rand if bound.params.seed.is_some() => self.lower_random_stream(bound),
            Func::BitwiseAnd | Func::BitwiseOr | Func::BitwiseXor => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let kname = match bound.def.id {
                    Func::BitwiseAnd => "bit_and",
                    Func::BitwiseOr => "bit_or",
                    _ => "bit_xor",
                };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: kname.into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1],
                })
            }
            Func::BitwiseNot => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "bit_not".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::Array | Func::Struct => {
                let mut lowered = Vec::with_capacity(args.len());
                for i in 0..args.len() {
                    let arg_id = self.lower_call_arg(bound, args, i, env)?;
                    lowered.push(self.guard_signed_zero_if_float(&args[i], arg_id)?);
                }
                self.push_expr(ExprNode::ScalarFunction {
                    name: "make_array".into(),
                    args: lowered,
                })
            }
            Func::Map => {
                if args.is_empty() {
                    return self.push_expr(ExprNode::ScalarFunction {
                        name: "make_array".into(),
                        args: Vec::new(),
                    });
                }
                let mut key_ids = Vec::with_capacity(args.len() / 2);
                let mut val_ids = Vec::with_capacity(args.len() / 2);
                for i in (0..args.len()).step_by(2) {
                    let k_id = self.lower_call_arg(bound, args, i, env)?;
                    let k_id = self.guard_signed_zero_if_float(&args[i], k_id)?;
                    let v_id = self.lower_call_arg(bound, args, i + 1, env)?;
                    let v_id = self.guard_signed_zero_if_float(&args[i + 1], v_id)?;
                    key_ids.push(k_id);
                    val_ids.push(v_id);
                }
                let keys_arr = self.push_expr(ExprNode::ScalarFunction {
                    name: "make_array".into(),
                    args: key_ids,
                })?;
                let vals_arr = self.push_expr(ExprNode::ScalarFunction {
                    name: "make_array".into(),
                    args: val_ids,
                })?;
                let key_is_float32 = matches!(ret_ty, T::Map(k, ..) if **k == T::Float);
                let payload = CreateMapPayload {
                    last_win: bound.ctx.map_key_dedup_last_win,
                    key_is_float32,
                }
                .encode()
                .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "create_map".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![keys_arr, vals_arr],
                })
            }
            Func::Subscript | Func::Get | Func::ElementAt | Func::TryElementAt => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let ret_tag = phys_type_tag(ret_ty);
                if matches!(args[0].ty, T::Map(..)) {
                    let payload = MapExtractPayload { ret_type: ret_tag }
                        .encode()
                        .map_err(Status::internal)?;
                    return self.push_expr(ExprNode::ExternalScalar {
                        func: PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: "map_extract".into(),
                            version: KERNEL_VERSION,
                            payload,
                        },
                        args: vec![a0, a1],
                    });
                }
                let mode = match bound.def.id {
                    Func::Subscript => ArrayExtractMode::Subscript,
                    Func::Get => ArrayExtractMode::Get,
                    Func::ElementAt => ArrayExtractMode::ElementAt,
                    Func::TryElementAt => ArrayExtractMode::TryElementAt,
                    _ => unreachable!(),
                };
                let ansi = bound.ctx.mode == Mode::Ansi;
                let payload = ArrayExtractPayload { mode, ansi, ret_type: ret_tag }
                    .encode()
                    .map_err(Status::internal)?;
                let extract = self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "array_extract".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0, a1],
                })?;
                // Match Spark 4.3.0 bug guard (`U-element-at-null-index`) when ANSI non-nullable
                // array extraction receives a nullable index.
                let needs_null_idx_guard = matches!(bound.def.id, Func::ElementAt | Func::Subscript)
                    && ansi
                    && args[1].nullable
                    && matches!(args[0].ty, T::Array(_, false))
                    && !args[0].nullable;
                if needs_null_idx_guard {
                    let a0_check = self.lower_call_arg(bound, args, 0, env)?;
                    let a1_check = self.lower_call_arg(bound, args, 1, env)?;
                    let a0_is_null = self.push_expr(ExprNode::IsNull { expr: a0_check })?;
                    let a1_is_null = self.push_expr(ExprNode::IsNull { expr: a1_check })?;
                    let null_val = self.push_lit(PlanLiteral::Null(lower_type(ret_ty)?))?;
                    let refuse = self.emit_raise_udf(
                        RaiseErrorPayload {
                            error_class: "U-element-at-null-index".into(),
                            sqlstate: None,
                            exception_kind: None,
                            message: "UNIMPLEMENTED [U-element-at-null-index]: nullable index on non-null array".into(),
                            parameters: Vec::new(),
                            dynamic_param_names: Vec::new(),
                            return_type: None,
                        },
                        Vec::new(),
                        ret_ty,
                    )?;
                    self.push_expr(ExprNode::Case {
                        operand: None,
                        when_then: vec![(a0_is_null, null_val), (a1_is_null, refuse)],
                        else_expr: Some(extract),
                    })
                } else {
                    Ok(extract)
                }
            }
            Func::Size | Func::ArraySize => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let null_as_minus_one =
                    bound.def.id == Func::Size && bound.ctx.legacy_size_of_null;
                let payload = CollectionSizePayload { null_as_minus_one }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "collection_size".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::StructExtract => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let ordinal = bound
                    .params
                    .options
                    .iter()
                    .find(|(k, _)| k == "ord")
                    .and_then(|(_, v)| v.parse::<usize>().ok())
                    .ok_or_else(|| Status::internal("struct_extract missing ordinal"))?;
                let payload = StructExtractPayload { ordinal, ret_type: phys_type_tag(ret_ty) }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "struct_extract".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::ArrayStructExtract => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let ordinal = bound
                    .params
                    .options
                    .iter()
                    .find(|(k, _)| k == "ord")
                    .and_then(|(_, v)| v.parse::<usize>().ok())
                    .ok_or_else(|| Status::internal("array_struct_extract missing ordinal"))?;
                let payload = ArrayStructExtractPayload { ordinal }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "array_struct_extract".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::MapContainsKey => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "map_contains_key".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1],
                })
            }
            Func::MapSort => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.wrap_map_sort(a0, ret_ty)
            }
            Func::MapKeys => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "map_keys".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::MapValues => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "map_values".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::MapEntries => {
                // Positional Variant encoding of MAP ([[k, v], ...]) is identical to ARRAY<STRUCT<key, value>>.
                self.lower_call_arg(bound, args, 0, env)
            }
            Func::ArrayContains => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "array_contains".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1],
                })
            }
            // Only the type changes: a collated string is the same Utf8 value.
            Func::Collate => self.lower_call_arg(bound, args, 0, env),
            Func::CollationKey => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.lower_collation_key(a0, &args[0].ty)
            }
            Func::Reverse => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "reverse".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0],
                })
            }
            Func::SortArray => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let asc = bound
                    .params
                    .options
                    .iter()
                    .find(|(k, _)| k == "asc")
                    .map(|(_, v)| v != "false")
                    .unwrap_or(true);
                let payload = SortArrayPayload { asc }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "sort_array".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0],
                })
            }
            Func::Slice => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "slice".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: vec![a0, a1, a2],
                })
            }
            Func::ArrayInsert => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let a2 = self.lower_call_arg(bound, args, 2, env)?;
                let a2 = self.guard_signed_zero_if_float(&args[2], a2)?;
                let payload = ArrayInsertPayload {
                    legacy_negative_index: bound.ctx.legacy_negative_index_in_array_insert,
                }
                .encode()
                .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "array_insert".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0, a1, a2],
                })
            }
            Func::ArraysZip => {
                if args.len() > 16 {
                    return Err(crate::unsupported("expansion", "arrays_zip with more than 16 arguments"));
                }
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "arrays_zip".into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::MakeTimestamp | Func::TryMakeTimestamp => {
                self.lower_make_timestamp_call(bound, args, env)
            }
            Func::MakeTime
            | Func::TimeTrunc
            | Func::TimeDiff
            | Func::TimeFromSeconds
            | Func::TimeFromMillis
            | Func::TimeFromMicros
            | Func::TimeToSeconds
            | Func::TimeToMillis
            | Func::TimeToMicros
            | Func::ToTime
            | Func::TryToTime
            | Func::TimeExtract
            | Func::SubtractTimes => self.lower_time_call(bound, args, env),
            Func::Hour | Func::Minute | Func::Second if matches!(args[0].ty, T::Time(..)) => {
                self.lower_time_call(bound, args, env)
            }
            Func::TimestampAdd | Func::TimestampDiff => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let unit = bound
                    .params
                    .literals
                    .iter()
                    .find_map(|(pos, lit)| {
                        if *pos == 0 {
                            if let L::String(s) = lit { Some(s.clone()) } else { None }
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| Status::internal("missing timestamp unit literal"))?;
                let ntz = if bound.def.id == Func::TimestampAdd {
                    *ret_ty == T::TimestampNtz
                } else {
                    args[0].ty == T::TimestampNtz && args[1].ty == T::TimestampNtz
                };
                let payload = TimestampUnitPayload {
                    unit,
                    tz: bound.ctx.tz.to_string(),
                    ntz,
                }
                .encode()
                .map_err(Status::internal)?;
                let kname = if bound.def.id == Func::TimestampAdd {
                    "timestamp_add"
                } else {
                    "timestamp_diff"
                };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: kname.into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0, a1],
                })
            }
            Func::NextDay => {
                let a0 = self.lower_call_arg(bound, args, 0, env)?;
                let a1 = self.lower_call_arg(bound, args, 1, env)?;
                let payload = AnsiPayload { ansi: bound.ctx.mode == Mode::Ansi }
                    .encode()
                    .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "next_day".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: vec![a0, a1],
                })
            }
            Func::MakeYmInterval | Func::MakeDtInterval => {
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let kname = if bound.def.id == Func::MakeYmInterval {
                    "make_ym_interval"
                } else {
                    "make_dt_interval"
                };
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: kname.into(),
                        version: KERNEL_VERSION,
                        payload: Vec::new(),
                    },
                    args: lowered,
                })
            }
            Func::MakeInterval => {
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                // `MakeInterval.failOnError` is the ANSI flag of the session that bound it.
                let payload = crate::spark_kernels::MakeIntervalPayload {
                    ansi: bound.ctx.mode == Mode::Ansi,
                }
                .encode()
                .map_err(Status::internal)?;
                self.push_expr(ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "make_interval".into(),
                        version: KERNEL_VERSION,
                        payload,
                    },
                    args: lowered,
                })
            }
            Func::Greatest | Func::Least => {
                let lowered = (0..args.len())
                    .map(|i| self.lower_call_arg(bound, args, i, env))
                    .collect::<Result<Vec<_>, _>>()?;
                let fname = if bound.def.id == Func::Greatest { "greatest" } else { "least" };
                self.push_expr(ExprNode::ScalarFunction {
                    name: fname.into(),
                    args: lowered,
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

    #[inline(never)]
    fn lower_wave3_scalar(
        &mut self,
        bound: &crate::scalar::Bound,
        args: &[Expr],
        env: &[SlotEntry],
    ) -> Result<ExprId, Status> {
        let lowered = (0..args.len())
            .map(|i| self.lower_call_arg(bound, args, i, env))
            .collect::<Result<Vec<_>, _>>()?;
        let (name, payload) = match bound.def.id {
            Func::Split => ("split", Vec::new()),
            Func::RegexpExtractAll => ("regexp_extract_all", Vec::new()),
            Func::ToBinary | Func::TryToBinary => {
                let format = bound
                    .params
                    .options
                    .iter()
                    .find_map(|(k, v)| (k == "fmt").then(|| v.clone()));
                let payload = ToBinaryPayload {
                    format,
                    fail_on_error: bound.def.id == Func::ToBinary,
                }
                .encode()
                .map_err(Status::internal)?;
                ("to_binary", payload)
            }
            Func::ToCharNum => {
                let format = bound
                    .params
                    .options
                    .iter()
                    .find_map(|(k, v)| (k == "fmt").then(|| v.clone()))
                    .ok_or_else(|| Status::internal("missing to_char_num format option"))?;
                let payload = ToCharNumPayload { format }.encode().map_err(Status::internal)?;
                if payload.len() > 4096 {
                    return Err(crate::reject::unsupported(
                        "format",
                        "to_char serialized payload exceeds 4096 bytes",
                    ));
                }
                ("to_char_num", payload)
            }
            Func::VectorNorm => ("vector_norm", Vec::new()),
            Func::VectorNormalize => ("vector_normalize", Vec::new()),
            Func::VectorCosineSimilarity => ("vector_cosine_similarity", Vec::new()),
            Func::VectorInnerProduct => ("vector_inner_product", Vec::new()),
            Func::VectorL2Distance => ("vector_l2_distance", Vec::new()),
            Func::JsonArrayLength => ("json_array_length", Vec::new()),
            Func::JsonObjectKeys => ("json_object_keys", Vec::new()),
            Func::Ascii => ("ascii", Vec::new()),
            Func::ToJson => {
                let ty = crate::types::to_json_type_node(&args[0].ty)?;
                let opt = |key: &str| {
                    bound
                        .params
                        .options
                        .iter()
                        .find(|(k, _)| k == key)
                        .map(|(_, v)| v.clone())
                };
                let tz = opt("tz").unwrap_or_else(|| bound.ctx.tz.to_string());
                let payload = ToJsonPayload {
                    ty,
                    tz,
                    ignore_null_fields: opt("in").is_none_or(|v| v != "0"),
                    date_format: opt("df"),
                    timestamp_format: opt("tf"),
                    timestamp_ntz_format: opt("nf"),
                    time_format: opt("mf"),
                    pretty: opt("p").is_some_and(|v| v == "1"),
                    escape_non_ascii: opt("na").is_some_and(|v| v == "1"),
                }
                .encode()
                .map_err(Status::internal)?;
                if payload.len() > 4096 {
                    return Err(crate::reject::unsupported(
                        "json-schema",
                        "to_json serialized payload exceeds 4096 bytes",
                    ));
                }
                ("to_json", payload)
            }
            Func::FromJson => {
                let target = bound
                    .params
                    .target
                    .as_ref()
                    .ok_or_else(|| Status::internal("from_json missing target schema"))?;
                let schema = crate::types::to_json_type_node(target)?;
                let opt = |key: &str| {
                    bound
                        .params
                        .options
                        .iter()
                        .find(|(k, _)| k == key)
                        .map(|(_, v)| v.clone())
                };
                let flag = |key: &str, def: bool| match opt(key).as_deref() {
                    Some("1") => true,
                    Some("0") => false,
                    _ => def,
                };
                let tz = opt("tz").unwrap_or_else(|| bound.ctx.tz.to_string());
                let scanner = JsonScannerOpts {
                    allow_single_quotes: flag("sq", true),
                    allow_unquoted_control_chars: flag("ctrl", false),
                    allow_numeric_leading_zeros: flag("lz", false),
                    allow_non_numeric_numbers: flag("nn", true),
                    allow_comments: flag("cm", false),
                    allow_unquoted_field_names: flag("uf", false),
                    allow_backslash_escaping_any_char: flag("bs", false),
                };
                let payload = FromJsonPayload {
                    schema,
                    tz,
                    date_format: opt("df"),
                    timestamp_format: opt("tf"),
                    timestamp_ntz_format: opt("nf"),
                    time_format: opt("mf"),
                    corrupt_col: Some(opt("cc").unwrap_or_else(|| "_corrupt_record".into())),
                    scanner,
                    now_micros: bound.ctx.now,
                    unsupported_mode: opt("um"),
                    corrupt_type_error: opt("ct"),
                }
                .encode()
                .map_err(Status::internal)?;
                if payload.len() > 4096 {
                    return Err(crate::reject::unsupported(
                        "json-schema",
                        "from_json serialized payload exceeds 4096 bytes",
                    ));
                }
                ("from_json", payload)
            }
            Func::SchemaOfJson => {
                let opt = |key: &str| {
                    bound
                        .params
                        .options
                        .iter()
                        .find(|(k, _)| k == key)
                        .map(|(_, v)| v.clone())
                };
                let flag = |key: &str, def: bool| match opt(key).as_deref() {
                    Some("1") => true,
                    Some("0") => false,
                    _ => def,
                };
                let opts = JsonInferOptions {
                    primitives_as_string: flag("ps", false),
                    prefers_decimal: flag("pd", false),
                    drop_field_if_all_null: flag("df", false),
                    scanner: JsonScannerOpts {
                        allow_single_quotes: flag("sq", true),
                        allow_unquoted_control_chars: flag("ctrl", false),
                        allow_numeric_leading_zeros: flag("lz", false),
                        allow_non_numeric_numbers: flag("nn", true),
                        allow_comments: flag("cm", false),
                        allow_unquoted_field_names: flag("uf", false),
                        allow_backslash_escaping_any_char: flag("bs", false),
                    },
                };
                let payload = SchemaOfJsonPayload { opts }
                    .encode()
                    .map_err(Status::internal)?;
                ("schema_of_json", payload)
            }
            _ => unreachable!(),
        };
        self.push_expr(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: SPARK_NAMESPACE.into(),
                name: name.into(),
                version: KERNEL_VERSION,
                payload,
            },
            args: lowered,
        })
    }

    fn guard_signed_zero_if_float(
        &mut self,
        expr: &Expr,
        expr_id: ExprId,
    ) -> Result<ExprId, Status> {
        if !matches!(expr.ty, T::Float | T::Double) {
            return Ok(expr_id);
        }
        let known_safe = match expr.kind {
            Kind::Lit(L::Float(v)) => !(v == 0.0 && v.is_sign_negative()),
            Kind::Lit(L::Double(v)) => !(v == 0.0 && v.is_sign_negative()),
            Kind::Lit(L::Null(_)) => true,
            _ => false,
        };
        if known_safe {
            return Ok(expr_id);
        }
        self.push_expr(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: SPARK_NAMESPACE.into(),
                name: "guard_signed_zero".into(),
                version: KERNEL_VERSION,
                payload: Vec::new(),
            },
            args: vec![expr_id],
        })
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
            func: PlanExternalFunc {
                namespace: SPARK_NAMESPACE.into(),
                name: "raise_error".into(),
                version: KERNEL_VERSION,
                payload: encoded,
            },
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

enum FusedConjunct<'a> {
    Col(Id),
    Expr(&'a Expr),
}

struct FusedFilterChain<'a> {
    next_idx: usize,
    helper_batches: Vec<Vec<(Id, &'a Expr)>>,
    conjuncts: Vec<FusedConjunct<'a>>,
}

/// Detects a contiguous sequence of infallible, non-volatile, dead-after-filter
/// `Op::Let(Binding::Slot)` ops ending in `Op::Filter(Ref(last_id))`, where each slot
/// is guarded only by `Test::True` (as emitted by `place.rs::Placement::filter`).
/// Batches any intermediate helper slots referenced by later bodies into layered
/// `Project` nodes and fuses all guard/predicate slots into a balanced `AND` `Filter`.
fn mark_non_true_guard_uses(expr: &Expr, out: &mut HashSet<Id>) {
    match &expr.kind {
        Kind::Ref(id) => {
            out.insert(*id);
        }
        Kind::Guard(g_id, Test::True, body) => {
            mark_non_true_guard_uses(body, out);
            let _ = g_id;
        }
        Kind::Guard(g_id, _, body) => {
            out.insert(*g_id);
            mark_non_true_guard_uses(body, out);
        }
        Kind::Call(_, args) => {
            for arg in args {
                mark_non_true_guard_uses(arg, out);
            }
        }
        Kind::ScalarSubquery { outer_refs, .. } | Kind::Exists { outer_refs, .. } => {
            out.extend(outer_refs.iter().copied());
        }
        Kind::InSubquery { expr, outer_refs, .. } => {
            mark_non_true_guard_uses(expr, out);
            out.extend(outer_refs.iter().copied());
        }
        Kind::With(id, val, body) => {
            out.insert(*id);
            mark_non_true_guard_uses(val, out);
            mark_non_true_guard_uses(body, out);
        }
        Kind::Lit(_) | Kind::OuterRef { .. } => {}
    }
}

struct StageGuardOpt {
    aliases: HashMap<Id, Id>,
    true_guards_of: HashMap<Id, HashSet<Id>>,
    inlined_guards: HashMap<Id, Expr>,
}

fn strip_redundant_outer_guards<'a>(
    mut expr: &'a Expr,
    aliases: &HashMap<Id, Id>,
    true_guards_of: &HashMap<Id, HashSet<Id>>,
) -> &'a Expr {
    while let Kind::Guard(g_id, Test::True, body) = &expr.kind {
        let ra = aliases.get(g_id).copied().unwrap_or(*g_id);
        if let Kind::Guard(inner_g, Test::True, _) = &body.kind {
            let rb = aliases.get(inner_g).copied().unwrap_or(*inner_g);
            if true_guards_of.get(&rb).is_some_and(|s| s.contains(&ra)) {
                expr = body.as_ref();
                continue;
            }
        }
        break;
    }
    expr
}

fn count_effective_true_guard_uses(
    expr: &Expr,
    aliases: &HashMap<Id, Id>,
    true_guards_of: &HashMap<Id, HashSet<Id>>,
    counts: &mut HashMap<Id, usize>,
) {
    match &expr.kind {
        Kind::Guard(g_id, Test::True, body) => {
            let ra = aliases.get(g_id).copied().unwrap_or(*g_id);
            if let Kind::Guard(inner_g, Test::True, _) = &body.kind {
                let rb = aliases.get(inner_g).copied().unwrap_or(*inner_g);
                if true_guards_of.get(&rb).is_some_and(|s| s.contains(&ra)) {
                    count_effective_true_guard_uses(body, aliases, true_guards_of, counts);
                    return;
                }
            }
            *counts.entry(ra).or_insert(0) += 1;
            count_effective_true_guard_uses(body, aliases, true_guards_of, counts);
        }
        Kind::Guard(_, _, body) => {
            count_effective_true_guard_uses(body, aliases, true_guards_of, counts);
        }
        Kind::Call(_, args) => {
            for arg in args {
                count_effective_true_guard_uses(arg, aliases, true_guards_of, counts);
            }
        }
        Kind::InSubquery { expr, .. } => {
            count_effective_true_guard_uses(expr, aliases, true_guards_of, counts);
        }
        Kind::With(_, val, body) => {
            count_effective_true_guard_uses(val, aliases, true_guards_of, counts);
            count_effective_true_guard_uses(body, aliases, true_guards_of, counts);
        }
        Kind::Ref(_)
        | Kind::Lit(_)
        | Kind::OuterRef { .. }
        | Kind::ScalarSubquery { .. }
        | Kind::Exists { .. } => {}
    }
}

/// Identifies `Placement::guarded` prefix-helper slots (`Guard(a, True, true)` or
/// `Guard(a, True, Guard(b, True, true))` where `b` is already `Test::True`-guarded by `a`)
/// and single-use infallible `Test::True` guard slots, avoiding redundant `PlanNode::Project`
/// layers on wide filter chains while preserving exact short-circuit and error semantics.
fn compute_redundant_guard_aliases(stage: &Stage) -> StageGuardOpt {
    let mut non_true_uses: HashSet<Id> = stage.output.iter().map(|a| a.id).collect();
    for key in &stage.order {
        non_true_uses.insert(key.id);
    }
    for op in &stage.ops {
        match op {
            Op::Let(Binding::Slot { expr, .. }) | Op::Filter(expr) => {
                mark_non_true_guard_uses(expr, &mut non_true_uses);
            }
            Op::Let(Binding::Project(items)) => {
                for (_, expr) in items {
                    mark_non_true_guard_uses(expr, &mut non_true_uses);
                }
            }
            Op::Aggregate { keys, calls } => {
                for (_, expr) in keys {
                    mark_non_true_guard_uses(expr, &mut non_true_uses);
                }
                for (_, call) in calls {
                    if let Some(arg) = &call.arg {
                        mark_non_true_guard_uses(arg, &mut non_true_uses);
                    }
                    if let Some(filter) = &call.filter {
                        mark_non_true_guard_uses(filter, &mut non_true_uses);
                    }
                }
            }
            Op::Window { partition, order, calls } => {
                for expr in partition {
                    mark_non_true_guard_uses(expr, &mut non_true_uses);
                }
                for key in order {
                    mark_non_true_guard_uses(&key.expr, &mut non_true_uses);
                }
                for (_, call) in calls {
                    for arg in &call.args {
                        mark_non_true_guard_uses(arg, &mut non_true_uses);
                    }
                    if let Some(filter) = &call.filter {
                        mark_non_true_guard_uses(filter, &mut non_true_uses);
                    }
                }
            }
            Op::Sort(keys) => {
                for key in keys {
                    non_true_uses.insert(key.id);
                }
            }
            Op::Limit { .. } => {}
        }
    }

    let mut aliases: HashMap<Id, Id> = HashMap::new();
    let mut true_guards_of: HashMap<Id, HashSet<Id>> = HashMap::new();
    for op in &stage.ops {
        let Op::Let(Binding::Slot {
            id,
            expr,
            materialize: false,
        }) = op
        else {
            continue;
        };
        let mut guards = Vec::new();
        let mut cur = expr;
        while let Kind::Guard(g_id, Test::True, inner) = &cur.kind {
            guards.push(aliases.get(g_id).copied().unwrap_or(*g_id));
            cur = inner.as_ref();
        }
        if !non_true_uses.contains(id) && matches!(cur.kind, Kind::Lit(L::Boolean(true))) {
            match guards.as_slice() {
                [a] => {
                    aliases.insert(*id, *a);
                    continue;
                }
                [a, b] if true_guards_of.get(b).is_some_and(|s| s.contains(a)) => {
                    aliases.insert(*id, *b);
                    continue;
                }
                _ => {}
            }
        }
        if !guards.is_empty() {
            true_guards_of.insert(*id, guards.into_iter().collect());
        }
    }

    // Count effective `Test::True` guard uses (ignoring elided prefix ops and redundant
    // outer guards) to identify single-use infallible guard slots safe to inline.
    let mut guard_use_counts: HashMap<Id, usize> = HashMap::new();
    for op in &stage.ops {
        match op {
            Op::Let(Binding::Slot { id, expr, .. }) => {
                if aliases.contains_key(id) {
                    continue;
                }
                count_effective_true_guard_uses(expr, &aliases, &true_guards_of, &mut guard_use_counts);
            }
            Op::Filter(expr) => {
                count_effective_true_guard_uses(expr, &aliases, &true_guards_of, &mut guard_use_counts);
            }
            Op::Let(Binding::Project(items)) => {
                for (_, expr) in items {
                    count_effective_true_guard_uses(expr, &aliases, &true_guards_of, &mut guard_use_counts);
                }
            }
            Op::Aggregate { keys, calls } => {
                for (_, expr) in keys {
                    count_effective_true_guard_uses(expr, &aliases, &true_guards_of, &mut guard_use_counts);
                }
                for (_, call) in calls {
                    if let Some(arg) = &call.arg {
                        count_effective_true_guard_uses(arg, &aliases, &true_guards_of, &mut guard_use_counts);
                    }
                    if let Some(filter) = &call.filter {
                        count_effective_true_guard_uses(filter, &aliases, &true_guards_of, &mut guard_use_counts);
                    }
                }
            }
            Op::Window { partition, order, calls } => {
                for expr in partition {
                    count_effective_true_guard_uses(expr, &aliases, &true_guards_of, &mut guard_use_counts);
                }
                for key in order {
                    count_effective_true_guard_uses(&key.expr, &aliases, &true_guards_of, &mut guard_use_counts);
                }
                for (_, call) in calls {
                    for arg in &call.args {
                        count_effective_true_guard_uses(arg, &aliases, &true_guards_of, &mut guard_use_counts);
                    }
                    if let Some(filter) = &call.filter {
                        count_effective_true_guard_uses(filter, &aliases, &true_guards_of, &mut guard_use_counts);
                    }
                }
            }
            Op::Sort(_) | Op::Limit { .. } => {}
        }
    }

    let mut inlined_guards: HashMap<Id, Expr> = HashMap::new();
    // Only inline single-use guard slots on very deep stages approaching `MAX_PLAN_DEPTH`
    // so ordinary `WHERE` chains keep flat `AND` filters for predicate pushdown & decorrelation.
    if stage.ops.len() > 128 {
        for i in 0..stage.ops.len() {
            let Op::Let(Binding::Slot {
                id: s1,
                expr: e1,
                materialize: false,
            }) = &stage.ops[i]
            else {
                continue;
            };
            if aliases.contains_key(s1)
                || non_true_uses.contains(s1)
                || e1.fallible()
                || e1.produces_draw()
                || guard_use_counts.get(s1) != Some(&1)
            {
                continue;
            }
            // Keep expression nesting shallow: do not chain already-inlined guards.
            let stripped_e1 = strip_redundant_outer_guards(e1, &aliases, &true_guards_of);
            let mut e1_refs = HashSet::new();
            stripped_e1.refs(&mut e1_refs);
            if e1_refs
                .iter()
                .any(|r| inlined_guards.contains_key(&aliases.get(r).copied().unwrap_or(*r)))
            {
                continue;
            }
            // Verify the next non-elided op is a Slot that consumes `s1` as a `Test::True` guard.
            let mut next_idx = i + 1;
            while let Some(Op::Let(Binding::Slot { id, .. })) = stage.ops.get(next_idx) {
                if aliases.contains_key(id) {
                    next_idx += 1;
                } else {
                    break;
                }
            }
            if let Some(Op::Let(Binding::Slot {
                expr: e2,
                materialize: false,
                ..
            })) = stage.ops.get(next_idx)
            {
                let mut next_uses = HashMap::new();
                count_effective_true_guard_uses(e2, &aliases, &true_guards_of, &mut next_uses);
                if next_uses.get(s1) == Some(&1) {
                    inlined_guards.insert(*s1, stripped_e1.clone());
                }
            }
        }
    }

    StageGuardOpt {
        aliases,
        true_guards_of,
        inlined_guards,
    }
}

fn expr_refs_any(expr: &Expr, set: &HashSet<Id>) -> bool {
    if set.is_empty() {
        return false;
    }
    let mut refs = HashSet::new();
    expr.refs(&mut refs);
    refs.iter().any(|id| set.contains(id))
}

fn try_fuse_infallible_filter_chain<'a>(
    ops: &'a [Op],
    start: usize,
    live_after: &[HashSet<Id>],
    guard_aliases: &HashMap<Id, Id>,
    inlined_guards: &HashMap<Id, Expr>,
) -> Option<FusedFilterChain<'a>> {
    let mut chain_ids = HashSet::new();
    let mut raw_slots: Vec<(Id, &'a Expr)> = Vec::new();
    let mut idx = start;
    while let Some(Op::Let(Binding::Slot {
        id,
        expr,
        materialize: false,
    })) = ops.get(idx)
    {
        if expr.fallible()
            || expr.produces_draw()
            || guard_aliases.contains_key(id)
            || inlined_guards.contains_key(id)
        {
            return None;
        }
        chain_ids.insert(*id);
        raw_slots.push((*id, expr));
        idx += 1;
    }
    if raw_slots.is_empty() {
        return None;
    }
    let Some(Op::Filter(cond)) = ops.get(idx) else {
        return None;
    };
    let last_id = raw_slots.last()?.0;
    if cond.id() != Some(last_id) {
        return None;
    }
    let live_after_filter = &live_after[idx];
    if chain_ids.iter().any(|id| live_after_filter.contains(id)) {
        return None;
    }

    // Compute the strict dominating guard set backwards from `last_id`.
    // Only outer `Test::True` guards that strictly dominate the final filter
    // predicate may be hoisted into the fused top-level AND. Any intermediate
    // slot with a non-dominating guard (e.g. a branch inside nested IF/CASE)
    // aborts fusion.
    let mut slot_map: HashMap<Id, (usize, &'a Expr)> = HashMap::with_capacity(raw_slots.len());
    for (pos, &(id, expr)) in raw_slots.iter().enumerate() {
        slot_map.insert(id, (pos, expr));
    }
    let mut dominating: HashSet<Id> = HashSet::new();
    dominating.insert(last_id);
    let mut work = vec![last_id];
    while let Some(cur_id) = work.pop() {
        let (pos, mut expr) = slot_map[&cur_id];
        while let Kind::Guard(g_id, test, inner) = &expr.kind {
            if !matches!(test, Test::True) {
                return None;
            }
            let resolved_g = guard_aliases.get(g_id).copied().unwrap_or(*g_id);
            if inlined_guards.contains_key(&resolved_g) {
                return None;
            }
            if let Some(&(g_pos, _)) = slot_map.get(&resolved_g) {
                if g_pos >= pos {
                    return None;
                }
                if dominating.insert(resolved_g) {
                    work.push(resolved_g);
                }
            }
            expr = inner.as_ref();
        }
    }

    let mut seen_before = HashSet::new();
    let mut pre_guard_set = HashSet::new();
    let mut pre_chain_guards: Vec<Id> = Vec::new();
    let mut used_in_body = HashSet::new();
    let mut unwrapped: Vec<(Id, &'a Expr, bool, Vec<Id>)> = Vec::with_capacity(raw_slots.len());

    for (id, mut expr) in raw_slots {
        let is_dom = dominating.contains(&id);
        let mut had_guard = false;
        if is_dom {
            while let Kind::Guard(g_id, test, inner) = &expr.kind {
                if !matches!(test, Test::True) {
                    return None;
                }
                had_guard = true;
                let resolved_g = guard_aliases.get(g_id).copied().unwrap_or(*g_id);
                if inlined_guards.contains_key(&resolved_g) {
                    return None;
                }
                if chain_ids.contains(&resolved_g) {
                    if !seen_before.contains(&resolved_g) {
                        return None;
                    }
                } else if pre_guard_set.insert(resolved_g) {
                    pre_chain_guards.push(resolved_g);
                }
                expr = inner.as_ref();
            }
        } else if matches!(expr.kind, Kind::Guard(..)) {
            // Non-dominating branch guard (e.g. nested IF/CASE branch): abort fusion.
            return None;
        }
        let mut refs = HashSet::new();
        expr.refs(&mut refs);
        let mut chain_refs = Vec::new();
        for r in refs {
            if chain_ids.contains(&r) {
                if !seen_before.contains(&r) {
                    return None;
                }
                used_in_body.insert(r);
                chain_refs.push(r);
            }
        }
        unwrapped.push((id, expr, had_guard, chain_refs));
        seen_before.insert(id);
    }

    // Do not strip guards from any slot whose guarded NULL semantics are
    // observed by a downstream expression body in the chain.
    if unwrapped
        .iter()
        .any(|(id, _, had_guard, _)| *had_guard && used_in_body.contains(id))
    {
        return None;
    }

    let mut helper_batches: Vec<Vec<(Id, &'a Expr)>> = Vec::new();
    let mut current_batch: Vec<(Id, &'a Expr)> = Vec::new();
    let mut current_batch_ids = HashSet::new();
    for (id, expr, _, chain_refs) in &unwrapped {
        if !used_in_body.contains(id) {
            continue;
        }
        if chain_refs.iter().any(|r| current_batch_ids.contains(r)) && !current_batch.is_empty() {
            helper_batches.push(std::mem::take(&mut current_batch));
            current_batch_ids.clear();
        }
        current_batch.push((*id, *expr));
        current_batch_ids.insert(*id);
    }
    if !current_batch.is_empty() {
        helper_batches.push(current_batch);
    }

    let mut conjuncts = Vec::with_capacity(pre_chain_guards.len() + dominating.len());
    for g_id in pre_chain_guards {
        conjuncts.push(FusedConjunct::Col(g_id));
    }
    for (id, expr, _, _) in &unwrapped {
        if dominating.contains(id) {
            if used_in_body.contains(id) {
                conjuncts.push(FusedConjunct::Col(*id));
            } else if !matches!(expr.kind, Kind::Lit(L::Boolean(true))) {
                conjuncts.push(FusedConjunct::Expr(*expr));
            }
        }
    }
    if conjuncts.is_empty() {
        return None;
    }
    Some(FusedFilterChain {
        next_idx: idx + 1,
        helper_batches,
        conjuncts,
    })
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
            }
            Op::Let(Binding::Project(items)) => {
                for (id, _) in items {
                    live.remove(id);
                }
                for (_, expr) in items {
                    expr.refs(&mut live);
                }
            }
            Op::Filter(cond) => {
                cond.refs(&mut live);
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
                }
                for (_, call) in calls {
                    if let Some(arg) = &call.arg {
                        arg.refs(&mut live);
                    }
                    if let Some(filter) = &call.filter {
                        filter.refs(&mut live);
                    }
                }
            }
            Op::Window {
                partition,
                order,
                calls,
            } => {
                for (id, _) in calls {
                    live.remove(id);
                }
                for expr in partition
                    .iter()
                    .chain(order.iter().map(|k| &k.expr))
                    .chain(calls.iter().flat_map(|(_, c)| c.filter.iter().chain(&c.args)))
                {
                    expr.refs(&mut live);
                }
            }
        }
    }
    live_after
}

fn is_empty_window_frame(frame: Option<&WindowFrame>) -> bool {
    matches!(
        frame,
        Some(
            WindowFrame::Rows { start: RowBound::CurrentRow, end: RowBound::Preceding(_) }
                | WindowFrame::Rows { start: RowBound::Following(_), end: RowBound::CurrentRow }
                | WindowFrame::Range { start: RangeBound::CurrentRow, end: RangeBound::Preceding(_) }
                | WindowFrame::Range { start: RangeBound::Following(_), end: RangeBound::CurrentRow }
        )
    )
}

fn lower_window_frame(frame: &WindowFrame) -> PlanWindowFrame {
    match frame {
        WindowFrame::Rows { start, end } => PlanWindowFrame::Rows {
            start: lower_row_bound(*start),
            end: lower_row_bound(*end),
        },
        WindowFrame::Range { start, end } => PlanWindowFrame::Range {
            start: lower_range_bound(start),
            end: lower_range_bound(end),
        },
    }
}

fn lower_row_bound(b: RowBound) -> PlanRowFrameBound {
    match b {
        RowBound::UnboundedPreceding => PlanRowFrameBound::UnboundedPreceding,
        RowBound::Preceding(n) => PlanRowFrameBound::Preceding(n),
        RowBound::CurrentRow => PlanRowFrameBound::CurrentRow,
        RowBound::Following(n) => PlanRowFrameBound::Following(n),
        RowBound::UnboundedFollowing => PlanRowFrameBound::UnboundedFollowing,
    }
}

fn lower_range_bound(b: &RangeBound) -> PlanRangeFrameBound {
    match b {
        RangeBound::UnboundedPreceding => PlanRangeFrameBound::UnboundedPreceding,
        RangeBound::Preceding(o) => PlanRangeFrameBound::Preceding(lower_range_offset(o)),
        RangeBound::CurrentRow => PlanRangeFrameBound::CurrentRow,
        RangeBound::Following(o) => PlanRangeFrameBound::Following(lower_range_offset(o)),
        RangeBound::UnboundedFollowing => PlanRangeFrameBound::UnboundedFollowing,
    }
}

fn lower_range_offset(o: &RangeOffset) -> PlanRangeOffset {
    match o {
        RangeOffset::Exact { value, scale } => PlanRangeOffset::Exact {
            value: value.to_string(),
            scale: *scale,
        },
    }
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
        T::String | T::CollatedString(_) => PlanType::Utf8,
        // A calendar interval is its 16-byte little-endian carrier.
        T::Binary | T::CalendarInterval => PlanType::Binary,
        T::Date => PlanType::Date32,
        T::Timestamp | T::TimestampNtz => PlanType::TimestampMicros,
        T::YearMonthInterval(..) => PlanType::Int32,
        T::DayTimeInterval(..) | T::Time(..) => PlanType::Int64,
        // Epoch nanoseconds as an exact i128; only the audited nanosecond casts read it.
        T::TimestampNanos { .. } => PlanType::Decimal { precision: NANOS_CARRIER_PRECISION, scale: 0 },
        T::Array(..) | T::Map(..) | T::Struct(_) if crate::types::contains_timestamp_nanos(ty) => {
            return Err(crate::unsupported("type", "nanosecond timestamp inside complex types"));
        }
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
        L::YearMonthInterval { start, end, .. } => T::YearMonthInterval(*start, *end),
        L::DayTimeInterval { start, end, .. } => T::DayTimeInterval(*start, *end),
        L::Time { precision, .. } => T::Time(*precision),
        L::CalendarInterval { .. } => T::CalendarInterval,
        L::TimestampNanos { precision, ntz, .. } => T::TimestampNanos { precision: *precision, ntz: *ntz },
        L::LocalTimestampNanos { precision, .. } => T::TimestampNanos { precision: *precision, ntz: false },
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
        L::YearMonthInterval { months, .. } => PlanLiteral::Int32(*months),
        L::DayTimeInterval { micros, .. } => PlanLiteral::Int64(*micros),
        L::Time { nanos, .. } => PlanLiteral::Int64(*nanos),
        L::CalendarInterval { months, days, micros } => PlanLiteral::Binary(
            crate::spark_kernels::CalendarInterval { months: *months, days: *days, micros: *micros }
                .encode()
                .to_vec(),
        ),
        L::TimestampNanos { nanos, .. } => PlanLiteral::Decimal128 {
            value: nanos.to_string(),
            precision: NANOS_CARRIER_PRECISION,
            scale: 0,
        },
        L::LocalTimestampNanos { .. } => {
            return Err(Status::internal("unbound local nanosecond timestamp literal"));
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
        T::YearMonthInterval(..) => PlanLiteral::Int32(0),
        T::DayTimeInterval(..) => PlanLiteral::Int64(0),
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

        // Seeded `rand(7)` across intermediate slots is reproducible and in [0, 1).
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
            data: Some(ipc_bytes.into()),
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
            transport: Transport::Embedded,
            cancelled: &cancelled,
            budget: Budget::default(),
            guards: Vec::new(),
            remote_scans: Vec::new(),
            local_scans: 0,
            pending_uploads: Vec::new(),
            import_bytes: 0,
            insert_map_sort_in_distinct: true,
            enforce_contract: false,
            outer_envs: Vec::new(),
            guard_aliases: HashMap::new(),
            true_guards_of: HashMap::new(),
            inlined_guards: HashMap::new(),
            fallible_ids: HashSet::new(),
            cte_fallible_cols: HashMap::new(),
            next_hoist_id: DUMMY_ROW_ID - 1,
            single_row_draws: false,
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

        // DISTINCT SUM/AVG over unbounded scans now lowers directly to native
        // PlanAggExpr::External { distinct: true } without static proofs.
        let mut read = analyze_with_conf(
            "SELECT SUM(DISTINCT id) FROM VALUES (CAST(NULL AS BIGINT)) t(id)",
            &[],
        );
        let id_col = match &read.plan.input {
            Input::Leaf(Leaf::Values { columns, .. }) => columns[0],
            other => panic!("expected Values leaf, got {other:?}"),
        };
        read.plan.input = Input::Leaf(Leaf::Scan(Scan {
            inputs: vec![ScanInput::NamedRelation(vec!["t".into()])].into(),
            guards: Default::default(),
            columns: vec![ScanColumn {
                id: id_col,
                ty: T::Long,
                names: vec![Some("id".into())].into(),
                indices: vec![Some(0)].into(),
            }],
            bounds: None,
            first_fields: vec![Some(("id".into(), T::Long))].into(),
        }));
        let compiled = compile(read, Transport::Remote, &AtomicBool::new(false)).unwrap();
        assert!(compiled.envelope.nodes.iter().any(|n| matches!(
            n,
            PlanNode::Aggregate { aggr_exprs, .. }
                if aggr_exprs.iter().any(|a| matches!(
                    a,
                    PlanAggExpr::External { func, distinct: true, .. }
                        if func.namespace == "spark" && func.name == "sum"
                ))
        )));

        // Float MIN/MAX with -0.0 / +0.0 is now admitted and returns first-seen (-0.0).
        let batches = run_plan_sql("SELECT MIN(x) FROM VALUES (-0.0e0), (0.0e0) t(x)", &[]).unwrap();
        let v = batches[0].column(0).as_primitive::<Float64Type>().value(0);
        assert!(v == 0.0 && v.is_sign_negative(), "expected -0.0, got {v:?}");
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

        // Grouped and ordered branch keeps its order in a UNION ALL via PlanNode::Window.
        let sql = "(SELECT id, count(*) AS c FROM range(3) GROUP BY id ORDER BY id DESC) UNION ALL (SELECT 10L, 1L)";
        let compiled = compile_sql(sql, &[]).unwrap();
        assert!(
            compiled.envelope.nodes.iter().any(|n| matches!(
                n,
                PlanNode::Window { window_exprs, .. }
                    if window_exprs.len() == 1 && window_exprs[0].func == "row_number"
            )),
            "expected PlanNode::Window(row_number) for sorted UNION ALL branch"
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
            bounds: None,
            first_fields: vec![Some(("id".into(), T::Long)), Some(("id".into(), T::Long))].into(),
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
            data: Some(big_ipc.into()),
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

    #[test]
    fn volatile_barrier_preserves_draw_order_multi_use_and_filter_barriers() {
        // Count draw calls (native `random` / `spark.random_stream@1` / `spark.randn@1`) in an expr subtree.
        fn count_draws_in_expr(exprs: &[ExprNode], eid: ExprId) -> usize {
            match &exprs[eid.0 as usize] {
                ExprNode::ScalarFunction { name, args } => {
                    let self_draw = usize::from(matches!(
                        name.as_str(),
                        "random"
                    ));
                    self_draw
                        + args
                            .iter()
                            .map(|&a| count_draws_in_expr(exprs, a))
                            .sum::<usize>()
                }
                ExprNode::Binary { left, right, .. } => {
                    count_draws_in_expr(exprs, *left) + count_draws_in_expr(exprs, *right)
                }
                ExprNode::Unary { expr, .. } | ExprNode::Cast { expr, .. } => {
                    count_draws_in_expr(exprs, *expr)
                }
                ExprNode::Case {
                    operand,
                    when_then,
                    else_expr,
                } => {
                    operand.map_or(0, |e| count_draws_in_expr(exprs, e))
                        + when_then
                            .iter()
                            .map(|(w, t)| {
                                count_draws_in_expr(exprs, *w) + count_draws_in_expr(exprs, *t)
                            })
                            .sum::<usize>()
                        + else_expr.map_or(0, |e| count_draws_in_expr(exprs, e))
                }
                ExprNode::ExternalScalar { func, args, .. } => {
                    let self_draw = usize::from(matches!(
                        func.name.as_str(),
                        "random_stream" | "randn"
                    ));
                    self_draw
                        + args
                            .iter()
                            .map(|&a| count_draws_in_expr(exprs, a))
                            .sum::<usize>()
                }
                _ => 0,
            }
        }
        fn count_draws_in_nodes(nodes: &[PlanNode], exprs: &[ExprNode]) -> usize {
            nodes
                .iter()
                .map(|n| match n {
                    PlanNode::Project { items, .. } => items
                        .iter()
                        .map(|it| count_draws_in_expr(exprs, it.expr))
                        .sum::<usize>(),
                    _ => 0,
                })
                .sum()
        }

        // Neither seeded `rand(1)` nor unseeded `rand()` / `randn(0)` moves across
        // `Op::Filter` or `Op::Sort`.
        for (filter_sql, expected_counts) in [
            (
                "SELECT r1 + rand(3) AS v FROM \
                 (SELECT rand(1) AS r1, rand(2) AS r2, y FROM VALUES (1), (-1), (2), (-2) t(y)) \
                 WHERE y > 0",
                (1, 1),
            ),
            (
                "SELECT r1 + rand(3) AS v, r2 FROM \
                 (SELECT rand(1) AS r1, rand(2) AS r2, y FROM VALUES (1), (-1), (2), (-2) t(y)) \
                 WHERE y > 0",
                (2, 1),
            ),
            (
                "SELECT r1 + rand() AS v, r2 FROM \
                 (SELECT rand() AS r1, rand() AS r2, y FROM VALUES (1), (-1), (2), (-2) t(y)) \
                 WHERE y > 0",
                (2, 1),
            ),
            (
                "SELECT r1 + randn(3) AS v, r2 FROM \
                 (SELECT randn(1) AS r1, randn(2) AS r2, y FROM VALUES (1), (-1), (2), (-2) t(y)) \
                 WHERE y > 0",
                (2, 1),
            ),
        ] {
            let c = compile_sql(filter_sql, &[]).unwrap();
            let filter_pos = c
                .envelope
                .nodes
                .iter()
                .position(|n| matches!(n, PlanNode::Filter { .. }))
                .expect("expected Filter node");
            let before = count_draws_in_nodes(&c.envelope.nodes[..filter_pos], &c.envelope.exprs);
            let after =
                count_draws_in_nodes(&c.envelope.nodes[filter_pos + 1..], &c.envelope.exprs);
            assert_eq!(
                (before, after),
                expected_counts,
                "r1 must stay before Filter: {filter_sql}"
            );
        }

        for (sort_sql, expected_counts) in [
            (
                "SELECT r1 + rand(3) AS v FROM \
                 (SELECT rand(1) AS r1, rand(2) AS r2, y FROM VALUES (3), (1), (2) t(y) ORDER BY y)",
                (1, 1),
            ),
            (
                "SELECT r1 + rand(3) AS v, r2 FROM \
                 (SELECT rand(1) AS r1, rand(2) AS r2, y FROM VALUES (3), (1), (2) t(y) ORDER BY y)",
                (2, 1),
            ),
            (
                "SELECT r1 + rand() AS v, r2 FROM \
                 (SELECT rand() AS r1, rand() AS r2, y FROM VALUES (3), (1), (2) t(y) ORDER BY y)",
                (2, 1),
            ),
        ] {
            let c = compile_sql(sort_sql, &[]).unwrap();
            let sort_pos = c
                .envelope
                .nodes
                .iter()
                .position(|n| matches!(n, PlanNode::Sort { .. }))
                .expect("expected Sort node");
            let before = count_draws_in_nodes(&c.envelope.nodes[..sort_pos], &c.envelope.exprs);
            let after = count_draws_in_nodes(&c.envelope.nodes[sort_pos + 1..], &c.envelope.exprs);
            assert_eq!(
                (before, after),
                expected_counts,
                "r1 must stay before Sort: {sort_sql}"
            );
        }

        // P1-1: `pmod(randn(), 2D)` must evaluate `randn()` strictly once per row (all outputs >= 0.0).
        let pmod_batches = run_plan_sql("SELECT pmod(randn(), 2D) FROM range(1000)", &[]).unwrap();
        let pmod_vals: Vec<f64> = pmod_batches
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Float64Type>().values().iter().copied())
            .collect();
        assert_eq!(pmod_vals.len(), 1000);
        assert!(
            pmod_vals.iter().all(|&v| (0.0..2.0).contains(&v)),
            "pmod(randn(), 2D) produced out-of-range value"
        );

        // P1-2: `CASE WHEN id > 0L THEN r1 ELSE rand() END` must NOT inline `r1 = randn(0)`
        // into the conditional branch (both `r1` and `r2` advance on all 3 rows, so `v == r2` for `id > 0`).
        let case_batches = run_plan_sql(
            "SELECT id, CASE WHEN id > 0L THEN r1 ELSE rand() END AS v, r2 \
             FROM (SELECT id, randn(0) AS r1, randn(0) AS r2 FROM range(3))",
            &[],
        )
        .unwrap();
        let mut checked_pos = 0usize;
        for b in &case_batches {
            let ids = b.column(0).as_primitive::<Int64Type>();
            let vs = b.column(1).as_primitive::<Float64Type>();
            let r2s = b.column(2).as_primitive::<Float64Type>();
            for i in 0..b.num_rows() {
                if ids.value(i) > 0 {
                    assert_eq!(
                        vs.value(i).to_bits(),
                        r2s.value(i).to_bits(),
                        "row {}: r1 drifted from r2",
                        ids.value(i)
                    );
                    checked_pos += 1;
                }
            }
        }
        assert_eq!(checked_pos, 2);

        // P1-3: Intermediate arithmetic over volatile draws (`(random() + 1D) + CAST(...)`
        // and `(rand(1) + 1D) + CAST(...)`) must keep the `volatile_barrier` above `CAST`,
        // preventing `WHERE id > 0L` from masking `CAST_INVALID_INPUT`.
        for sql in [
            "SELECT x FROM (SELECT id, (random() + 1D) + CAST(CASE WHEN id = 0 THEN 'bad' ELSE '1' END AS DOUBLE) AS x FROM range(3)) WHERE id > 0L",
            "SELECT x FROM (SELECT id, (rand(1) + 1D) + CAST(CASE WHEN id = 0 THEN 'bad' ELSE '1' END AS DOUBLE) AS x FROM range(3)) WHERE id > 0L",
        ] {
            let err = run_plan_sql(sql, &[]).expect_err(sql);
            assert_eq!(err.condition, "CAST_INVALID_INPUT", "{sql}: {err:?}");
        }

        // Volatile slot consumed via `Guard` or correlated subquery executes cleanly.
        for sql in [
            "SELECT CASE WHEN r IS NOT NULL THEN 1 ELSE 0 END FROM (SELECT rand(1) AS r FROM range(3))",
            "SELECT (SELECT COUNT(*) FROM range(2) t WHERE t.id < r) FROM (SELECT rand(1) AS r FROM range(3))",
        ] {
            let batches = run_plan_sql(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
            let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
            assert_eq!(total_rows, 3, "{sql}");
        }
    }
}
