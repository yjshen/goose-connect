//! Gate P0 end-to-end test suite verifying direct `goose-plan` lowering, native Spark
//! scalar kernels, demand-based guard semantics, structured `SparkError` propagation, and
//! deep pipelines across:
//! 1. Embedded GooseDB (`Session::execute_plan` + streaming `QueryStream::next_batch`),
//! 2. Remote HTTP single-node Coordinator (`POST /api/v1/plan`), and
//! 3. Remote HTTP 2-worker distributed Coordinator (`ControlPlane` + 2 TCP `WorkerNode`s).

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Array, Int64Array, RecordBatch, StringArray, cast::AsArray};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType as ArrowType, Field as ArrowField, Schema as ArrowSchema};
use asyncband::shutdown as async_shutdown;
use goose_control::{ControlPlane, ControlPlaneConfig, HttpControlServer, RoutingMode};
use goose_dataframe::{Database, DatabaseOptions};
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use goose_plan::{
    ExprId, ExprNode, NodeId, PLAN_PROTOCOL_VERSION, PlanBinaryOp, PlanEnvelope, PlanLiteral,
    PlanNode, PlanOptions, PlanType, ProjectItem, ScanBinding,
};

use super::{PlanBackend, RemotePlanClient};
use crate::errors::{ANSI, SparkError, SparkExceptionKind};
use crate::ir::{DataType as SparkType, Expr as IrExpr, Field as IrField, Literal as IrLit, Node, Plan};
use crate::logical::Snapshot;
use crate::lower_plan::lower_read_to_plan;
use crate::spark_kernels::{KERNEL_VERSION, RaiseErrorPayload, SPARK_NAMESPACE, spark_udf_registry};

struct HttpServerGuard {
    url: String,
    control: ControlPlane,
    shutdown: async_shutdown::Shutdown,
    handle: Option<tokio::task::JoinHandle<Result<(), String>>>,
}

impl HttpServerGuard {
    async fn start(control: ControlPlane) -> Self {
        let server = HttpControlServer::bind("127.0.0.1:0", control.clone())
            .await
            .expect("bind HttpControlServer");
        let url = format!("http://{}", server.local_addr());
        let (shutdown, guard) = async_shutdown::new();
        let handle = tokio::spawn(async move {
            server
                .serve(guard.watch())
                .await
                .map_err(|e| format!("{e:?}"))
        });
        Self {
            url,
            control,
            shutdown,
            handle: Some(handle),
        }
    }

    async fn stop(mut self) {
        self.shutdown.request_shutdown();
        if let Some(handle) = self.handle.take() {
            handle.await.unwrap().unwrap();
        }
    }
}

impl Drop for HttpServerGuard {
    fn drop(&mut self) {
        self.shutdown.request_shutdown();
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

struct DistributedCluster {
    server: HttpServerGuard,
    _workers: Vec<WorkerNode>,
}

impl DistributedCluster {
    async fn start() -> Self {
        let registry = spark_udf_registry();
        let mut cfg = ControlPlaneConfig {
            num_threads: 2,
            mode: "coordinator".into(),
            // Force distributed scale-out even on small range scans so Gate P0 tests
            // exercise real coordinator <-> worker RPC serialization and execution.
            scale_out_threshold_bytes: 1,
            udf_registry: Arc::clone(&registry),
            ..Default::default()
        };
        cfg.allow_local_paths = true;
        let control = ControlPlane::new(cfg);

        let mut workers = Vec::new();
        for worker_name in ["w1", "w2"] {
            let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
            wcfg.udf_registry = Arc::clone(&registry);
            let worker = WorkerNode::start_with_storage(
                "127.0.0.1:0",
                wcfg,
                goose_lakehouse::io_storage_provider(),
            )
            .expect("start WorkerNode");
            control
                .register_worker(worker_name.into(), worker.addr(), None, 2)
                .expect("register worker");
            workers.push(worker);
        }

        let server = HttpServerGuard::start(control).await;
        Self {
            server,
            _workers: workers,
        }
    }

    fn client(&self) -> RemotePlanClient {
        RemotePlanClient::new(&self.server.url).expect("build RemotePlanClient")
    }

    async fn stop(self) {
        self.server.stop().await;
    }
}

fn open_embedded_backend() -> PlanBackend {
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open embedded Database with Spark kernels");
    PlanBackend::Embedded(db)
}

fn analyze_sql(sql: &str) -> crate::logical::Read {
    let plan = crate::from_sql::parse_query(sql).unwrap_or_else(|e| panic!("parse {sql}: {e}"));
    crate::analyze::analyze(plan, &Snapshot::default(), &HashMap::new())
        .unwrap_or_else(|e| panic!("analyze {sql}: {e}"))
}

fn collect_i64(batches: &[RecordBatch]) -> Vec<Option<i64>> {
    let mut out = Vec::new();
    for b in batches {
        let col = b.column(0);
        for row in 0..b.num_rows() {
            if col.is_null(row) {
                out.push(None);
            } else {
                let v = match col.data_type() {
                    ArrowType::Int64 => col.as_primitive::<arrow_array::types::Int64Type>().value(row),
                    ArrowType::Int32 => {
                        i64::from(col.as_primitive::<arrow_array::types::Int32Type>().value(row))
                    }
                    other => panic!("unexpected integer column type {other}"),
                };
                out.push(Some(v));
            }
        }
    }
    out
}

fn collect_i64_str_pairs(batches: &[RecordBatch]) -> Vec<(Option<i64>, Option<String>)> {
    let mut out = Vec::new();
    for b in batches {
        let c0 = b.column(0);
        let c1 = b.column(1);
        let c1_str = arrow_cast::cast(c1, &ArrowType::Utf8).expect("cast col1 to Utf8");
        let s = c1_str.as_string::<i32>();
        for row in 0..b.num_rows() {
            let k = if c0.is_null(row) {
                None
            } else {
                Some(match c0.data_type() {
                    ArrowType::Int64 => {
                        c0.as_primitive::<arrow_array::types::Int64Type>().value(row)
                    }
                    ArrowType::Int32 => {
                        i64::from(c0.as_primitive::<arrow_array::types::Int32Type>().value(row))
                    }
                    other => panic!("unexpected col0 type {other}"),
                })
            };
            let v = (!s.is_null(row)).then(|| s.value(row).to_owned());
            out.push((k, v));
        }
    }
    out
}

fn make_local_relation_plan() -> Plan {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", ArrowType::Int64, false),
        ArrowField::new("label", ArrowType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![30i64, 10, 20])),
            Arc::new(StringArray::from(vec![Some("thirty"), Some("ten"), None])),
        ],
    )
    .expect("build local batch");
    let mut ipc_bytes = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut ipc_bytes, &schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }
    let local = Plan::new(Node::LocalRelation {
        data: Some(ipc_bytes.into()),
        schema: Some(vec![
            IrField {
                name: "k".into(),
                ty: SparkType::Long,
                nullable: false,
            },
            IrField {
                name: "label".into(),
                ty: SparkType::String,
                nullable: true,
            },
        ]),
    });

    // Union LocalRelation with Values, then Sort DESC + Limit 3 + Offset 1.
    let values = Plan::new(Node::Values(vec![
        vec![
            IrExpr::Literal(IrLit::Long(40)),
            IrExpr::Literal(IrLit::String("forty".into())),
        ],
        vec![
            IrExpr::Literal(IrLit::Long(5)),
            IrExpr::Literal(IrLit::String("five".into())),
        ],
    ]));

    let union = Plan::new(Node::SetOp {
        left: Box::new(local),
        right: Box::new(values),
        op: crate::ir::SetOpKind::Union,
        all: true,
        by_name: false,
        allow_missing: false,
    });
    let sorted = Plan::new(Node::Sort {
        input: Box::new(union),
        order: vec![crate::ir::SortOrder {
            expr: IrExpr::Column {
                name: vec!["k".into()],
                plan_id: None,
            },
            desc: true,
            nulls_first: Some(false),
        }],
        global: true,
        sql_ordinals: false,
    });
    Plan::new(Node::Limit {
        input: Box::new(sorted),
        limit: Some(3),
        offset: Some(1),
    })
}

fn build_deep_chain_read(depth: usize) -> (crate::logical::Read, i64) {
    // Build a 220+ deep chained Project/Filter plan directly in IR (avoiding SQL parser depth).
    // Note: GooseDB's `plan_codec::validate_physical_plan` currently enforces `MAX_TREE_DEPTH = 96`
    // on unmerged `PhysicalPlan` trees containing `ExternalScalar` barriers, so we interleave
    // `spark.add` steps every 5 layers with `Filter` + `Project` layers so the wire `PlanEnvelope`
    // has 220+ chained `Project`/`Filter` nodes while exercising real `spark.add` execution.
    let mut plan = Plan::new(Node::Range {
        start: 0,
        end: 5,
        step: 1,
        partitions: None,
    });
    plan = Plan::new(Node::Project {
        input: Some(Box::new(plan)),
        exprs: vec![IrExpr::Alias {
            expr: Box::new(IrExpr::Column {
                name: vec!["id".into()],
                plan_id: None,
            }),
            name: "x".into(),
        }],
    });
    let mut expected_delta = 0i64;
    for step in 0..depth {
        if step % 5 == 0 {
            expected_delta += 1;
            plan = Plan::new(Node::Project {
                input: Some(Box::new(plan)),
                exprs: vec![IrExpr::Alias {
                    expr: Box::new(IrExpr::Function {
                        name: "+".into(),
                        args: vec![
                            IrExpr::Column {
                                name: vec!["x".into()],
                                plan_id: None,
                            },
                            IrExpr::Literal(IrLit::Long(1)),
                        ],
                        distinct: false,
                        filter: None,
                    }),
                    name: "x".into(),
                }],
            });
        } else {
            plan = Plan::new(Node::Filter {
                input: Box::new(plan),
                cond: IrExpr::Function {
                    name: ">=".into(),
                    args: vec![
                        IrExpr::Column {
                            name: vec!["x".into()],
                            plan_id: None,
                        },
                        IrExpr::Literal(IrLit::Long(-(step as i64))),
                    ],
                    distinct: false,
                    filter: None,
                },
            });
        }
    }
    let read = crate::analyze::analyze(plan, &Snapshot::default(), &HashMap::new())
        .expect("analyze deep chain");
    (read, expected_delta)
}

fn assert_divide_by_zero(err: &SparkError, context: &str) {
    assert_eq!(err.condition, "DIVIDE_BY_ZERO", "{context}: {err:?}");
    assert_eq!(err.sql_state.as_deref(), Some("22012"), "{context}: {err:?}");
    assert_eq!(err.exception_kind, SparkExceptionKind::Arithmetic, "{context}: {err:?}");
    assert!(
        err.params.iter().any(|(k, v)| k == "config" && v == ANSI),
        "{context}: missing config param in {err:?}"
    );
}

fn assert_arithmetic_overflow(err: &SparkError, context: &str) {
    assert_eq!(err.condition, "ARITHMETIC_OVERFLOW", "{context}: {err:?}");
    assert_eq!(err.sql_state.as_deref(), Some("22003"), "{context}: {err:?}");
    assert_eq!(err.exception_kind, SparkExceptionKind::Arithmetic, "{context}: {err:?}");
    assert!(
        err.params.iter().any(|(k, v)| k == "config" && v == ANSI),
        "{context}: missing config param in {err:?}"
    );
}

/// Runs the complete Gate P0 verification matrix against any [`PlanBackend`].
async fn run_gate_p0_matrix(backend: &PlanBackend, label: &str) {
    // 1. Demand-based guard: Filter(id > 0) protects 10 DIV id from id = 0.
    {
        let read = analyze_sql("SELECT x FROM (SELECT id, 10 DIV id AS x FROM range(4)) WHERE id > 0");
        let batches = backend.execute_read(&read).await.unwrap_or_else(|e| panic!("[{label}] case 1: {e}"));
        assert_eq!(
            collect_i64(&batches),
            vec![Some(10), Some(5), Some(3)],
            "[{label}] case 1"
        );
    }

    // 2. Demand-based guard: id > 0 AND x > 3 evaluates id > 0 before x = 10 DIV id.
    {
        let read = analyze_sql(
            "SELECT x FROM (SELECT id, 10 DIV id AS x FROM range(4)) WHERE id > 0 AND x > 3",
        );
        let batches = backend.execute_read(&read).await.unwrap_or_else(|e| panic!("[{label}] case 2: {e}"));
        assert_eq!(collect_i64(&batches), vec![Some(10), Some(5)], "[{label}] case 2");
    }

    // 3. Demand-based guard: x > 3 AND id > 0 evaluates x = 10 DIV id on id = 0 -> DIVIDE_BY_ZERO.
    {
        let read = analyze_sql(
            "SELECT x FROM (SELECT id, 10 DIV id AS x FROM range(4)) WHERE x > 3 AND id > 0",
        );
        let err = backend
            .execute_read(&read)
            .await
            .expect_err(&format!("[{label}] case 3 must raise DIVIDE_BY_ZERO"));
        assert_divide_by_zero(&err, &format!("[{label}] case 3"));
    }

    // 4a. CASE WHEN id > 0 THEN raise_error(...) ELSE 0 END on range(1) -> [0] (active-row-only).
    {
        let read = analyze_sql(
            "SELECT CASE WHEN id > 0 THEN raise_error('boom on positive') ELSE 0 END FROM range(1)",
        );
        let batches = backend.execute_read(&read).await.unwrap_or_else(|e| panic!("[{label}] case 4a: {e}"));
        assert_eq!(collect_i64(&batches), vec![Some(0)], "[{label}] case 4a");
    }

    // 4b. CASE WHEN id > 0 THEN raise_error(...) ELSE 0 END on range(2) -> structured USER_RAISED_EXCEPTION.
    {
        let read = analyze_sql(
            "SELECT CASE WHEN id > 0 THEN raise_error('boom on positive') ELSE 0 END FROM range(2)",
        );
        let err = backend
            .execute_read(&read)
            .await
            .expect_err(&format!("[{label}] case 4b must raise USER_RAISED_EXCEPTION"));
        assert_eq!(err.condition, "USER_RAISED_EXCEPTION", "[{label}] case 4b: {err:?}");
        assert_eq!(err.sql_state.as_deref(), Some("P0001"), "[{label}] case 4b: {err:?}");
        assert_eq!(err.exception_kind, SparkExceptionKind::Runtime, "[{label}] case 4b: {err:?}");
        assert!(
            err.params
                .iter()
                .any(|(k, v)| k == "errorMessage" && v == "boom on positive"),
            "[{label}] case 4b params: {:?}",
            err.params
        );
    }

    // 4c. Dynamic raise_error payload with custom error_class, sqlstate, exception_kind, and parameters.
    {
        let payload = RaiseErrorPayload {
            error_class: "CUSTOM_SPARK_CONDITION".into(),
            sqlstate: Some("22023".into()),
            exception_kind: Some("SparkIllegalArgumentException".into()),
            message: "invalid value <val> in <ctx>".into(),
            parameters: vec![("ctx".into(), "gate_p0".into())],
            dynamic_param_names: vec!["val".into()],
            return_type: Some(PlanType::Int64),
        }
        .encode()
        .unwrap();

        let make_case_plan = |end: i64| PlanEnvelope {
            protocol_version: PLAN_PROTOCOL_VERSION,
            root: NodeId(1),
            nodes: vec![
                PlanNode::TableScan {
                    scan_id: 0,
                    projection: None,
                    expected_schema: None,
                },
                PlanNode::Project {
                    input: NodeId(0),
                    items: vec![ProjectItem {
                        expr: ExprId(6),
                        alias: "res".into(),
                    }],
                },
            ],
            exprs: vec![
                ExprNode::Column { index: 0 },
                ExprNode::Literal {
                    value: PlanLiteral::Int64(0),
                },
                ExprNode::Binary {
                    left: ExprId(0),
                    op: PlanBinaryOp::Gt,
                    right: ExprId(1),
                },
                ExprNode::Column { index: 0 },
                ExprNode::ExternalScalar {
                    func: goose_plan::PlanExternalFunc {
                        namespace: SPARK_NAMESPACE.into(),
                        name: "raise_error".into(),
                        version: KERNEL_VERSION,
                        payload: payload.clone(),
                    },
                    args: vec![ExprId(3)],
                },
                ExprNode::Literal {
                    value: PlanLiteral::Int64(0),
                },
                ExprNode::Case {
                    operand: None,
                    when_then: vec![(ExprId(2), ExprId(4))],
                    else_expr: Some(ExprId(5)),
                },
            ],
            scans: vec![ScanBinding::Range {
                start: 0,
                end,
                step: 1,
            }],
            options: PlanOptions::default(),
        };

        let ok_batches = backend
            .execute_envelope(&make_case_plan(1))
            .await
            .unwrap_or_else(|e| panic!("[{label}] case 4c ok: {e}"));
        assert_eq!(collect_i64(&ok_batches), vec![Some(0)], "[{label}] case 4c ok");

        let err = backend
            .execute_envelope(&make_case_plan(2))
            .await
            .expect_err(&format!("[{label}] case 4c err"));
        assert_eq!(err.condition, "CUSTOM_SPARK_CONDITION", "[{label}] case 4c: {err:?}");
        assert_eq!(err.sql_state.as_deref(), Some("22023"), "[{label}] case 4c: {err:?}");
        assert_eq!(
            err.exception_kind,
            SparkExceptionKind::SparkIllegalArgument,
            "[{label}] case 4c: {err:?}"
        );
        assert!(
            err.params.iter().any(|(k, v)| k == "ctx" && v == "gate_p0")
                && err.params.iter().any(|(k, v)| k == "val" && v == "1"),
            "[{label}] case 4c params: {:?}",
            err.params
        );
    }

    // 5a. try_add(9223372036854775807L, 1L) -> [NULL] directly via spark.try_add (zero replay).
    {
        let read = analyze_sql("SELECT try_add(9223372036854775807L, 1L)");
        let env = lower_read_to_plan(&read).expect("lower try_add");
        assert!(
            env.exprs.iter().any(|e| matches!(
                e,
                ExprNode::ExternalScalar { func, .. }
                if func.namespace == "spark" && func.name == "try_add" && func.version == 1
            )),
            "[{label}] case 5a must lower to spark.try_add"
        );
        let batches = backend.execute_envelope(&env).await.unwrap_or_else(|e| panic!("[{label}] case 5a: {e}"));
        assert_eq!(collect_i64(&batches), vec![None], "[{label}] case 5a");
    }

    // 5b. try_add(1 DIV id, 1) FROM range(1) -> DIVIDE_BY_ZERO (SPARK-40222: argument error is NOT swallowed!).
    {
        let read = analyze_sql("SELECT try_add(1 DIV id, 1) FROM range(1)");
        let err = backend
            .execute_read(&read)
            .await
            .expect_err(&format!("[{label}] case 5b must raise DIVIDE_BY_ZERO"));
        assert_divide_by_zero(&err, &format!("[{label}] case 5b"));
    }

    // 5c. try_divide(1, 0) -> [NULL] via spark.try_div.
    {
        let read = analyze_sql("SELECT try_divide(1, 0)");
        let batches = backend.execute_read(&read).await.unwrap_or_else(|e| panic!("[{label}] case 5c: {e}"));
        assert_eq!(batches.len(), 1);
        assert!(batches[0].column(0).is_null(0), "[{label}] case 5c must be NULL");
    }

    // 6. 9223372036854775807L + 1L -> ARITHMETIC_OVERFLOW (22003) via native spark.add (zero DECIMAL(38,0)!).
    {
        let read = analyze_sql("SELECT 9223372036854775807L + 1L");
        let env = lower_read_to_plan(&read).expect("lower overflow add");
        assert!(
            env.exprs.iter().any(|e| matches!(
                e,
                ExprNode::ExternalScalar { func, .. }
                if func.namespace == "spark" && func.name == "add" && func.version == 1
            )),
            "[{label}] case 6 must lower to spark.add"
        );
        assert!(
            !env.exprs.iter().any(|e| matches!(
                e,
                ExprNode::Cast { data_type: PlanType::Decimal { precision: 38, scale: 0 }, .. }
            )),
            "[{label}] case 6 must NOT wrap in DECIMAL(38,0)"
        );
        let err = backend
            .execute_envelope(&env)
            .await
            .expect_err(&format!("[{label}] case 6 must raise ARITHMETIC_OVERFLOW"));
        assert_arithmetic_overflow(&err, &format!("[{label}] case 6"));
    }

    // 6b. Int64 modulo by zero -> REMAINDER_BY_ZERO (22012) via native spark.mod.
    {
        let read = analyze_sql("SELECT 10L % id FROM range(1)");
        let err = backend
            .execute_read(&read)
            .await
            .expect_err(&format!("[{label}] case 6b must raise REMAINDER_BY_ZERO"));
        assert_eq!(err.condition, "REMAINDER_BY_ZERO", "[{label}] case 6b: {err:?}");
        assert_eq!(err.sql_state.as_deref(), Some("22012"), "[{label}] case 6b: {err:?}");
        assert_eq!(err.exception_kind, SparkExceptionKind::Arithmetic, "[{label}] case 6b: {err:?}");
    }

    // 7. Values + InlineArrow (LocalRelation) + UnionAll + Sort + Limit round-trip.
    {
        let plan = make_local_relation_plan();
        let read = crate::analyze::analyze(plan, &Snapshot::default(), &HashMap::new())
            .expect("analyze local + values + union + sort + limit");
        let env = lower_read_to_plan(&read).expect("lower local + values + union + sort + limit");
        assert!(
            env.scans
                .iter()
                .any(|s| matches!(s, ScanBinding::InlineArrow { .. })),
            "[{label}] case 7 must emit ScanBinding::InlineArrow"
        );
        let batches = backend
            .execute_envelope(&env)
            .await
            .unwrap_or_else(|e| panic!("[{label}] case 7: {e}"));
        // Combined rows: (40, "forty"), (30, "thirty"), (20, None), (10, "ten"), (5, "five")
        // Sorted DESC, skip 1, fetch 3 -> (30, "thirty"), (20, None), (10, "ten").
        assert_eq!(
            collect_i64_str_pairs(&batches),
            vec![
                (Some(30), Some("thirty".into())),
                (Some(20), None),
                (Some(10), Some("ten".into())),
            ],
            "[{label}] case 7"
        );
    }

    // 8. 220-deep chained Project/Filter pipeline executes cleanly with zero recursion limit.
    {
        let (read, delta) = build_deep_chain_read(220);
        let env = lower_read_to_plan(&read).expect("lower 220-deep chain");
        assert!(
            env.nodes.len() > 220 && env.nodes.len() < 1000,
            "[{label}] case 8 expected flat linear nodes (>220), got {}",
            env.nodes.len()
        );
        assert!(
            env.exprs.len() < 3000,
            "[{label}] case 8 expected O(N) exprs, got {}",
            env.exprs.len()
        );
        let batches = backend
            .execute_envelope(&env)
            .await
            .unwrap_or_else(|e| panic!("[{label}] case 8: {e}"));
        let expected: Vec<Option<i64>> = (0..5).map(|i| Some(i + delta)).collect();
        assert_eq!(collect_i64(&batches), expected, "[{label}] case 8");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_p0_embedded_end_to_end() {
    let backend = open_embedded_backend();
    run_gate_p0_matrix(&backend, "embedded").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_p0_remote_http_single_node_end_to_end() {
    let control = ControlPlane::new(ControlPlaneConfig {
        num_threads: 2,
        udf_registry: spark_udf_registry(),
        ..Default::default()
    });
    let server = HttpServerGuard::start(control).await;
    let client = RemotePlanClient::new(&server.url).expect("build RemotePlanClient");
    let backend = PlanBackend::Remote(client);

    run_gate_p0_matrix(&backend, "remote-http-single").await;

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_p0_remote_http_distributed_two_workers_end_to_end() {
    let cluster = DistributedCluster::start().await;
    let client = cluster.client();
    let backend = PlanBackend::Remote(client.clone());

    // Run the full Gate P0 matrix over HTTP against the real 2-worker distributed ControlPlane!
    run_gate_p0_matrix(&backend, "remote-http-2-workers").await;

    // Explicitly verify distributed routing evidence on a multi-partition range plan through
    // BOTH job mode (GET /api/v1/jobs/{id}/results) AND ControlPlane::execute_plan!
    let guard_read =
        analyze_sql("SELECT x FROM (SELECT id, 1000 DIV id AS x FROM range(1000)) WHERE id > 0 AND x > 300");
    let guard_env = lower_read_to_plan(&guard_read).expect("lower distributed guard plan");

    let direct_exec = cluster
        .server
        .control
        .execute_plan(&guard_env, None)
        .expect("distributed ControlPlane::execute_plan");
    assert_eq!(
        direct_exec.routing_mode,
        RoutingMode::DistributedCluster,
        "expected real 2-worker DistributedCluster routing"
    );
    assert_eq!(direct_exec.total_rows, 3);

    let job_exec = client
        .execute_plan_job_mode(&guard_env)
        .await
        .expect("HTTP job-mode plan execution on 2-worker cluster");
    assert!(job_exec.job_id.is_some(), "expected job_id from job mode");
    assert_eq!(
        job_exec.routing_mode.as_deref(),
        Some("DistributedCluster"),
        "expected HTTP job record to report DistributedCluster routing_mode"
    );
    let mut vals = collect_i64(&job_exec.batches);
    vals.sort();
    assert_eq!(vals, vec![Some(333), Some(500), Some(1000)]);

    // Verify failing worker propagates exact SparkError through RPC -> Coordinator -> HTTP JSON
    // on both direct Arrow mode and job mode!
    let fail_read = analyze_sql(
        "SELECT x FROM (SELECT id, 1000 DIV id AS x FROM range(1000)) WHERE x > 300 AND id > 0",
    );
    let fail_env = lower_read_to_plan(&fail_read).expect("lower distributed failing plan");

    let err_direct = client
        .execute_plan(&fail_env)
        .await
        .expect_err("distributed HTTP direct mode must raise DIVIDE_BY_ZERO");
    assert_divide_by_zero(&err_direct, "distributed-http-direct");

    let err_job = client
        .execute_plan_job_mode(&fail_env)
        .await
        .expect_err("distributed HTTP job mode must raise DIVIDE_BY_ZERO");
    assert_divide_by_zero(&err_job, "distributed-http-job");

    // Verify Embedded and Remote HTTP produce identical SparkError fields!
    let embedded = open_embedded_backend();
    let err_embedded = embedded
        .execute_envelope(&fail_env)
        .await
        .expect_err("embedded must raise DIVIDE_BY_ZERO");
    assert_eq!(err_embedded.condition, err_direct.condition);
    assert_eq!(err_embedded.sql_state, err_direct.sql_state);
    assert_eq!(err_embedded.exception_kind, err_direct.exception_kind);
    assert_eq!(err_embedded.params, err_direct.params);

    cluster.stop().await;
}

#[test]
fn gate_p0_rejects_unported_p1_p2_operators_cleanly() {
    // Unsupported window functions (e.g. decimal window SUM) must fail cleanly with U-window-call.
    let plan = crate::from_sql::parse_query(
        "SELECT sum(CAST(id AS DECIMAL(10, 2))) OVER (ORDER BY id) FROM range(3)",
    )
    .expect("parse window query");
    let err = crate::analyze::analyze(plan, &Snapshot::default(), &HashMap::new())
        .err()
        .expect("decimal window SUM should return clean U-window-call error");
    assert_eq!(err.code(), tonic::Code::Unimplemented);
    assert!(
        err.message().contains("[U-window-call]"),
        "expected U-window-call rejection, got: {err:?}"
    );
}

#[test]
fn gate_p0_int32_arithmetic_kernels_overflow_and_try() {
    let embedded = open_embedded_backend();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    // Int32 overflow: 2147483647 + 1 -> ARITHMETIC_OVERFLOW (22003).
    let read_overflow = analyze_sql("SELECT 2147483647 + 1");
    let err = rt
        .block_on(embedded.execute_read(&read_overflow))
        .expect_err("Int32 overflow must fail");
    assert_arithmetic_overflow(&err, "int32-overflow");

    // Int32 try_add(2147483647, 1) -> [NULL].
    let read_try = analyze_sql("SELECT try_add(2147483647, 1)");
    let batches = rt
        .block_on(embedded.execute_read(&read_try))
        .expect("Int32 try_add overflow must return NULL");
    assert_eq!(collect_i64(&batches), vec![None]);

    // Int64 MIN DIV -1 -> ARITHMETIC_OVERFLOW (22003) with "Overflow in integral divide".
    let read_div_ovf = analyze_sql("SELECT CAST(-9223372036854775808 AS BIGINT) DIV -1L");
    let err = rt
        .block_on(embedded.execute_read(&read_div_ovf))
        .expect_err("i64::MIN DIV -1 must fail");
    assert_arithmetic_overflow(&err, "int64-div-min-neg1");
    assert!(
        err.params
            .iter()
            .any(|(k, v)| k == "message" && v == "Overflow in integral divide"),
        "expected Spark integral divide overflow message, got {:?}",
        err.params
    );
}

#[test]
fn p1_regression_spark_udaf_multi_driver_small_int_and_dict_utf8_group_by() {
    use std::collections::BTreeMap;

    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(4)
            .with_allow_local_paths(true)
            .with_udf_registry(spark_udf_registry()),
    )
    .expect("open 4-driver embedded Database with Spark kernels");
    let setup_session = db
        .session(goose_dataframe::SessionOptions::new().with_num_threads(4))
        .expect("open 4-driver setup session");

    let pq_path = std::env::temp_dir().join(format!(
        "goose_connect_p1_udaf_perfect_hash_{}.parquet",
        std::process::id()
    ));
    let pq_str = pq_path.to_string_lossy().to_string();
    let _ = std::fs::remove_file(&pq_path);

    let mut rows_sql = Vec::new();
    let mut expected_int: BTreeMap<(i8, i8), (i64, f64)> = BTreeMap::new();
    let mut expected_str: BTreeMap<(String, String), (i64, f64)> = BTreeMap::new();
    let labels_a = ["a", "b", "c", "d"];
    let labels_b = ["x", "y"];
    let mut int_counts: BTreeMap<(i8, i8), i64> = BTreeMap::new();
    let mut str_counts: BTreeMap<(String, String), i64> = BTreeMap::new();

    for i in 0..512_i64 {
        let k1 = (i % 16) as i8;
        let k2 = ((i / 16) % 4) as i8;
        let d1 = labels_a[(i % 4) as usize];
        let d2 = labels_b[((i / 4) % 2) as usize];
        let v = i + 1;
        let e_int = expected_int.entry((k1, k2)).or_insert((0, 0.0));
        e_int.0 += v;
        *int_counts.entry((k1, k2)).or_insert(0) += 1;

        let e_str = expected_str
            .entry((d1.to_owned(), d2.to_owned()))
            .or_insert((0, 0.0));
        e_str.0 += v;
        *str_counts.entry((d1.to_owned(), d2.to_owned())).or_insert(0) += 1;

        rows_sql.push(format!("({k1}, {k2}, '{d1}', '{d2}', {v})"));
    }
    for (k, (sum, avg)) in &mut expected_int {
        *avg = (*sum as f64) / (int_counts[k] as f64);
    }
    for (k, (sum, avg)) in &mut expected_str {
        *avg = (*sum as f64) / (str_counts[k] as f64);
    }

    let mut s = setup_session
        .query(
            &format!(
                "COPY (SELECT CAST(c1 AS TINYINT) AS k1, CAST(c2 AS TINYINT) AS k2, c3 AS d1, c4 AS d2, CAST(c5 AS BIGINT) AS v FROM (VALUES {}) AS t(c1, c2, c3, c4, c5)) TO '{}' WITH (FORMAT PARQUET)",
                rows_sql.join(","),
                pq_str
            ),
            &[],
        )
        .expect("write parquet fixture");
    while s.next_batch().expect("drain copy").is_some() {}

    let payload = crate::spark_kernels::SparkAggPayload {
        mode: crate::spark_kernels::SparkAggMode::Ansi,
        out_precision: None,
        out_scale: None,
    }
    .encode()
    .expect("encode SparkAggPayload");

    // 1. Small-integer multi-column GROUP BY (k1, k2) with spark.sum@1 and spark.avg@1 across 4 drivers.
    let int_env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![
                    goose_plan::PlanGroupExpr {
                        expr: ExprId(0),
                        alias: "k1".into(),
                    },
                    goose_plan::PlanGroupExpr {
                        expr: ExprId(1),
                        alias: "k2".into(),
                    },
                ],
                aggr_exprs: vec![
                    goose_plan::PlanAggExpr::External {
                        func: goose_plan::PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: "sum".into(),
                            version: KERNEL_VERSION,
                            payload: payload.clone(),
                        },
                        args: vec![ExprId(2)],
                        distinct: false,
                        filter: None,
                        alias: "s".into(),
                    },
                    goose_plan::PlanAggExpr::External {
                        func: goose_plan::PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: "avg".into(),
                            version: KERNEL_VERSION,
                            payload: payload.clone(),
                        },
                        args: vec![ExprId(2)],
                        distinct: false,
                        filter: None,
                        alias: "a".into(),
                    },
                ],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 4 },
        ],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![pq_str.clone()],
        }],
        options: PlanOptions::default(),
    };
    let mut stream = setup_session
        .execute_plan(&int_env)
        .expect("execute small-int GROUP BY with spark.sum + spark.avg");
    let mut actual_int: BTreeMap<(i8, i8), (i64, f64)> = BTreeMap::new();
    while let Some(batch) = stream.next_batch().expect("next small-int batch") {
        let batch = batch.into_compact();
        for r in 0..batch.num_rows {
            let (
                goose_ir::ScalarValue::Int8(k1),
                goose_ir::ScalarValue::Int8(k2),
                goose_ir::ScalarValue::Int64(sum),
                goose_ir::ScalarValue::Float64(avg),
            ) = (
                batch.columns[0].get_scalar(r),
                batch.columns[1].get_scalar(r),
                batch.columns[2].get_scalar(r),
                batch.columns[3].get_scalar(r),
            )
            else {
                panic!("unexpected small-int row at {r}");
            };
            assert!(actual_int.insert((k1, k2), (sum, avg)).is_none());
        }
    }
    assert_eq!(actual_int.len(), expected_int.len());
    for (k, (exp_sum, exp_avg)) in &expected_int {
        let (act_sum, act_avg) = actual_int[k];
        assert_eq!(act_sum, *exp_sum, "sum mismatch for {k:?}");
        assert!((act_avg - *exp_avg).abs() < 1e-9, "avg mismatch for {k:?}: {act_avg} vs {exp_avg}");
    }

    // 2. Low-cardinality dictionary-encoded UTF-8 multi-column GROUP BY (d1, d2) with spark.sum@1 and spark.avg@1 across 4 drivers.
    let str_env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![
                    goose_plan::PlanGroupExpr {
                        expr: ExprId(0),
                        alias: "d1".into(),
                    },
                    goose_plan::PlanGroupExpr {
                        expr: ExprId(1),
                        alias: "d2".into(),
                    },
                ],
                aggr_exprs: vec![
                    goose_plan::PlanAggExpr::External {
                        func: goose_plan::PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: "sum".into(),
                            version: KERNEL_VERSION,
                            payload: payload.clone(),
                        },
                        args: vec![ExprId(2)],
                        distinct: false,
                        filter: None,
                        alias: "s".into(),
                    },
                    goose_plan::PlanAggExpr::External {
                        func: goose_plan::PlanExternalFunc {
                            namespace: SPARK_NAMESPACE.into(),
                            name: "avg".into(),
                            version: KERNEL_VERSION,
                            payload,
                        },
                        args: vec![ExprId(2)],
                        distinct: false,
                        filter: None,
                        alias: "a".into(),
                    },
                ],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 2 },
            ExprNode::Column { index: 3 },
            ExprNode::Column { index: 4 },
        ],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![pq_str],
        }],
        options: PlanOptions::default(),
    };
    let mut stream = setup_session
        .execute_plan(&str_env)
        .expect("execute dict-utf8 GROUP BY with spark.sum + spark.avg");
    let mut actual_str: BTreeMap<(String, String), (i64, f64)> = BTreeMap::new();
    while let Some(batch) = stream.next_batch().expect("next dict-utf8 batch") {
        let batch = batch.into_compact();
        for r in 0..batch.num_rows {
            let (
                goose_ir::ScalarValue::Utf8(d1),
                goose_ir::ScalarValue::Utf8(d2),
                goose_ir::ScalarValue::Int64(sum),
                goose_ir::ScalarValue::Float64(avg),
            ) = (
                batch.columns[0].get_scalar(r),
                batch.columns[1].get_scalar(r),
                batch.columns[2].get_scalar(r),
                batch.columns[3].get_scalar(r),
            )
            else {
                panic!("unexpected dict-utf8 row at {r}");
            };
            assert!(actual_str.insert((d1, d2), (sum, avg)).is_none());
        }
    }
    assert_eq!(actual_str.len(), expected_str.len());
    for (k, (exp_sum, exp_avg)) in &expected_str {
        let (act_sum, act_avg) = actual_str[k];
        assert_eq!(act_sum, *exp_sum, "sum mismatch for {k:?}");
        assert!((act_avg - *exp_avg).abs() < 1e-9, "avg mismatch for {k:?}: {act_avg} vs {exp_avg}");
    }
    let _ = std::fs::remove_file(&pq_path);
}
