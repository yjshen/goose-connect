use super::*;
use crate::tests::test_server;
use std::time::Duration;

pub(super) fn executable(op: &Operation, sql: &str) -> CompiledPlan {
    let plan = from_sql::parse_query(sql).unwrap();
    let read = analyze::analyze(plan, &op.conf, &EvidenceMap::new()).unwrap();
    lower_plan::compile_embedded(read, &op.cancelled).unwrap()
}

#[test]
fn cancelled_local_import_stops_before_batch_conversion() {
    let batch = RecordBatch::try_from_iter([("x", Arc::new(Int64Array::from(vec![1])) as ArrayRef)]).unwrap();
    let data = ipc(&batch.schema(), &[batch.clone(), batch.clone()]).unwrap();
    let fields = vec![ir::Field { name: "x".into(), ty: ir::DataType::Long, nullable: false }];
    let local = Import { data: Some(data), fields };
    let schema = import_schema(&local).unwrap();
    let error = normalize_batch(&RecordBatch::new_empty(batch.schema()), &schema, 0, &AtomicBool::new(true))
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::Cancelled);

    let plan = from_sql::parse_query("SELECT 1").unwrap();
    let op = Operation::new(default_conf()).unwrap();
    let read = analyze::analyze(plan, &op.conf, &EvidenceMap::new()).unwrap();
    let error = lower_plan::compile_embedded(read, &AtomicBool::new(true)).unwrap_err();
    assert_eq!(error.code(), tonic::Code::Cancelled);
}

#[tokio::test]
async fn disconnect_cancels_before_first_pull() {
    let server = test_server();
    let sess = server.session("disconnect").unwrap();
    for explicit in [false, true] {
        let mut query = sess.goose.as_ref().unwrap().query("SELECT * FROM range(1000)", &[]).unwrap();
        let op = Operation::snapshot(&sess).unwrap();
        let (tx, batches) = mpsc::channel(1);
        let mut running = RunningRead {
            query: Arc::new(executable(&op, "SELECT 1")),
            batches,
            cancelled: op.cancelled.clone(),
            handle: Some(CancelAction::Embedded(query.cancel_handle())),
            terminal: tokio::spawn(std::future::pending()),
        };
        if explicit {
            running.cancel();
            running.cancel();
        }
        drop(running);
        assert!(tx.is_closed());
        assert!(op.cancelled.load(Ordering::Acquire));
        let Some(Err(error)) = query.next() else { panic!("query survived disconnect") };
        assert!(format!("{error:?}").to_lowercase().contains("cancel"), "{error:?}");
    }
}

#[tokio::test]
async fn cancelling_a_finished_producer_does_not_interrupt_the_handle() {
    let server = test_server();
    let sess = server.session("finished").unwrap();
    let op = Operation::snapshot(&sess).unwrap();
    let mut query = sess.goose.as_ref().unwrap().query("SELECT 1", &[]).unwrap();
    let (tx, batches) = mpsc::channel(1);
    let mut running = RunningRead {
        query: Arc::new(executable(&op, "SELECT 1")),
        batches,
        cancelled: op.cancelled.clone(),
        handle: Some(CancelAction::Embedded(query.cancel_handle())),
        terminal: tokio::spawn(async { Ok(()) }),
    };
    (&mut running.terminal).await.unwrap().unwrap();
    running.cancel();
    assert!(tx.is_closed());
    assert!(query.next().unwrap().is_ok());
}

#[tokio::test]
async fn dropping_running_read_cancels_a_live_bounded_producer() {
    let server = test_server();
    let sess = server.session("drop").unwrap();
    let op = Operation::snapshot(&sess).unwrap();
    let q = executable(&op, "SELECT NULL AS n, id FROM range(1000000)");
    let mut running = server.backend.start(&op, sess, q).await.unwrap();
    assert_eq!(running.batches.max_capacity(), 2);
    let batch = running.batches.recv().await.unwrap().unwrap();
    // An untyped Spark NULL still has its physical type on the backend channel.
    assert_eq!(batch.column(0).data_type(), &ArrowType::Int32);
    assert_eq!(running.schema().field(0).data_type(), &ArrowType::Null);
    assert!(!op.cancelled.load(Ordering::Acquire));
    let producer = running.terminal.abort_handle();
    drop(running);
    assert!(op.cancelled.load(Ordering::Acquire));
    tokio::time::timeout(Duration::from_secs(5), async {
        while !producer.is_finished() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("producer did not exit after its receiver was dropped");
}

#[tokio::test]
async fn consumer_preserves_refusals_and_classifies_internal_conversion_errors() {
    let server = test_server();
    let sess = server.session("conversion").unwrap();
    for (has_scan, condition) in [(false, "INTERNAL_ERROR"), (true, "U-scan-runtime")] {
        let op = Operation::snapshot(&sess).unwrap();
        let mut q = executable(&op, "SELECT 1");
        q.local_scans = usize::from(has_scan);
        // Keep the native schema valid but make Spark batch construction fail.
        q.schema = Arc::new(Schema::empty());
        let running = server.backend.start(&op, sess.clone(), q).await.unwrap();
        let refusal = unsupported("signed-zero", "negative zero");
        crate::errors::tests::assert_same_error(running.conversion_error(refusal.clone()), refusal);
        let status = read::stream_batches(running, None, |_, _| async {
            panic!("conversion failure must precede the first response")
        })
        .await
        .unwrap_err();
        assert!(status.message().contains(condition), "{status}");
        if has_scan {
            assert_eq!(status.metadata().get("goose-phase").unwrap(), "runtime");
        }
    }
}

#[tokio::test]
async fn closed_batches_do_not_imply_a_successful_terminal_outcome() {
    let (tx, batches) = mpsc::channel(1);
    drop(tx);
    let op = Operation::new(HashMap::new()).unwrap();
    let running = RunningRead {
        query: Arc::new(executable(&op, "SELECT 1")),
        batches,
        cancelled: op.cancelled.clone(),
        handle: None,
        terminal: tokio::spawn(async { Err(Status::aborted("failed after EOF")) }),
    };
    let status = read::stream_batches(running, None, |_, _| async {
        panic!("no empty batch may precede a failed terminal outcome")
    })
    .await
    .unwrap_err();
    assert_eq!(status.code(), tonic::Code::Aborted);
    assert_eq!(status.message(), "failed after EOF");
}

#[test]
fn analysis_uses_the_original_settings_and_query_instant() {
    let server = test_server();
    let sess = server.session("snapshot").unwrap();
    let op = Operation::snapshot(&sess).unwrap();
    sess.conf.lock().unwrap().insert("spark.sql.caseSensitive".into(), "true".into());
    let plan = from_sql::parse_query("SELECT current_timestamp()").unwrap();
    let bind = || analyze::analyze(plan.clone(), &op.conf, &EvidenceMap::new()).unwrap();
    assert_eq!(bind().rules.ctx.now, op.conf.now);
    assert_eq!(bind().plan, bind().plan);
    let changed = Operation::snapshot(&sess).unwrap();
    let error = analyze::analyze(plan, &changed.conf, &EvidenceMap::new()).err().unwrap();
    assert!(error.message().contains("[U-configuration]"));
}

#[test]
fn embedded_uses_each_live_local_import_once() {
    use crate::ir::{Node, Plan, SetOpKind};
    let local = |values: Vec<i64>| {
        let b = RecordBatch::try_from_iter([("x", Arc::new(Int64Array::from(values)) as ArrayRef)]).unwrap();
        Plan::boxed(Node::LocalRelation { data: Some(ipc(&b.schema(), &[b]).unwrap().into()), schema: None })
    };
    for left in [vec![8, 1], vec![]] {
        let p = Plan::new(Node::SetOp {
            left: local(left.clone()),
            right: local(vec![3, 2, 3]),
            op: SetOpKind::Union,
            all: true,
            by_name: false,
            allow_missing: false,
        });
        let r = read::tests::bind(p, &default_conf()).unwrap();
        assert_eq!(r.imports.len(), 2);
        let q = lower_plan::compile_embedded(r, &AtomicBool::new(false)).unwrap();
        assert!(q.pending_uploads.is_empty());
        let inline_scans = q
            .envelope
            .scans
            .iter()
            .filter(|s| matches!(s, goose_plan::ScanBinding::InlineArrow { .. }))
            .count();
        assert_eq!(inline_scans, 1 + usize::from(!left.is_empty()));
        let batches = read::tests::run_query(q).unwrap();
        let actual: Vec<_> = batches
            .iter()
            .flat_map(|b| {
                b.column(0).as_primitive::<arrow_array::types::Int64Type>().values().iter().copied()
            })
            .collect();
        assert_eq!(actual, [left, vec![3, 2, 3]].concat());
    }
}
