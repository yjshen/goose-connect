use super::*;

fn bind(sql: &str) -> Read {
    super::super::analyze(
        crate::from_sql::parse_query(sql).unwrap(),
        &Default::default(),
        &Default::default(),
    )
    .unwrap()
}

#[test]
fn normalization_is_idempotent_and_preserves_schema() {
    for sql in [
        "SELECT x FROM (SELECT id x,rand() r,1 DIV id bad FROM range(10) ORDER BY id) WHERE x>0 LIMIT 2",
        "SELECT id FROM (SELECT id FROM range(10) ORDER BY id DESC) ORDER BY id",
        "SELECT IF(id>0,1,1),coalesce(NULL,id,10 DIV id) FROM range(3)",
        "SELECT id FROM range(4) WHERE false OR NULL",
        "SELECT * FROM (SELECT 1 DIV id x FROM range(3) LIMIT 2) OFFSET 2",
        "SELECT id FROM (SELECT id FROM range(4) LIMIT 3 OFFSET 1) LIMIT 1 OFFSET 1",
        "SELECT (id+9223372036854775807)*0, (id+1)=(id+1) FROM range(2)",
    ] {
        let mut r = bind(sql);
        let schema = crate::lower_plan::schema(&r).unwrap();
        normalize(&mut r.plan, &mut r.budget, &Columns::new()).unwrap();
        let once = r.plan.clone();
        normalize(&mut r.plan, &mut r.budget, &Columns::new()).unwrap();
        assert_eq!(r.plan, once, "{sql}");
        assert_eq!(crate::lower_plan::schema(&r).unwrap(), schema);
        schedule_with(&mut r.plan, &mut r.budget, &r.rules.ctx, Boundary::default(), &HashMap::new()).unwrap();
        verify_placed_with(&r).unwrap();
    }
}

#[test]
fn stage_exports_only_declared_columns_and_replays_row_bounds() {
    let mut r = bind("SELECT id AS a, id AS b FROM range(10) ORDER BY id + 1 LIMIT 3");
    place_for_plan(&mut r).unwrap();
    let verified = verify_stage_with(&r.plan, &[], 1, &mut HashSet::new(), false, &HashMap::new()).unwrap();
    assert_eq!(verified.rows.static_min_rows, 3);
    assert_eq!(verified.rows.static_max_rows, 3);
    let exported = verified.columns.iter().map(|(a, _)| a).collect::<Vec<_>>();
    assert_eq!(exported, r.plan.output.iter().collect::<Vec<_>>());
    assert_eq!(exported.len(), 2);
    assert!(exported.iter().all(|a| a.id != 0 && a.id != r.plan.order[0].id));
    assert!(verified.columns.iter().all(|(_, fact)| fact.unique));
    r.plan.ops.push(Op::slot(999, Expr { kind: Kind::Ref(0), ty: T::Long, nullable: false }));
    assert!(verify_placed_with(&r).is_err());

    // Private non-zero VALUES ordinal cannot be aliased or leaked, and output
    // nullability cannot claim non-null for a nullable producer.
    let mut leak = bind("SELECT x FROM VALUES (1), (NULL) t(x)");
    place_for_plan(&mut leak).unwrap();
    let Input::Leaf(Leaf::Values { ord, .. }) = leak.plan.input else { panic!() };
    assert_ne!(ord, 0);
    leak.plan.ops.push(Op::slot(999, Expr { kind: Kind::Ref(ord), ty: T::Long, nullable: false }));
    leak.plan.output.push(Attr {
        id: 999,
        name: "ord_leak".into(),
        ty: T::Long,
        nullable: false,
        qualifier: None,
    });
    assert!(verify_placed_with(&leak).is_err());

    let mut bad_null = bind("SELECT x FROM VALUES (1), (NULL) t(x)");
    place_for_plan(&mut bad_null).unwrap();
    bad_null.plan.output[0].nullable = false;
    assert_eq!(verify_placed_with(&bad_null).unwrap_err().message(), "output nullability mismatch");

    use crate::sources::{Scan, ScanColumn, ScanInput};
    let mut bad_scan = bind("SELECT id FROM range(1)");
    place_for_plan(&mut bad_scan).unwrap();
    bad_scan.plan.input = Input::Leaf(Leaf::Scan(Scan {
        inputs: vec![ScanInput::NamedRelation(vec!["t".into()])].into(),
        guards: vec![].into(),
        columns: vec![ScanColumn {
            id: 1,
            ty: T::Long,
            names: vec![Some("id".into())].into(),
            indices: vec![Some(0)].into(),
        }],
        bounds: None,
        first_fields: vec![Some(("id".into(), T::Long))].into(),
    }));
    bad_scan.plan.output[0].nullable = false;
    assert_eq!(verify_placed_with(&bad_scan).unwrap_err().message(), "output nullability mismatch");
}

#[test]
fn stage_depth_is_independent_of_unary_operator_count() {
    let mut r = bind("SELECT id FROM range(2)");
    std::thread::Builder::new()
        .stack_size(256 << 10)
        .spawn(move || {
            for _ in 0..=MAX_STAGE_DEPTH {
                r.plan.ops.push(Op::Limit { count: Some(2), offset: 0, order: vec![] });
            }
            place_stage_with(&mut r.plan, &mut r.budget, &r.rules.ctx, MAX_STAGE_DEPTH, false, &HashMap::new()).unwrap();
            assert!(r.plan.ops.is_empty());
            verify_stage_with(&r.plan, &[], MAX_STAGE_DEPTH, &mut HashSet::new(), false, &HashMap::new()).unwrap();
            let err =
                verify_stage_with(&r.plan, &[], MAX_STAGE_DEPTH + 1, &mut HashSet::new(), false, &HashMap::new()).err().unwrap();
            assert!(err.message().contains("[U-expansion]"));
            assert!(
                place_stage_with(&mut r.plan, &mut r.budget, &r.rules.ctx, MAX_STAGE_DEPTH + 1, false, &HashMap::new()).is_err()
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn admission_rejects_only_surviving_unproved_demand() {
    for (sql, id) in [
        ("SELECT id FROM range(5) WHERE id>=0 ORDER BY 10 DIV id", "sort-key-lazy"),
        (
            "SELECT id FROM range(3) WHERE (10 DIV id > 5 AND id <> 0) OR (10 DIV id < 3 AND id <> 0)",
            "boolean-factor",
        ),
        ("SELECT id FROM range(3) WHERE 1 DIV id>0 AND (lower('A')='b')", "constant-fold"),
        ("SELECT id FROM range(5) ORDER BY id%2,10 DIV id", "sort-key-lazy"),
        ("SELECT 10 DIV id FROM range(4) ORDER BY id%2 LIMIT 1", "peer-limit"),
        ("SELECT id FROM range(100) WHERE 100 DIV (id-50)<>0 LIMIT 1", "limit-prefix"),
        (
            "SELECT id FROM (SELECT id FROM range(3) ORDER BY id DESC) WHERE 10 DIV id>0 LIMIT 1",
            "limit-prefix",
        ),
        ("SELECT * FROM VALUES (0),(1/0) t(i)", "local"),
        ("SELECT IF(rand()<0.5,10 DIV id,0) FROM range(2)", "random-guard"),
        ("SELECT IF(r>0.5e0,1 DIV id,0) FROM (SELECT id,rand() r FROM range(2))", "random-guard"),
        ("SELECT CAST(r AS INT) FROM (SELECT rand() r FROM range(1))", "random-guard"),
        (
            "SELECT x+1 FROM (SELECT y+1 x FROM (SELECT IF(rand()<0.5e0,1L,2L) y FROM range(2)))",
            "random-guard",
        ),
        ("SELECT id FROM range(3) WHERE (10 DIV id > 5 OR id = 0) AND (id < 2 OR id = 0)", "boolean-factor"),
        (
            "SELECT id FROM (SELECT id FROM range(3) ORDER BY 1 DIV id) \
             WHERE CAST(CAST(id AS STRING) AS INT) > 0",
            "sort-key-lazy",
        ),
        ("SELECT 1 DIV id FROM (SELECT id,rand() r FROM range(4)) WHERE r>0.2", "random-guard"),
        ("SELECT IF(id=0,rand(7),0) FROM range(2)", "seed-guard"),
        ("SELECT id FROM range(3) WHERE rand(1)>0.3", "seed-position"),
        ("SELECT IF(id=0,x,0),IF(id=1,x,0) FROM (SELECT id,1 DIV id x FROM range(2))", "shared-guard"),
    ] {
        let result = super::super::analyze(
            crate::from_sql::parse_query(sql).unwrap(),
            &Default::default(),
            &Default::default(),
        )
        .and_then(|mut r| place_for_plan(&mut r));
        let err = result.expect_err(sql);
        assert!(err.message().contains(&format!("[U-{id}]")), "{sql}: {err}");
    }
}

#[test]
fn sort_and_prefix_are_one_statement() {
    for sql in [
        "SELECT id FROM range(5) ORDER BY 10 DIV id",
        "SELECT id FROM range(5) ORDER BY id,10 DIV id",
        "SELECT id FROM range(1) ORDER BY 10 DIV id",
        "SELECT id FROM range(5) WHERE id+1>2 LIMIT 1",
        "SELECT id FROM range(5) WHERE 10 DIV id>0 ORDER BY id LIMIT 1",
        "SELECT id FROM range(5) WHERE 10 DIV id>0 LIMIT 5",
        "SELECT 10 DIV id FROM range(5) LIMIT 2 OFFSET 1",
    ] {
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let q = crate::lower_plan::compile_embedded(bind(sql), &cancelled).unwrap();
        let range_scans = q
            .envelope
            .scans
            .iter()
            .filter(|s| matches!(s, goose_plan::ScanBinding::Range { .. }))
            .count();
        assert_eq!(range_scans, 1, "{sql}");
        assert!(
            !q.envelope
                .nodes
                .iter()
                .any(|n| matches!(n, goose_plan::PlanNode::Window { .. })),
            "{sql}"
        );
    }
}

#[test]
fn verifier_checks_scope_sources_and_duplicated_effects() {
    let mut r = bind("SELECT 10 DIV id FROM range(2)");
    place_for_plan(&mut r).unwrap();
    let Some(Op::Let(Binding::Slot { expr: x, .. })) = r.plan.ops.last().cloned() else { panic!() };
    r.plan.ops.push(Op::slot(999, x));
    assert!(verify_placed_with(&r).is_err());
    r.plan.ops.pop();
    let original = std::mem::replace(&mut r.plan.input, Input::Leaf(Leaf::One));
    assert!(verify_placed_with(&r).is_err());
    r.plan.input = original;
    r.plan.output[0].id = 0;
    assert!(verify_placed_with(&r).is_err());
    r.plan.output[0].id = 999;
    assert!(verify_placed_with(&r).is_err());
}

#[test]
fn annihilators_prune_live_failures_without_changing_null_semantics() {
    let mut r = bind(
        "SELECT IF(1 DIV id>0,4,4), (id+9223372036854775807)*0, \
                       (id+1)=(id+1), NULL AND TRUE, 1 BETWEEN 0 AND 2 FROM range(2)",
    );
    normalize(&mut r.plan, &mut r.budget, &Columns::new()).unwrap();
    let Some(Op::Let(Binding::Project(items))) = r.plan.ops.last() else { panic!() };
    let values = items
        .iter()
        .map(|(_, x)| match &x.kind {
            Kind::Lit(v) => v.clone(),
            _ => panic!("unfolded expression {x:?}"),
        })
        .collect::<Vec<_>>();
    assert_eq!(values, vec![L::Int(4), L::Long(0), L::Boolean(true), L::Null(T::Boolean), L::Boolean(true)]);
    let mut empty = bind("SELECT 1 DIV id FROM range(2) WHERE NULL AND TRUE");
    normalize(&mut empty.plan, &mut empty.budget, &Columns::new()).unwrap();
    assert!(matches!(empty.plan.input, Input::Leaf(Leaf::Empty(_))));
    assert!(empty.plan.ops.is_empty());
    let mut live = bind("SELECT (1 DIV id)*0 FROM range(2)");
    normalize(&mut live.plan, &mut live.budget, &Columns::new()).unwrap();
    assert!(live.plan.ops.iter().flat_map(Op::exprs).any(Expr::fallible));
}

#[test]
fn nullable_index_keeps_the_nonnullable_ansi_rejection() {
    let column = Expr { kind: Kind::Ref(1), ty: T::Array(Box::new(T::Long), false), nullable: false };
    let e = F::ElementAt
        .bind(vec![column, Expr::null(T::Int)], &Rules::new(&HashMap::new(), 0).unwrap().ctx)
        .unwrap();
    assert!(!e.nullable);
    let e = simplify(e, false, &HashMap::new(), &mut Columns::new(), &mut Budget::default()).unwrap();
    assert!(e.call(F::ElementAt).is_some() && e.fallible());
}

#[test]
fn output_demand_precedes_conditional_consumers_in_both_orders() {
    for outputs in ["IF(id=0,x,0),x", "x,IF(id=0,x,0)"] {
        let sql = format!("SELECT {outputs} FROM (SELECT id,1 DIV id x FROM range(2))");
        let err = crate::read::tests::run(&sql, &[]).unwrap_err();
        assert!(err.message().starts_with("[DIVIDE_BY_ZERO]"), "{err}");
    }
}

#[test]
fn verifier_checks_guard_dominance_and_canonical_nullability() {
    let mut r = bind("SELECT IF(id=0,0,1 DIV id) FROM range(2)");
    place_for_plan(&mut r).unwrap();
    let leaked = r
        .plan
        .ops
        .iter()
        .find_map(|op| match op {
            Op::Let(Binding::Slot { id, expr: x, .. }) if matches!(x.kind, Kind::Guard(..)) => {
                Some(reference(*id, x))
            }
            _ => None,
        })
        .unwrap();
    r.plan.ops.push(Op::slot(999, leaked));
    assert!(verify_placed_with(&r).unwrap_err().message().contains("dominate"));
    r.plan.ops.pop();
    let Some(Op::Let(Binding::Slot { expr: x, .. })) = r.plan.ops.last_mut() else { panic!() };
    x.nullable = !x.nullable;
    assert!(verify_placed_with(&r).is_err());
}

#[test]
fn decimal_divisor_nonzero_is_insufficient_for_totality() {
    let r = bind("SELECT 1.5/2.25");
    let Some(Op::Let(Binding::Project(items))) = r.plan.ops.last() else { panic!() };
    assert!(infer(&items[0].1, &Columns::new()).risk);
    let r = bind("SELECT 1e0/2e0");
    let Some(Op::Let(Binding::Project(items))) = r.plan.ops.last() else { panic!() };
    assert!(!infer(&items[0].1, &Columns::new()).risk);
}

#[test]
fn simple_case_rebinds_each_key_like_case_key_when() {
    let r = bind("SELECT CASE (rand()<0.5) WHEN true THEN 1 WHEN false THEN 2 ELSE 3 END FROM range(5)");
    let Some(Op::Let(Binding::Project(items))) = r.plan.ops.last() else { panic!() };
    let branches = items[0].1.call(F::CaseWhen).unwrap();
    let occurrence = |i: usize| {
        let key = &branches[i].call(F::Eq).unwrap()[0];
        let Kind::Call(rand, _) = &key.call(F::Lt).unwrap()[0].kind else { panic!() };
        rand.occurrence_id.unwrap()
    };
    assert_ne!(occurrence(0), occurrence(2));
}

#[test]
fn sort_commutation_respects_demand_and_partial_keys() {
    for (tail, key, commute) in
        [("", "id", true), ("LIMIT 1", "id", false), ("OFFSET 1", "id", false), ("", "1 DIV id", true)]
    {
        let mut r = bind(&format!(
            "SELECT id FROM (SELECT id FROM range(4) ORDER BY {key}) WHERE 10 DIV id>0 {tail}"
        ));
        normalize(&mut r.plan, &mut r.budget, &Columns::new()).unwrap();
        let filter = r.plan.ops.iter().position(|op| matches!(op, Op::Filter(_))).unwrap();
        let sort = r.plan.ops.iter().position(|op| matches!(op, Op::Sort(_))).unwrap();
        assert_eq!(filter < sort, commute);
    }
}

#[test]
fn unknown_sort_key_fails_closed() {
    let mut r = bind("SELECT id FROM range(2) ORDER BY id");
    let Some(Op::Sort(keys)) = r.plan.ops.last_mut() else { panic!() };
    keys[0].id = 999;
    assert_eq!(
        normalize(&mut r.plan, &mut r.budget, &Columns::new()).unwrap_err().message(),
        "unknown sort key"
    );

    let mut r = bind("SELECT x FROM VALUES (1),(2) t(x) ORDER BY x LIMIT 1");
    place_for_plan(&mut r).unwrap();
    // The private source ordinal is reserved in `seen` but excluded from visible scope `ids`.
    let Input::Leaf(Leaf::Values { ord, .. }) = &r.plan.input else { panic!() };
    let [Op::Sort(keys), Op::Limit { order, .. }] = r.plan.ops.as_mut_slice() else { panic!() };
    keys[0].id = *ord;
    order[0].id = *ord;
    r.plan.order[0].id = *ord;
    let err = verify_placed_with(&r).unwrap_err();
    assert_eq!(err.code(), tonic::Code::Internal);
    assert_eq!(err.message(), "invalid single-source pipeline");
}

#[test]
fn commutative_boolean_absorption() {
    let batches =
        crate::read::tests::run("SELECT id FROM range(3) WHERE (10 DIV id > 5 OR id = 0L) AND 0L = id", &[])
            .unwrap();
    let total: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total, 1);
}

#[test]
fn nested_fallible_filter_order_preserved() {
    for sql in [
        "SELECT id FROM (SELECT id FROM range(4) WHERE 10 DIV id > 3) WHERE id > 0",
        "SELECT id FROM (SELECT id FROM range(4) WHERE 10 DIV id > 3 ORDER BY id) WHERE id > 0",
    ] {
        let err = crate::read::tests::run(sql, &[]).unwrap_err();
        assert!(err.message().contains("[DIVIDE_BY_ZERO]"), "{sql}: {err}");
    }
}

#[test]
fn legacy_float_div_neg_zero_is_null() {
    use arrow_array::Array;
    let batches =
        crate::read::tests::run("SELECT 1e0 / -0e0", &[("spark.sql.ansi.enabled", "false")]).unwrap();
    assert_eq!(batches.len(), 1);
    assert!(batches[0].column(0).is_null(0));
}

#[test]
fn s6_signed_zero_not_folded() {
    use arrow_array::Float64Array;
    for sql in [
        "SELECT IF(id = 0, -0e0, 0e0) FROM range(2)",
        "SELECT CASE WHEN id = 0 THEN -0e0 ELSE 0e0 END FROM range(2)",
    ] {
        let batches = crate::read::tests::run(sql, &[]).unwrap();
        let bits: Vec<u64> = batches
            .iter()
            .flat_map(|b| b.column(0).as_any().downcast_ref::<Float64Array>().unwrap().values().iter())
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(bits, vec![(-0.0f64).to_bits(), (0.0f64).to_bits()], "{sql}");
    }
}

#[test]
fn reverse_order_random_guard_rejected() {
    let mut r = bind("SELECT (r >= 0.5e0 OR 1 DIV id > 0) FROM (SELECT id, rand() r FROM range(2))");
    let err = place_for_plan(&mut r).unwrap_err();
    assert!(err.message().contains("[U-random-guard]"), "{err}");
}

fn scan() -> Leaf {
    use crate::sources::{Scan, ScanColumn, ScanInput};
    Leaf::Scan(Scan {
        inputs: vec![ScanInput::NamedRelation(vec!["fixture".into()])].into(),
        guards: Default::default(),
        columns: vec![ScanColumn {
            id: 1,
            ty: T::Long,
            names: vec![Some("id".into())].into(),
            indices: vec![Some(0)].into(),
        }],
        bounds: None,
        first_fields: vec![Some(("id".into(), T::Long))].into(),
    })
}

#[test]
fn file_source_bounds_and_ordinal_are_independent() {
    for (op, min, max, ordinal) in [
        (scan(), 0, u64::MAX, false),
        (Leaf::Empty(vec![(1, T::Long)]), 0, 0, false),
        (
            Leaf::Local {
                import: ImportId(0),
                columns: vec![1],
                ord: 2,
                rows: 0,
                ranges: vec![LocalBounds::Unknown],
            },
            0,
            0,
            true,
        ),
    ] {
        let mut cols = Columns::new();
        let props = facts::source(&op, &mut cols);
        assert_eq!(props.has_ordinal, ordinal);
        assert_eq!((props.rows.static_min_rows, props.rows.static_max_rows), (min, max));
        let col = cols[&1];
        assert!(!col.unique && !col.constant && !col.nonnull);
    }
}

#[test]
fn verifier_reconstructs_file_order_and_scan_columns() {
    let mut r = bind("SELECT id FROM range(10) ORDER BY id LIMIT 2");
    r.plan.input = Input::Leaf(scan());
    r.plan.output[0].nullable = true;
    place_for_plan(&mut r).unwrap();
    let Some(Op::Limit { order, .. }) = r.plan.ops.last_mut() else { panic!() };
    assert_eq!(order.len(), 1);
    order.push(SortKey { id: 0, desc: false, first: true });
    assert!(verify_placed_with(&r).is_err());
    let Some(Op::Limit { order, .. }) = r.plan.ops.last_mut() else { panic!() };
    order.clear();
    assert!(verify_placed_with(&r).is_err());

    let mut r = bind("SELECT id FROM range(10) LIMIT 2");
    place_for_plan(&mut r).unwrap();
    let Some(Op::Limit { order, .. }) = r.plan.ops.last_mut() else { panic!() };
    order.clear();
    assert!(verify_placed_with(&r).is_err());
    r.plan.input = Input::Leaf(scan());
    r.plan.output[0].nullable = true;
    verify_placed_with(&r).unwrap();
    let Input::Leaf(Leaf::Scan(s)) = &mut r.plan.input else { panic!() };
    s.columns.push(s.columns[0].clone());
    assert!(verify_placed_with(&r).is_err());
    let Input::Leaf(Leaf::Scan(s)) = &mut r.plan.input else { panic!() };
    s.columns[1].id = 0;
    assert!(verify_placed_with(&r).is_err());
    r.plan.input = Input::Leaf(Leaf::Empty(vec![(1, T::Long), (1, T::Long)]));
    assert!(verify_placed_with(&r).is_err());

    let mut r = bind("SELECT 1 DIV 0 FROM range(10)");
    r.plan.input = Input::Leaf(scan());
    place_for_plan(&mut r).unwrap();
    verify_placed_with(&r).unwrap();

    let mut r = bind("SELECT rand(7) FROM range(10)");
    place_for_plan(&mut r).unwrap();
    r.plan.input = Input::Leaf(scan());
    assert!(verify_placed_with(&r).is_err());
}

#[test]
fn verifier_checks_filter_barrier_before_discharging_the_terminal() {
    let mut r = bind(
        "SELECT * FROM (SELECT * FROM VALUES (2,40),(NULL,NULL) t(k,v)
                      WHERE 10 DIV k > 0) WHERE v > 0",
    );
    place_for_plan(&mut r).unwrap();
    let i = r.plan.ops.iter().rposition(|op| matches!(op, Op::Filter(_))).unwrap();
    let Op::Filter(original) = r.plan.ops[i].clone() else { panic!() };
    let Kind::Guard(prev, Test::True, body) = &original.kind else { panic!() };
    let last = body.id().unwrap();
    assert!(
        matches!(&r.plan.ops[i-1], Op::Let(Binding::Slot { id, expr: x, .. }) if *id == last && matches!(x.kind, Kind::Guard(..)))
    );
    for kind in [
        Kind::Guard(999, Test::True, body.clone()),
        Kind::Guard(last, Test::True, body.clone()),
        Kind::Guard(*prev, Test::NotTrue, body.clone()),
        Kind::Guard(*prev, Test::True, Box::new(reference(*prev, body))),
        Kind::Guard(*prev, Test::True, Box::new(original.clone())),
    ] {
        r.plan.ops[i] = Op::Filter(Expr { kind, ..original.clone() });
        assert!(verify_placed_with(&r).is_err());
    }
    r.plan.ops[i] = Op::slot(999, *body.clone());
    assert!(verify_placed_with(&r).unwrap_err().message().contains("dominate"));
    r.plan.ops[i] = Op::Filter(original);
    verify_placed_with(&r).unwrap();
}

#[test]
fn verifier_rejects_materialization_without_ordinal_and_missing_tie_breaker() {
    let mut r = bind("SELECT rand() FROM range(10)");
    place_for_plan(&mut r).unwrap();
    assert!(r.plan.ops.iter().any(|op| matches!(op, Op::Let(Binding::Slot { materialize: true, .. }))));
    r.plan.input = Input::Leaf(scan());
    assert!(verify_placed_with(&r).is_err());
    for sql in [
        "SELECT id FROM range(10) ORDER BY id % 2 LIMIT 2",
        "SELECT x FROM VALUES (1),(1),(2) t(x) ORDER BY x LIMIT 1",
    ] {
        let mut r = bind(sql);
        place_for_plan(&mut r).unwrap();
        let Some(Op::Limit { order, .. }) = r.plan.ops.last_mut() else { panic!() };
        assert_eq!(order.pop().unwrap().id, 0);
        assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid slice order");
    }
    for sql in [
        "SELECT id FROM range(10) ORDER BY id + 1 LIMIT 2",
        "SELECT x FROM VALUES (1),(2),(3) t(x) ORDER BY x LIMIT 1",
    ] {
        let mut r = bind(sql);
        place_for_plan(&mut r).unwrap();
        assert!(matches!(r.plan.ops.last(), Some(Op::Limit {order,..}) if order.len() == 1));
    }
}

#[test]
fn aggregate_verifier_replays_scope_proofs_and_cardinality() {
    let mut r = bind("SELECT 1 DIV sum(id), avg(id) FROM range(3) GROUP BY id%2");
    place_for_plan(&mut r).unwrap();
    let index = r.plan.ops.iter().position(|op| matches!(op, Op::Aggregate { .. })).unwrap();
    let original = r.plan.clone();
    let Op::Let(Binding::Slot { expr: nonatom, .. }) = r.plan.ops[index - 1].clone() else { panic!() };
    assert!(!nonatom.atom());
    for change in 0..7 {
        r.plan = original.clone();
        let Op::Aggregate { keys, calls } = &mut r.plan.ops[index] else { panic!() };
        match change {
            0 => keys.clear(),
            1 => calls[0].1.proof = None,
            2 => calls[1].1.proof = Some(AggProof::IntAvg { rows: 0, interval: (0, 2) }),
            3 => calls[0].1.arg = Some(nonatom.clone()),
            4 => keys[0].0 = 1,
            5 => calls[1].1.nullable = false,
            _ => calls[0].1.arg.as_mut().unwrap().ty = T::Byte,
        }
        assert!(verify_placed_with(&r).is_err(), "mutation {change}");
    }
    let mut seed = bind("SELECT rand(7) FROM range(2)");
    place_for_plan(&mut seed).unwrap();
    let seeded = seed.plan.ops.iter().flat_map(Op::exprs).find(|x| seeded(x)).unwrap().clone();
    for op in [
        Op::slot(999, Expr { kind: Kind::Ref(1), ty: T::Long, nullable: false }),
        Op::slot(1, Expr::lit(L::Int(2)).unwrap()),
        Op::Let(Binding::Slot { id: 999, expr: Expr::lit(L::Int(1)).unwrap(), materialize: true }),
        Op::slot(999, seeded),
        Op::Limit { count: Some(1), offset: 0, order: vec![SortKey { id: 0, desc: false, first: true }] },
    ] {
        r.plan = original.clone();
        r.plan.ops.push(op);
        assert!(verify_placed_with(&r).is_err());
    }
}

#[test]
fn aggregate_empty_prefix_and_unbounded_scan() {
    let mut r = bind("SELECT sum(x),count(*) FROM (SELECT 1 DIV id x, id FROM range(2) LIMIT 0)");
    place_for_plan(&mut r).unwrap();
    assert!(matches!(&r.plan.input, Input::Leaf(Leaf::Empty(cols)) if cols.len() == 1));
    assert!(matches!(&r.plan.ops[..], [Op::Aggregate { .. }]));
    assert!(!r.plan.ops.iter().any(Op::fallible));
    for op in ["sum", "avg"] {
        // Non-distinct SUM/AVG on unbounded scan lowers to native spark UDAF.
        let mut r = bind(&format!("SELECT {op}(id) FROM VALUES (CAST(NULL AS BIGINT)) t(id)"));
        r.plan.input = Input::Leaf(scan());
        place_for_plan(&mut r).unwrap();
        // DISTINCT SUM/AVG on unbounded scan still requires a numeric proof.
        let mut rd = bind(&format!("SELECT {op}(DISTINCT id) FROM VALUES (CAST(NULL AS BIGINT)) t(id)"));
        rd.plan.input = Input::Leaf(scan());
        assert!(place_for_plan(&mut rd).unwrap_err().message().contains("[U-aggregate-call]"));
    }
}

#[test]
fn aggregate_proofs_replay_slice_and_filter_domains() {
    let mut r = bind("SELECT sum(x) FROM (SELECT id x FROM range(10) LIMIT 3)");
    place_for_plan(&mut r).unwrap();
    let proof = |r: &Read| {
        r.plan
            .ops
            .iter()
            .find_map(|op| match op {
                Op::Aggregate { calls, .. } => calls[0].1.proof,
                _ => None,
            })
            .unwrap()
    };
    assert!(matches!(proof(&r), AggProof::IntSum { rows: 3, .. }));
    let filtered = || {
        let mut r = bind("SELECT sum(DISTINCT id) FROM VALUES (CAST(NULL AS BIGINT)) t(id) WHERE id BETWEEN 0 AND 10");
        r.plan.input = Input::Leaf(scan());
        r
    };
    let mut unbounded = filtered();
    // Bounded values alone cannot prove DISTINCT sum without a row cap.
    let err = place_for_plan(&mut unbounded).unwrap_err();
    assert!(err.message().contains("[U-aggregate-call]"), "{err}");
    let mut r = filtered();
    let Input::Leaf(Leaf::Scan(input)) = &mut r.plan.input else { panic!() };
    input.bounds = Some(crate::sources::ScanBounds { rows: 20, ranges: HashMap::new() });
    place_for_plan(&mut r).unwrap();
    assert_eq!(proof(&r), AggProof::IntSum { rows: 20, interval: (0, 10) });
    verify_placed_with(&r).unwrap();
}

#[test]
fn aggregate_verifier_rejects_forged_intermediate_types() {
    let mut r = bind("SELECT sum(id) FROM VALUES (CAST(NULL AS BIGINT)) t(id)");
    let mut source = scan();
    let Leaf::Scan(input) = &mut source else { panic!() };
    input.bounds = Some(crate::sources::ScanBounds { rows: 2, ranges: HashMap::new() });
    input.columns[0].ty = T::Byte;
    r.plan.input = Input::Leaf(source);
    let Op::Aggregate { calls, .. } = &mut r.plan.ops[0] else { panic!() };
    let arg = calls[0].1.arg.as_mut().unwrap();
    arg.ty = T::Byte;
    place_for_plan(&mut r).unwrap();
    let Op::Aggregate { calls, .. } = &mut r.plan.ops[0] else { panic!() };
    let arg = calls[0].1.arg.as_mut().unwrap();
    let alias = Op::slot(999, arg.clone());
    arg.kind = Kind::Ref(999);
    r.plan.ops.insert(0, alias);
    verify_placed_with(&r).unwrap();
    let Input::Leaf(Leaf::Scan(input)) = &mut r.plan.input else { panic!() };
    input.columns[0].ty = T::Long;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "reference type mismatch");
    let Op::Let(Binding::Slot { expr: x, .. }) = &mut r.plan.ops[0] else { panic!() };
    x.kind = Kind::Lit(L::Long(1000));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "literal type mismatch");
}

#[test]
fn aggregate_partial_result_precedes_top_k() {
    let mut r =
        bind("SELECT 1 DIV x FROM VALUES (1,1),(0,1),(2,2) t(x,y) GROUP BY x,y ORDER BY y,x DESC LIMIT 1");
    place_for_plan(&mut r).unwrap();
    let pos = |test: fn(&Op) -> bool| r.plan.ops.iter().position(test).unwrap();
    let aggregate = pos(|op| matches!(op, Op::Aggregate { .. }));
    let divide =
        pos(|op| matches!(op, Op::Let(Binding::Slot { expr: x, .. }) if x.call(F::Quotient).is_some()));
    let sort = pos(|op| matches!(op, Op::Sort(_)));
    let limit = pos(|op| matches!(op, Op::Limit { .. }));
    assert!(aggregate < divide && divide < sort && sort < limit);
}

#[test]
fn aggregate_verifier_rejects_partial_work_after_peer_selection() {
    for order in ["", "ORDER BY y"] {
        let sql = format!("SELECT 1 DIV x FROM VALUES (0,1),(1,1),(2,2) t(x,y) GROUP BY x,y {order}");
        let mut r = bind(&sql);
        place_for_plan(&mut r).unwrap();
        let pos = r
            .plan
            .ops
            .iter()
            .position(|op| matches!(op, Op::Let(Binding::Slot { expr: x, .. }) if x.fallible()))
            .unwrap();
        r.plan.ops.insert(pos, Op::Limit { count: Some(1), offset: 0, order: r.plan.order.clone() });
        assert_eq!(verify_placed_with(&r).unwrap_err().message(), "fallible expression after peer limit");
    }
}

#[test]
fn fallible_inline_table_cannot_be_cut_from_a_dead_prefix() {
    let mut r = bind("SELECT count(*) FROM VALUES (1) t(x) WHERE false");
    let Input::Leaf(Leaf::Values { rows, .. }) = &mut r.plan.input else { panic!() };
    rows[0][0] = F::Quotient
        .bind(vec![Expr::lit(L::Int(1)).unwrap(), Expr::lit(L::Int(0)).unwrap()], &r.rules.ctx)
        .unwrap();
    let err = normalize(&mut r.plan, &mut r.budget, &Columns::new()).unwrap_err();
    assert!(err.message().contains("[U-local]"));
}

#[test]
fn implicit_double_divisors_do_not_consume_slots() {
    let mut r = bind(&format!("SELECT id{} AS x FROM range(4)", " / 1".repeat(30)));
    place_for_plan(&mut r).unwrap();
    // The result uses one slot. Each widened divisor stays a literal.
    assert_eq!(r.plan.ops.iter().filter(|op| matches!(op, Op::Let(..))).count(), 1);
}

#[test]
fn partial_division_has_no_scalar_range() {
    for op in ["DIV", "%"] {
        let r = bind(&format!("SELECT 10 {op} (id-3) FROM range(8)"));
        let mut cols = Columns::new();
        let Input::Leaf(leaf) = &r.plan.input else { panic!() };
        facts::source(leaf, &mut cols);
        let Op::Let(Binding::Project(items)) = &r.plan.ops[0] else { panic!() };
        let f = infer(&items[0].1, &cols);
        assert!(f.risk && f.range.is_none(), "{op}: {f:?}");
    }
}

#[test]
fn aggregate_guard_verifier_checks_extracted_operands_and_filters() {
    let mut r =
        bind("SELECT sum(1e0+CAST(s AS DOUBLE)) FILTER (WHERE p) FROM VALUES (true,'1'),(NULL,'bad') t(p,s)");
    place_for_plan(&mut r).unwrap();
    let original = r.plan.clone();
    let index = r.plan.ops.iter().position(|op| matches!(op, Op::Aggregate { .. })).unwrap();
    let Op::Aggregate { calls, .. } = &r.plan.ops[index] else { panic!() };
    let pred = calls[0].1.filter.as_ref().unwrap().id().unwrap();
    let guarded: Vec<_> =
        r.plan
            .ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| match op {
                Op::Let(Binding::Slot {
                    expr: Expr { kind: Kind::Guard(id, Test::True, _), .. }, ..
                }) if *id == pred => Some(i),
                _ => None,
            })
            .collect();
    assert_eq!(guarded.len(), 2);
    for i in guarded {
        r.plan = original.clone();
        let Op::Let(Binding::Slot { expr: x, .. }) = &mut r.plan.ops[i] else { panic!() };
        let Kind::Guard(_, _, value) = &x.kind else { panic!() };
        *x = *value.clone();
        let error = verify_placed_with(&r).unwrap_err();
        // Removing the outer guard can expose a guarded child before the
        // verifier reaches the aggregate. Both checks enforce dominance.
        assert!(
            matches!(error.message(), "unguarded aggregate input" | "guard does not dominate use"),
            "{error}"
        );
    }
    for change in 0..3 {
        r.plan = original.clone();
        let Op::Aggregate { calls, .. } = &mut r.plan.ops[index] else { panic!() };
        let call = &mut calls[0].1;
        match change {
            0 => call.filter = None,
            1 => call.filter = Some(Expr::lit(L::Boolean(true)).unwrap()),
            _ => call.filter = call.arg.clone(),
        }
        assert!(verify_placed_with(&r).is_err(), "invalid mutation {change}");
    }
}

#[test]
fn aggregate_verifier_checks_distinct_decimal_intermediate_overflow() {
    let mut r = bind("SELECT sum(DISTINCT CAST(4611686018427387904L AS DECIMAL(38,0))) FROM range(1)");
    place_for_plan(&mut r).unwrap();
    let Input::Leaf(Leaf::Range { end, .. }) = &mut r.plan.input else { panic!() };
    *end = 2;
    let Op::Aggregate { calls, .. } = r.plan.ops.last_mut().unwrap() else { panic!() };
    let Some(AggProof::DecimalSum { rows, .. }) = &mut calls[0].1.proof else { panic!() };
    *rows = 2;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "unproved aggregate signature or bounds");
}

#[test]
fn aggregate_proofs_are_typed_and_mandatory() {
    let mut r = bind("SELECT sum(1),avg(1),sum(2e0),avg(2e0),sum(1.5),max(1e0),count(*)");
    place_for_plan(&mut r).unwrap();
    let Op::Aggregate { calls, .. } = r.plan.ops.last().unwrap() else { panic!() };
    let proofs = calls.iter().map(|(_, c)| c.proof).collect::<Vec<_>>();
    use AggProof::*;
    assert!(matches!(
        proofs.as_slice(),
        [
            Some(IntSum { .. }),
            Some(IntAvg { .. }),
            Some(DoubleSum { .. }),
            Some(DoubleAvg { .. }),
            Some(DecimalSum { .. }),
            None,
            None
        ]
    ));
    for (i, &expected) in proofs.iter().enumerate() {
        for &proof in &proofs {
            let Op::Aggregate { calls, .. } = r.plan.ops.last_mut().unwrap() else { panic!() };
            calls[i].1.proof = proof;
            assert_eq!(verify_placed_with(&r).is_ok(), expected == proof, "proof {i} {proof:?}");
        }
        let Op::Aggregate { calls, .. } = r.plan.ops.last_mut().unwrap() else { panic!() };
        calls[i].1.proof = expected;
    }
}

#[test]
fn tuple_grouping_prunes_empty_groups_and_limits_null_keys_to_the_suffix() {
    let mut empty = bind("SELECT id, count(DISTINCT id, id + 1) FROM range(0) GROUP BY id");
    place_for_plan(&mut empty).unwrap();
    assert!(matches!(empty.plan.input, Input::Leaf(Leaf::Empty(_))));
    assert!(empty.plan.ops.is_empty());
    assert!(empty.plan.aggregates.is_empty());

    let mut r = bind("SELECT count(DISTINCT NULL, id) FROM range(3) GROUP BY id");
    place_for_plan(&mut r).unwrap();
    let keys = r
        .plan
        .ops
        .iter_mut()
        .find_map(|op| match op {
            Op::Aggregate { keys, .. } => Some(keys),
            _ => None,
        })
        .unwrap();
    assert_eq!(keys[1].1.ty, T::Null);
    keys[0].1 = keys[1].1.clone();
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid grouping keys or cardinality");
}

#[test]
fn aggregate_tuple_rewrite_and_call_identity_survive_placement() {
    for suffix in ["", " FROM range(0)", " FROM range(3) WHERE false"] {
        let mut r = bind(&format!("SELECT count(DISTINCT 2), count(DISTINCT 3,2){suffix}"));
        for placed in [false, true] {
            if placed {
                place_for_plan(&mut r).unwrap();
            }
            assert_eq!(r.plan.aggregates.len(), 2);
            let mut stages = r.plan.ops.iter().filter_map(|op| match op {
                Op::Aggregate { keys, .. } => Some(keys),
                _ => None,
            });
            let inner = stages.next().unwrap();
            assert_eq!(inner.len(), 2);
            assert!(inner.iter().all(|(_, x)| x.id().is_some() == placed));
            assert!(stages.next().unwrap().is_empty());
        }
    }
    let mut r = bind(
        "SELECT min(DISTINCT i),min(i),sum(i),sum(DISTINCT i),
        sum(i) FILTER (WHERE p),sum(i) FILTER (WHERE q),sum(i) FILTER (WHERE q)
        FROM VALUES (1,true,false),(2,false,true) t(i,p,q)",
    );
    place_for_plan(&mut r).unwrap();
    let Op::Aggregate { calls, .. } = r.plan.ops.last().unwrap() else { panic!() };
    assert_eq!(calls.len(), 5);
    assert!(!calls[0].1.distinct);
    assert_eq!(r.plan.output[0].id, r.plan.output[1].id);
    assert_ne!(r.plan.output[2].id, r.plan.output[3].id);
    assert_ne!(r.plan.output[4].id, r.plan.output[5].id);
    assert_eq!(r.plan.output[5].id, r.plan.output[6].id);
}

#[test]
fn forged_aggregate_literal_nullability_is_rejected() {
    // Forged non-nullable NULL literal must be rejected independently by verify_placed_with.
    let mut forged = bind("SELECT COUNT(1) FILTER (WHERE 1 DIV id > 0) FROM range(2)");
    place_for_plan(&mut forged).unwrap();
    let Op::Aggregate { calls, .. } = forged.plan.ops.last_mut().unwrap() else { panic!() };
    calls[0].1.arg = Some(Expr { kind: Kind::Lit(L::Null(T::Int)), ty: T::Int, nullable: false });
    assert_eq!(verify_placed_with(&forged).unwrap_err().message(), "literal type mismatch");
}

fn placed_union() -> Read {
    let mut r = bind("SELECT id + 1 AS a FROM range(3) UNION ALL SELECT NULL");
    place_for_plan(&mut r).unwrap();
    r
}

#[test]
fn set_verifier_rejects_private_child_reference() {
    let mut r = placed_union();
    let Input::Set { left, .. } = &r.plan.input else { panic!() };
    let Input::Leaf(Leaf::Range { id, .. }) = left.input else { panic!() };
    assert_ne!(id, left.output[0].id);
    r.plan.ops.push(Op::slot(999, Expr { kind: Kind::Ref(id), ty: T::Long, nullable: false }));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "dangling reference");
}

#[test]
fn set_verifier_rejects_sibling_reference() {
    let mut r = placed_union();
    let Input::Set { left, right, .. } = &mut r.plan.input else { panic!() };
    right.ops.push(Op::slot(999, left.output[0].reference()));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "dangling reference");
}

#[test]
fn set_verifier_rejects_nonnullable_null_side() {
    let mut r = placed_union();
    let Input::Set { columns, right, .. } = &mut r.plan.input else { panic!() };
    assert!(right.output[0].nullable);
    columns[0].nullable = false;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid set column");
}

#[test]
fn set_verifier_replays_rows_and_types() {
    let mut r = placed_union();
    let Input::Set { rows, .. } = &mut r.plan.input else { panic!() };
    assert_eq!(*rows, Some(Rows::exact(4)));
    *rows = Some(Rows::exact(5));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid set row bounds or order");
    let Input::Set { rows, columns, .. } = &mut r.plan.input else { panic!() };
    *rows = Some(Rows::exact(4));
    columns[0].ty = T::Int;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid set column");
    let Input::Set { columns, .. } = &mut r.plan.input else { panic!() };
    columns.clear();
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "set arity mismatch");
}

#[test]
fn set_verifier_rejects_borrowed_child_ordinal() {
    let mut r = placed_union();
    r.plan.ops.push(Op::Limit {
        count: Some(1),
        offset: 0,
        order: vec![SortKey { id: 0, desc: false, first: true }],
    });
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid slice order");
}

#[test]
fn set_bounds_do_not_turn_overflow_into_a_finite_proof() {
    let mut rows = Rows::exact(u64::MAX - 1).union(Rows::exact(5));
    assert_eq!(rows, Rows::exact(u64::MAX));
    assert!(rows.binding(Some(u64::MAX - 1), 10));
    rows.slice(None, 20);
    assert_eq!(rows.static_max_rows, u64::MAX);
    rows.slice(Some(3), 2);
    assert_eq!(rows, Rows::exact(3));
    let mut r = bind(
        "SELECT sum(DISTINCT id) FROM (SELECT id FROM range(9223372036854775807)
        UNION ALL SELECT id FROM range(9223372036854775807) UNION ALL SELECT id FROM range(2))",
    );
    assert!(place_for_plan(&mut r).unwrap_err().message().contains("unproved aggregate bounds"));
}

#[test]
fn union_demand_propagates_across_nested_sets() {
    let pair = "SELECT id a, 1 DIV id b FROM range(3) UNION ALL SELECT 4, 5";
    for sql in [
        format!("{pair} LIMIT 1"),
        format!("SELECT * FROM ({pair}) WHERE a > 0"),
        format!("SELECT a FROM ({pair})"),
        format!("SELECT a, IF(a=0,0,b) FROM ({pair})"),
        format!("SELECT * FROM ({pair} UNION ALL SELECT 2, 3) LIMIT 1"),
        format!("{pair} UNION ALL SELECT 3, CAST('bad' AS BIGINT)"),
        "SELECT rand(1) FROM range(2) UNION ALL SELECT 1e0".into(),
        "SELECT 1e0 UNION ALL SELECT rand()".into(),
    ] {
        let err = place_for_plan(&mut bind(&sql)).unwrap_err();
        assert!(err.message().contains("[U-multi]"), "{sql}: {err}");
    }
    for sql in [pair.to_owned(), format!("SELECT b x, a y FROM ({pair}) ORDER BY y")] {
        place_for_plan(&mut bind(&sql)).unwrap();
    }
}

#[test]
fn union_order_requires_both_children() {
    let mut r = bind("SELECT id FROM range(2) UNION ALL SELECT id FROM range(3) LIMIT 2");
    let Input::Set { right, .. } = &mut r.plan.input else { panic!() };
    let mut source = scan();
    let Leaf::Scan(s) = &mut source else { panic!() };
    s.columns[0].id = right.output[0].id;
    right.output[0].nullable = true;
    right.input = Input::Leaf(source);
    let Input::Set { columns, .. } = &mut r.plan.input else { panic!() };
    columns[0].nullable = true;
    r.plan.output[0].nullable = true;
    place_for_plan(&mut r).unwrap();
    assert!(r.plan.order.is_empty());
    assert!(matches!(&r.plan.ops[0], Op::Limit { order, .. } if order.is_empty()));
}

#[test]
fn binary_stage_passes_fit_a_small_stack() {
    use crate::ir::{Node, Plan, SetOpKind};
    fn tree(depth: usize) -> Plan {
        let leaf = || Plan::new(Node::Range { start: 0, end: 1, step: 1, partitions: None });
        (1..depth).fold(leaf(), |left, _| {
            Plan::new(Node::SetOp {
                op: SetOpKind::Union,
                all: true,
                by_name: false,
                allow_missing: false,
                left: Box::new(left),
                right: Box::new(leaf()),
            })
        })
    }
    std::thread::Builder::new()
        .stack_size(256 << 10)
        .spawn(|| {
            let analyze = |d| crate::analyze::analyze(tree(d), &Snapshot::default(), &Default::default());
            let err = analyze(MAX_STAGE_DEPTH + 1).err().unwrap();
            assert!(err.message().contains("[U-expansion]"));
            let r = analyze(MAX_STAGE_DEPTH).unwrap();
            let cancelled = std::sync::atomic::AtomicBool::new(false);
            let q = crate::lower_plan::compile_embedded(r, &cancelled).unwrap();
            let union_inputs: usize = q
                .envelope
                .nodes
                .iter()
                .filter_map(|n| match n {
                    goose_plan::PlanNode::Union { inputs } => Some(inputs.len().saturating_sub(1)),
                    _ => None,
                })
                .sum();
            assert_eq!(union_inputs, MAX_STAGE_DEPTH - 1);
        })
        .unwrap()
        .join()
        .unwrap();
}

fn rejects(sql: &str, condition: &str) {
    let err = place_for_plan(&mut bind(sql)).unwrap_err();
    assert!(err.message().contains(&format!("[{condition}]")), "{sql}: {err}");
}

#[test]
fn parent_failures_cannot_race_a_fallible_union() {
    // Spark pipelines row 0 through the parent (ARITHMETIC_OVERFLOW) before
    // the branch reaches row 1 (DIVIDE_BY_ZERO).
    let set = "SELECT 100 DIV (id - 1) AS a FROM range(3) UNION ALL SELECT 1L";
    for sql in [
        format!("SELECT a * 9223372036854775807L FROM ({set})"),
        format!("SELECT a, a * 9223372036854775807L FROM ({set})"),
        format!("SELECT a FROM ({set}) ORDER BY a * 9223372036854775807L"),
    ] {
        rejects(&sql, "U-multi");
    }
    // The verifier replays the same rule on a forged parent slot.
    let mut r = bind(&format!("SELECT a FROM ({set})"));
    place_for_plan(&mut r).unwrap();
    let a = r.plan.output[0].reference();
    let one = Expr::lit(L::Long(1)).unwrap();
    let div = F::Quotient.bind(vec![one, a], &r.rules.ctx).unwrap();
    r.plan.ops.push(Op::slot(999, div));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "fallible expression above fallible set");
}

#[test]
fn two_failure_sites_never_share_an_error_across_branches() {
    // Even one condition differs by query context (and often parameters).
    for sql in [
        "SELECT 1 DIV id FROM range(2) UNION ALL SELECT 1 DIV (id - 1) FROM range(2)",
        "SELECT CAST(IF(id > 0, 'x', '1') AS BIGINT) FROM range(2)
         UNION ALL SELECT CAST(IF(id > 0, 'y', '1') AS BIGINT) FROM range(2)",
    ] {
        rejects(sql, "U-multi");
    }
    place_for_plan(&mut bind("SELECT 1 DIV id FROM range(2) UNION ALL SELECT 1 DIV id FROM range(1, 3)")).unwrap();
}

#[test]
fn lossy_cast_chains_preserve_ieee_semantics() {
    let float = "SELECT CAST(id AS FLOAT) AS v FROM range(16777217, 16777218) UNION ALL SELECT CAST(1 AS FLOAT)";
    let nullable_float =
        "SELECT CAST(id AS FLOAT) AS v FROM range(16777217, 16777218) UNION ALL SELECT CAST(NULL AS FLOAT)";
    // Exact IEEE narrowing is preserved without imitating Spark's SimplifyCasts bug.
    for sql in [
        format!("{float} UNION ALL SELECT 2e0"),
        format!("SELECT CAST(v AS DOUBLE) FROM ({float})"),
        format!("SELECT CAST(w AS DOUBLE) FROM (SELECT v AS w FROM ({float}))"),
        format!("SELECT CAST(COALESCE(v, CAST(0 AS FLOAT)) AS DOUBLE) FROM ({nullable_float})"),
        format!(
            "SELECT CAST(w AS DOUBLE) FROM (SELECT COALESCE(v, CAST(0 AS FLOAT)) AS w FROM ({nullable_float}))"
        ),
        format!(
            "SELECT COALESCE(v, CAST(0 AS FLOAT)) FROM ({nullable_float}) UNION ALL SELECT 2e0"
        ),
        format!("SELECT CAST(IF(v IS NOT NULL, v, CAST(0 AS FLOAT)) AS DOUBLE) FROM ({nullable_float})"),
    ] {
        place_for_plan(&mut bind(&sql)).unwrap();
    }
    place_for_plan(&mut bind(float)).unwrap();
    place_for_plan(&mut bind(&format!("SELECT CAST(v AS DOUBLE) FROM ({float}) GROUP BY v"))).unwrap();
    let batches = crate::read::tests::run(
        "SELECT CAST(f AS DOUBLE) FROM (SELECT CAST(id AS FLOAT) f FROM range(16777217, 16777218))",
        &[],
    )
    .unwrap();
    let val = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Float64Array>()
        .unwrap()
        .value(0);
    assert_eq!(val, 16777216.0);
}

#[test]
fn widened_union_drops_left_qualifier() {
    // Implicit widening on the left branch wraps the column in Alias(Cast(...)),
    // dropping the source qualifier just like Spark's WidenSetOperationTypes.
    let Err(err) = crate::analyze::analyze(
        crate::from_sql::parse_query(
            "SELECT t.id FROM (SELECT t.id FROM range(3) t UNION ALL SELECT 2e0)",
        )
        .unwrap(),
        &Default::default(),
        &Default::default(),
    ) else {
        panic!("expected unresolved column")
    };
    assert!(err.message().contains("[UNRESOLVED_COLUMN.WITH_SUGGESTION]"), "{}", err.message());
    let Err(err) = crate::analyze::analyze(
        crate::from_sql::parse_query("SELECT t.id FROM range(3) t UNION ALL SELECT 2e0 ORDER BY t.id")
            .unwrap(),
        &Default::default(),
        &Default::default(),
    ) else {
        panic!("expected unresolved sort key")
    };
    assert!(err.message().contains("[U-sort-key]"), "{}", err.message());
    // Without widening, the left qualifier is preserved.
    place_for_plan(&mut bind("SELECT t.id FROM range(3) t UNION ALL SELECT id FROM range(2) ORDER BY t.id"))
        .unwrap();
}

#[test]
fn peer_selection_crosses_set_boundaries() {
    for sql in [
        "SELECT 1 DIV k FROM ((SELECT id k FROM range(3) GROUP BY id LIMIT 2) UNION ALL SELECT 1L)",
        "SELECT 1 DIV id FROM ((SELECT id FROM range(3) UNION ALL SELECT id FROM range(3, 6)) ORDER BY id < 10 LIMIT 2)",
    ] {
        rejects(sql, "U-peer-limit");
    }
    // Without a sort, the set order is total and selects no peers.
    place_for_plan(&mut bind("SELECT 1 DIV id FROM ((SELECT id FROM range(3) UNION ALL SELECT id FROM range(3, 6)) LIMIT 2)"))
        .unwrap();
    // The verifier reconstructs peer selection from the child stage.
    let mut r = bind("(SELECT id k FROM range(3) GROUP BY id LIMIT 2) UNION ALL SELECT 1L");
    place_for_plan(&mut r).unwrap();
    let k = r.plan.output[0].reference();
    let one = Expr::lit(L::Long(1)).unwrap();
    r.plan.ops.push(Op::slot(999, F::Quotient.bind(vec![one.clone(), k], &r.rules.ctx).unwrap()));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "fallible expression after peer limit");
    // The verifier also reconstructs peer selection for a Limit on an unordered Input::Set.
    let mut r = bind("((SELECT id FROM range(3) GROUP BY id) UNION ALL SELECT 1L) LIMIT 2");
    place_for_plan(&mut r).unwrap();
    let id = r.plan.output[0].reference();
    r.plan.ops.push(Op::slot(999, F::Quotient.bind(vec![one, id], &r.rules.ctx).unwrap()));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "fallible expression after peer limit");
}

#[test]
fn set_verifier_requires_exact_nullability() {
    let mut r = bind("SELECT id FROM range(2) UNION ALL SELECT id FROM range(3)");
    place_for_plan(&mut r).unwrap();
    let Input::Set { columns, .. } = &mut r.plan.input else { panic!() };
    columns[0].nullable = true;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid set column");
    let mut r = placed_union();
    let Input::Set { columns, left, right, .. } = &mut r.plan.input else { panic!() };
    assert!(!left.output[0].nullable && right.output[0].nullable && columns[0].nullable);
    columns[0].nullable = false;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid set column");
}

#[test]
fn set_verifier_rejects_unknown_order_keys() {
    let mut r = bind("SELECT id FROM range(2) UNION ALL SELECT id FROM range(3)");
    place_for_plan(&mut r).unwrap();
    assert!(!r.plan.order.is_empty());
    r.plan.order.push(SortKey { id: 999, desc: false, first: true });
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "dangling output");
}

#[test]
fn deep_raw_plan_drops_iteratively_on_a_small_stack() {
    use crate::ir::{Node, Plan, SetOpKind};
    std::thread::Builder::new()
        .stack_size(256 << 10)
        .spawn(|| {
            let leaf = || Plan::new(Node::Range { start: 0, end: 1, step: 1, partitions: None });
            let deep = || {
                (0..4096).fold(leaf(), |left, _| {
                    Plan::new(Node::SetOp {
                        op: SetOpKind::Union,
                        all: true,
                        by_name: false,
                        allow_missing: false,
                        left: Box::new(left),
                        right: Box::new(leaf()),
                    })
                })
            };
            drop(deep());
            let analyze = |p| crate::analyze::analyze(p, &Snapshot::default(), &Default::default());
            let err = analyze(deep()).err().unwrap();
            assert!(err.message().contains("[U-expansion]"));
        })
        .unwrap()
        .join()
        .unwrap();
}

// The right key is an expression, so the right child exports a private key.
fn placed_join() -> Read {
    let mut r = bind(
        "SELECT a.id, b.x FROM range(3) a JOIN (SELECT CAST(id AS INT) x FROM range(4)) b ON a.id = b.x",
    );
    place_for_plan(&mut r).unwrap();
    r
}

fn join_parts(
    r: &mut Read,
) -> (&mut Stage, &mut Stage, &mut Vec<JoinCond>, &mut Vec<Attr>, &mut Option<Rows>) {
    let Input::Join { left, right, on, columns, rows, .. } = &mut r.plan.input else { panic!() };
    (left, right, on, columns, rows)
}

#[test]
fn join_rows_are_a_checked_product() {
    let unknown = Rows { static_min_rows: 0, static_max_rows: u64::MAX };
    assert_eq!(Rows::exact(3).join(Rows::exact(4), JoinKind::Cross, false), Rows::exact(12));
    assert_eq!(
        Rows::exact(3).join(Rows::exact(4), JoinKind::Inner, true),
        Rows { static_min_rows: 0, static_max_rows: 12 }
    );
    assert_eq!(Rows::exact(0).join(unknown, JoinKind::Cross, false), Rows::exact(0));
    assert_eq!(unknown.join(Rows::exact(0), JoinKind::Inner, true), Rows::exact(0));
    assert_eq!(unknown.join(Rows::exact(1), JoinKind::Cross, false), unknown);
    // An overflowing product is fully unknown, never exact(u64::MAX).
    assert_eq!(Rows::exact(1 << 33).join(Rows::exact(1 << 33), JoinKind::Cross, false), unknown);
    assert_eq!(Rows::exact(1 << 33).join(Rows::exact(1 << 33), JoinKind::Inner, true), unknown);
    // Outer join cardinality bounds.
    assert_eq!(
        Rows::exact(3).join(Rows::exact(4), JoinKind::LeftOuter, true),
        Rows { static_min_rows: 3, static_max_rows: 12 }
    );
    assert_eq!(Rows::exact(3).join(Rows::exact(0), JoinKind::LeftOuter, true), Rows::exact(3));
    assert_eq!(Rows::exact(0).join(unknown, JoinKind::LeftOuter, true), Rows::exact(0));
    assert_eq!(
        Rows::exact(3).join(Rows::exact(4), JoinKind::RightOuter, true),
        Rows { static_min_rows: 4, static_max_rows: 12 }
    );
    assert_eq!(Rows::exact(0).join(Rows::exact(4), JoinKind::RightOuter, true), Rows::exact(4));
    // FULL OUTER of 1x1 with a condition can emit 2 disjoint rows, not 1.
    assert_eq!(
        Rows::exact(1).join(Rows::exact(1), JoinKind::FullOuter, true),
        Rows { static_min_rows: 1, static_max_rows: 2 }
    );
    assert_eq!(
        Rows::exact(1).join(Rows::exact(5), JoinKind::FullOuter, true),
        Rows { static_min_rows: 5, static_max_rows: 6 }
    );
    assert_eq!(
        Rows::exact(3).join(Rows::exact(4), JoinKind::FullOuter, true),
        Rows { static_min_rows: 4, static_max_rows: 12 }
    );
    assert_eq!(Rows::exact(1).join(Rows::exact(1), JoinKind::FullOuter, false), Rows::exact(1));
    assert_eq!(Rows::exact(0).join(Rows::exact(4), JoinKind::FullOuter, true), Rows::exact(4));
    assert_eq!(Rows::exact(3).join(Rows::exact(0), JoinKind::FullOuter, true), Rows::exact(3));
    assert_eq!(Rows::exact(1 << 33).join(Rows::exact(1 << 33), JoinKind::FullOuter, true), unknown);
    assert_eq!(Rows::exact(u64::MAX - 1).join(Rows::exact(1), JoinKind::FullOuter, true), unknown);
    // LEFT SEMI / LEFT ANTI bounds are always capped by the left side.
    assert_eq!(Rows::exact(0).join(unknown, JoinKind::LeftSemi, true), Rows::exact(0));
    assert_eq!(Rows::exact(3).join(Rows::exact(0), JoinKind::LeftSemi, false), Rows::exact(0));
    assert_eq!(Rows::exact(3).join(Rows::exact(2), JoinKind::LeftSemi, false), Rows::exact(3));
    assert_eq!(
        Rows::exact(3).join(Rows { static_min_rows: 0, static_max_rows: 2 }, JoinKind::LeftSemi, false),
        Rows { static_min_rows: 0, static_max_rows: 3 }
    );
    assert_eq!(
        Rows::exact(3).join(unknown, JoinKind::LeftSemi, true),
        Rows { static_min_rows: 0, static_max_rows: 3 }
    );
    assert_eq!(Rows::exact(0).join(unknown, JoinKind::LeftAnti, true), Rows::exact(0));
    assert_eq!(Rows::exact(3).join(Rows::exact(0), JoinKind::LeftAnti, true), Rows::exact(3));
    assert_eq!(Rows::exact(3).join(Rows::exact(0), JoinKind::LeftAnti, false), Rows::exact(3));
    assert_eq!(Rows::exact(3).join(Rows::exact(1), JoinKind::LeftAnti, false), Rows::exact(0));
    assert_eq!(
        Rows::exact(3).join(Rows { static_min_rows: 0, static_max_rows: 5 }, JoinKind::LeftAnti, false),
        Rows { static_min_rows: 0, static_max_rows: 3 }
    );
    assert_eq!(
        Rows::exact(3).join(unknown, JoinKind::LeftAnti, true),
        Rows { static_min_rows: 0, static_max_rows: 3 }
    );
    // An unknown product can never satisfy a finite DISTINCT SUM bound.
    let mut r = bind("SELECT sum(DISTINCT a.id) FROM range(3037000500) a CROSS JOIN range(3037000500) b");
    assert!(place_for_plan(&mut r).unwrap_err().message().contains("unproved aggregate bounds"));
    // 4.3e9 * 4.3e9 > u64::MAX: no Int, Decimal or Double DISTINCT SUM proof, and COUNT
    // keeps no exact row evidence.
    let cross = "FROM range(4300000000) a CROSS JOIN range(4300000000) b";
    for sum in ["sum(DISTINCT a.id)", "sum(DISTINCT CAST(a.id AS DECIMAL(20, 0)))", "sum(DISTINCT CAST(a.id AS DOUBLE))"] {
        let mut r = bind(&format!("SELECT {sum} {cross}"));
        assert!(place_for_plan(&mut r).unwrap_err().message().contains("unproved aggregate bounds"), "{sum}");
    }
    let mut r = bind(&format!("SELECT count(*) {cross}"));
    place_for_plan(&mut r).unwrap();
    let (.., rows) = join_parts(&mut r);
    assert_eq!(*rows, Some(unknown));
    let Op::Aggregate { calls, .. } = &r.plan.ops[0] else { panic!("{:?}", r.plan.ops) };
    assert_eq!(calls[0].1.proof, None);
    let mut r = bind("SELECT sum(a.id), count(*) FROM range(10) a JOIN range(10) b ON a.id = b.id");
    place_for_plan(&mut r).unwrap();
    let Op::Aggregate { calls, .. } = &r.plan.ops[0] else { panic!("{:?}", r.plan.ops) };
    assert_eq!(calls[0].1.proof, Some(AggProof::IntSum { rows: 100, interval: (0, 9) }));
}

#[test]
fn join_verifier_rejects_private_and_cross_branch_references() {
    let mut r = placed_join();
    let (left, right, on, columns, _) = join_parts(&mut r);
    let private = right.output.last().unwrap().id;
    assert_eq!(on[0].right, private);
    assert!(!columns.iter().any(|c| c.id == private));
    assert_eq!(on[0].left, left.output[0].id);
    // The parent cannot read a child-private key or any child definition.
    let mut parent = r.plan.clone();
    parent.ops.push(Op::slot(999, Expr { kind: Kind::Ref(private), ty: T::Int, nullable: false }));
    let forged = Read {
        plan: parent,
        imports: vec![],
        rules: Rules::new(&Default::default(), 0).unwrap(),
        budget: Budget::default(),
    };
    assert_eq!(verify_placed_with(&forged).unwrap_err().message(), "dangling reference");

    // A right key naming a left definition, and a left key naming a right one.
    for side in [0, 1] {
        let mut r = placed_join();
        let (left, right, on, ..) = join_parts(&mut r);
        if side == 0 {
            on[0].right = left.output[0].id;
        } else {
            on[0].left = right.output[0].id;
        }
        let err = verify_placed_with(&r).unwrap_err();
        assert!(matches!(err.message(), "invalid join key" | "private join column is not a key"), "{err}");
    }
    // A right child referencing a left definition.
    let mut r = placed_join();
    let (left, right, ..) = join_parts(&mut r);
    right.ops.push(Op::slot(998, left.output[0].reference()));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "dangling reference");
    // A private suffix column that is no key.
    let mut r = placed_join();
    let (_, _, on, _, rows) = join_parts(&mut r);
    on.clear();
    *rows = Some(Rows::exact(12));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "join kind does not match its keys");
    let Input::Join { kind, .. } = &mut r.plan.input else { panic!() };
    *kind = JoinKind::Cross;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "private join column is not a key");
}

#[test]
fn join_verifier_replays_rows_columns_and_nullability() {
    let mut r = placed_join();
    let (.., rows) = join_parts(&mut r);
    assert_eq!(*rows, Some(Rows { static_min_rows: 0, static_max_rows: 12 }));
    *rows = Some(Rows::exact(12));
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid join row bounds");
    let mut r = placed_join();
    let (_, _, _, columns, _) = join_parts(&mut r);
    columns[1].nullable = true;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid join column");
    let mut r = placed_join();
    let (_, _, _, columns, _) = join_parts(&mut r);
    columns[0].ty = T::Int;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid join column");
    let mut r = placed_join();
    let (_, _, on, ..) = join_parts(&mut r);
    assert_eq!(on[0].ty, T::Long);
    on[0].ty = T::Int;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid join key");
    // Two left positions of distinct definitions cannot share one column id.
    let mut r = bind("SELECT * FROM (SELECT id, id + 0 y FROM range(2)) a CROSS JOIN range(2) b");
    place_for_plan(&mut r).unwrap();
    let (_, _, _, columns, _) = join_parts(&mut r);
    columns[1] = Attr { name: columns[1].name.clone(), ..columns[0].clone() };
    columns[1].id = columns[0].id;
    let err = verify_placed_with(&r).unwrap_err();
    assert!(
        matches!(err.message(), "invalid join column" | "join column merges distinct definitions"),
        "{err}"
    );
}

#[test]
fn semi_anti_and_theta_join_verifier_rejects_forged_plans() {
    // 1. SEMI/ANTI cannot export right columns.
    let mut r = bind("SELECT * FROM range(3) a LEFT SEMI JOIN range(2) b ON a.id = b.id");
    place_for_plan(&mut r).unwrap();
    let Input::Join { columns, right, .. } = &mut r.plan.input else { panic!() };
    let mut bad_right = right.output[0].clone();
    bad_right.id = 9999;
    columns.push(bad_right);
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "semi or anti join exports right columns");

    // 2. CROSS join cannot carry a theta filter.
    let mut r = bind("SELECT * FROM range(2) a CROSS JOIN range(2) b");
    place_for_plan(&mut r).unwrap();
    let Input::Join { filter, rows, .. } = &mut r.plan.input else { panic!() };
    *filter = Some(Expr::lit(L::Boolean(true)).unwrap());
    *rows = Some(Rows { static_min_rows: 0, static_max_rows: 4 });
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "join kind does not match its keys");

    // 3. Theta filter checks: non-boolean, dangling ref, parent ref,
    //    forged non-nullability, Kind::With, Kind::Guard, volatile call.
    let theta_base = || {
        let mut r = bind(
            "SELECT * FROM VALUES (CAST(NULL AS INT)), (1) a(x) \
             INNER JOIN VALUES (2) b(y) ON a.x < b.y",
        );
        place_for_plan(&mut r).unwrap();
        r
    };
    let mut r = theta_base();
    let Input::Join { filter, .. } = &mut r.plan.input else { panic!() };
    *filter = Some(Expr::lit(L::Int(1)).unwrap());
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "non-boolean join filter");

    let mut r = theta_base();
    let Input::Join { filter, .. } = &mut r.plan.input else { panic!() };
    *filter = Some(Expr { kind: Kind::Ref(99999), ty: T::Boolean, nullable: false });
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "dangling join filter reference");

    // Parent join column id cannot appear inside filter (must be child ids only).
    let mut r = theta_base();
    let Input::Join { filter, columns, .. } = &mut r.plan.input else { panic!() };
    let parent_id = columns[0].id;
    *filter = Some(Expr { kind: Kind::Ref(parent_id), ty: T::Boolean, nullable: true });
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "dangling join filter reference");

    // Forged non-nullability on nullable child ref inside filter.
    let mut r = theta_base();
    let ctx = r.rules.ctx.clone();
    let Input::Join { filter, left, .. } = &mut r.plan.input else { panic!() };
    let lid = left.output[0].id;
    let forged_ref = Expr { kind: Kind::Ref(lid), ty: T::Int, nullable: false };
    *filter = Some(F::IsNull.bind(vec![forged_ref], &ctx).unwrap());
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "join filter reference nullability mismatch");

    // Unplaced Kind::With inside filter.
    let mut r = theta_base();
    let Input::Join { filter, .. } = &mut r.plan.input else { panic!() };
    let t = Expr::lit(L::Boolean(true)).unwrap();
    *filter = Some(Expr { kind: Kind::With(8888, Box::new(t.clone()), Box::new(t)), ty: T::Boolean, nullable: false });
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "unplaced shared input in join filter");

    // Kind::Guard inside filter.
    let mut r = theta_base();
    let Input::Join { filter, left, .. } = &mut r.plan.input else { panic!() };
    let lid = left.output[0].id;
    *filter = Some(Expr {
        kind: Kind::Guard(lid, Test::NotNull, Box::new(Expr::lit(L::Boolean(true)).unwrap())),
        ty: T::Boolean,
        nullable: true,
    });
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "guard in join filter");

    // Forged empty right child output on unconditional SEMI.
    let mut r = bind("SELECT l.id FROM range(2) l LEFT SEMI JOIN range(2) r");
    place_for_plan(&mut r).unwrap();
    let Input::Join { right, .. } = &mut r.plan.input else { panic!() };
    right.output.clear();
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "join arity mismatch");

    // Forged fallible VALUES cell rejected independently by verifier.
    let mut r = bind("SELECT a FROM VALUES (1) t(a)");
    place_for_plan(&mut r).unwrap();
    let ctx = r.rules.ctx.clone();
    let Input::Leaf(Leaf::Values { rows, .. }) = &mut r.plan.input else { panic!() };
    let bad = F::Div.bind(vec![Expr::lit(L::Int(1)).unwrap(), Expr::lit(L::Int(0)).unwrap()], &ctx).unwrap();
    rows[0][0] = bad;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "fallible inline table");

    // Malformed empty-arg Call (both root and nested) fails verify_placed_with without panicking.
    let mut r = theta_base();
    let ctx = r.rules.ctx.clone();
    let Input::Join { filter, .. } = &mut r.plan.input else { panic!() };
    let t = Expr::lit(L::Boolean(true)).unwrap();
    let Expr { kind: Kind::Call(and_bound, _), .. } = F::And.bind(vec![t.clone(), t], &ctx).unwrap() else {
        panic!()
    };
    *filter = Some(Expr { kind: Kind::Call(and_bound, vec![]), ty: T::Boolean, nullable: false });
    assert!(verify_placed_with(&r).is_err());

    let mut r = theta_base();
    let ctx = r.rules.ctx.clone();
    let Input::Join { filter, left, .. } = &mut r.plan.input else { panic!() };
    let lref = left.output[0].reference();
    let one = Expr::lit(L::Int(1)).unwrap();
    let mut try_params = crate::scalar::Params::default();
    try_params.eval_mode = Some(Mode::Try);
    let inner_add = F::Add.definition().bind_with(vec![lref.clone(), one.clone()], try_params.clone(), &ctx).unwrap();
    let outer_add = F::Add.definition().bind_with(vec![inner_add.clone(), one], try_params, &ctx).unwrap();
    let Expr { kind: Kind::Call(inner_b, _), ty: it, nullable: inull } = inner_add else { panic!() };
    let Expr { kind: Kind::Call(outer_b, mut oargs), ty: ot, nullable: onull } = outer_add else { panic!() };
    oargs[0] = Expr { kind: Kind::Call(inner_b, vec![]), ty: it, nullable: inull };
    let bad_outer = Expr { kind: Kind::Call(outer_b, oargs), ty: ot, nullable: onull };
    *filter = Some(F::Gt.bind(vec![bad_outer, Expr::lit(L::Int(0)).unwrap()], &ctx).unwrap());
    let err = verify_placed_with(&r).unwrap_err();
    assert_ne!(err.message(), "fallible or volatile join filter", "{err}");

    // Over-depth forged filter fails closed on a 256 KiB stack.
    std::thread::Builder::new()
        .stack_size(256 << 10)
        .spawn(|| {
            let mut r = bind("SELECT l.id FROM range(2) l LEFT SEMI JOIN range(2) r ON l.id < r.id");
            place_for_plan(&mut r).unwrap();
            let ctx = r.rules.ctx.clone();
            let Input::Join { filter, .. } = &mut r.plan.input else { panic!() };
            let mut deep = filter.take().unwrap();
            for _ in 0..(MAX_FILTER_DEPTH + 4) {
                deep = F::Not.bind(vec![deep], &ctx).unwrap();
            }
            *filter = Some(deep);
            let err = verify_placed_with(&r).unwrap_err();
            assert!(err.message().contains("[U-expansion]"), "{err}");
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn outer_join_verifier_checks_null_padding_nested_ids_and_peer_choice() {
    // Fable #4: wrong nullable on NULL-padded side is rejected by verify_placed_with.
    for (sql, idx) in [
        ("SELECT * FROM range(2) a LEFT JOIN range(2) b ON a.id = b.id", 1),
        ("SELECT * FROM range(2) a RIGHT JOIN range(2) b ON a.id = b.id", 0),
        ("SELECT * FROM range(2) a FULL JOIN range(2) b ON a.id = b.id", 0),
        ("SELECT * FROM range(2) a FULL JOIN range(2) b ON a.id = b.id", 1),
    ] {
        let mut r = bind(sql);
        place_for_plan(&mut r).unwrap();
        let (_, _, _, columns, _) = join_parts(&mut r);
        assert!(columns[idx].nullable, "{sql} col {idx}");
        columns[idx].nullable = false;
        assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid join column", "{sql}");
    }
    // Fable #20: nonnull and constant are cleared on NULL-padded sides.
    let mut f = facts::Fact::default();
    f.nonnull = true;
    f.constant = true;
    f.unique = true;
    f.range = Some((1, 5));
    let unpadded = facts::join_column(f, false);
    assert!(unpadded.nonnull && !unpadded.constant && !unpadded.unique && unpadded.range == Some((1, 5)));
    let padded = facts::join_column(f, true);
    assert!(!padded.nonnull && !padded.constant && !padded.unique && padded.range == Some((1, 5)));

    // Forged nested-join ID reuse (grandparent reusing a grandchild definition).
    let mut r = bind("SELECT * FROM (SELECT a.id x FROM range(2) a JOIN range(2) b ON a.id = b.id) j JOIN range(2) c ON j.x = c.id");
    place_for_plan(&mut r).unwrap();
    let grandchild_id = {
        let Input::Join { left, .. } = &r.plan.input else { panic!() };
        let Input::Join { left: ll, .. } = &left.input else { panic!() };
        ll.output[0].id
    };
    let Input::Join { columns, .. } = &mut r.plan.input else { panic!() };
    columns[0].id = grandchild_id;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "join column reuses a child definition");

    // Place a valid unique VALUES slice, then forge a non-unique key without _0.
    let mut r = bind("SELECT * FROM (SELECT x FROM VALUES (1), (2) t(x) ORDER BY x LIMIT 1) a JOIN range(2) b ON a.x = b.id");
    place_for_plan(&mut r).unwrap();
    let Input::Join { left, .. } = &mut r.plan.input else { panic!() };
    let Input::Leaf(Leaf::Values { rows, .. }) = &mut left.input else { panic!() };
    rows[1][0] = rows[0][0].clone(); // make x non-unique while Limit still lacks _0
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "invalid slice order");

    // P1-5A: forging a non-nullable Ref to a NULL-padded join column is rejected.
    let mut r = bind("SELECT b.id FROM range(1) a LEFT JOIN range(1, 2) b ON a.id = b.id");
    place_for_plan(&mut r).unwrap();
    let padded_id = r.plan.output[0].id;
    let forged_id = r.budget.id().unwrap();
    r.plan.ops.push(Op::slot(
        forged_id,
        Expr { kind: Kind::Ref(padded_id), ty: T::Long, nullable: false },
    ));
    r.plan.output[0] = Attr { id: forged_id, nullable: false, ..r.plan.output[0].clone() };
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "reference nullability mismatch");
}

#[test]
fn join_volatility_transitive_guard_and_relaxed_predicates() {
    // Volatile draws in joins and post-join filters over fallible children fail closed for:
    // 1. Opposite-side equi-key (`b.id <> 1`),
    // 2. Sibling alias deriving from opposite-side equi-key (`b.h <> 1`),
    // 3. Multi-layer alias projection (inside child and above JOIN),
    // 4. Same-side filter on fallible child (`a.id <> 1`, `a.k2 <> 2`) on GooseDB e05bdb21.
    for sql in [
        "SELECT rand() FROM range(2) a JOIN range(2) b ON a.id = b.id",
        "SELECT * FROM (SELECT rand(1) r FROM range(2)) a CROSS JOIN range(2) b",
        "SELECT * FROM range(2) a JOIN range(2) b ON a.id = b.id + rand()",
        "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) r FROM range(3)) a JOIN range(3) b ON a.id = b.id WHERE b.id <> 1",
        "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) r FROM range(3)) a JOIN (SELECT id AS k, id AS h FROM range(3)) b ON a.id = b.k WHERE b.h <> 1",
        "SELECT r2 FROM (SELECT r1 AS r2, h1 AS h2 FROM (SELECT a.r AS r1, b.h AS h1 FROM (SELECT id, 10 DIV (id - 1) r FROM range(3)) a JOIN (SELECT x AS k, y AS h FROM (SELECT id AS x, id AS y FROM range(3)) inner_b) b ON a.id = b.k) j1) j2 WHERE h2 <> 1",
        "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) r FROM range(3)) a JOIN range(3) b ON a.id = b.id WHERE a.id <> 1",
        "SELECT a.r FROM (SELECT id, id * 2 k2, 10 DIV (id - 1) r FROM range(3)) a JOIN range(3) b ON a.id = b.id WHERE a.k2 <> 2",
        "WITH b AS (SELECT id AS k, id AS h FROM range(3)) SELECT a.r FROM (SELECT id, 10 DIV (id - 1) r FROM range(3)) a JOIN b ON a.id = b.k WHERE b.h <> 1",
        "WITH a AS (SELECT id, 10 DIV (id - 1) r FROM range(3)) SELECT a.r FROM a JOIN range(3) b ON a.id = b.id WHERE a.id <> 1",
        "SELECT a.r FROM (SELECT id, 10 DIV (id - 1) r FROM range(3)) a JOIN (SELECT id AS k, id AS h FROM range(3) UNION ALL SELECT id AS k, id AS h FROM range(3)) b ON a.id = b.k WHERE b.h <> 1",
        "SELECT (SELECT a.r FROM (SELECT id, 10 DIV (id - 1) r FROM range(3)) a JOIN (SELECT id AS k, id AS h FROM range(3)) b ON a.id = b.k WHERE b.h <> 1 LIMIT 1)",
        "SELECT a.r FROM (SELECT id, CAST(s AS INT) r FROM VALUES (0, '10'), (1, '20') t(id, s)) a JOIN VALUES (0, true), (1, false) b(id, flag) ON a.id = b.id WHERE b.id <> 1",
    ] {
        let analyzed = super::super::analyze(
            crate::from_sql::parse_query(sql).unwrap(),
            &Default::default(),
            &Default::default(),
        );
        let err = analyzed.and_then(|mut r| place_for_plan(&mut r)).unwrap_err();
        assert!(err.message().contains("[U-join]"), "{sql}: {err}");
    }
    // Single-side fallible INNER JOIN predicates and completely unrelated opposite-side
    // post-join WHERE filters over genuinely fallible join children are admitted cleanly.
    for (sql, expected_rows) in [
        ("SELECT * FROM range(2) a JOIN VALUES (0,'1'),(5,'bad') b(k,s) ON a.id=b.k AND CAST(b.s AS INT)>0", 1),
        ("SELECT * FROM range(2) a JOIN VALUES (0,'1'),(5,'bad') b(k,s) ON a.id=b.k WHERE CAST(b.s AS INT)>0", 1),
        ("SELECT a.id FROM range(2) a JOIN VALUES (0,'1'),(5,'bad') b(id,s) ON a.id=b.id AND ((a.id=0 AND CAST(b.s AS INT)>0) OR (a.id=1 AND b.s='ok'))", 1),
        ("SELECT a.r FROM (SELECT id, CAST(s AS INT) r FROM VALUES (0, '10'), (1, '20') t(id, s)) a JOIN VALUES (0, true), (1, false) b(id, flag) ON a.id = b.id WHERE b.flag = true", 1),
        ("WITH b AS (SELECT id, flag FROM VALUES (0, true), (1, false) t(id, flag)) SELECT a.r FROM (SELECT id, CAST(s AS INT) r FROM VALUES (0, '10'), (1, '20') t(id, s)) a JOIN b ON a.id = b.id WHERE b.flag = true", 1),
    ] {
        let batches = crate::read::tests::run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, expected_rows, "{sql}");
    }
}

#[test]
fn verifier_rejects_unguarded_agg_input_hoisted_before_unrelated_filter() {
    // P2-1 mutation test: strip the guard from CAST(s AS INT) and hoist it before
    // `k > 0` (keeping `Filter` immediately after its terminal slot). `verify_pipeline`
    // must NOT treat unreferenced slots in scope as already unconditionally evaluated.
    let sql = "SELECT MAX(CAST(s AS INT)) FILTER (WHERE p) \
               FROM VALUES (false, 'bad', 1), (true, '1', 2), (false, 'bad', 0) AS t(p, s, k) \
               WHERE k > 0";
    let mut r = super::super::analyze(
        crate::from_sql::parse_query(sql).unwrap(),
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    place_for_plan(&mut r).unwrap();
    assert!(verify_placed_with(&r).is_ok());

    let filter_pos = r
        .plan
        .ops
        .iter()
        .position(|op| matches!(op, Op::Filter(_)))
        .expect("filter op");
    assert!(filter_pos >= 1, "expected terminal slot immediately before Filter");
    let cast_pos = r
        .plan
        .ops
        .iter()
        .position(|op| {
            matches!(op, Op::Let(Binding::Slot { expr, .. }) if matches!(expr.kind, Kind::Guard(..)))
        })
        .expect("guarded cast slot");
    assert!(cast_pos > filter_pos, "cast slot should be placed after Filter");

    let mut cast_op = r.plan.ops.remove(cast_pos);
    if let Op::Let(Binding::Slot { expr, .. }) = &mut cast_op {
        let unwrapped = match std::mem::replace(expr, Expr::null(T::Null)).kind {
            Kind::Guard(_, _, body) => *body,
            other => panic!("expected Guard, got {other:?}"),
        };
        *expr = unwrapped;
    }
    // Insert unguarded CAST slot before the filter's terminal slot so Filter still
    // immediately follows its own terminal slot.
    r.plan.ops.insert(filter_pos - 1, cast_op);
    let err = verify_placed_with(&r).unwrap_err();
    assert_eq!(err.message(), "unguarded aggregate input", "{err}");
}

#[test]
fn decimal_mod_fold_respects_spark_39_digit_quotient_limit_and_cast_validates_bounds() {
    // P2-3: Java BigDecimal.remainder(MathContext(39)) strips trailing base-10 zeros
    // from the integer quotient before checking `precision <= 39`:
    // - 10^37 % 0.01BD: q = 10^39 -> stripped to 1 (< 10^39) -> 0.00
    // - 10^37 % 0.0011BD: q = 9090...9090 (40 digits, ends in 0) -> stripped to 39 digits -> 0.0010
    // - 10^37 % 0.003BD: q = 3333...3333 (40 threes, no trailing zero) -> Division impossible
    assert_eq!(
        crate::spark_kernels::decimal_mod_fold(10_i128.pow(37), 0, 1, 2, 38, 2),
        Some(0)
    );
    assert_eq!(
        crate::spark_kernels::decimal_mod_fold(10_i128.pow(37), 0, 11, 4, 38, 4),
        Some(10)
    );
    assert_eq!(
        crate::spark_kernels::decimal_mod_fold(10_i128.pow(37), 0, 3, 3, 38, 3),
        None
    );
    // 10^36 % 0.003 has a 39-digit integer quotient (< 10^39), which folds to 0.001.
    assert_eq!(
        crate::spark_kernels::decimal_mod_fold(10_i128.pow(36), 0, 3, 3, 38, 3),
        Some(1)
    );
    // End-to-end check: unproved decimal `%` guard does NOT silently fold to FALSE and drop
    // `1 DIV id > 0` — instead placement fails closed with [U-constant-fold].
    let sql = "SELECT id FROM range(2) \
               WHERE 1 DIV id > 0 AND (10000000000000000000000000000000000000 % 0.003 = 0.002)";
    let err = super::super::analyze(
        crate::from_sql::parse_query(sql).unwrap(),
        &Default::default(),
        &Default::default(),
    )
    .and_then(|mut r| place_for_plan(&mut r))
    .unwrap_err();
    assert!(err.message().contains("[U-constant-fold]"), "{err}");

    // End-to-end parity across ANSI, legacy, and TRY modes for trailing-zero-stripped
    // quotients (`0.00` and `0.0010`) and guarded conditional wide `try_mod`.
    for (sql, conf, expected_unscaled) in [
        ("SELECT CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)) % 0.01BD", vec![], 0_i128),
        ("SELECT CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)) % 0.01BD", vec![("spark.sql.ansi.enabled", "false")], 0_i128),
        ("SELECT try_mod(CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.01BD)", vec![], 0_i128),
        ("SELECT a % b FROM VALUES (CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.01BD) t(a, b)", vec![], 0_i128),
        ("SELECT try_mod(a, b) FROM VALUES (CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.01BD) t(a, b)", vec![], 0_i128),
        ("SELECT CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)) % 0.0011BD", vec![], 10_i128),
        ("SELECT CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)) % 0.0011BD", vec![("spark.sql.ansi.enabled", "false")], 10_i128),
        ("SELECT try_mod(CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.0011BD)", vec![], 10_i128),
        ("SELECT a % b FROM VALUES (CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.0011BD) t(a, b)", vec![], 10_i128),
        ("SELECT try_mod(a, b) FROM VALUES (CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.0011BD) t(a, b)", vec![], 10_i128),
    ] {
        let batches = crate::read::tests::run(sql, &conf).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let arr = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::Decimal128Array>()
            .expect("decimal128");
        assert_eq!(arr.value(0), expected_unscaled, "{sql}");
    }
    // Wide `try_mod` (`p1 - s1 + s2 >= 39`) is marked fallible so conditional guards are preserved.
    let guarded_try_mod = crate::read::tests::run(
        "SELECT CASE WHEN id < 0 THEN m ELSE CAST(0 AS DECIMAL(38,3)) END \
         FROM (SELECT id, try_mod(CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.003BD) AS m FROM range(2)) q",
        &[],
    )
    .unwrap();
    assert_eq!(guarded_try_mod[0].num_rows(), 2);

    // Runtime decimal `%` and `try_mod` also match live Spark 4.3.0's `MathContext(39)`
    // `ArithmeticException: Division impossible` in ANSI, legacy, and TRY modes.
    for (sql, conf) in [
        (
            "SELECT CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)) % 0.003BD",
            vec![],
        ),
        (
            "SELECT CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)) % 0.003BD",
            vec![("spark.sql.ansi.enabled", "false")],
        ),
        (
            "SELECT try_mod(CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.003BD)",
            vec![],
        ),
        (
            "SELECT a % b FROM VALUES (CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.003BD) t(a, b)",
            vec![],
        ),
        (
            "SELECT try_mod(a, b) FROM VALUES (CAST(10000000000000000000000000000000000000 AS DECIMAL(38,0)), 0.003BD) t(a, b)",
            vec![],
        ),
    ] {
        let err = crate::read::tests::run(sql, &conf).unwrap_err();
        assert_eq!(err.message(), "Division impossible", "{sql}: {err}");
    }

    // Minor 1: strict precision/scale validation in decimal_cast (s > p must return None).
    assert_eq!(crate::spark_kernels::decimal_cast(0, 0, 1, 2), None);
    assert_eq!(crate::spark_kernels::decimal_cast(0, 0, 0, 0), None);
    assert_eq!(crate::spark_kernels::decimal_cast(0, 0, 39, 0), None);
    assert_eq!(crate::spark_kernels::decimal_cast(0, 39, 10, 0), None);
}

#[test]
fn deep_join_trees_drop_and_fail_closed_on_a_small_stack() {
    std::thread::Builder::new()
        .stack_size(256 << 10)
        .spawn(|| {
            let stage =
                |input| Stage { input, output: vec![], ops: vec![], aggregates: vec![], order: vec![] };
            let leaf = || stage(Input::Leaf(Leaf::One));
            let tree = (0..4096).fold(leaf(), |left, _| {
                stage(Input::Join {
                    kind: JoinKind::Cross,
                    left: Box::new(left),
                    right: Box::new(leaf()),
                    on: vec![],
                    filter: None,
                    columns: vec![],
                    split: 0,
                    rows: None,
                })
            });
            assert!(contains_join(&tree));
            let err = verify_stage_with(&tree, &[], 1, &mut HashSet::new(), true, &HashMap::new()).err().unwrap();
            assert!(err.message().contains("[U-expansion]"));
            drop(tree);
            use crate::ir::{JoinKind as K, Node, Plan};
            let raw = (0..4096).fold(
                Plan::new(Node::Range { start: 0, end: 1, step: 1, partitions: None }),
                |l, _| {
                    Plan::new(Node::Join {
                        left: Box::new(l),
                        right: Plan::boxed(Node::Range { start: 0, end: 1, step: 1, partitions: None }),
                        kind: K::Cross,
                        on: None,
                        using: vec![],
                        natural: false,
                    })
                },
            );
            let err = crate::analyze::analyze(raw, &Snapshot::default(), &Default::default()).err().unwrap();
            assert!(err.message().contains("[U-expansion]"));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn join_verifier_rejects_reused_join_ids() {
    let sql = "SELECT * FROM (SELECT id FROM range(10) LIMIT 2) a CROSS JOIN range(2) b";
    let mut r = bind(sql);
    place_for_plan(&mut r).unwrap();
    verify_placed_with(&r).unwrap();

    // A join column cannot reuse an id defined by a child stage.
    let mut r = bind(sql);
    place_for_plan(&mut r).unwrap();
    let (_, right, _, columns, _) = join_parts(&mut r);
    columns[1].id = right.output[0].id;
    assert_eq!(verify_placed_with(&r).unwrap_err().message(), "join column reuses a child definition");
}

#[test]
fn deep_try_add_alias_dag_and_arithmetic_chains_admit_linearly() {
    use crate::ir::{Expr as E, Node, Plan};
    let build_dag = |base: Plan, levels: usize| {
        let mut p = base;
        for _ in 0..levels {
            let x = E::Column { name: vec!["x".into()], plan_id: None };
            let call = E::Function {
                name: "try_add".into(),
                args: vec![x.clone(), x],
                distinct: false,
                filter: None,
            };
            p = Plan::new(Node::Project {
                input: Some(Box::new(p)),
                exprs: vec![E::Alias { expr: Box::new(call), name: "x".into() }],
            });
        }
        p
    };
    // 30-level doubling DAG (2^30 expanded paths if traversed naively) stays
    // O(depth) and succeeds without any range-based arithmetic chain rejection.
    let base_overflow = Plan::new(Node::Project {
        input: Some(Plan::boxed(Node::Range { start: -1, end: 0, step: 1, partitions: None })),
        exprs: vec![E::Alias {
            expr: Box::new(E::Function {
                name: "try_add".into(),
                args: vec![
                    E::Column { name: vec!["id".into()], plan_id: None },
                    E::Literal(L::Long(4_611_686_018_427_387_904)),
                ],
                distinct: false,
                filter: None,
            }),
            name: "x".into(),
        }],
    });
    let mut r = crate::analyze::analyze(
        build_dag(base_overflow, 30),
        &Snapshot::default(),
        &Default::default(),
    )
    .unwrap();
    place_for_plan(&mut r).unwrap();
    verify_placed_with(&r).unwrap();

    // Unbounded integral and floating-point chains are admitted directly with
    // exact left-to-right semantics (no range-based U-reassociate / U-float-reassoc).
    for sql in [
        "SELECT (id + 9223372036854775807) + (-1) FROM range(3)",
        "SELECT (id + 1e0) + 2e0 FROM range(3)",
        "SELECT x + (-1) FROM (SELECT id + 9223372036854775807 x FROM range(1, 2))",
        "SELECT x + 2e0 FROM (SELECT id + 1e0 x FROM range(3))",
        "SELECT x + 1e0 FROM (SELECT r + 2e0 x FROM (SELECT rand() r FROM range(2)))",
        "SELECT try_add(x, 1) FROM (\
            SELECT try_multiply(id, 2) AS x FROM range(-1, 0) \
            UNION ALL \
            SELECT try_add(id, 9223372036854775807) AS x FROM range(-1, 0)\
        )",
        // Rule S Condition 3: overflowing constant subtrees never crash on empty input.
        "SELECT (9223372036854775807L + 1L) + id FROM range(0)",
    ] {
        let mut r = bind(sql);
        place_for_plan(&mut r).unwrap();
        verify_placed_with(&r).unwrap();
    }

    // Integral x + 0 -> x identity preserves analyzed TRY output nullability.
    let mut r = bind("SELECT try_add(id, 0L) AS v FROM range(2)");
    assert!(r.plan.output[0].nullable, "analyzed TRY output must stay nullable");
    place_for_plan(&mut r).unwrap();
    verify_placed_with(&r).unwrap();
    assert!(r.plan.output[0].nullable, "placement must preserve analyzed TRY nullability");
    assert!(
        r.plan.ops.iter().all(|op| !matches!(op, Op::Let(Binding::Slot { expr, .. }) if expr.call(F::Add).is_some())),
        "expected try_add(id, 0L) to simplify to id"
    );

    // Floating-point -0.0 + 0.0 must NOT be folded by integral + 0 identity.
    let mut r = bind("SELECT CAST(id AS DOUBLE) + 0e0 AS v FROM range(2)");
    place_for_plan(&mut r).unwrap();
    verify_placed_with(&r).unwrap();
    assert!(
        r.plan.ops.iter().any(|op| matches!(op, Op::Let(Binding::Slot { expr, .. }) if expr.call(F::Add).is_some())),
        "float + 0e0 must remain unsimplified to preserve -0.0 + 0.0 = +0.0"
    );

    // Pin same()/same_pred() against unsound associative canonicalization:
    // ((a + c) + b) = (a + (c + b)) must keep the live comparison operator
    // instead of folding to TRUE for floats or TRY ints.
    for (sql, cmp_op) in [
        (
            "SELECT ((a + c) + b) = (a + (c + b)) FROM (SELECT CAST(id AS DOUBLE) a, 1e0 b, -1e16 c FROM range(1))",
            F::Eq,
        ),
        (
            "SELECT try_add(try_add(x, y), z) <=> try_add(x, try_add(y, z)) \
             FROM (SELECT CAST(id AS INT) x, CAST(id + 1 AS INT) y, CAST(id - 1 AS INT) z FROM range(1))",
            F::NullSafe,
        ),
        (
            "SELECT (n + (id + 9223372036854775807)) <=> ((id + 9223372036854775807) + n) \
             FROM (SELECT id, try_add(id, 9223372036854775807) AS n FROM range(1, 2))",
            F::NullSafe,
        ),
    ] {
        let mut r = bind(sql);
        place_for_plan(&mut r).unwrap();
        verify_placed_with(&r).unwrap();
        let kept_cmp = r.plan.ops.iter().any(|op| {
            matches!(op, Op::Let(Binding::Slot { expr, .. }) if expr.call(cmp_op).is_some())
        });
        assert!(kept_cmp, "unsound associative comparison fold on: {sql}");
    }
    // Shared pending fallible operand under nullable+fallible commutation must
    // not be folded to TRUE either; placement fails closed on guard dominance.
    let mut r = bind(
        "SELECT (n + bad) <=> (bad + n) \
         FROM (SELECT try_add(id, 9223372036854775807) AS n, id + 9223372036854775807 AS bad FROM range(1, 2))",
    );
    let err = place_for_plan(&mut r).unwrap_err();
    assert!(err.message().contains("[U-shared-guard]"), "{err}");

    // Even when simplify() is called with empty `cols` (unknown Ref facts),
    // safe_commute() must fail closed and refuse to absorb `n + bad` with `bad + n`.
    let r = bind(
        "SELECT ((n + bad) IS NULL AND id = 1L) OR ((bad + n) IS NULL) \
         FROM (SELECT id, try_add(id, 9223372036854775807) AS n, id + 9223372036854775807 AS bad FROM range(1, 2))",
    );
    let or_expr = r
        .plan
        .ops
        .iter()
        .rev()
        .find_map(|op| match op {
            Op::Let(Binding::Project(items)) => items.first().map(|(_, e)| e.clone()),
            _ => None,
        })
        .unwrap();
    let simplified = simplify(or_expr, false, &HashMap::new(), &mut Columns::new(), &mut Budget::default()).unwrap();
    assert!(simplified.call(F::Or).is_some(), "empty cols must not absorb commuted Ref operands: {simplified:?}");
}
