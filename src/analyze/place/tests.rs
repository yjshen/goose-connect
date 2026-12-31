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
        let schema = crate::emit::schema(&r).unwrap();
        normalize(&mut r).unwrap();
        let once = r.plan.clone();
        normalize(&mut r).unwrap();
        assert_eq!(r.plan, once, "{sql}");
        assert_eq!(crate::emit::schema(&r).unwrap(), schema);
        schedule(&mut r).unwrap();
        verify_placed(&r).unwrap();
    }
}

#[test]
fn admission_rejects_only_surviving_unproved_demand() {
    for (sql, id) in [
        ("SELECT id FROM range(5) WHERE id>=0 ORDER BY 10 DIV id", "sort-key-lazy"),
        (
            "SELECT id FROM range(3) WHERE (10 DIV id > 5 AND id <> 0) OR (10 DIV id < 3 AND id <> 0)",
            "boolean-factor",
        ),
        ("SELECT id FROM range(3) WHERE 1 DIV id>0 AND ((1.0/2.0)=1.0)", "constant-fold"),
        (
            "SELECT CAST(f AS DOUBLE) FROM (SELECT CAST(id AS FLOAT) f FROM range(16777217,16777218))",
            "cast-chain",
        ),
        ("SELECT x+(-1) FROM (SELECT id+9223372036854775807 x FROM range(1,2))", "reassociate"),
        ("SELECT x+2e0 FROM (SELECT id+1e0 x FROM range(3))", "float-reassoc"),
        (
            "SELECT id FROM (SELECT id,CAST('bad' AS INT) x FROM range(1)) WHERE IF(id=0,NULL,1)=x",
            "notnull-guard",
        ),
        ("SELECT id FROM range(5) ORDER BY id%2,10 DIV id", "sort-key-lazy"),
        ("SELECT 10 DIV id FROM range(4) ORDER BY id%2 LIMIT 1", "peer-limit"),
        ("SELECT id FROM range(100) WHERE 100 DIV (id-50)<>0 LIMIT 1", "limit-prefix"),
        (
            "SELECT id FROM (SELECT id FROM range(3) ORDER BY id DESC) WHERE 10 DIV id>0 LIMIT 1",
            "limit-prefix",
        ),
        ("SELECT * FROM VALUES (0),(1/0) t(i)", "local"),
        ("SELECT CAST(CAST(9007199254740993L AS DOUBLE) AS BIGINT)", "cast-chain"),
        ("SELECT IF(rand()<0.5,10 DIV id,0) FROM range(2)", "random-guard"),
        ("SELECT IF(r>0.5e0,1 DIV id,0) FROM (SELECT id,rand() r FROM range(2))", "random-guard"),
        ("SELECT CAST(r AS INT) FROM (SELECT rand() r FROM range(1))", "random-guard"),
        (
            "SELECT CAST(f AS DOUBLE) FROM (SELECT CAST(x AS FLOAT) AS f FROM \
             (SELECT IF(rand()<0.5e0,16777217L,16777219L) AS x FROM range(1)) a) b",
            "cast-chain",
        ),
        ("SELECT x+1e0 FROM (SELECT r+2e0 x FROM (SELECT rand() r FROM range(2)))", "float-reassoc"),
        (
            "SELECT x+1 FROM (SELECT y+1 x FROM (SELECT IF(rand()<0.5e0,1L,2L) y FROM range(2)))",
            "reassociate",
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
        ("SELECT id FROM (SELECT id,1 DIV id x FROM range(3)) WHERE id>0 AND x>0", "notnull-guard"),
        ("SELECT (id+9223372036854775807)+(-1) FROM range(3)", "reassociate"),
        ("SELECT (id+1e0)+2e0 FROM range(3)", "float-reassoc"),
        ("SELECT CAST(CAST(id AS DOUBLE) AS BIGINT) FROM range(2)", "cast-chain"),
    ] {
        let result = super::super::analyze(
            crate::from_sql::parse_query(sql).unwrap(),
            &Default::default(),
            &Default::default(),
        )
        .and_then(|mut r| place(&mut r));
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
        let q = crate::emit::emit(bind(sql), "n".into()).unwrap();
        assert_eq!(q.sql.matches("FROM range(").count(), 1);
        assert!(!q.sql.contains("MATERIALIZED") && !q.sql.contains(" OVER ") && !q.sql.contains(';'));
    }
}

#[test]
fn verifier_checks_scope_sources_and_duplicated_effects() {
    let mut r = bind("SELECT 10 DIV id FROM range(2)");
    place(&mut r).unwrap();
    let Some(Op::Let(_, x)) = r.plan.ops.last().cloned() else { panic!() };
    r.plan.ops.push(Op::Let(999, x));
    assert!(verify_placed(&r).is_err());
    r.plan.ops.pop();
    r.plan.ops.push(Op::One);
    assert!(verify_placed(&r).is_err());
    r.plan.ops.pop();
    r.output[0].id = 0;
    assert!(verify_placed(&r).is_err());
    r.output[0].id = 999;
    assert!(verify_placed(&r).is_err());
}

#[test]
fn annihilators_prune_live_failures_without_changing_null_semantics() {
    let mut r = bind(
        "SELECT IF(1 DIV id>0,4,4), (id+9223372036854775807)*0, \
                       (id+1)=(id+1), NULL AND TRUE, 1 BETWEEN 0 AND 2 FROM range(2)",
    );
    normalize(&mut r).unwrap();
    let Some(Op::Project(items)) = r.plan.ops.last() else { panic!() };
    let values = items
        .iter()
        .map(|(_, x)| match &x.kind {
            Kind::Lit(v) => v.clone(),
            _ => panic!("unfolded expression {x:?}"),
        })
        .collect::<Vec<_>>();
    assert_eq!(values, vec![L::Int(4), L::Long(0), L::Boolean(true), L::Null(T::Boolean), L::Boolean(true)]);
    let mut empty = bind("SELECT 1 DIV id FROM range(2) WHERE NULL AND TRUE");
    normalize(&mut empty).unwrap();
    assert!(matches!(empty.plan.ops.as_slice(), [Op::Empty(_)]));
    let mut live = bind("SELECT (1 DIV id)*0 FROM range(2)");
    normalize(&mut live).unwrap();
    assert!(live.plan.ops.iter().flat_map(Op::exprs).any(Expr::fallible));
}

#[test]
fn nullable_index_keeps_the_nonnullable_ansi_rejection() {
    let column = Expr { kind: Kind::Ref(1), ty: T::Array(Box::new(T::Long), false), nullable: false };
    let e = F::ElementAt
        .bind(vec![column, Expr::null(T::Int)], &Rules::new(&HashMap::new(), 0).unwrap().ctx)
        .unwrap();
    assert!(!e.nullable);
    let e = simplify(e, false, &HashMap::new(), &mut Budget::default()).unwrap();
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
    place(&mut r).unwrap();
    let leaked = r
        .plan
        .ops
        .iter()
        .find_map(|op| match op {
            Op::Let(id, x) if matches!(x.kind, Kind::Guard(..)) => Some(reference(*id, x)),
            _ => None,
        })
        .unwrap();
    r.plan.ops.push(Op::Let(999, leaked));
    assert!(verify_placed(&r).unwrap_err().message().contains("dominate"));
    r.plan.ops.pop();
    let Some(Op::Let(_, x)) = r.plan.ops.last_mut() else { panic!() };
    x.nullable = !x.nullable;
    assert!(verify_placed(&r).is_err());
}

#[test]
fn decimal_divisor_nonzero_is_insufficient_for_totality() {
    let r = bind("SELECT 1.5/2.25");
    let Some(Op::Project(items)) = r.plan.ops.last() else { panic!() };
    assert!(infer(&items[0].1, &Columns::new()).risk);
    let r = bind("SELECT 1e0/2e0");
    let Some(Op::Project(items)) = r.plan.ops.last() else { panic!() };
    assert!(!infer(&items[0].1, &Columns::new()).risk);
}

#[test]
fn simple_case_rebinds_each_key_like_case_key_when() {
    let r = bind("SELECT CASE (rand()<0.5) WHEN true THEN 1 WHEN false THEN 2 ELSE 3 END FROM range(5)");
    let Some(Op::Project(items)) = r.plan.ops.last() else { panic!() };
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
        normalize(&mut r).unwrap();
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
    assert_eq!(normalize(&mut r).unwrap_err().message(), "unknown sort key");

    let mut r = bind("SELECT x FROM VALUES (1),(2) t(x) ORDER BY x LIMIT 1");
    place(&mut r).unwrap();
    // The private source ordinal has a definition but no column facts.
    let [Op::Values { ord, .. }, Op::Sort(keys), Op::Limit { order, .. }] = r.plan.ops.as_mut_slice() else {
        panic!()
    };
    keys[0].id = *ord;
    order[0].id = *ord;
    r.plan.order[0].id = *ord;
    let err = verify_placed(&r).unwrap_err();
    assert_eq!(err.code(), tonic::Code::Internal);
    assert_eq!(err.message(), "unknown sort key");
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
    let err = place(&mut r).unwrap_err();
    assert!(err.message().contains("[U-random-guard]"), "{err}");
}

fn scan() -> Op {
    use crate::sources::{Scan, ScanColumn, ScanInput};
    Op::Scan(Scan {
        inputs: vec![ScanInput::NamedRelation(vec!["fixture".into()])].into(),
        guards: Default::default(),
        columns: vec![ScanColumn { id: 1, ty: T::Long, names: vec![Some("id".into())].into() }],
        bounds: None,
        row_anchor: None,
    })
}

#[test]
fn file_source_bounds_and_ordinal_are_independent() {
    for (op, min, max, ordinal) in [
        (scan(), 0, u64::MAX, false),
        (Op::Empty(vec![(1, T::Long)]), 0, 0, false),
        (Op::Local { columns: vec![1], ord: 2, rows: 0, ranges: vec![None] }, 0, 0, true),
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
fn verifier_reconstructs_file_order_and_checks_anchor_presence() {
    let mut r = bind("SELECT id FROM range(10) ORDER BY id LIMIT 2");
    r.plan.ops[0] = scan();
    place(&mut r).unwrap();
    let Some(Op::Limit { order, .. }) = r.plan.ops.last_mut() else { panic!() };
    assert_eq!(order.len(), 1);
    order.push(SortKey { id: 0, desc: false, first: true });
    assert!(verify_placed(&r).is_err());
    let Some(Op::Limit { order, .. }) = r.plan.ops.last_mut() else { panic!() };
    order.clear();
    assert!(verify_placed(&r).is_err());

    let mut r = bind("SELECT id FROM range(10) LIMIT 2");
    place(&mut r).unwrap();
    let Some(Op::Limit { order, .. }) = r.plan.ops.last_mut() else { panic!() };
    order.clear();
    assert!(verify_placed(&r).is_err());
    r.plan.ops[0] = scan();
    verify_placed(&r).unwrap();
    let Op::Scan(s) = &mut r.plan.ops[0] else { panic!() };
    s.columns.push(s.columns[0].clone());
    assert!(verify_placed(&r).is_err());
    let Op::Scan(s) = &mut r.plan.ops[0] else { panic!() };
    s.columns[1].id = 0;
    assert!(verify_placed(&r).is_err());
    r.plan.ops[0] = scan();
    r.plan.ops.push(scan());
    assert!(verify_placed(&r).is_err());

    let mut r = bind("SELECT 1 DIV 0 FROM range(10)");
    r.plan.ops[0] = scan();
    place(&mut r).unwrap();
    let Op::Scan(s) = &mut r.plan.ops[0] else { panic!() };
    assert_eq!(s.row_anchor, Some(1));
    s.columns[0].names = vec![None].into();
    assert!(verify_placed(&r).is_err());
    r.plan.ops[0] = scan();
    assert!(verify_placed(&r).is_err());

    let mut r = bind("SELECT rand(7) FROM range(10)");
    place(&mut r).unwrap();
    r.plan.ops[0] = scan();
    assert!(verify_placed(&r).is_err());
}

#[test]
fn verifier_checks_filter_barrier_before_discharging_the_terminal() {
    let mut r = bind(
        "SELECT * FROM (SELECT * FROM VALUES (2,40),(NULL,NULL) t(k,v)
                      WHERE 10 DIV k > 0) WHERE v > 0",
    );
    place(&mut r).unwrap();
    let i = r.plan.ops.iter().rposition(|op| matches!(op, Op::Filter(_))).unwrap();
    let Op::Filter(original) = r.plan.ops[i].clone() else { panic!() };
    let Kind::Guard(prev, Test::True, body) = &original.kind else { panic!() };
    let last = body.id().unwrap();
    assert!(matches!(&r.plan.ops[i-1], Op::Let(id,x) if *id == last && matches!(x.kind, Kind::Guard(..))));
    for kind in [
        Kind::Guard(999, Test::True, body.clone()),
        Kind::Guard(last, Test::True, body.clone()),
        Kind::Guard(*prev, Test::NotTrue, body.clone()),
        Kind::Guard(*prev, Test::True, Box::new(reference(*prev, body))),
        Kind::Guard(*prev, Test::True, Box::new(original.clone())),
    ] {
        r.plan.ops[i] = Op::Filter(Expr { kind, ..original.clone() });
        assert!(verify_placed(&r).is_err());
    }
    r.plan.ops[i] = Op::Let(999, *body.clone());
    assert!(verify_placed(&r).unwrap_err().message().contains("dominate"));
    r.plan.ops[i] = Op::Filter(original);
    verify_placed(&r).unwrap();
}

#[test]
fn verifier_rejects_materialization_without_ordinal_and_missing_tie_breaker() {
    let mut r = bind("SELECT rand() FROM range(10)");
    place(&mut r).unwrap();
    assert!(r.plan.ops.contains(&Op::Boundary));
    r.plan.ops[0] = scan();
    assert!(verify_placed(&r).is_err());
    for sql in [
        "SELECT id FROM range(10) ORDER BY id % 2 LIMIT 2",
        "SELECT x FROM VALUES (1),(1),(2) t(x) ORDER BY x LIMIT 1",
    ] {
        let mut r = bind(sql);
        place(&mut r).unwrap();
        let Some(Op::Limit { order, .. }) = r.plan.ops.last_mut() else { panic!() };
        assert_eq!(order.pop().unwrap().id, 0);
        assert_eq!(verify_placed(&r).unwrap_err().message(), "invalid slice order");
    }
    for sql in [
        "SELECT id FROM range(10) ORDER BY id + 1 LIMIT 2",
        "SELECT x FROM VALUES (1),(2),(3) t(x) ORDER BY x LIMIT 1",
    ] {
        let mut r = bind(sql);
        place(&mut r).unwrap();
        assert!(matches!(r.plan.ops.last(), Some(Op::Limit {order,..}) if order.len() == 1));
    }
}

#[test]
fn aggregate_verifier_replays_scope_proofs_and_cardinality() {
    let mut r = bind("SELECT 1 DIV sum(id), avg(id) FROM range(3) GROUP BY id%2");
    place(&mut r).unwrap();
    let index = r.plan.ops.iter().position(|op| matches!(op, Op::Aggregate { .. })).unwrap();
    let original = r.plan.clone();
    let anchor = r.plan.aggregates[0].anchor.unwrap();
    assert!(!r.output.iter().any(|a| a.id == anchor.0));
    let Op::Let(_, nonatom) = r.plan.ops[index - 1].clone() else { panic!() };
    assert!(!nonatom.atom());
    for change in 0..9 {
        r.plan = original.clone();
        let Op::Aggregate { keys, calls } = &mut r.plan.ops[index] else { panic!() };
        match change {
            0 => keys.clear(),
            1 => calls[0].1.proof = None,
            2 => calls[1].1.proof.as_mut().unwrap().rows = 0,
            3 => calls[0].1.arg = Some(nonatom.clone()),
            4 => keys[0].0 = 1,
            5 => calls[1].1.nullable = false,
            6 => r.plan.aggregates[0].anchor = None,
            7 => calls[0].1.arg.as_mut().unwrap().ty = T::Byte,
            _ => r.plan.aggregates[0].anchor = Some(Anchor(calls[0].0)),
        }
        assert!(verify_placed(&r).is_err(), "mutation {change}");
    }
    r.plan = original.clone();
    let first = r.output[0].id;
    r.output[0].id = anchor.0;
    assert!(verify_placed(&r).is_err());
    r.output[0].id = first;
    let mut seed = bind("SELECT rand(7) FROM range(2)");
    place(&mut seed).unwrap();
    let seeded = seed.plan.ops.iter().flat_map(Op::exprs).find(|x| seeded(x)).unwrap().clone();
    for op in [
        Op::Let(999, Expr { kind: Kind::Ref(1), ty: T::Long, nullable: false }),
        Op::Let(1, Expr::lit(L::Int(2)).unwrap()),
        Op::Boundary,
        Op::Let(999, seeded),
        Op::Limit { count: Some(1), offset: 0, order: vec![SortKey { id: 0, desc: false, first: true }] },
    ] {
        r.plan = original.clone();
        r.plan.ops.push(op);
        assert!(verify_placed(&r).is_err());
    }
}

#[test]
fn aggregate_empty_prefix_and_unbounded_scan() {
    let mut r = bind("SELECT sum(x),count(*) FROM (SELECT 1 DIV id x, id FROM range(2) LIMIT 0)");
    place(&mut r).unwrap();
    assert!(matches!(&r.plan.ops[..], [Op::Empty(cols),Op::Aggregate{..}] if cols.len()==1));
    assert!(!r.plan.ops.iter().any(Op::fallible));
    for op in ["sum", "avg"] {
        let mut r = bind(&format!("SELECT {op}(id) FROM range(2)"));
        r.plan.ops[0] = scan();
        assert!(place(&mut r).unwrap_err().message().contains("[U-aggregate-call]"));
    }
}

#[test]
fn aggregate_proofs_replay_slice_and_filter_domains() {
    let mut r = bind("SELECT sum(x) FROM (SELECT id x FROM range(10) LIMIT 3)");
    place(&mut r).unwrap();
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
    assert_eq!(proof(&r).rows, 3);
    let filtered = || {
        let mut r = bind("SELECT sum(id) FROM range(20) WHERE id BETWEEN 0 AND 10");
        r.plan.ops[0] = scan();
        r
    };
    let mut unbounded = filtered();
    // Bounded values alone cannot prove the sum without a row cap.
    let err = place(&mut unbounded).unwrap_err();
    assert!(err.message().contains("[U-aggregate-call]"), "{err}");
    let mut r = filtered();
    let Op::Scan(input) = &mut r.plan.ops[0] else { panic!() };
    input.bounds = Some(crate::sources::ScanBounds { rows: 20, ranges: HashMap::new() });
    place(&mut r).unwrap();
    assert_eq!(proof(&r), AggProof { rows: 20, interval: (0, 10) });
    verify_placed(&r).unwrap();
}

#[test]
fn aggregate_verifier_rejects_forged_intermediate_types() {
    let mut r = bind("SELECT sum(id) FROM range(2)");
    let mut source = scan();
    let Op::Scan(input) = &mut source else { panic!() };
    input.bounds = Some(crate::sources::ScanBounds { rows: 2, ranges: HashMap::new() });
    input.columns[0].ty = T::Byte;
    r.plan.ops[0] = source;
    let Op::Aggregate { calls, .. } = &mut r.plan.ops[1] else { panic!() };
    let arg = calls[0].1.arg.as_mut().unwrap();
    arg.ty = T::Byte;
    place(&mut r).unwrap();
    let Op::Aggregate { calls, .. } = &mut r.plan.ops[1] else { panic!() };
    let arg = calls[0].1.arg.as_mut().unwrap();
    let alias = Op::Let(999, arg.clone());
    arg.kind = Kind::Ref(999);
    r.plan.ops.insert(1, alias);
    verify_placed(&r).unwrap();
    let Op::Scan(input) = &mut r.plan.ops[0] else { panic!() };
    input.columns[0].ty = T::Long;
    assert_eq!(verify_placed(&r).unwrap_err().message(), "reference type mismatch");
    let Op::Let(_, x) = &mut r.plan.ops[1] else { panic!() };
    x.kind = Kind::Lit(L::Long(1000));
    assert_eq!(verify_placed(&r).unwrap_err().message(), "literal type mismatch");
}

#[test]
fn aggregate_partial_result_precedes_top_k() {
    let mut r =
        bind("SELECT 1 DIV x FROM VALUES (1,1),(0,1),(2,2) t(x,y) GROUP BY x,y ORDER BY y,x DESC LIMIT 1");
    place(&mut r).unwrap();
    let pos = |test: fn(&Op) -> bool| r.plan.ops.iter().position(test).unwrap();
    let aggregate = pos(|op| matches!(op, Op::Aggregate { .. }));
    let divide = pos(|op| matches!(op, Op::Let(_, x) if x.call(F::Quotient).is_some()));
    let sort = pos(|op| matches!(op, Op::Sort(_)));
    let limit = pos(|op| matches!(op, Op::Limit { .. }));
    assert!(aggregate < divide && divide < sort && sort < limit);
}

#[test]
fn aggregate_verifier_rejects_partial_work_after_peer_selection() {
    for order in ["", "ORDER BY y"] {
        let sql = format!("SELECT 1 DIV x FROM VALUES (0,1),(1,1),(2,2) t(x,y) GROUP BY x,y {order}");
        let mut r = bind(&sql);
        place(&mut r).unwrap();
        let pos = r.plan.ops.iter().position(|op| matches!(op, Op::Let(_, x) if x.fallible())).unwrap();
        r.plan.ops.insert(pos, Op::Limit { count: Some(1), offset: 0, order: r.plan.order.clone() });
        assert_eq!(verify_placed(&r).unwrap_err().message(), "fallible expression after peer limit");
    }
}

#[test]
fn fallible_inline_table_cannot_be_cut_from_a_dead_prefix() {
    let mut r = bind("SELECT count(*) FROM VALUES (1) t(x) WHERE false");
    let Op::Values { rows, .. } = &mut r.plan.ops[0] else { panic!() };
    rows[0][0] = F::Quotient
        .bind(vec![Expr::lit(L::Int(1)).unwrap(), Expr::lit(L::Int(0)).unwrap()], &r.rules.ctx)
        .unwrap();
    let err = normalize(&mut r).unwrap_err();
    assert!(err.message().contains("[U-local]"));
}

#[test]
fn partial_division_has_no_scalar_range() {
    for op in ["DIV", "%"] {
        let r = bind(&format!("SELECT 10 {op} (id-3) FROM range(8)"));
        let mut cols = Columns::new();
        facts::source(&r.plan.ops[0], &mut cols);
        let Op::Project(items) = &r.plan.ops[1] else { panic!() };
        let f = infer(&items[0].1, &cols);
        assert!(f.risk && f.range.is_none(), "{op}: {f:?}");
    }
}
