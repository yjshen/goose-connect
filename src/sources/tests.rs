use super::*;
use crate::{
    analyze,
    backend::{Operation, discover_embedded},
    from_proto, from_sql, lower_plan, pb,
};
use std::collections::HashSet;
use std::sync::atomic::AtomicBool;

#[test]
fn canonical_names_and_aliases_are_unique() {
    let mut names = HashSet::new();
    for provider in SOURCES.0 {
        for name in std::iter::once(provider.name()).chain(provider.aliases().iter().copied()) {
            assert!(!name.is_empty());
            assert!(names.insert(name.to_ascii_lowercase()), "duplicate source name or alias: {name}");
            assert_eq!(SOURCES.lookup(name).unwrap().name(), provider.name());
        }
    }
}

pub(super) struct Mock;

impl Provider for Mock {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn aliases(&self) -> &'static [&'static str] {
        &["fixture"]
    }

    fn prepare(&self, raw: Arc<RawScan>, _: &HashMap<String, String>) -> Result<Box<dyn PreparedScan>> {
        Ok(Box::new(PreparedMock(raw.paths[0].clone())))
    }
}

#[derive(Debug)]
struct PreparedMock(String);

impl PreparedScan for PreparedMock {
    fn bind(self: Box<Self>, evidence: Evidence, budget: &mut Budget) -> Result<BoundScan> {
        assert!(matches!(evidence, Evidence::None));
        let id = budget.id()?;
        Ok(BoundScan {
            scan: Scan {
                inputs: vec![ScanInput::NamedRelation(vec![self.0])].into(),
                guards: Arc::default(),
                columns: vec![ScanColumn {
                    id,
                    ty: T::Int,
                    names: vec![Some("value".into())].into(),
                    indices: vec![Some(0)].into(),
                }],
                bounds: None,
                row_anchor: None,
                first_fields: vec![Some(("value".into(), T::Int))].into(),
            },
            attrs: vec![Attr { id, name: "x".into(), ty: T::Int, nullable: true, qualifier: None }],
        })
    }
}

fn reader(format: &str, path: &str) -> Plan {
    let source =
        pb::read::DataSource { paths: vec![path.into()], format: Some(format.into()), ..Default::default() };
    let rel = pb::Relation {
        rel_type: Some(pb::relation::RelType::Read(pb::Read {
            read_type: Some(pb::read::ReadType::DataSource(source)),
            ..Default::default()
        })),
        ..Default::default()
    };
    from_proto::plan_with_default(&rel, "parquet").unwrap()
}

#[tokio::test]
async fn alias_uses_the_generic_decode_discover_bind_and_render_path() {
    let plan = reader("FiXtUrE", "odd\"name");
    assert_eq!(plan, reader("mock", "odd\"name"));
    let op = Operation::new(HashMap::new()).unwrap();
    let evidence = discover_embedded(&op, collect(&plan, &op.conf.settings)).await;
    let read = analyze::analyze(plan, &op.conf, &evidence).unwrap();
    assert!(read.plan.order.is_empty());
    assert!(read.plan.output[0].nullable);
    let q = lower_plan::compile_embedded(read, &AtomicBool::new(false)).unwrap();
    assert_eq!(
        q.envelope.scans,
        vec![goose_plan::ScanBinding::CatalogTable {
            name: "odd\"name".into(),
            snapshot_id: None,
        }]
    );
    assert!(q.local_scans > 0 && q.guards.is_empty());
    assert_eq!(q.schema.field(0).name(), "x");
}

#[tokio::test]
async fn discovery_errors_are_deferred_and_only_identical_scans_share_evidence() {
    let missing = reader("parquet", "missing-phase-0-input.parquet");
    let other = reader("parquet", "another-missing-phase-0-input.parquet");
    let table = Plan::new(Node::Table { name: vec!["shadow".into()] });
    let outer = Plan::new(Node::WithCtes {
        input: Box::new(table.clone()),
        ctes: vec![
            ("shadow".into(), missing.clone()),
            ("copy".into(), missing.clone()),
            ("other".into(), other),
        ],
    });
    let op = Operation::new(HashMap::new()).unwrap();
    let requests = collect(&outer, &op.conf.settings);
    // Lexical CTE `shadow` is never sent to remote catalog discovery; only the two distinct
    // file scans (`missing` shared across `shadow`/`copy`, plus `other`) are collected.
    assert_eq!(requests.len(), 2);
    let mut evidence = discover_embedded(&op, requests).await;
    assert_eq!(evidence.len(), 2);
    assert!(evidence.values().all(Result::is_err));
    let key = ScanKey::Table(vec!["shadow".into()]);
    evidence.insert(key, Err(Status::permission_denied("shadowed name")));
    let resolve = |plan| analyze::analyze(plan, &op.conf, &evidence);
    assert!(resolve(from_sql::parse_query("SELECT 1").unwrap()).is_ok());
    let failure = |plan| resolve(plan).err().unwrap();
    assert!(failure(outer).message().contains("[PATH_NOT_FOUND]"));
    assert_eq!(failure(table).code(), tonic::Code::PermissionDenied);
    let status = failure(missing);
    assert!(status.message().contains("[PATH_NOT_FOUND]"));
    assert!(!status.details().is_empty());
}
