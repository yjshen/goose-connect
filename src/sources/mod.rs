//! Source selection is static. Discovery sees only unresolved reader data.
//! Binding consumes evidence at the leaf and never calls the backend.
mod legacy;
mod remote;
pub use remote::{RemoteRequest, RemoteTarget};
#[cfg(test)]
mod tests;

use crate::{
    backend::{Discovery, Evidence, ExecutionGuard},
    ir::{DataType as T, Node, Plan, RawScan},
    logical::{Attr, Budget, Id, Leaf, Result},
    unsupported,
};
use std::{collections::HashMap, fmt::Debug, sync::Arc};
use tonic::Status;

pub struct SourceRegistry(&'static [&'static dyn Provider]);

pub static SOURCES: SourceRegistry = SourceRegistry(&[
    &crate::files::Parquet,
    &remote::IcebergProvider,
    &legacy::Legacy("csv"),
    &legacy::Legacy("json"),
    &legacy::Legacy("text"),
    #[cfg(test)]
    &tests::Mock,
]);

impl SourceRegistry {
    pub fn lookup(&self, name: &str) -> Option<&'static dyn Provider> {
        self.0.iter().copied().find(|p| {
            p.name().eq_ignore_ascii_case(name)
                || p.aliases().iter().any(|alias| alias.eq_ignore_ascii_case(name))
        })
    }

    pub fn owns_conf(&self, key: &str) -> bool {
        self.0.iter().any(|p| p.owns_conf(key))
    }
}

pub trait Provider: Sync {
    fn name(&self) -> &'static str;
    fn aliases(&self) -> &'static [&'static str] {
        &[]
    }
    fn owns_conf(&self, _key: &str) -> bool {
        false
    }
    fn schema_error(&self, _detail: &str) -> Option<Status> {
        None
    }
    fn requires_path(&self) -> bool {
        true
    }
    fn validate_options(
        &self,
        _options: &HashMap<String, String>,
        _schema: Option<&[crate::ir::Field]>,
    ) -> Result<()> {
        Ok(())
    }
    // Pure and repeatable: the pre-pass requests evidence once per key,
    // then each resolved occurrence consumes a fresh typed binder.
    fn prepare(&self, raw: Arc<RawScan>, conf: &HashMap<String, String>) -> Result<Box<dyn PreparedScan>>;
}

pub trait PreparedScan: Debug {
    fn discovery(&self) -> Discovery {
        Discovery::None
    }
    fn bind(self: Box<Self>, evidence: Evidence, budget: &mut Budget) -> Result<BoundScan>;
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ScanKey {
    Files(Arc<RawScan>),
    Table(Vec<String>),
}

pub struct ScanRequest {
    pub discovery: Result<Discovery>,
    // Identical leaves share preparation, but still count separately in discovery metrics.
    pub leaf_count: usize,
}

pub type Requests = HashMap<ScanKey, ScanRequest>;
pub type EvidenceMap = HashMap<ScanKey, Result<Evidence>>;

impl ScanKey {
    fn prepare(&self, conf: &HashMap<String, String>) -> Result<Box<dyn PreparedScan>> {
        match self {
            Self::Files(raw) => SOURCES
                .lookup(raw.format)
                .ok_or_else(|| unsupported("format", raw.format))?
                .prepare(raw.clone(), conf),
            Self::Table(parts) => {
                remote::check_conf(conf)?;
                Ok(Box::new(RemoteRequest::Named { parts: parts.clone(), snapshot_id: None }))
            }
        }
    }

    pub fn bind(
        &self,
        conf: &HashMap<String, String>,
        evidence: &EvidenceMap,
        budget: &mut Budget,
    ) -> Result<BoundScan> {
        let evidence =
            evidence.get(self).ok_or_else(|| Status::internal("missing scan evidence"))?.clone()?;
        // Each occurrence needs a fresh, consuming binder and fresh column IDs.
        // Only the I/O and its evidence are shared between occurrences.
        self.prepare(conf)?.bind(evidence, budget)
    }
}

/// Over-collect even under currently unsupported operators. No preparation
/// or discovery failure can take precedence over the enclosing operator.
/// All child plans live in `Node`. Expression subqueries are rejected at decode.
pub fn collect(plan: &Plan, conf: &HashMap<String, String>) -> Requests {
    let mut requests = Requests::new();
    let mut pending = vec![plan];
    while let Some(plan) = pending.pop() {
        let key = match &plan.node {
            Node::Files(raw) => ScanKey::Files(raw.clone()),
            Node::Table { name } => ScanKey::Table(name.clone()),
            Node::Join { left, right, .. } | Node::SetOp { left, right, .. } => {
                pending.extend([left.as_ref(), right.as_ref()]);
                continue;
            }
            Node::WithCtes { input, ctes } => {
                pending.push(input);
                pending.extend(ctes.iter().map(|(_, child)| child));
                continue;
            }
            Node::Project { input: Some(input), .. }
            | Node::Filter { input, .. }
            | Node::Limit { input, .. }
            | Node::Sort { input, .. }
            | Node::Alias { input, .. }
            | Node::WithColumns { input, .. }
            | Node::ToDf { input, .. }
            | Node::Drop { input, .. }
            | Node::Rename { input, .. }
            | Node::LateralView { input, .. }
            | Node::RepartitionByColumn { input, .. }
            | Node::Distinct { input, .. }
            | Node::Aggregate { input, .. } => {
                pending.push(input);
                continue;
            }
            Node::Project { input: None, .. }
            | Node::LocalRelation { .. }
            | Node::Range { .. }
            | Node::Values(_)
            | Node::TableFunction { .. }
            | Node::Empty { .. } => continue,
        };
        let request = requests.entry(key).or_insert_with_key(|key| ScanRequest {
            discovery: key.prepare(conf).map(|scan| scan.discovery()),
            leaf_count: 0,
        });
        request.leaf_count += 1;
    }
    requests
}

#[derive(Clone, Debug, PartialEq)]
pub enum ScanInput {
    NativeCall {
        function: NativeFunction,
        path: String,
        known_empty: bool,
    },
    Remote(RemoteTarget),
    #[cfg(test)]
    NamedRelation(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum NativeFunction {
    ReadParquet,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScanColumn {
    pub id: Id,
    pub ty: T,
    // One physical name per input, or None for a typed NULL.
    pub names: Arc<[Option<String>]>,
    // Optional 0-based physical column index per input for direct TableScan projection.
    pub indices: Arc<[Option<usize>]>,
}

impl ScanColumn {
    pub fn can_anchor(&self) -> bool {
        matches!(
            self.ty,
            T::Boolean
                | T::Byte
                | T::Short
                | T::Int
                | T::Long
                | T::Float
                | T::Double
                | T::Date
                | T::Timestamp
                | T::Decimal(..)
                | T::String
        ) && self.names.iter().all(Option::is_some)
    }
}

/// Optional evidence for numeric aggregate admission, independent of order.
/// Parquet assumes the writer reported truthful row counts and exact signed
/// extrema for every contributing row group. We check footer consistency and
/// file identity, but do not read data pages to validate the writer's claims.
#[derive(Clone, Debug, PartialEq)]
pub struct ScanBounds {
    pub rows: u64,
    pub ranges: HashMap<Id, (i64, i64)>,
}

/// A scan is an unordered union of projected inputs with no implicit ordinal.
/// Column IDs and physical anchor candidates survive projection pruning.
#[derive(Clone, Debug, PartialEq)]
pub struct Scan {
    pub inputs: Arc<[ScanInput]>,
    pub guards: Arc<[ExecutionGuard]>,
    pub columns: Vec<ScanColumn>,
    pub row_anchor: Option<Id>,
    pub bounds: Option<ScanBounds>,
}

pub struct BoundScan {
    pub scan: Scan,
    pub attrs: Vec<Attr>,
}

impl BoundScan {
    pub fn into_leaf(self) -> (Leaf, Vec<Attr>) {
        let leaf = if self.scan.inputs.is_empty() {
            Leaf::Empty(self.scan.columns.into_iter().map(|c| (c.id, c.ty)).collect())
        } else {
            Leaf::Scan(self.scan)
        };
        (leaf, self.attrs)
    }
}
