//! Serialize only resolved ids, typed literals and bound templates.
use crate::backend::ExecutionGuard;
use crate::errors::SparkErrorSite;
use crate::ir::{DataType as T, Literal as L};
use crate::logical::*;
use crate::scalar::{Test, Tpl};
use crate::types::{goose_type, literal, quote_str};
use crate::unsupported;
use arrow_schema::{Field, Schema, SchemaRef};
use goose_dataframe::internal::DataType as Phys;
use std::sync::Arc;
use tonic::Status;

// Import aliases and inline CTEs are transport specific. A backend refuses
// an executable emitted for the other one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Embedded,
    Remote,
}

// Query-wide cap on LocalRelation wire bytes, matching the per-upload cap.
pub(crate) const MAX_IMPORT_BYTES: usize = 64 << 20;

pub struct Executable {
    pub sql: String,
    pub transport: Transport,
    pub schema: SchemaRef,
    pub physical: Vec<Phys>,
    pub imports: Vec<Import>,
    pub nonce: String,
    sites: Vec<Site>,
    pub guards: Vec<ExecutionGuard>,
    pub local_scans: usize,
    pub remote_sites: Vec<RemoteSite>,
}

#[derive(Debug)]
pub struct RemoteSite {
    pub guard_index: usize,
    pub table_span: std::ops::Range<usize>,
}

#[derive(Debug, Default)]
pub(crate) struct Fragment {
    pub sql: String,
    pub remote_sites: Vec<RemoteSite>,
}

impl Fragment {
    fn append(&mut self, mut child: Self) {
        let base = self.sql.len();
        self.sql.push_str(&child.sql);
        for site in &mut child.remote_sites {
            site.table_span.start += base;
            site.table_span.end += base;
        }
        self.remote_sites.append(&mut child.remote_sites);
    }

    fn wrap(self, prefix: &str, suffix: &str) -> Result<Self> {
        let len = prefix.len() + self.sql.len() + suffix.len();
        if len > Budget::LIMIT {
            return Err(unsupported("expansion", "SQL byte budget"));
        }
        let mut result = Self { sql: String::with_capacity(len), remote_sites: vec![] };
        result.sql.push_str(prefix);
        result.append(self);
        result.sql.push_str(suffix);
        Ok(result)
    }
}

// The server supplies a fresh nonce for each execution. Keep its separators
// distinct and stay within the Coordinator's 64-byte input name limit.
pub(crate) fn local_alias(nonce: &str) -> String {
    format!("__gc_local_{}", identifier(nonce))
}

fn identifier(nonce: &str) -> String {
    nonce.chars().take(53).map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
}

pub fn schema(r: &Read) -> Result<SchemaRef> {
    let fields = r
        .plan
        .output
        .iter()
        .map(|a| Ok(Field::new(&a.name, crate::types::to_arrow(&a.ty, &r.rules.ctx.tz)?, a.nullable)))
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(Schema::new(fields)))
}

fn physical(t: &T) -> Result<Phys> {
    Ok(match t {
        T::Byte => Phys::Int8,
        T::Short => Phys::Int16,
        T::Int | T::Null => Phys::Int32,
        T::Long => Phys::Int64,
        T::Boolean => Phys::Boolean,
        T::Float => Phys::Float32,
        T::Double => Phys::Float64,
        T::Decimal(p, s) => Phys::Decimal(*p, *s),
        T::String => Phys::Utf8,
        T::Binary => Phys::Binary,
        T::Timestamp => Phys::TimestampMicros,
        T::Date => Phys::Date32,
        T::Array(..) => Phys::Variant,
        _ => return Err(unsupported("output-type", "unproved output type")),
    })
}

const MARKER_PAYLOAD_BYTES: usize = 200;

// Static values never travel through the engine's bounded diagnostic.
struct Site {
    desc: SparkErrorSite,
    values: Vec<Option<String>>,
}

impl Executable {
    pub(crate) fn decode(&self, msg: &str) -> Option<Status> {
        let payload = msg
            .strip_prefix("Cannot cast Utf8 '")?
            .strip_prefix(&self.nonce)?
            .strip_prefix('#')?
            .strip_suffix("!' to Int32")?;
        if payload.len() > MARKER_PAYLOAD_BYTES {
            return None;
        }
        let mut fields = payload.split(':');
        let id = fields.next()?;
        let index = id.parse::<usize>().ok()?;
        if id != index.to_string() {
            return None;
        }
        let site = self.sites.get(index)?;
        let mut values = vec![];
        for (name, v) in site.desc.param_names.iter().zip(&site.values) {
            if let Some(v) = v {
                values.push(v.clone());
                continue;
            }
            let field = fields.next()?;
            if field.is_empty() {
                values.push("NULL".into());
                continue;
            }
            let (flag, hex) = field.split_at_checked(1)?;
            if !matches!(flag, "v" | "t") {
                return None;
            }
            if hex.len() % 2 != 0 || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
                return None;
            }
            let bytes = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).ok())
                .collect::<Option<Vec<_>>>()?;
            let mut value = String::from_utf8(bytes).ok()?;
            let length = value.chars().count();
            if length > 40 || flag == "t" && !matches!(length, 20 | 40) {
                return None;
            }
            if flag == "t" {
                value.push_str("...");
            }
            if *name == "expression" {
                value = quote_str(&value);
            }
            values.push(value);
        }
        if fields.next().is_some() {
            return None;
        }
        Some(match site.desc.condition {
            c if c.starts_with("U-") => unsupported(&c[2..], "runtime rejection"),
            _ => site.desc.error(values).into_status(),
        })
    }
}

// The nonce keeps private tables from colliding with default-schema objects.
pub fn embedded_alias(nonce: &str, import: ImportId) -> String {
    format!("_import_{}_{}", identifier(nonce), import.0)
}

pub fn emit(r: Read, nonce: String) -> Result<Executable> {
    emit_with(r, nonce, None)
}

type Inline<'a> = dyn Fn(&Import, &str) -> Result<Option<String>> + 'a;

pub fn emit_with(mut r: Read, nonce: String, inline: Option<&Inline<'_>>) -> Result<Executable> {
    crate::analyze::place::place(&mut r)?;
    let schema = schema(&r)?;
    let physical = r.plan.output.iter().map(|a| physical(&a.ty)).collect::<Result<Vec<_>>>()?;
    let mut resources = Resources {
        registry: r.imports.into_iter().map(Some).collect(),
        remote_alias: inline.map(|_| local_alias(&nonce)),
        ..Resources::default()
    };
    let mut fragment = emit_stage(&r.plan, 1, None, &nonce, &mut r.budget, &mut resources)?;
    // The Coordinator binds one alias to at most one upload.
    if resources.remote_alias.is_some() && resources.imports.len() > 1 {
        return Err(unsupported("source", "multiple or mixed Coordinator imports"));
    }
    // Choose transport only after liveness and before assembling the final
    // statement. A CTE that would exceed the SQL cap falls back to upload.
    // Fable #25: one bounded inline import may sit beside remote scans;
    // wrap() shifts every remote site past the CTE prefix.
    if let (Some(inline), Some(alias), [import]) =
        (inline, &resources.remote_alias, resources.imports.as_slice())
        && resources.local_scans == 0
        && let Some(cte) = inline(import, alias)?
        && cte.len() <= r.budget.remaining()
    {
        r.budget.charge(cte.len())?;
        fragment = fragment.wrap(&cte, "")?;
        resources.imports.clear();
    }
    Ok(Executable {
        sql: fragment.sql,
        transport: if inline.is_some() { Transport::Remote } else { Transport::Embedded },
        schema,
        physical,
        imports: resources.imports,
        nonce,
        guards: resources.guards,
        sites: resources.sites,
        remote_sites: fragment.remote_sites,
        local_scans: resources.local_scans,
    })
}

#[derive(Default)]
struct Resources {
    registry: Vec<Option<Import>>,
    imports: Vec<Import>,
    remote_alias: Option<String>,
    guards: Vec<ExecutionGuard>,
    local_scans: usize,
    sites: Vec<Site>,
    import_bytes: usize,
}

fn add_import_bytes(total: usize, import: &Import) -> Result<usize> {
    let total = total.saturating_add(import.data.as_ref().map_or(0, Vec::len));
    if total > MAX_IMPORT_BYTES {
        return Err(unsupported("local", "LocalRelation inputs exceed 64 MiB"));
    }
    Ok(total)
}

// A child renames its first outputs to the parent's columns, once per
// column. Any further output is a private join key and keeps its own id;
// a key that is also visible is exported a second time under its own id.
#[derive(Clone, Copy)]
struct Branch<'a> {
    columns: &'a [Attr],
    tag: u8,
    order: Option<SetOrder>,
    keys: &'a [Id],
}

// Only this thin traversal recurses. The writer and its evaluation domain
// belong to one pipeline; marker indices and scan guards are query-wide.
fn emit_stage(
    plan: &Stage,
    depth: usize,
    branch: Option<Branch<'_>>,
    nonce: &str,
    budget: &mut Budget,
    resources: &mut Resources,
) -> Result<Fragment> {
    check_stage_depth(depth)?;
    let mut writer = Writer { nonce, budget, resources, anchor: None, ordinal: None };
    let q = match &plan.input {
        Input::Set { op: SetOp::UnionAll, left, right, columns, order, .. } => {
            let mut q = Fragment::default();
            for (tag, child) in [(0, left), (1, right)] {
                if tag != 0 {
                    q.sql.push_str(" UNION ALL ");
                }
                let branch = Branch { columns, tag, order: *order, keys: &[] };
                let child =
                    emit_stage(child, depth + 1, Some(branch), nonce, writer.budget, writer.resources)?;
                q.sql.push_str("SELECT * FROM (");
                q.append(child);
                q.sql.push_str(") b");
            }
            writer.anchor = order.map(|o| Anchor(o.branch)).or_else(|| columns.first().map(|c| Anchor(c.id)));
            q
        }
        Input::Join { kind, left, right, on, filter, columns, split, .. } => {
            let mut q = Fragment { sql: "SELECT * FROM (".into(), remote_sites: vec![] };
            let mut keys =
                [on.iter().map(|c| c.left).collect::<Vec<_>>(), on.iter().map(|c| c.right).collect()];
            let mut qual = std::collections::HashMap::new();
            if let Some(expr) = filter {
                let mut refs = std::collections::HashSet::new();
                expr.refs(&mut refs);
                for (side, (child, prefix)) in [(left, "_l"), (right, "_r")].into_iter().enumerate() {
                    for a in &child.output {
                        if refs.contains(&a.id) {
                            keys[side].push(a.id);
                            qual.insert(a.id, prefix);
                        }
                    }
                }
            }
            let sides = [(left, &columns[..*split]), (right, &columns[*split..])];
            for (tag, (child, columns)) in sides.into_iter().enumerate() {
                let branch = Branch { columns, tag: tag as u8, order: None, keys: &keys[tag] };
                let child =
                    emit_stage(child, depth + 1, Some(branch), nonce, writer.budget, writer.resources)?;
                q.append(child);
                q.sql.push_str(match (tag, kind) {
                    (0, JoinKind::Inner) => ") _l INNER JOIN (",
                    (0, JoinKind::Cross) => ") _l CROSS JOIN (",
                    (0, JoinKind::LeftOuter) => ") _l LEFT OUTER JOIN (",
                    (0, JoinKind::RightOuter) => ") _l RIGHT OUTER JOIN (",
                    (0, JoinKind::FullOuter) => ") _l FULL OUTER JOIN (",
                    (0, JoinKind::LeftSemi) => ") _l LEFT SEMI JOIN (",
                    (0, JoinKind::LeftAnti) => ") _l LEFT ANTI JOIN (",
                    _ => ") _r",
                });
            }
            let mut conds = vec![];
            for c in on {
                let op = if c.null_safe { "IS NOT DISTINCT FROM" } else { "=" };
                let [l, r] =
                    [("_l", c.left), ("_r", c.right)].map(|(q, id)| canonical(format!("{q}._{id}"), &c.ty));
                conds.push(format!("{} {op} {}", l?, r?));
            }
            if let Some(expr) = filter {
                conds.push(format!("({})", writer.expr_in(expr, Some(&qual))?));
            }
            if !conds.is_empty() {
                q.sql.push_str(" ON ");
                q.sql.push_str(&conds.join(" AND "));
            } else if matches!(
                kind,
                JoinKind::LeftOuter
                    | JoinKind::RightOuter
                    | JoinKind::FullOuter
                    | JoinKind::LeftSemi
                    | JoinKind::LeftAnti
            ) {
                q.sql.push_str(" ON TRUE");
            }
            writer.anchor = columns.first().map(|c| Anchor(c.id));
            q
        }
        Input::Leaf(leaf) => writer.emit_leaf(leaf)?,
    };
    writer.pipeline(plan, q, branch)
}

// Spark normalizes both zero signs and every NaN in grouping and join keys.
// Apply it to the compared value only, never to an output column.
fn canonical(arg: String, ty: &T) -> Result<String> {
    if !crate::types::is_fractional(ty) {
        return Ok(arg);
    }
    let ty = goose_type(ty)?;
    Ok(format!(
        "CASE WHEN {arg} = CAST(0 AS {ty}) THEN CAST(0 AS {ty}) WHEN is_nan({arg}) THEN CAST('NaN' AS {ty}) ELSE {arg} END"
    ))
}

fn order(keys: &[SortKey]) -> String {
    if keys.is_empty() {
        return String::new();
    }
    let text = keys
        .iter()
        .map(|k| {
            format!(
                "_{} {} NULLS {}",
                k.id,
                if k.desc { "DESC" } else { "ASC" },
                if k.first { "FIRST" } else { "LAST" }
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(" ORDER BY {text}")
}

struct Writer<'a> {
    nonce: &'a str,
    anchor: Option<Anchor>,
    ordinal: Option<Ordinal>,
    budget: &'a mut Budget,
    resources: &'a mut Resources,
}

impl Writer<'_> {
    fn emit_leaf(&mut self, leaf: &Leaf) -> Result<Fragment> {
        let sql = match leaf {
            Leaf::Range { id, start, end, step, .. } => {
                let p = if *start == 0 && *step == 1 {
                    "id".into()
                } else {
                    format!("CAST((CAST(id AS DECIMAL(38,0)) - ({start})) DIV ({step}) AS BIGINT)")
                };
                format!("SELECT id AS _{id}, {p} AS _0 FROM range({start},{end},{step}) r(id)")
            }
            Leaf::Scan(scan) => {
                let q = crate::scan_emit::render(scan, self.resources.guards.len())?;
                self.resources.guards.extend(scan.guards.iter().cloned());
                self.resources.local_scans += scan.inputs.len() - q.remote_sites.len();
                self.anchor = scan.row_anchor.map(Anchor);
                return Ok(q);
            }
            Leaf::Local { import, columns, ord, .. } => {
                let local = self
                    .resources
                    .registry
                    .get_mut(import.0)
                    .and_then(Option::take)
                    .ok_or_else(|| Status::internal("missing or reused import"))?;
                let bytes = self.resources.import_bytes;
                self.resources.import_bytes = add_import_bytes(bytes, &local)?;
                let id = ImportId(self.resources.imports.len());
                self.resources.imports.push(local);
                let name =
                    self.resources.remote_alias.clone().unwrap_or_else(|| embedded_alias(self.nonce, id));
                crate::scan_emit::local(columns, *ord, &name)
            }
            Leaf::One => "SELECT 0 AS _0".to_string(),
            Leaf::Values { columns, ord, rows } => {
                let start = self.resources.sites.len();
                let mut values = vec![];
                for (i, row) in rows.iter().enumerate() {
                    let mut cells = row.iter().map(|e| self.expr(e)).collect::<Result<Vec<_>>>()?;
                    cells.push(format!("CAST({i} AS BIGINT)"));
                    values.push(format!("({})", cells.join(",")));
                }
                // Row ordinals only exist outside the VALUES constructor.
                if self.resources.sites.len() != start {
                    return Err(unsupported("local", "error marker in a VALUES cell"));
                }
                let cols =
                    columns.iter().chain([ord]).map(|id| format!("_{id}")).collect::<Vec<_>>().join(",");
                format!("SELECT *, _{ord} AS _0 FROM (VALUES {}) v({cols})", values.join(","))
            }
            Leaf::Empty(cols) => {
                let cols = cols
                    .iter()
                    .map(|(id, t)| Ok(format!("CAST(NULL AS {}) AS _{id}", goose_type(t)?)))
                    .collect::<Result<Vec<_>>>()?;
                let columns = if cols.is_empty() { "1 AS _row".into() } else { cols.join(",") };
                format!("SELECT {columns} WHERE FALSE")
            }
        };
        if !matches!(leaf, Leaf::Empty(_)) {
            self.ordinal = Some(Ordinal);
            self.anchor = Some(Anchor(Ordinal.id()));
        }
        Ok(Fragment { sql, remote_sites: vec![] })
    }

    fn pipeline(&mut self, plan: &Stage, mut q: Fragment, branch: Option<Branch<'_>>) -> Result<Fragment> {
        let mut stages = plan.aggregates.iter();
        // Preserve SQL layer numbering: the input and each materialization
        // count as separate layers when naming a volatile projection.
        let mut index = 1;
        for op in &plan.ops {
            index += 1;
            q = match op {
                Op::Aggregate { keys, calls } => {
                    let mut columns = vec![];
                    let mut group = vec![];
                    for (id, x) in keys {
                        let key = self.group_key(x)?;
                        columns.push(format!("{key} AS _{id}"));
                        group.push(key);
                    }
                    for (id, c) in calls {
                        let name = match c.func {
                            AggFunc::Count | AggFunc::CountStar => "COUNT",
                            AggFunc::Min => "MIN",
                            AggFunc::Max => "MAX",
                            AggFunc::Sum => "SUM",
                            AggFunc::Avg => "AVG",
                        };
                        let mut arg = match &c.arg {
                            Some(x) if c.distinct => self.group_key(x)?,
                            Some(x) => self.expr(x)?,
                            None => "*".into(),
                        };
                        // Spark accumulates Float in Double. Widening Float and
                        // the proven integer AVG inputs also preserves DISTINCT.
                        if c.func == AggFunc::Avg
                            || c.func == AggFunc::Sum && c.arg.as_ref().is_some_and(|x| x.ty == T::Float)
                        {
                            arg = format!("CAST({arg} AS DOUBLE)");
                        }
                        let distinct = if c.distinct { "DISTINCT " } else { "" };
                        let mut value = format!("{name}({distinct}{arg})");
                        if let Some(p) = &c.filter {
                            value.push_str(&format!(" FILTER (WHERE {})", self.expr(p)?));
                        }
                        if c.func == AggFunc::Sum {
                            value = format!("CAST({value} AS {})", goose_type(&c.ty)?);
                        }
                        columns.push(format!("{value} AS _{id}"));
                    }
                    self.ordinal = None;
                    self.anchor =
                        stages.next().ok_or_else(|| Status::internal("missing aggregate stage"))?.anchor;
                    let by = if group.is_empty() {
                        String::new()
                    } else {
                        format!(" GROUP BY {}", group.join(", "))
                    };
                    q.wrap(&format!("SELECT {} FROM (", columns.join(", ")), &format!(") q{by}"))?
                }
                Op::Filter(cond) => q.wrap("SELECT * FROM (", &format!(") q WHERE {}", self.expr(cond)?))?,
                Op::Let(Binding::Project(_)) => return Err(Status::internal("unplaced projection")),
                Op::Let(Binding::Slot { id, expr, materialize }) => {
                    let slot = q.wrap(&format!("SELECT *, {} AS _{id} FROM (", self.expr(expr)?), ") q")?;
                    if *materialize {
                        let name = format!("e{index}");
                        index += 1;
                        slot.wrap(
                            &format!("WITH {name} AS MATERIALIZED ("),
                            &format!(") SELECT * FROM {name}"),
                        )?
                    } else {
                        slot
                    }
                }
                Op::Sort(keys) => q.wrap("SELECT * FROM (", &format!(") q{}", order(keys)))?,
                Op::Limit { count, offset, order: keys } => {
                    let take = count.map(|n| format!(" LIMIT {n}")).unwrap_or_default();
                    let skip = if *offset > 0 { format!(" OFFSET {offset}") } else { String::new() };
                    q.wrap("SELECT * FROM (", &format!(") q{}{take}{skip}", order(keys)))?
                }
            };
        }
        let mut seen = std::collections::HashSet::new();
        let mut columns = Vec::with_capacity(plan.output.len() + 2);
        for (pos, c) in plan.output.iter().enumerate() {
            let id = c.id;
            columns.push(match branch.map(|b| b.columns.get(pos)) {
                Some(Some(to)) if seen.insert(to.id) => format!("_{id} AS _{}", to.id),
                Some(None) if seen.insert(id) => format!("_{id}"),
                Some(_) => continue,
                None if seen.insert(id) => format!("_{id}"),
                None => format!("_{id} AS _{id}_{pos}"),
            });
        }
        for &key in branch.map_or(&[][..], |b| b.keys) {
            if seen.insert(key) {
                columns.push(format!("_{key}"));
            }
        }
        if let Some(Branch { tag, order: Some(keys), .. }) = branch {
            columns.push(format!("{tag} AS _{}", keys.branch));
            let mut child_order = plan.order.clone();
            let position = match self.ordinal {
                Some(_) if child_order.is_empty() => "CAST(_0 AS BIGINT)".into(),
                None if child_order.is_empty() => "CAST(0 AS BIGINT)".into(), // at most one row
                ordinal => {
                    if let Some(ord) = ordinal {
                        child_order.push(SortKey { id: ord.id(), desc: false, first: true });
                    }
                    format!("ROW_NUMBER() OVER ({})", order(&child_order).trim_start())
                }
            };
            columns.push(format!("{position} AS _{}", keys.position));
        }
        let final_order = if branch.is_none() { order(&plan.order) } else { String::new() };
        let q = q.wrap(&format!("SELECT {} FROM (", columns.join(", ")), &format!(") q{final_order}"))?;
        // Only the root owns the complete SQL, including all set wrappers.
        if branch.is_none() {
            self.budget.charge(q.sql.len())?;
        }
        Ok(q)
    }

    // Ordered aggregation can return the first raw key. Canonicalize
    // only the grouping expression, leaving measure inputs untouched.
    fn group_key(&mut self, x: &Expr) -> Result<String> {
        let arg = self.expr(x)?;
        canonical(arg, &x.ty)
    }

    fn expr(&mut self, e: &Expr) -> Result<String> {
        self.expr_in(e, None)
    }

    fn expr_in(&mut self, e: &Expr, qual: Option<&std::collections::HashMap<Id, &'static str>>) -> Result<String> {
        let sql = match &e.kind {
            Kind::With(..) => return Err(Status::internal("shared input survived placement")),
            Kind::Ref(i) => match qual {
                Some(map) => {
                    let side = map.get(i).ok_or_else(|| Status::internal("unknown join filter column"))?;
                    format!("{side}._{i}")
                }
                None => format!("_{i}"),
            },
            Kind::Lit(crate::ir::Literal::Null(_)) => format!("CAST(NULL AS {})", goose_type(&e.ty)?),
            Kind::Lit(crate::ir::Literal::Double(v)) if v.to_bits() == (-0.0f64).to_bits() => {
                "CAST('-0' AS DOUBLE)".into()
            }
            Kind::Lit(crate::ir::Literal::Float(v)) if v.to_bits() == (-0.0f32).to_bits() => {
                format!("CAST('-0' AS {})", goose_type(&e.ty)?)
            }
            Kind::Lit(l) => literal(l)?.sql,
            Kind::Guard(cond, test, x) => {
                if qual.is_some() {
                    return Err(Status::internal("guard in join filter"));
                }
                let atom = format!("_{cond}");
                let check = match test {
                    Test::NotNull => "IS NOT NULL",
                    Test::Null => "IS NULL",
                    Test::NonZero => "<> 0",
                    Test::True => "IS NOT DISTINCT FROM TRUE",
                    Test::NotTrue => "IS DISTINCT FROM TRUE",
                    Test::NotFalse => "IS DISTINCT FROM FALSE",
                };
                format!("CASE WHEN {atom} {check} THEN {} END", self.expr_in(x, qual)?)
            }
            Kind::Call(b, args) => {
                let t = goose_type(&b.ret)?;
                let sql = args.iter().map(|a| self.expr_in(a, qual)).collect::<Result<Vec<_>>>()?;
                let body = self.tpl(&b.body, &sql, args, &t)?;
                format!("CAST({body} AS {t})")
            }
        };
        self.budget.charge(sql.len())?;
        Ok(sql)
    }

    fn tpl(&mut self, tpl: &Tpl, args: &[String], inputs: &[Expr], ret: &str) -> Result<String> {
        let mut sub = |e: &Tpl| self.tpl(e, args, inputs, ret);
        Ok(match tpl {
            Tpl::Arg(i) => {
                self.budget.charge(args[*i].len())?;
                args[*i].clone()
            }
            Tpl::Lit(l) => literal(l)?.sql,
            Tpl::Op(op, a, b) => format!("({} {op} {})", sub(a)?, sub(b)?),
            Tpl::Neg(x) => format!("(- {})", sub(x)?),
            Tpl::Post(a, test) => format!("({} {test})", sub(a)?),
            Tpl::Fn(f, a) => format!("{f}({})", a.iter().map(sub).collect::<Result<Vec<_>>>()?.join(",")),
            Tpl::Case(c, a, b) => format!("CASE WHEN {} THEN {} ELSE {} END", sub(c)?, sub(a)?, sub(b)?),
            Tpl::Cast(e, t, try_cast) => {
                format!("{}CAST({} AS {})", if *try_cast { "TRY_" } else { "" }, sub(e)?, goose_type(t)?)
            }
            Tpl::Seeded(seed) => {
                let id = self.ordinal.ok_or_else(|| Status::internal("missing source ordinal"))?.id();
                format!(
                    "(CAST(abs(xxhash64({seed},_{id}) % 9007199254740992) AS DOUBLE) / 9007199254740992.0)"
                )
            }
            Tpl::Raise(desc, params) => {
                // Reserve the site before visiting any nested templates.
                let index = self.resources.sites.len();
                self.resources.sites.push(Site { desc: *desc, values: vec![] });
                let mut msg = quote_str(&format!("{}#{index}", self.nonce));
                let mut max_payload = index.to_string().len();
                for (name, param) in desc.param_names.iter().zip(params) {
                    let constant = match param {
                        Tpl::Lit(L::String(s)) => Some(s.clone()),
                        Tpl::Lit(l) => Some(literal(l)?.name),
                        Tpl::Arg(i) => match &inputs[*i].kind {
                            Kind::Lit(L::String(s)) if *name == "expression" => Some(quote_str(s)),
                            Kind::Lit(l) => Some(literal(l)?.name),
                            _ => None,
                        },
                        _ => None,
                    };
                    if constant.is_none() {
                        let sql = self.tpl(param, args, inputs, ret)?;
                        // At most two 40-byte numeric values or one 20-character
                        // UTF-8 string fit the 160 hex digits in the diagnostic.
                        let string = matches!(param, Tpl::Arg(i) if inputs[*i].ty == T::String);
                        let width = if string { 20 } else { 40 };
                        // Separator, flag, then two hex digits per UTF-8 byte.
                        max_payload += 2 + 2 * width * if string { 4 } else { 1 };
                        if max_payload > MARKER_PAYLOAD_BYTES {
                            return Err(Status::internal("Raise payload exceeds diagnostic budget"));
                        }
                        let value = format!("CAST({sql} AS VARCHAR)");
                        msg.push_str(&format!(
                            " || ':' || CASE WHEN {value} IS NULL THEN '' ELSE \
                             (CASE WHEN substring({value},{},1) = '' THEN 'v' ELSE 't' END \
                             || hex(substring({value},1,{width}))) END",
                            width + 1
                        ));
                    }
                    self.resources.sites[index].values.push(constant);
                }
                // Keep even parameter-free failures row-dependent without
                // letting a NULL anchor turn the whole marker into NULL.
                let Anchor(anchor) = self.anchor.ok_or_else(|| Status::internal("missing row anchor"))?;
                format!(
                    "CAST(CAST(({msg} || '!' || substring(coalesce(CAST(_{anchor} AS VARCHAR), ''),1,0)) AS INTEGER) AS {ret})"
                )
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{analyze, backend, from_sql};
    fn compile(sql: &str) -> Result<Executable> {
        emit(
            analyze::analyze(from_sql::parse_query(sql)?, &Default::default(), &Default::default())?,
            "test_nonce".into(),
        )
    }

    #[test]
    fn stage_preserves_leaf_sql_and_volatile_layer_numbers() {
        let leaf = compile("SELECT id FROM range(2)").unwrap();
        assert_eq!(leaf.sql, "SELECT _1 FROM (SELECT id AS _1, id AS _0 FROM range(0,2,1) r(id)) q");
        let q = compile("SELECT x, rand(2) FROM (SELECT rand(1) x FROM range(2))").unwrap();
        assert_eq!(q.sql.matches("AS MATERIALIZED").count(), 2);
        assert!(q.sql.contains("WITH e4 AS MATERIALIZED"));
        assert!(q.sql.contains("WITH e2 AS MATERIALIZED"));
    }

    #[test]
    fn union_keeps_private_order_keys_and_global_marker_indices() {
        // Each Spark failure carries its own site context, so only one branch may fail.
        let both = compile("SELECT 1 / id a FROM range(3) UNION ALL SELECT 2 / id b FROM range(2)");
        assert!(both.err().unwrap().message().contains("[U-multi]"));
        let q = compile("SELECT 1 / id a FROM range(3) UNION ALL SELECT 2 / id b FROM range(1, 3)").unwrap();
        assert_eq!(q.sites.len(), 2);
        assert!(q.sql.contains("test_nonce#0") && q.sql.contains("test_nonce#1"));
        assert!(q.sql.contains(" UNION ALL ") && q.sql.contains(" ORDER BY "));
        assert_eq!(q.schema.fields().len(), 1);
        assert_eq!(q.schema.field(0).name(), "a");
        assert_eq!(q.physical, [Phys::Float64]);
        let failure = crate::read::tests::run_query(q).unwrap_err();
        assert!(failure.message().starts_with("[DIVIDE_BY_ZERO]"), "{failure}");
        let q = compile("SELECT 1 / id a FROM range(1,3) UNION ALL VALUES (1e0)").unwrap();
        assert!(!q.sites.is_empty());
        assert!(crate::read::tests::run_query(q).is_ok());
    }

    #[test]
    fn import_bytes_are_capped_across_the_query() {
        let import = |n| Import { data: Some(vec![0; n]), fields: vec![] };
        let half = add_import_bytes(0, &import(MAX_IMPORT_BYTES / 2)).unwrap();
        let full = add_import_bytes(half, &import(MAX_IMPORT_BYTES / 2)).unwrap();
        assert_eq!(full, MAX_IMPORT_BYTES);
        assert_eq!(add_import_bytes(full, &Import { data: None, fields: vec![] }).unwrap(), full);
        let err = add_import_bytes(full, &import(1)).unwrap_err();
        assert!(err.message().contains("[U-local]"), "{err}");
    }

    #[test]
    fn union_observes_order_through_nested_limits_sorts_and_projection() {
        use arrow_array::{cast::AsArray, types::Int64Type};
        for (sql, expected) in [
            (
                "SELECT id FROM range(3) UNION ALL SELECT id FROM range(5,0,-1) LIMIT 4 OFFSET 1",
                vec![1, 2, 5, 4],
            ),
            (
                "SELECT id FROM range(1) UNION ALL SELECT v FROM
              (SELECT CAST(id AS STRING) v FROM range(8,12) ORDER BY v) LIMIT 4",
                vec![0, 10, 11, 8],
            ),
            (
                "SELECT id FROM (SELECT id FROM range(4) ORDER BY id DESC LIMIT 2)
              UNION ALL SELECT id FROM range(1,3) UNION ALL SELECT id FROM range(2) LIMIT 5",
                vec![3, 2, 1, 2, 0],
            ),
            (
                "SELECT id FROM (SELECT id FROM range(2) UNION ALL SELECT id FROM range(4,6)) ORDER BY id % 2 LIMIT 3",
                vec![0, 4, 1],
            ),
            (
                "SELECT a FROM (SELECT id a, id b FROM range(2) UNION ALL SELECT id, id FROM range(2))",
                vec![0, 1, 0, 1],
            ),
            // Union.output keeps the left qualifier.
            ("SELECT t.id FROM range(3) t UNION ALL SELECT id FROM range(2) ORDER BY t.id", vec![0, 0, 1, 1, 2]),
            ("SELECT max(id) FROM range(3) UNION ALL SELECT 1", vec![2, 1]),
            // A tie-broken sort over a set stays ordered across an outer set.
            (
                "SELECT id FROM ((SELECT id FROM range(2) UNION ALL SELECT id FROM range(2)) ORDER BY id < 5)
              UNION ALL SELECT 9L",
                vec![0, 1, 0, 1, 9],
            ),
        ] {
            let q = compile(sql).unwrap();
            assert!(!q.sql.contains("OVER ()"));
            let batches = crate::read::tests::run_query(q).unwrap();
            let actual: Vec<_> = batches
                .iter()
                .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().iter().copied())
                .collect();
            assert_eq!(actual, expected, "{sql}");
        }
    }

    #[test]
    fn grouped_and_ordered_branch_keeps_its_order_in_a_union() {
        use arrow_array::{cast::AsArray, types::Int64Type};
        let sql = "(SELECT id, count(*) AS c FROM range(3) GROUP BY id ORDER BY id DESC) UNION ALL (SELECT 10L, 1L)";
        let batches = crate::read::tests::run_query(compile(sql).unwrap()).unwrap();
        let column = |i| -> Vec<i64> {
            batches.iter().flat_map(|b| b.column(i).as_primitive::<Int64Type>().values().to_vec()).collect()
        };
        assert_eq!(column(0), [2, 1, 0, 10]);
        assert_eq!(column(1), [1, 1, 1, 1]);
    }

    #[test]
    fn ordered_union_preserves_rows_across_batches() {
        use arrow_array::{cast::AsArray, types::Int64Type};
        let batches = crate::read::tests::run(
            "SELECT id FROM range(131073) UNION ALL SELECT id FROM range(131073,0,-1)",
            &[],
        )
        .unwrap();
        assert!(batches.len() > 1);
        let rows =
            batches.iter().flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().iter().copied());
        assert!(rows.eq((0..131073).chain((1..=131073).rev())));
    }

    // Sorted row-major values of an all-BIGINT or all-DOUBLE result.
    fn sorted_rows(q: Executable) -> Vec<Vec<Option<String>>> {
        use arrow_array::Array;
        let batches = crate::read::tests::run_query(q).unwrap();
        let mut rows = vec![];
        for b in &batches {
            for i in 0..b.num_rows() {
                rows.push(
                    b.columns()
                        .iter()
                        .map(|c| {
                            (!c.is_null(i)).then(|| arrow_cast::display::array_value_to_string(c, i).unwrap())
                        })
                        .collect::<Vec<_>>(),
                );
            }
        }
        rows.sort();
        rows
    }

    fn row(values: &[Option<&str>]) -> Vec<Option<String>> {
        values.iter().map(|v| v.map(str::to_string)).collect()
    }

    #[test]
    fn union_by_name_runs_as_an_aligned_positional_union() {
        use crate::ir::{Node, Plan, SetOpKind};
        let by_name = |l: &str, r: &str, all, allow_missing| {
            let plan = Plan::new(Node::SetOp {
                left: Box::new(from_sql::parse_query(l).unwrap()),
                right: Box::new(from_sql::parse_query(r).unwrap()),
                op: SetOpKind::Union,
                all,
                by_name: true,
                allow_missing,
            });
            let read = analyze::analyze(plan, &Default::default(), &Default::default()).unwrap();
            emit(read, "n".into()).unwrap()
        };
        let q = by_name("SELECT 1L a, 2L b", "SELECT 3L B, 4L A", true, false);
        assert!(!q.sql.contains("BY NAME") && q.sql.contains(" UNION ALL "), "{}", q.sql);
        assert_eq!(sorted_rows(q), [row(&[Some("1"), Some("2")]), row(&[Some("4"), Some("3")])]);
        let q = by_name("SELECT 1L a, 2L b", "SELECT 3L c, 4L a", true, true);
        assert_eq!(
            q.schema.fields().iter().map(|f| (f.name().as_str(), f.is_nullable())).collect::<Vec<_>>(),
            [("a", false), ("b", true), ("c", true)]
        );
        assert_eq!(sorted_rows(q), [row(&[Some("1"), Some("2"), None]), row(&[Some("4"), None, Some("3")])]);
        // A distinct by-name union deduplicates the aligned rows.
        let q = by_name("SELECT 1L a, 2L b", "SELECT 2L b, 1L a", false, false);
        assert_eq!(sorted_rows(q), [row(&[Some("1"), Some("2")])]);
    }

    #[test]
    fn union_distinct_deduplicates_canonical_keys_without_order() {
        for (sql, expected) in [
            ("SELECT -0.0e0 x UNION SELECT 0.0e0", vec![row(&[Some("0.0")])]),
            ("SELECT 0.0e0 x UNION SELECT -0.0e0", vec![row(&[Some("0.0")])]),
            ("SELECT id FROM range(4) UNION SELECT id FROM range(2, 6) ORDER BY id DESC LIMIT 2", vec![
                row(&[Some("4")]),
                row(&[Some("5")]),
            ]),
            ("SELECT CAST(NULL AS BIGINT) a, 1L b UNION SELECT NULL, 1L UNION SELECT 1L, NULL", vec![
                row(&[None, Some("1")]),
                row(&[Some("1"), None]),
            ]),
            ("SELECT 1L a UNION SELECT 1L UNION ALL SELECT 1L", vec![row(&[Some("1")]), row(&[Some("1")])]),
            ("SELECT 1L a UNION ALL SELECT 1L UNION SELECT 1L", vec![row(&[Some("1")])]),
            ("SELECT 1L a UNION ALL (SELECT 1L UNION SELECT 1L)", vec![row(&[Some("1")]), row(&[Some("1")])]),
            ("SELECT id FROM range(3) UNION DISTINCT SELECT id FROM range(5) WHERE id > 1", vec![
                row(&[Some("0")]),
                row(&[Some("1")]),
                row(&[Some("2")]),
                row(&[Some("3")]),
                row(&[Some("4")]),
            ]),
        ] {
            assert_eq!(sorted_rows(compile(sql).unwrap()), expected, "{sql}");
        }
        // Distinct clears the set order; the left qualifier still resolves.
        let sql = "SELECT t.id FROM range(3) t UNION SELECT id FROM range(2) ORDER BY t.id DESC";
        let q = compile(sql).unwrap();
        let batches = crate::read::tests::run_query(q).unwrap();
        use arrow_array::{cast::AsArray, types::Int64Type};
        let ids: Vec<_> =
            batches.iter().flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec()).collect();
        assert_eq!(ids, [2, 1, 0]);
        // A NULL-typed key is not a Distinct key type yet.
        let err = compile("SELECT NULL a UNION SELECT NULL").err().unwrap();
        assert!(err.message().contains("[U-aggregate-call]"), "{err}");
        // A fallible branch below DISTINCT stays closed: Aggregate is not full demand.
        let err = compile("SELECT 1 / id a FROM range(2) UNION SELECT 1").err().unwrap();
        assert!(err.message().contains("[U-multi]"), "{err}");
    }

    #[test]
    fn emit_rejects_and_drops_an_overdeep_tree_on_a_small_stack() {
        std::thread::Builder::new()
            .stack_size(256 << 10)
            .spawn(|| {
                let stage =
                    |input| Stage { input, output: vec![], ops: vec![], aggregates: vec![], order: vec![] };
                let leaf = || stage(Input::Leaf(Leaf::One));
                let tree = (0..4096).fold(leaf(), |left, _| {
                    stage(Input::Set {
                        op: SetOp::UnionAll,
                        left: Box::new(left),
                        right: Box::new(leaf()),
                        columns: vec![],
                        rows: None,
                        order: None,
                    })
                });
                let err =
                    emit_stage(&tree, 1, None, "depth", &mut Budget::default(), &mut Resources::default())
                        .unwrap_err();
                assert!(err.message().contains("[U-expansion]"));
                drop(tree);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn raise_fails_even_for_string_output_and_null_parameters() {
        let mut budget = Budget::default();
        let mut w = Writer {
            nonce: "nonce",
            budget: &mut budget,
            resources: &mut Resources::default(),
            anchor: Some(Anchor(0)),
            ordinal: Some(Ordinal),
        };
        let tpl = Tpl::Raise(
            SparkErrorSite::new("INTERNAL_ERROR", crate::errors::SparkExceptionKind::Internal),
            vec![Tpl::Arg(0)],
        );
        let text = w
            .tpl(
                &tpl,
                &["NULL".into()],
                &[Expr { kind: Kind::Ref(1), ty: T::String, nullable: true }],
                "VARCHAR",
            )
            .unwrap();
        let server = crate::tests::test_server();
        let sess = server.session("raise").unwrap();
        let sql = format!("SELECT {text} FROM (SELECT CAST(NULL AS BIGINT) AS _0) r");
        let failure = match sess.goose.as_ref().unwrap().query(&sql, &[]) {
            Err(e) => format!("{e:?}"),
            Ok(mut query) => match query.next() {
                Some(Err(e)) => format!("{e:?}"),
                _ => panic!("Raise returned a string"),
            },
        };
        assert!(failure.contains("nonce#0:!"), "{failure}");
    }

    #[test]
    fn reject_oversized_raise_before_execution() {
        let mut budget = Budget::default();
        let mut w = Writer {
            nonce: "nonce",
            budget: &mut budget,
            resources: &mut Resources::default(),
            anchor: Some(Anchor(0)),
            ordinal: Some(Ordinal),
        };
        let tpl = Tpl::Raise(
            SparkErrorSite::new(
                "INVALID_ARRAY_INDEX",
                crate::errors::SparkExceptionKind::ArrayIndexOutOfBounds,
            ),
            vec![Tpl::Arg(0), Tpl::Arg(1)],
        );
        let inputs = [T::String, T::Long].map(|ty| Expr { kind: Kind::Ref(1), ty, nullable: false });
        let err = w.tpl(&tpl, &["_1".into(), "_2".into()], &inputs, "INTEGER").unwrap_err();
        assert_eq!(err.message(), "Raise payload exceeds diagnostic budget");
    }

    #[test]
    fn range_stops_at_the_consumed_prefix() {
        for (query, scan) in [
            ("SELECT id FROM range(9223372036854775807) LIMIT 1", "range(0,1,1)"),
            ("SELECT id+1 FROM range(10,-100,-2) LIMIT 2 OFFSET 1", "range(10,4,-2)"),
            ("SELECT id FROM range(30) WHERE id>5 LIMIT 1", "range(0,30,1)"),
            ("SELECT id FROM range(30) ORDER BY id DESC LIMIT 1", "range(0,30,1)"),
        ] {
            let q = compile(query).unwrap();
            assert!(q.sql.contains(scan), "{}", q.sql);
        }
    }

    fn carrier(q: &Executable, marker: &str) -> Status {
        backend::failure(
            q,
            &goose_dataframe::DataFrameError::new(
                goose_dataframe::internal::ErrorCode::TypeMismatch,
                format!("Cannot cast Utf8 '{marker}' to Int32"),
            ),
        )
    }

    #[test]
    fn error_marker_is_statement_specific() {
        let q = compile("SELECT 1/id FROM range(1)").unwrap();
        for marker in [
            "other#0!",
            "test_nonce#55!",
            "test_nonce#0:00!",
            "test_nonce#0",
            "test_nonce#-1!",
            "test_nonce#+0!",
            "test_nonce#00!",
        ] {
            let s = carrier(&q, marker);
            assert_eq!(s.code(), tonic::Code::Internal);
            assert!(s.message().starts_with("[INTERNAL_ERROR]"), "{s}");
        }
        assert!(carrier(&q, "test_nonce#0!").message().starts_with("[DIVIDE_BY_ZERO]"));
    }
    #[test]
    fn only_a_typed_cast_failure_can_carry_a_marker() {
        use goose_dataframe::{DataFrameError, internal::ErrorCode};
        let mut q = compile("SELECT 1/id FROM range(1)").unwrap();
        let frame = "Cannot cast Utf8 'test_nonce#0!' to Int32";
        for (code, msg) in [
            (ErrorCode::InvalidSql, frame),
            (ErrorCode::TypeMismatch, "panic test_nonce#0!"),
            (ErrorCode::TypeMismatch, "Cannot cast Utf8 'test_nonce#0!extra' to Int32"),
        ] {
            assert!(
                backend::failure(&q, &DataFrameError::new(code, msg))
                    .message()
                    .starts_with("[INTERNAL_ERROR]")
            );
        }
        for code in ["overflow", "type_mismatch"] {
            let report = serde_json::json!({"error_code":code,"category":"user","error":frame});
            let arrow = arrow_schema::ArrowError::CDataInterface(format!(
                "Cannot get next batch from input stream. Error code: 5. Producer error: GooseError:{report}"
            ));
            assert_eq!(
                backend::arrow_failure(&q, arrow).message().starts_with("[DIVIDE_BY_ZERO]"),
                code == "type_mismatch"
            );
        }
        q.sites[0] = Site {
            desc: SparkErrorSite::new("U-type", crate::errors::SparkExceptionKind::Internal),
            values: vec![],
        };
        let status = carrier(&q, "test_nonce#0!");
        assert_eq!(status.code(), tonic::Code::Unimplemented);
        assert!(status.message().contains("[U-type]"));
    }

    #[test]
    fn dead_constant_raise_is_row_dependent() {
        let sql = "SELECT IF(id<0,1 DIV 0,7) FROM range(5000)";
        let q = compile(sql).unwrap();
        assert!(!q.sites.is_empty());
        assert!(q.sql.contains("substring(coalesce(CAST(_0 AS VARCHAR), ''),1,0)"));
        let batches = crate::read::tests::run(sql, &[]).unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 5000);
    }

    #[test]
    fn dynamic_null_empty_and_full_width_numbers_are_distinct() {
        let mut q = compile("SELECT CAST(CAST(id AS STRING) AS INT) FROM range(2)").unwrap();
        for (payload, expected) in [("", "value NULL "), ("v", "value '' "), ("v4E554C4C", "value 'NULL' ")] {
            let status = carrier(&q, &format!("test_nonce#0:{payload}!"));
            assert!(status.message().contains(expected), "{status}");
        }
        q.sites[0] = Site {
            desc: SparkErrorSite::new(
                "INVALID_ARRAY_INDEX",
                crate::errors::SparkExceptionKind::ArrayIndexOutOfBounds,
            ),
            values: vec![None, None],
        };
        let hex = |s: &str| s.bytes().map(|b| format!("{b:02X}")).collect::<String>();
        for value in ["-2147483648", "-9223372036854775808", "-1234567890123456789012345678901234567.8"] {
            let status = carrier(&q, &format!("test_nonce#0:v{}:v{}!", hex(value), hex("42")));
            assert!(status.message().contains(value) && status.message().contains("42 elements"), "{status}");
        }
    }

    #[test]
    fn malformed_dynamic_fields_and_unknown_engine_errors_fail_closed() {
        let q = compile("SELECT CAST(CAST(id AS STRING) AS INT) FROM range(1)").unwrap();
        for message in [
            "test_nonce#0:t!",
            "test_nonce#0:t41!",
            "test_nonce#0:vFF!",
            "test_nonce#0:v123!",
            "test_nonce#0:vXY!",
            "test_nonce#0:FF!",
            "test_nonce#0:ABC!",
            "test_nonce#0:ZZ!",
            "test_nonce#0:41:42!",
            "test_nonce#0!",
            "division by zero",
        ] {
            assert!(carrier(&q, message).message().starts_with("[INTERNAL_ERROR]"), "{message}");
        }
        assert!(
            backend::failure(
                &q,
                &goose_dataframe::DataFrameError::new(
                    goose_dataframe::internal::ErrorCode::InvalidSql,
                    "SQL parse error: SQL nesting limit exceeded"
                )
            )
            .message()
            .contains("U-expansion")
        );
    }

    #[test]
    fn case_prefixes_and_shared_arguments_are_linear() {
        let sizes = |n: usize| {
            let cases = (0..n).map(|i| format!("WHEN id={i} THEN 1 DIV (id+1) ")).collect::<String>();
            let sql = format!("SELECT CASE {cases} ELSE 0 END FROM range(2)");
            let case = compile(&sql).unwrap().sql.len();
            // Construct the IR directly so the SQL parser's recursion limit
            // does not mask a superlinear template expansion.
            use crate::ir::{Expr as E, Literal, Node};
            let mut plan = from_sql::parse_query("SELECT id FROM range(1,2)").unwrap();
            let Node::Project { exprs, .. } = &mut plan.node else { panic!() };
            let mut rhs = exprs.pop().unwrap();
            for _ in 0..n {
                rhs = E::Function {
                    name: "/".into(),
                    args: vec![E::Literal(Literal::Int(1)), rhs],
                    distinct: false,
                    filter: None,
                };
            }
            exprs.push(rhs);
            let div = emit(
                analyze::analyze(plan, &Default::default(), &Default::default()).unwrap(),
                "test_nonce".into(),
            )
            .unwrap()
            .sql
            .len();
            (case, div)
        };
        let (a, b) = sizes(8);
        let (c, d) = sizes(32);
        assert!(c < 5 * a && d < 5 * b, "{a}, {b}, {c}, {d}");
    }
    #[test]
    fn shared_alias_chains_stay_linear() {
        // Stable pseudo-random shapes, without an extra dependency.
        for mut seed in 1..=8u32 {
            let mut sql = "SELECT id AS x FROM range(1,3)".to_string();
            for _ in 0..12 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let op = ["+", "-", "*", "DIV"][(seed >> 30) as usize];
                sql = format!("SELECT x {op} x AS x FROM ({sql})");
            }
            let q = compile(&sql).unwrap();
            assert!(q.sql.len() < 16_384);
        }
    }

    #[test]
    fn expansion_budget_precedes_execution() {
        let sql = format!("SELECT '{}'", "x".repeat(1 << 20));
        let Err(s) = compile(&sql) else { panic!() };
        assert!(s.message().contains("U-expansion"));
    }
}
