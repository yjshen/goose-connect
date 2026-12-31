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

pub struct Executable {
    pub sql: String,
    pub schema: SchemaRef,
    pub physical: Vec<Phys>,
    pub import: Option<Import>,
    pub nonce: String,
    sites: Vec<Site>,
    pub guards: Vec<ExecutionGuard>,
    pub has_scan: bool,
}

// The server supplies a fresh nonce for each execution. Keep its separators
// distinct and stay within the Coordinator's 64-byte input name limit.
pub(crate) fn local_alias(nonce: &str) -> String {
    let suffix: String =
        nonce.chars().take(53).map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    format!("__gc_local_{suffix}")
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

pub fn emit(mut r: Read, nonce: String) -> Result<Executable> {
    crate::analyze::place::place(&mut r)?;
    let schema = schema(&r)?;
    let physical = r.plan.output.iter().map(|a| physical(&a.ty)).collect::<Result<Vec<_>>>()?;
    let (guards, has_scan) = match &r.plan.input {
        Input::Leaf(Leaf::Scan(scan)) => (scan.guards.to_vec(), true),
        Input::Leaf(_) => (vec![], false),
    };
    let mut writer =
        Writer { nonce: &nonce, budget: &mut r.budget, sites: vec![], anchor: None, ordinal: None };
    let sql = writer.emit_stage(&r.plan, 1)?;
    Ok(Executable { sql, schema, physical, import: r.import, sites: writer.sites, nonce, guards, has_scan })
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
    sites: Vec<Site>,
}

impl Writer<'_> {
    fn emit_leaf(&mut self, leaf: &Leaf) -> Result<String> {
        Ok(match leaf {
            Leaf::Range { id, start, end, step, .. } => {
                let p = if *start == 0 && *step == 1 {
                    "id".into()
                } else {
                    format!("CAST((CAST(id AS DECIMAL(38,0)) - ({start})) DIV ({step}) AS BIGINT)")
                };
                format!("SELECT id AS _{id}, {p} AS _0 FROM range({start},{end},{step}) r(id)")
            }
            Leaf::Scan(scan) => crate::scan_emit::render(scan)?,
            Leaf::One => "SELECT 0 AS _0".to_string(),
            Leaf::Local { columns, ord, .. } => {
                // Rewrite only the generated leaf, never user literals in the outer SQL.
                let scan = crate::scan_emit::local(columns, *ord)?;
                let prefix = scan
                    .strip_suffix(" FROM __gc_local")
                    .ok_or_else(|| Status::internal("unexpected local scan"))?;
                format!("{prefix} FROM {}", local_alias(self.nonce))
            }
            Leaf::Values { columns, ord, rows } => {
                let mut values = vec![];
                for (i, row) in rows.iter().enumerate() {
                    let mut cells = row.iter().map(|e| self.expr(e)).collect::<Result<Vec<_>>>()?;
                    cells.push(format!("CAST({i} AS BIGINT)"));
                    values.push(format!("({})", cells.join(",")));
                }
                // Row ordinals only exist outside the VALUES constructor.
                if !self.sites.is_empty() {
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
        })
    }

    fn emit_stage(&mut self, plan: &Stage, depth: usize) -> Result<String> {
        check_stage_depth(depth)?;
        let Input::Leaf(leaf) = &plan.input;
        (self.anchor, self.ordinal) = match leaf {
            Leaf::Scan(scan) => (scan.row_anchor.map(Anchor), None),
            Leaf::Empty(_) => (None, None),
            _ => (Some(Anchor(Ordinal.id())), Some(Ordinal)),
        };
        let mut q = self.emit_leaf(leaf)?;
        if q.len() > Budget::LIMIT {
            return Err(unsupported("expansion", "SQL byte budget"));
        }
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
                    format!("SELECT {} FROM ({q}) q{by}", columns.join(", "))
                }
                Op::Filter(cond) => format!("SELECT * FROM ({q}) q WHERE {}", self.expr(cond)?),
                Op::Let(Binding::Project(_)) => return Err(Status::internal("unplaced projection")),
                Op::Let(Binding::Slot { id, expr, materialize }) => {
                    let slot = format!("SELECT *, {} AS _{id} FROM ({q}) q", self.expr(expr)?);
                    if *materialize {
                        let name = format!("e{index}");
                        index += 1;
                        format!("WITH {name} AS MATERIALIZED ({slot}) SELECT * FROM {name}")
                    } else {
                        slot
                    }
                }
                Op::Sort(keys) => format!("SELECT * FROM ({q}) q{}", order(keys)),
                Op::Limit { count, offset, order: keys } => {
                    let take = count.map(|n| format!(" LIMIT {n}")).unwrap_or_default();
                    let skip = if *offset > 0 { format!(" OFFSET {offset}") } else { String::new() };
                    format!("SELECT * FROM ({q}) q{}{take}{skip}", order(keys))
                }
            };
            if q.len() > Budget::LIMIT {
                return Err(unsupported("expansion", "SQL byte budget"));
            }
        }
        let mut seen = std::collections::HashSet::new();
        let columns = plan
            .output
            .iter()
            .enumerate()
            .map(|(pos, c)| {
                let id = c.id;
                if seen.insert(id) { format!("_{id}") } else { format!("_{id} AS _{id}_{pos}") }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!("SELECT {columns} FROM ({q}) q{}", order(&plan.order));
        self.budget.charge(sql.len())?;
        Ok(sql)
    }

    // Ordered aggregation can return the first raw key. Canonicalize
    // only the grouping expression, leaving measure inputs untouched.
    fn group_key(&mut self, x: &Expr) -> Result<String> {
        let arg = self.expr(x)?;
        if !crate::types::is_fractional(&x.ty) {
            return Ok(arg);
        }
        let ty = goose_type(&x.ty)?;
        Ok(format!(
            "CASE WHEN {arg} = CAST(0 AS {ty}) THEN CAST(0 AS {ty}) WHEN is_nan({arg}) THEN CAST('NaN' AS {ty}) ELSE {arg} END"
        ))
    }

    fn expr(&mut self, e: &Expr) -> Result<String> {
        let sql = match &e.kind {
            Kind::With(..) => return Err(Status::internal("shared input survived placement")),
            Kind::Ref(i) => format!("_{i}"),
            Kind::Lit(crate::ir::Literal::Null(_)) => format!("CAST(NULL AS {})", goose_type(&e.ty)?),
            Kind::Lit(crate::ir::Literal::Double(v)) if v.to_bits() == (-0.0f64).to_bits() => {
                "CAST('-0' AS DOUBLE)".into()
            }
            Kind::Lit(crate::ir::Literal::Float(v)) if v.to_bits() == (-0.0f32).to_bits() => {
                format!("CAST('-0' AS {})", goose_type(&e.ty)?)
            }
            Kind::Lit(l) => literal(l)?.sql,
            Kind::Guard(cond, test, x) => {
                let atom = format!("_{cond}");
                let check = match test {
                    Test::NotNull => "IS NOT NULL",
                    Test::Null => "IS NULL",
                    Test::NonZero => "<> 0",
                    Test::True => "IS NOT DISTINCT FROM TRUE",
                    Test::NotTrue => "IS DISTINCT FROM TRUE",
                    Test::NotFalse => "IS DISTINCT FROM FALSE",
                };
                format!("CASE WHEN {atom} {check} THEN {} END", self.expr(x)?)
            }
            Kind::Call(b, args) => {
                let t = goose_type(&b.ret)?;
                let sql = args.iter().map(|a| self.expr(a)).collect::<Result<Vec<_>>>()?;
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
                let index = self.sites.len();
                self.sites.push(Site { desc: *desc, values: vec![] });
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
                    self.sites[index].values.push(constant);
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
    fn raise_fails_even_for_string_output_and_null_parameters() {
        let mut budget = Budget::default();
        let mut w = Writer {
            nonce: "nonce",
            budget: &mut budget,
            sites: vec![],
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
            sites: vec![],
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
