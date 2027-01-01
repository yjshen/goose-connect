//! Unresolved Spark plans from `from_proto` and `from_sql`. The analyzer binds
//! names and types and rejects unsupported shapes before SQL emission.

use tonic::Status;

/// Spark data types (Spark's names, not Arrow's).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    Null,
    Boolean,
    Byte,
    Short,
    Int,
    Long,
    Float,
    Double,
    Decimal(u8, i8),
    String,
    Binary,
    Date,
    /// TIMESTAMP (session time zone, Spark's TimestampType).
    Timestamp,
    TimestampNtz,
    /// Element type, contains_null.
    Array(Box<DataType>, bool),
    /// Key type, value type, value_contains_null.
    Map(Box<DataType>, Box<DataType>, bool),
    Struct(Vec<Field>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Field {
    pub name: String,
    pub ty: DataType,
    pub nullable: bool,
}

#[derive(Clone, Debug)]
pub enum Literal {
    /// A typed NULL; `DataType::Null` for an untyped one.
    Null(DataType),
    Boolean(bool),
    Byte(i8),
    Short(i16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    Decimal {
        value: i128,
        precision: u8,
        scale: i8,
    },
    String(String),
    Binary(Vec<u8>),
    /// Days since 1970-01-01.
    Date(i32),
    /// Microseconds since the epoch, UTC.
    Timestamp(i64),
    /// SQL wall time before binding the session zone.
    LocalTimestamp(i64),
    /// Microseconds since 1970-01-01 00:00:00, wall clock.
    TimestampNtz(i64),
}

// Plan identity is reflexive for NaNs and distinguishes signed zero.
// SQL comparison semantics are separate from optimizer convergence.
impl PartialEq for Literal {
    fn eq(&self, other: &Self) -> bool {
        use Literal::*;
        match (self, other) {
            (Null(a), Null(b)) => a == b,
            (Boolean(a), Boolean(b)) => a == b,
            (Byte(a), Byte(b)) => a == b,
            (Short(a), Short(b)) => a == b,
            (Int(a), Int(b)) | (Date(a), Date(b)) => a == b,
            (Long(a), Long(b))
            | (Timestamp(a), Timestamp(b))
            | (TimestampNtz(a), TimestampNtz(b))
            | (LocalTimestamp(a), LocalTimestamp(b)) => a == b,
            (Double(a), Double(b)) => a.to_bits() == b.to_bits(),
            (Float(a), Float(b)) => a.to_bits() == b.to_bits(),
            (String(a), String(b)) => a == b,
            (Binary(a), Binary(b)) => a == b,
            (Decimal { value: a, precision: p, scale: s }, Decimal { value: b, precision: q, scale: t }) => {
                (a, p, s) == (b, q, t)
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalMode {
    Unspecified,
    Legacy,
    Ansi,
    Try,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YearMonthUnit {
    Year,
    Month,
    YearToMonth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalKind {
    YearMonth { months: i32, unit: YearMonthUnit },
    Days(i32),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Literal(Literal),
    Interval(IntervalKind),
    /// Multi-part name (`t.a`, `a`), optionally pinned to a plan by `df["a"]`.
    Column {
        name: Vec<String>,
        plan_id: Option<i64>,
    },
    /// `*`, `t.*`, or `df["*"]`.
    Star {
        target: Option<Vec<String>>,
        plan_id: Option<i64>,
    },
    Alias {
        expr: Box<Expr>,
        name: String,
    },
    MultiAlias {
        expr: Box<Expr>,
        names: Vec<String>,
    },
    /// `keep_name`: the result keeps the child's column name (DataFrame `col.cast`),
    /// otherwise it is named `CAST(child AS TYPE)` (SQL CAST).
    Cast {
        expr: Box<Expr>,
        to: DataType,
        mode: EvalMode,
        keep_name: bool,
    },
    /// Any function or operator by Spark's function name (`+`, `==`, `and`, `sum`, ...).
    Function {
        name: String,
        args: Vec<Expr>,
        distinct: bool,
        filter: Option<Box<Expr>>,
    },
    Window {
        function: Box<Expr>,
        spec: Box<WindowSpec>,
        ignore_nulls: Option<bool>,
    },
    ScalarSubquery(Box<Plan>),
    Exists {
        subquery: Box<Plan>,
        negated: bool,
    },
    InSubquery {
        expr: Box<Expr>,
        subquery: Box<Plan>,
        negated: bool,
    },
    NamedArg {
        name: String,
        value: Box<Expr>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct WindowSpec {
    pub partition: Vec<Expr>,
    pub order: Vec<SortOrder>,
    pub frame: Option<WindowFrame>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowFrame {
    pub range: bool,
    pub lower: FrameBound,
    pub upper: FrameBound,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameOffsetType {
    Byte,
    Short,
    Int,
    Long,
    Decimal(u8, i8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameBound {
    /// Lower means unbounded preceding, upper means unbounded following.
    Unbounded,
    CurrentRow,
    /// Signed displacement in units of 10^-scale. Keep SQL PRECEDING separate
    /// from Connect's negative FOLLOWING for Spark's generated column name, and
    /// preserve the literal's Spark type for strict `ROWS` (`INT`) validation.
    Offset {
        value: i128,
        scale: i8,
        preceding: bool,
        ty: FrameOffsetType,
    },
}

impl FrameBound {
    pub fn offset(expr: Expr, preceding: bool) -> Result<Self, Status> {
        let (value, scale, ty) = match expr {
            Expr::Literal(Literal::Byte(n)) => (i128::from(n), 0, FrameOffsetType::Byte),
            Expr::Literal(Literal::Short(n)) => (i128::from(n), 0, FrameOffsetType::Short),
            Expr::Literal(Literal::Int(n)) => (i128::from(n), 0, FrameOffsetType::Int),
            Expr::Literal(Literal::Long(n)) => (i128::from(n), 0, FrameOffsetType::Long),
            Expr::Literal(Literal::Decimal { value, precision, scale }) if scale >= 0 => {
                (value, scale, FrameOffsetType::Decimal(precision, scale))
            }
            _ => {
                return Err(crate::unsupported(
                    "window-call",
                    "window frame offset other than an integer or decimal literal",
                ));
            }
        };
        Ok(Self::Offset { value: if preceding { -value } else { value }, scale, preceding, ty })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SortOrder {
    pub expr: Expr,
    pub desc: bool,
    /// None: Spark's default (first for ascending, last for descending).
    pub nulls_first: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinKind {
    Inner,
    LeftOuter,
    RightOuter,
    FullOuter,
    LeftSemi,
    LeftAnti,
    Cross,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetOpKind {
    Union,
    Intersect,
    Except,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Connect `RelationCommon.plan_id`; None for SQL.
    pub plan_id: Option<i64>,
    pub node: Node,
}

/// Canonical provider name and raw, order-independent options. Paths retain
/// their order and multiplicity even when identical requests share discovery.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RawScan {
    pub format: &'static str,
    pub paths: Vec<String>,
    pub options: std::collections::BTreeMap<String, String>,
    pub schema: Option<Vec<Field>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    Range {
        start: i64,
        end: i64,
        step: i64,
        partitions: Option<i32>,
    },
    /// Arrow IPC stream and/or declared schema (schema alone: an empty relation).
    LocalRelation {
        data: Option<bytes::Bytes>,
        schema: Option<Vec<Field>>,
    },
    /// CTE, temporary view or GooseDB table, looked up in that order.
    Table {
        name: Vec<String>,
    },
    Files(std::sync::Arc<RawScan>),
    /// Table-valued function call in FROM (`range(10)`).
    TableFunction {
        name: String,
        args: Vec<Expr>,
    },
    /// No columns, one row (`SELECT 1` has no FROM) or zero rows.
    Empty {
        one_row: bool,
    },
    /// Inline table; columns are named col1, col2, ...
    Values(Vec<Vec<Expr>>),
    /// `input: None` is a SELECT without FROM.
    Project {
        input: Option<Box<Plan>>,
        exprs: Vec<Expr>,
    },
    LateralView {
        input: Box<Plan>,
        generator: Expr,
        qualifier: String,
        aliases: Vec<String>,
        outer: bool,
    },
    RepartitionByColumn {
        input: Box<Plan>,
        columns: Vec<Expr>,
    },
    Filter {
        input: Box<Plan>,
        cond: Expr,
    },
    Qualify {
        input: Box<Plan>,
        cond: Expr,
    },
    Limit {
        input: Box<Plan>,
        limit: Option<i64>,
        offset: Option<i64>,
    },
    Sort {
        input: Box<Plan>,
        order: Vec<SortOrder>,
        global: bool,
        sql_ordinals: bool,
    },
    /// SQL grouping positions stay unresolved until the SELECT list is available.
    /// `keep_group`: output the grouping expressions before `aggs` (DataFrame groupBy).
    /// `having`: SQL HAVING, may use aggregates and aliases of `aggs`.
    Aggregate {
        input: Box<Plan>,
        group: Vec<Expr>,
        aggs: Vec<Expr>,
        keep_group: bool,
        having: Option<Expr>,
        group_by_all: bool,
    },
    Join {
        left: Box<Plan>,
        right: Box<Plan>,
        kind: JoinKind,
        on: Option<Expr>,
        using: Vec<String>,
        natural: bool,
    },
    SetOp {
        left: Box<Plan>,
        right: Box<Plan>,
        op: SetOpKind,
        all: bool,
        by_name: bool,
        allow_missing: bool,
    },
    /// `columns` empty: distinct over all columns; otherwise dropDuplicates(columns).
    Distinct {
        input: Box<Plan>,
        columns: Vec<String>,
    },
    /// Subquery / table alias; non-empty `columns` renames the output (`t(a, b)`).
    Alias {
        input: Box<Plan>,
        name: String,
        columns: Vec<String>,
    },
    /// Expanded session temporary view. Isolates inner `plan_id`s, CTEs, outer scopes,
    /// and captured creation-time config from the outer query.
    /// `schema: Some(fields)` enforces SQL view column binding (name lookup + upcast).
    View {
        input: Box<Plan>,
        name: String,
        schema: Option<Vec<Field>>,
        conf: std::sync::Arc<std::collections::HashMap<String, String>>,
    },
    WithCtes {
        input: Box<Plan>,
        ctes: Vec<(String, Plan)>,
    },
    ToDf {
        input: Box<Plan>,
        names: Vec<String>,
    },
    Rename {
        input: Box<Plan>,
        pairs: Vec<(String, String)>,
    },
    Drop {
        input: Box<Plan>,
        exprs: Vec<Expr>,
        names: Vec<String>,
    },
    /// Each expression is an `Expr::Alias`; same-named columns are replaced in place.
    WithColumns {
        input: Box<Plan>,
        exprs: Vec<Expr>,
    },
}

impl Plan {
    pub fn new(node: Node) -> Self {
        Plan { plan_id: None, node }
    }

    pub fn boxed(node: Node) -> Box<Self> {
        Box::new(Plan::new(node))
    }

    /// Plan implements Drop, so take the node instead of moving the field.
    pub fn into_node(mut self) -> Node {
        std::mem::replace(&mut self.node, Node::Empty { one_row: false })
    }
}

/// A modeled Spark SQL statement.
#[derive(Clone, Debug, PartialEq)]
pub enum Statement {
    Query(Plan),
    CreateTempView {
        name: Vec<String>,
        global: bool,
        replace: bool,
        if_not_exists: bool,
        query: Plan,
    },
    /// DROP VIEW and DROP TEMPORARY VIEW.
    DropView {
        name: Vec<String>,
        if_exists: bool,
    },
    DropTable {
        name: Vec<String>,
        if_exists: bool,
    },
    DropFunction {
        name: Vec<String>,
        if_exists: bool,
    },
    DropDatabase {
        name: Vec<String>,
        if_exists: bool,
    },
    /// `SET k=v` (value is the raw text after `=`, trimmed, as Spark keeps it),
    /// `SET k` (value None).
    Set {
        key: String,
        value: Option<String>,
    },
    Reset {
        key: Option<String>,
    },
    CacheTable {
        name: Vec<String>,
    },
    UncacheTable {
        name: Vec<String>,
        if_exists: bool,
    },
    ClearCache,
}

/// Splits a multi-part identifier (`db.t`, `` `a.b`.c ``) as Spark's catalog API does.
pub fn split_name(s: &str) -> Result<Vec<String>, Status> {
    let mut parts = vec![String::new()];
    let mut quoted = false;
    let mut it = s.chars().peekable();
    while let Some(ch) = it.next() {
        let cur = parts.last_mut().expect("parts starts non-empty and only grows");
        match ch {
            '`' if quoted && it.peek() == Some(&'`') => {
                it.next();
                cur.push('`');
            }
            '`' => {
                if (!quoted && !cur.is_empty()) || (quoted && !matches!(it.peek(), None | Some('.'))) {
                    return Err(Status::invalid_argument("backticks must enclose a whole identifier"));
                }
                quoted = !quoted;
            }
            '.' if !quoted => parts.push(String::new()),
            c => cur.push(c),
        }
    }
    if quoted {
        return Err(Status::invalid_argument("unclosed backtick in identifier"));
    }
    Ok(parts)
}

/// Parses a Spark DDL type string: a type (`int`, `array<struct<a:int>>`) or a table
/// schema (`a INT, b STRING NOT NULL`), as Spark's `DataType.fromDDL` accepts.
pub fn parse_ddl(s: &str) -> Result<DataType, Status> {
    parse_ddl_type(s).map(|(ty, _)| ty)
}

/// Return whether parsing discarded CHAR, VARCHAR or field metadata so the
/// caller can apply the reader's schema policy after syntax validation.
pub(crate) fn parse_ddl_type(s: &str) -> Result<(DataType, bool), Status> {
    let toks = tokenize(s)?;
    if toks.windows(2).any(|w| matches!(w, [Tok::Word(a), Tok::Word(b)]
        if a.eq_ignore_ascii_case("interval") && matches!(b.to_ascii_lowercase().as_str(), "year" | "month" | "day" | "hour" | "minute" | "second"))) {
        return Err(crate::unsupported("type", "interval DDL requires interval storage"));
    }
    let mut p = DdlParser { toks: &toks, i: 0, has_annotations: false };
    // A field starts with a name followed by ':' or its type. Once that
    // prefix is present, report errors in the field type at their source.
    let ty = match toks.as_slice() {
        // Multi-word standalone Spark types (TIME/TIMESTAMP WITH|WITHOUT TIME ZONE,
        // STRING/CHAR/VARCHAR/CHARACTER COLLATE ..., CHARACTER VARYING, DOUBLE PRECISION).
        [Tok::Word(t), Tok::Word(w), ..]
            if ((t.eq_ignore_ascii_case("time") || t.eq_ignore_ascii_case("timestamp"))
                && (w.eq_ignore_ascii_case("with") || w.eq_ignore_ascii_case("without")))
                || ((t.eq_ignore_ascii_case("string")
                    || t.eq_ignore_ascii_case("char")
                    || t.eq_ignore_ascii_case("varchar")
                    || t.eq_ignore_ascii_case("character"))
                    && w.eq_ignore_ascii_case("collate"))
                || (t.eq_ignore_ascii_case("character") && w.eq_ignore_ascii_case("varying"))
                || (t.eq_ignore_ascii_case("double") && w.eq_ignore_ascii_case("precision")) =>
        {
            p.ty()?
        }
        [Tok::Word(_) | Tok::Quoted(_), Tok::P(':') | Tok::Word(_), ..] => DataType::Struct(p.fields()?),
        _ => p.ty()?,
    };
    if p.i != toks.len() {
        return Err(ddl_err(s));
    }
    Ok((ty, p.has_annotations))
}

fn ddl_err(s: &str) -> Status {
    Status::invalid_argument(format!("[PARSE_SYNTAX_ERROR] Syntax error in type string '{s}'."))
}

#[derive(Debug, PartialEq)]
enum Tok {
    Word(String),
    Quoted(String),
    Str(String),
    Num(i64),
    P(char),
}

fn tokenize(s: &str) -> Result<Vec<Tok>, Status> {
    let mut out = vec![];
    let mut it = s.chars().peekable();
    while let Some(&ch) = it.peek() {
        if ch.is_whitespace() {
            it.next();
        } else if ch == '`' || ch == '\'' || ch == '"' {
            it.next();
            let mut v = String::new();
            loop {
                match it.next() {
                    Some(c) if c == ch && it.peek() == Some(&ch) => {
                        it.next();
                        v.push(c);
                    }
                    Some(c) if c == ch => break,
                    Some(c) => v.push(c),
                    None => return Err(ddl_err(s)),
                }
            }
            out.push(if ch == '`' { Tok::Quoted(v) } else { Tok::Str(v) });
        } else if ch.is_ascii_digit() || ch == '-' {
            let mut v = String::new();
            v.push(ch);
            it.next();
            while let Some(&d) = it.peek().filter(|c| c.is_ascii_digit()) {
                v.push(d);
                it.next();
            }
            out.push(Tok::Num(v.parse().map_err(|_| ddl_err(s))?));
        } else if ch.is_alphanumeric() || ch == '_' {
            let mut v = String::new();
            while let Some(&c) = it.peek().filter(|c| c.is_alphanumeric() || **c == '_') {
                v.push(c);
                it.next();
            }
            out.push(Tok::Word(v));
        } else if "<>(),:".contains(ch) {
            out.push(Tok::P(ch));
            it.next();
        } else {
            return Err(ddl_err(s));
        }
    }
    Ok(out)
}

struct DdlParser<'a> {
    toks: &'a [Tok],
    has_annotations: bool,
    i: usize,
}

impl DdlParser<'_> {
    fn err(&self) -> Status {
        Status::invalid_argument(format!(
            "[PARSE_SYNTAX_ERROR] Syntax error in type string at token {}.",
            self.i
        ))
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.i)
    }

    fn eat_p(&mut self, c: char) -> bool {
        let hit = self.peek() == Some(&Tok::P(c));
        self.i += hit as usize;
        hit
    }

    fn expect_p(&mut self, c: char) -> Result<(), Status> {
        if self.eat_p(c) { Ok(()) } else { Err(self.err()) }
    }

    fn eat_word(&mut self, w: &str) -> bool {
        let hit = matches!(self.peek(), Some(Tok::Word(x)) if x.eq_ignore_ascii_case(w));
        self.i += hit as usize;
        hit
    }

    fn num(&mut self) -> Result<i64, Status> {
        match self.peek() {
            Some(Tok::Num(n)) => {
                let n = *n;
                self.i += 1;
                Ok(n)
            }
            _ => Err(self.err()),
        }
    }

    fn ident(&mut self) -> Result<String, Status> {
        match self.peek() {
            Some(Tok::Word(w) | Tok::Quoted(w)) => {
                let w = w.clone();
                self.i += 1;
                Ok(w)
            }
            _ => Err(self.err()),
        }
    }

    /// `name [:] type [NOT NULL] [COMMENT 'text']`, comma separated; `close` ends the list.
    fn fields_until(&mut self, close: Option<char>) -> Result<Vec<Field>, Status> {
        let mut out = vec![];
        if close.is_some_and(|c| self.peek() == Some(&Tok::P(c))) {
            return Ok(out);
        }
        loop {
            let name = self.ident()?;
            self.eat_p(':');
            let ty = self.ty()?;
            let not_null = self.eat_word("NOT");
            if not_null && !self.eat_word("NULL") {
                return Err(self.err());
            }
            let nullable = !not_null;
            if self.eat_word("COMMENT") {
                self.has_annotations = true;
                match self.peek() {
                    Some(Tok::Str(_)) => self.i += 1,
                    _ => return Err(self.err()),
                }
            }
            out.push(Field { name, ty, nullable });
            if !self.eat_p(',') {
                return Ok(out);
            }
        }
    }

    fn fields(&mut self) -> Result<Vec<Field>, Status> {
        self.fields_until(None)
    }

    fn ty(&mut self) -> Result<DataType, Status> {
        use DataType as T;
        let word = match self.peek() {
            Some(Tok::Word(w)) => w.to_ascii_lowercase(),
            _ => return Err(self.err()),
        };
        self.i += 1;
        Ok(match word.as_str() {
            "boolean" => T::Boolean,
            "tinyint" | "byte" => T::Byte,
            "smallint" | "short" => T::Short,
            "int" | "integer" => T::Int,
            "bigint" | "long" => T::Long,
            "float" | "real" => T::Float,
            "double" => T::Double,
            "decimal" | "dec" | "numeric" => {
                if self.eat_p('(') {
                    let p = self.num()?;
                    let s = if self.eat_p(',') { self.num()? } else { 0 };
                    self.expect_p(')')?;
                    if p > 38 {
                        return Err(crate::errors::frontend(
                            crate::errors::SparkExceptionKind::Arithmetic,
                            "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION",
                            [p.to_string(), "38".into()],
                        ));
                    }
                    if p < 1 || !(0..=p).contains(&s) {
                        return Err(Status::invalid_argument(format!("invalid decimal({p},{s})")));
                    }
                    T::Decimal(p as u8, s as i8)
                } else {
                    T::Decimal(10, 0)
                }
            }
            "string" => T::String,
            "varchar" | "char" | "character" => {
                self.has_annotations = true;
                self.expect_p('(')?;
                self.num()?;
                self.expect_p(')')?;
                T::String
            }
            "binary" => T::Binary,
            "date" => T::Date,
            "time" | "interval" | "geography" | "geometry" | "variant" => {
                return Err(crate::unsupported("type", word));
            }
            "timestamp" | "timestamp_ltz" | "timestamp_ntz" if self.eat_p('(') => {
                return Err(crate::unsupported("type", "timestamp precision"));
            }
            "timestamp" | "timestamp_ltz" => T::Timestamp,
            "timestamp_ntz" => T::TimestampNtz,
            "void" => T::Null,
            "array" => {
                self.expect_p('<')?;
                let e = self.ty()?;
                self.expect_p('>')?;
                T::Array(Box::new(e), true)
            }
            "map" => {
                self.expect_p('<')?;
                let k = self.ty()?;
                self.expect_p(',')?;
                let v = self.ty()?;
                self.expect_p('>')?;
                T::Map(Box::new(k), Box::new(v), true)
            }
            "struct" => {
                self.expect_p('<')?;
                let fields = self.fields_until(Some('>'))?;
                self.expect_p('>')?;
                T::Struct(fields)
            }
            _ => {
                return Err(crate::errors::frontend(
                    crate::errors::SparkExceptionKind::Parse,
                    "UNSUPPORTED_DATATYPE",
                    [format!("\"{}\"", word.to_uppercase())],
                ));
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{DataType as T, *};

    fn f(name: &str, ty: T, nullable: bool) -> Field {
        Field { name: name.into(), ty, nullable }
    }

    #[test]
    fn spark_types_missing_from_the_ir_are_numbered() {
        for ddl in [
            "time",
            "time(6)",
            "interval year to month",
            "interval day to second",
            "geography(4326)",
            "geometry",
            "variant",
            "timestamp_ntz(9)",
            "array<variant>",
        ] {
            let status = parse_ddl(ddl).unwrap_err();
            assert!(status.message().contains("[U-type]"), "{ddl}: {status}");
        }
        assert!(parse_ddl("bint").unwrap_err().message().starts_with("[UNSUPPORTED_DATATYPE]"));
    }

    #[test]
    fn ddl_preserves_field_type_errors() {
        for (ddl, condition) in [
            ("a decimal(39,1)", "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION"),
            ("`a`: decimal(39,1)", "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION"),
            ("k int, d variant", "U-type"),
            ("k int, d time", "U-type"),
            ("time without time zone", "U-type"),
            ("timestamp without time zone", "PARSE_SYNTAX_ERROR"),
            ("timestamp with local time zone", "PARSE_SYNTAX_ERROR"),
            ("string collate UTF8_BINARY", "PARSE_SYNTAX_ERROR"),
        ] {
            let err = parse_ddl_type(ddl).unwrap_err();
            assert!(err.message().contains(&format!("[{condition}]")), "{ddl}: {err}");
        }
    }

    #[test]
    fn ddl() {
        assert!(!parse_ddl_type("a int").unwrap().1);
        assert!(parse_ddl_type("a array<varchar(8)>").unwrap().1);
        assert!(parse_ddl_type("a int COMMENT 'x'").unwrap().1);
        for ddl in ["decimal(39,0)", "decimal(1,2)", "array<decimal(10,-1)>"] {
            assert_eq!(parse_ddl(ddl).unwrap_err().code(), tonic::Code::InvalidArgument);
        }
        assert_eq!(parse_ddl("int").unwrap(), T::Int);
        assert_eq!(parse_ddl(" DECIMAL(12, 2) ").unwrap(), T::Decimal(12, 2));
        assert_eq!(parse_ddl("decimal").unwrap(), T::Decimal(10, 0));
        assert_eq!(
            parse_ddl("array<struct<a:int,`b c`: string not null>>").unwrap(),
            T::Array(Box::new(T::Struct(vec![f("a", T::Int, true), f("b c", T::String, false)])), true)
        );
        assert_eq!(
            parse_ddl("map<string, array<long>>").unwrap(),
            T::Map(Box::new(T::String), Box::new(T::Array(Box::new(T::Long), true)), true)
        );
        assert_eq!(
            parse_ddl("a INT, b string NOT NULL COMMENT 'x'").unwrap(),
            T::Struct(vec![f("a", T::Int, true), f("b", T::String, false)])
        );
        assert_eq!(parse_ddl("a: int").unwrap(), T::Struct(vec![f("a", T::Int, true)]));
        assert_eq!(parse_ddl("struct<>").unwrap(), T::Struct(vec![]));
        assert!(parse_ddl("int,").is_err());
        assert!(parse_ddl("array<int").is_err());
        assert!(parse_ddl("foo").is_err());
    }

    #[test]
    fn backticks_must_enclose_a_whole_name_component() {
        assert_eq!(split_name("db.`a.b`.c").unwrap(), ["db", "a.b", "c"]);
        assert_eq!(split_name("a.`b``c`").unwrap(), ["a", "b`c"]);
        for name in ["`a", "ma`in`.orders", "main.`ord`ers"] {
            assert_eq!(split_name(name).unwrap_err().code(), tonic::Code::InvalidArgument, "{name}");
        }
    }
}

// Drain a tree without recursively dropping its boxes, including deep trees
// rejected by a depth check before analysis consumed them.
impl Drop for Plan {
    fn drop(&mut self) {
        let mut pending = vec![];
        let detach = |node: &mut Node, pending: &mut Vec<Plan>| {
            let leaf = || Plan::new(Node::Empty { one_row: false });
            let mut take = |p: &mut Box<Plan>| pending.push(std::mem::replace(&mut **p, leaf()));
            match node {
                Node::Range { .. }
                | Node::LocalRelation { .. }
                | Node::Table { .. }
                | Node::Files(_)
                | Node::TableFunction { .. }
                | Node::Empty { .. }
                | Node::Values(_)
                | Node::Project { input: None, .. } => {}
                Node::Project { input: Some(input), .. }
                | Node::LateralView { input, .. }
                | Node::RepartitionByColumn { input, .. }
                | Node::Filter { input, .. }
                | Node::Qualify { input, .. }
                | Node::Limit { input, .. }
                | Node::Sort { input, .. }
                | Node::Aggregate { input, .. }
                | Node::Distinct { input, .. }
                | Node::Alias { input, .. }
                | Node::View { input, .. }
                | Node::ToDf { input, .. }
                | Node::Rename { input, .. }
                | Node::Drop { input, .. }
                | Node::WithColumns { input, .. } => take(input),
                Node::Join { left, right, .. } | Node::SetOp { left, right, .. } => {
                    take(left);
                    take(right);
                }
                Node::WithCtes { input, ctes } => {
                    take(input);
                    pending.extend(ctes.drain(..).map(|(_, p)| p));
                }
            }
        };
        detach(&mut self.node, &mut pending);
        while let Some(mut plan) = pending.pop() {
            detach(&mut plan.node, &mut pending);
        }
    }
}
