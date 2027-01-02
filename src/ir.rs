//! Unresolved Spark plans from `from_proto` and `from_sql`. The analyzer binds
//! names and types and rejects unsupported shapes before SQL emission.

use tonic::Status;

/// Spark ANSI year-month interval boundary fields (`YearMonthIntervalType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum YearMonthField {
    Year = 0,
    Month = 1,
}

impl YearMonthField {
    pub fn from_proto(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Year),
            1 => Some(Self::Month),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Year => "year",
            Self::Month => "month",
        }
    }
}

/// Spark ANSI day-time interval boundary fields (`DayTimeIntervalType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum DayTimeField {
    Day = 0,
    Hour = 1,
    Minute = 2,
    Second = 3,
}

impl DayTimeField {
    pub fn from_proto(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Day),
            1 => Some(Self::Hour),
            2 => Some(Self::Minute),
            3 => Some(Self::Second),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Day => "day",
            Self::Hour => "hour",
            Self::Minute => "minute",
            Self::Second => "second",
        }
    }
}

/// A Spark 4.3.0 collation whose name resolves without the ICU locale table: the four UTF8
/// collations and the `UNICODE` (ICU root locale) family. Only `Utf8Binary` and
/// `Utf8BinaryRtrim` have an execution path; the others are metadata tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Collation {
    /// An explicit `UTF8_BINARY`. Spark compares it equal to the default `STRING` but prints
    /// `string collate UTF8_BINARY` and sends the name over Connect.
    Utf8Binary,
    Utf8BinaryRtrim,
    Utf8Lcase,
    Utf8LcaseRtrim,
    Unicode { ci: bool, ai: bool, rtrim: bool },
}

/// Spark `CollationFactory.collationInvalidNameException` (a `SparkException`).
fn collation_invalid_name(name: &str, proposals: String) -> Status {
    crate::errors::frontend(
        crate::errors::SparkExceptionKind::SparkException,
        "COLLATION_INVALID_NAME",
        [name.to_string(), proposals],
    )
}

fn levenshtein(a: &[u8], b: &[u8]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let next = (diagonal + usize::from(x != y)).min(row[j] + 1).min(row[j + 1] + 1);
            diagonal = std::mem::replace(&mut row[j + 1], next);
        }
    }
    row[b.len()]
}

impl Collation {
    /// Spark's normalized collation name (`CollationSpec.normalizedCollationName`).
    pub fn name(self) -> String {
        match self {
            Self::Utf8Binary => "UTF8_BINARY".into(),
            Self::Utf8BinaryRtrim => "UTF8_BINARY_RTRIM".into(),
            Self::Utf8Lcase => "UTF8_LCASE".into(),
            Self::Utf8LcaseRtrim => "UTF8_LCASE_RTRIM".into(),
            Self::Unicode { ci, ai, rtrim } => format!(
                "UNICODE{}{}{}",
                if ci { "_CI" } else { "" },
                if ai { "_AI" } else { "" },
                if rtrim { "_RTRIM" } else { "" }
            ),
        }
    }

    /// Spark `CollationFactory.resolveFullyQualifiedName` followed by `collationNameToId`:
    /// one part, or `SYSTEM.BUILTIN.<name>` in any case.
    pub fn resolve(parts: &[String]) -> Result<Self, Status> {
        // Java's `equalsIgnoreCase` and `toUpperCase` fold some non-ASCII letters to ASCII.
        if parts.iter().any(|p| !p.is_ascii()) {
            return Err(crate::unsupported("collation", "non-ASCII collation name"));
        }
        match parts {
            [name] => Self::by_name(name),
            [catalog, schema, name]
                if catalog.eq_ignore_ascii_case("SYSTEM") && schema.eq_ignore_ascii_case("BUILTIN") =>
            {
                Self::by_name(name)
            }
            _ => Self::invalid(parts.last().map_or("", String::as_str)),
        }
    }

    /// Spark `CollationFactory.collationNameToId` for one case-insensitive name.
    pub fn by_name(name: &str) -> Result<Self, Status> {
        if !name.is_ascii() {
            return Err(crate::unsupported("collation", "non-ASCII collation name"));
        }
        let upper = name.to_ascii_uppercase();
        if upper.starts_with("UTF8_") {
            return match upper.as_str() {
                "UTF8_BINARY" => Ok(Self::Utf8Binary),
                "UTF8_BINARY_RTRIM" => Ok(Self::Utf8BinaryRtrim),
                "UTF8_LCASE" => Ok(Self::Utf8Lcase),
                "UTF8_LCASE_RTRIM" => Ok(Self::Utf8LcaseRtrim),
                _ => Self::invalid(name),
            };
        }
        // `UNICODE` is the longest locale name any name starting with it can match, so the
        // specifiers after it decide validity without the ICU locale table.
        let Some(rest) = upper.strip_prefix("UNICODE") else {
            return Err(crate::unsupported("collation", "ICU locale collation name"));
        };
        if rest.is_empty() {
            return Ok(Self::Unicode { ci: false, ai: false, rtrim: false });
        }
        let Some(rest) = rest.strip_prefix('_') else {
            return Self::invalid(name);
        };
        // Java `String.split` on an underscore: an empty input is one empty specifier, and trailing empty
        // specifiers are dropped.
        let mut specifiers: Vec<&str> = rest.split('_').collect();
        while specifiers.len() > 1 && specifiers.last() == Some(&"") {
            specifiers.pop();
        }
        if !rest.is_empty() && specifiers == [""] {
            specifiers.clear();
        }
        let (mut case, mut accent, mut rtrim) = (None, None, false);
        for specifier in specifiers {
            let slot = match specifier {
                "CI" | "CS" => &mut case,
                "AI" | "AS" => &mut accent,
                "RTRIM" if !rtrim => {
                    rtrim = true;
                    continue;
                }
                _ => return Self::invalid(name),
            };
            if slot.replace(specifier).is_some() {
                return Self::invalid(name);
            }
        }
        Ok(Self::Unicode { ci: case == Some("CI"), ai: accent == Some("AI"), rtrim })
    }

    /// Spark `CollationFactory.getClosestSuggestionsOnInvalidName`. Only a name that starts
    /// with a case-sensitive `UTF8_` draws its proposals from the two UTF8 names; every other
    /// name needs the ICU locale table, which is not modeled.
    fn invalid(name: &str) -> Result<Self, Status> {
        if !name.starts_with("UTF8_") {
            return Err(crate::unsupported("collation", "invalid collation name whose proposals need the ICU locales"));
        }
        let upper = name.to_ascii_uppercase();
        let mut root = upper.as_str();
        let mut rtrim = "";
        while let Some(stripped) = root.strip_suffix("_RTRIM") {
            root = stripped;
            rtrim = "_RTRIM";
        }
        let mut roots = ["UTF8_BINARY", "UTF8_LCASE"];
        // `Arrays.sort` is stable.
        roots.sort_by_key(|r| levenshtein(r.as_bytes(), root.as_bytes()));
        let second = format!("{}{rtrim}", roots[1]);
        if levenshtein(second.as_bytes(), upper.as_bytes()) < 3 {
            // Spark then reads a third root name that does not exist.
            return Err(crate::unsupported("collation", "invalid collation name with two close proposals"));
        }
        Err(collation_invalid_name(name, format!("{}{rtrim}", roots[0])))
    }
}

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
    /// `STRING COLLATE <name>`: a `StringType` with an explicit collation. The value is the
    /// same UTF-8 text as `String`.
    CollatedString(Collation),
    Binary,
    Date,
    /// TIMESTAMP (session time zone, Spark's TimestampType).
    Timestamp,
    TimestampNtz,
    /// ANSI year-month interval; invariant: `start <= end`.
    YearMonthInterval(YearMonthField, YearMonthField),
    /// ANSI day-time interval; invariant: `start <= end`.
    DayTimeInterval(DayTimeField, DayTimeField),
    /// Spark `TimeType(precision)`; invariant: `precision <= 9` (default 6).
    Time(u8),
    /// Spark `CalendarIntervalType` (bare `INTERVAL`): months, days and microseconds.
    CalendarInterval,
    /// Spark `TimestampNTZNanosType(p)` (`ntz`) or `TimestampLTZNanosType(p)`; invariant:
    /// `7 <= precision <= 9`. Precision 6 is `Timestamp` / `TimestampNtz`.
    TimestampNanos { precision: u8, ntz: bool },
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
    /// ANSI year-month interval (signed months).
    YearMonthInterval {
        months: i32,
        start: YearMonthField,
        end: YearMonthField,
    },
    /// ANSI day-time interval (signed microseconds).
    DayTimeInterval {
        micros: i64,
        start: DayTimeField,
        end: DayTimeField,
    },
    /// Time of day (nanoseconds since midnight in `[0, 86_400_000_000_000)`).
    Time {
        nanos: i64,
        precision: u8,
    },
    /// Spark `CalendarInterval`: the three fields are independent and never normalized.
    CalendarInterval {
        months: i32,
        days: i32,
        micros: i64,
    },
    /// Nanoseconds since the epoch: a UTC instant (LTZ) or a wall clock (`ntz`), already
    /// floored to `precision` (`7..=9`).
    TimestampNanos {
        nanos: i128,
        precision: u8,
        ntz: bool,
    },
    /// SQL LTZ wall time in nanoseconds before binding the session zone.
    LocalTimestampNanos {
        nanos: i128,
        precision: u8,
    },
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
            (
                YearMonthInterval { months: m1, start: s1, end: e1 },
                YearMonthInterval { months: m2, start: s2, end: e2 },
            ) => (m1, s1, e1) == (m2, s2, e2),
            (
                DayTimeInterval { micros: m1, start: s1, end: e1 },
                DayTimeInterval { micros: m2, start: s2, end: e2 },
            ) => (m1, s1, e1) == (m2, s2, e2),
            (Time { nanos: n1, precision: p1 }, Time { nanos: n2, precision: p2 }) => {
                (n1, p1) == (n2, p2)
            }
            (
                CalendarInterval { months: m1, days: d1, micros: u1 },
                CalendarInterval { months: m2, days: d2, micros: u2 },
            ) => (m1, d1, u1) == (m2, d2, u2),
            (
                TimestampNanos { nanos: n1, precision: p1, ntz: z1 },
                TimestampNanos { nanos: n2, precision: p2, ntz: z2 },
            ) => (n1, p1, z1) == (n2, p2, z2),
            (LocalTimestampNanos { nanos: n1, precision: p1 }, LocalTimestampNanos { nanos: n2, precision: p2 }) => {
                (n1, p1) == (n2, p2)
            }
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
    /// `x -> body` or `(x, y) -> body`, an argument of a higher-order function.
    Lambda {
        params: Vec<String>,
        body: Box<Expr>,
        /// From a Connect `LambdaFunction` message rather than SQL text. Spark prints the
        /// operators of the two differently while the lambda is unresolved.
        connect: bool,
    },
    /// Spark's `UnresolvedNamedLambdaVariable`: the first part names a lambda parameter in
    /// scope and the rest are nested fields; otherwise the whole name is a column.
    LambdaVar(Vec<String>),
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
    let mut p = DdlParser { toks: &toks, i: 0, has_annotations: false, depth: 0 };
    // A field starts with a name followed by ':' or its type. Once that
    // prefix is present, report errors in the field type at their source.
    let ty = match toks.as_slice() {
        // Multi-word standalone Spark types (INTERVAL <unit> [TO <unit>],
        // TIME/TIMESTAMP WITH|WITHOUT TIME ZONE, STRING/CHAR/VARCHAR/CHARACTER COLLATE ...,
        // CHARACTER VARYING, DOUBLE PRECISION).
        [Tok::Word(t), Tok::Word(w), ..]
            if (t.eq_ignore_ascii_case("interval")
                && matches!(
                    w.to_ascii_lowercase().as_str(),
                    "year" | "month" | "day" | "hour" | "minute" | "second"
                ))
                || ((t.eq_ignore_ascii_case("time") || t.eq_ignore_ascii_case("timestamp"))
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
    /// Value, a leading `-`, and the text as written.
    Num(i64, bool, String),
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
            let neg = ch == '-';
            let mut v = String::new();
            v.push(ch);
            it.next();
            while let Some(&d) = it.peek().filter(|c| c.is_ascii_digit()) {
                v.push(d);
                it.next();
            }
            out.push(Tok::Num(v.parse().map_err(|_| ddl_err(s))?, neg, v));
        } else if ch.is_alphanumeric() || ch == '_' {
            let mut v = String::new();
            while let Some(&c) = it.peek().filter(|c| c.is_alphanumeric() || **c == '_') {
                v.push(c);
                it.next();
            }
            out.push(Tok::Word(v));
        } else if "<>(),:.".contains(ch) {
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
    depth: usize,
}

impl DdlParser<'_> {
    fn err(&self) -> Status {
        Status::invalid_argument(format!(
            "[PARSE_SYNTAX_ERROR] Syntax error in type string at token {}.",
            self.i
        ))
    }

    fn spark_syntax_err(&self, near: &str) -> Status {
        crate::errors::frontend(
            crate::errors::SparkExceptionKind::Parse,
            "PARSE_SYNTAX_ERROR",
            [format!("'{near}'"), String::new()],
        )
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
            Some(Tok::Num(n, _, _)) => {
                let n = *n;
                self.i += 1;
                Ok(n)
            }
            _ => Err(self.err()),
        }
    }

    /// Spark grammar `INTEGER_VALUE : DIGIT+` (rejects leading `-`, including `-0`).
    fn unsigned_num(&mut self) -> Result<i64, Status> {
        self.unsigned_num_text().map(|(n, _)| n)
    }

    /// `unsigned_num` and its text as written (Spark reports `010`, not `10`).
    fn unsigned_num_text(&mut self) -> Result<(i64, String), Status> {
        match self.peek() {
            Some(Tok::Num(n, false, text)) => {
                let out = (*n, text.clone());
                self.i += 1;
                Ok(out)
            }
            Some(Tok::Num(_, true, _)) => Err(self.spark_syntax_err("-")),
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

    /// Parses one type; nesting is bounded so a hostile type string cannot exhaust the stack.
    fn ty(&mut self) -> Result<DataType, Status> {
        const MAX_TYPE_DEPTH: usize = 128;
        if self.depth >= MAX_TYPE_DEPTH {
            return Err(crate::unsupported("type", "type nesting deeper than 128 levels"));
        }
        self.depth += 1;
        let parsed = self.ty_unguarded();
        self.depth -= 1;
        parsed
    }

    fn ty_unguarded(&mut self) -> Result<DataType, Status> {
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
            "string" => {
                if self.eat_word("COLLATE") {
                    // `collateClause: COLLATE multipartIdentifier`.
                    let mut parts = vec![self.ident()?];
                    while self.eat_p('.') {
                        parts.push(self.ident()?);
                    }
                    T::CollatedString(Collation::resolve(&parts)?)
                } else {
                    T::String
                }
            }
            "varchar" | "char" | "character" => {
                self.has_annotations = true;
                self.expect_p('(')?;
                self.num()?;
                self.expect_p(')')?;
                if self.eat_word("COLLATE") {
                    return Err(crate::unsupported("collation", "collated CHAR or VARCHAR type"));
                }
                T::String
            }
            "binary" => T::Binary,
            "date" => T::Date,
            "time" => {
                let precision = if self.eat_p('(') {
                    let p = self.unsigned_num()?;
                    self.expect_p(')')?;
                    if !(0..=9).contains(&p) {
                        return Err(crate::errors::frontend(
                            crate::errors::SparkExceptionKind::SparkException,
                            "UNSUPPORTED_TIME_PRECISION",
                            [p.to_string()],
                        ));
                    }
                    p as u8
                } else {
                    6
                };
                if self.eat_word("WITHOUT") {
                    if !self.eat_word("TIME") || !self.eat_word("ZONE") {
                        return Err(self.err());
                    }
                } else if self.eat_word("WITH") {
                    return Err(self.spark_syntax_err("with"));
                }
                T::Time(precision)
            }
            "interval" => {
                // Spark 4.3.0 SqlBaseParser.g4:1609-1611:
                //   INTERVAL (fromYearMonth=(YEAR|MONTH) (TO to=MONTH)?
                //           | fromDayTime=(DAY|HOUR|MINUTE|SECOND) (TO to=(HOUR|MINUTE|SECOND))?)?
                // Tokens outside the grammar's `to` set (e.g. MONTH TO YEAR, YEAR TO SECOND,
                // SECOND TO DAY) are PARSE_SYNTAX_ERROR; grammar-valid pairs with end <= start
                // (e.g. MONTH TO MONTH, MINUTE TO HOUR) fail in AstBuilder with
                // INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION.
                let next_word = match self.peek() {
                    Some(Tok::Word(w)) => Some(w.to_ascii_lowercase()),
                    _ => None,
                };
                let parse_ym = |w: &str| match w {
                    "year" => Some(YearMonthField::Year),
                    "month" => Some(YearMonthField::Month),
                    _ => None,
                };
                let parse_dt = |w: &str| match w {
                    "day" => Some(DayTimeField::Day),
                    "hour" => Some(DayTimeField::Hour),
                    "minute" => Some(DayTimeField::Minute),
                    "second" => Some(DayTimeField::Second),
                    _ => None,
                };
                let bad_from_to = |from: &str, to: &str| {
                    crate::errors::frontend(
                        crate::errors::SparkExceptionKind::Parse,
                        "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION",
                        [String::new(), from.to_string(), to.to_string()],
                    )
                };
                match next_word.as_deref() {
                    Some(w) if parse_ym(w).is_some() => {
                        let start = parse_ym(w).unwrap();
                        let start_str = w.to_string();
                        self.i += 1;
                        if self.eat_word("TO") {
                            let end_word = match self.peek() {
                                Some(Tok::Word(ew)) => ew.to_ascii_lowercase(),
                                _ => return Err(self.spark_syntax_err("to")),
                            };
                            if end_word != "month" {
                                return Err(self.spark_syntax_err("to"));
                            }
                            self.i += 1;
                            let end = YearMonthField::Month;
                            if end <= start {
                                return Err(bad_from_to(&start_str, &end_word));
                            }
                            T::YearMonthInterval(start, end)
                        } else {
                            T::YearMonthInterval(start, start)
                        }
                    }
                    Some(w) if parse_dt(w).is_some() => {
                        let start = parse_dt(w).unwrap();
                        let start_str = w.to_string();
                        self.i += 1;
                        if self.eat_word("TO") {
                            let end_word = match self.peek() {
                                Some(Tok::Word(ew)) => ew.to_ascii_lowercase(),
                                _ => return Err(self.spark_syntax_err("to")),
                            };
                            let end = match end_word.as_str() {
                                "hour" => DayTimeField::Hour,
                                "minute" => DayTimeField::Minute,
                                "second" => DayTimeField::Second,
                                _ => return Err(self.spark_syntax_err("to")),
                            };
                            self.i += 1;
                            if end <= start {
                                return Err(bad_from_to(&start_str, &end_word));
                            }
                            T::DayTimeInterval(start, end)
                        } else {
                            T::DayTimeInterval(start, start)
                        }
                    }
                    // No qualifier: Spark `CalendarIntervalType`.
                    _ => T::CalendarInterval,
                }
            }
            "geography" | "geometry" | "variant" => {
                return Err(crate::unsupported("type", word));
            }
            "timestamp" | "timestamp_ltz" | "timestamp_ntz" => {
                // DataTypeAstBuilder.scala:354-389: `TIMESTAMP` takes an optional
                // `WITH LOCAL TIME ZONE` / `WITHOUT TIME ZONE`, else `spark.sql.timestampType`
                // (always TIMESTAMP_LTZ here).
                let precision = if self.eat_p('(') {
                    let p = self.unsigned_num_text()?;
                    self.expect_p(')')?;
                    Some(p)
                } else {
                    None
                };
                let mut ntz = word == "timestamp_ntz";
                if word == "timestamp" {
                    if self.eat_word("WITHOUT") {
                        if !self.eat_word("TIME") || !self.eat_word("ZONE") {
                            return Err(self.err());
                        }
                        ntz = true;
                    } else if self.eat_word("WITH") {
                        if !self.eat_word("LOCAL") || !self.eat_word("TIME") || !self.eat_word("ZONE") {
                            return Err(self.err());
                        }
                    }
                }
                timestamp_type(precision.as_ref().map(|(p, text)| (*p, text.as_str())), ntz)?
            }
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

thread_local! {
    static TIMESTAMP_NANOS_FLAG: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with `spark.sql.timestampNanosTypes.enabled` known to the type parser, as Spark's
/// `DataTypeAstBuilder` knows it: with the flag off, the first nanosecond type parsed raises
/// `FEATURE_NOT_ENABLED` after its own precision check and before any later parse or analysis
/// error. Outside `f` (and for plans built without SQL text) the analyzer raises it instead.
pub fn with_timestamp_nanos_flag<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    // Restores the outer value when `f` is done, including on unwind.
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TIMESTAMP_NANOS_FLAG.set(self.0);
        }
    }
    let _reset = Reset(TIMESTAMP_NANOS_FLAG.replace(Some(enabled)));
    f()
}

/// `DataTypeErrors.timestampNanosTypesNotEnabledError`.
pub(crate) fn timestamp_nanos_not_enabled() -> Status {
    crate::errors::frontend(
        crate::errors::SparkExceptionKind::SparkException,
        "FEATURE_NOT_ENABLED",
        [
            "Nanosecond-precision timestamp types".to_string(),
            "spark.sql.timestampNanosTypes.enabled".to_string(),
            "true".to_string(),
        ],
    )
}

/// `DataTypeAstBuilder.parseTimestamp{Ltz,Ntz}NanosPrecision`, given the precision and its text
/// as written: 6 is the microsecond type, anything outside `7..=9` is
/// `INVALID_TIMESTAMP_PRECISION` whatever the preview flag says, and then the flag is checked
/// when it is known (see `with_timestamp_nanos_flag`).
pub(crate) fn timestamp_type(precision: Option<(i64, &str)>, ntz: bool) -> Result<DataType, Status> {
    Ok(match precision {
        None | Some((6, _)) if ntz => DataType::TimestampNtz,
        None | Some((6, _)) => DataType::Timestamp,
        Some((p @ 7..=9, _)) => {
            if TIMESTAMP_NANOS_FLAG.get() == Some(false) {
                return Err(timestamp_nanos_not_enabled());
            }
            DataType::TimestampNanos { precision: p as u8, ntz }
        }
        Some((_, text)) => {
            return Err(crate::errors::frontend(
                crate::errors::SparkExceptionKind::SparkException,
                "INVALID_TIMESTAMP_PRECISION",
                [text.to_string(), if ntz { "TIMESTAMP_NTZ" } else { "TIMESTAMP_LTZ" }.into()],
            ));
        }
    })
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
            "geography(4326)",
            "geometry",
            "variant",
            "array<variant>",
        ] {
            let status = parse_ddl(ddl).unwrap_err();
            assert!(status.message().contains("[U-type]"), "{ddl}: {status}");
        }
        assert!(parse_ddl("bint").unwrap_err().message().starts_with("[UNSUPPORTED_DATATYPE]"));

        // A bare INTERVAL is Spark's CalendarIntervalType.
        assert_eq!(parse_ddl("interval").unwrap(), T::CalendarInterval);
        assert_eq!(parse_ddl("INTERVAL").unwrap(), T::CalendarInterval);

        // Wave 0 temporal DDL types
        assert_eq!(parse_ddl("time").unwrap(), T::Time(6));
        assert_eq!(parse_ddl("TIME(0)").unwrap(), T::Time(0));
        assert_eq!(parse_ddl("time(9)").unwrap(), T::Time(9));
        assert_eq!(parse_ddl("TIME(3) WITHOUT TIME ZONE").unwrap(), T::Time(3));
        assert_eq!(parse_ddl("TIME WITHOUT TIME ZONE").unwrap(), T::Time(6));
        assert_eq!(
            parse_ddl("interval year").unwrap(),
            T::YearMonthInterval(YearMonthField::Year, YearMonthField::Year)
        );
        assert_eq!(
            parse_ddl("interval month").unwrap(),
            T::YearMonthInterval(YearMonthField::Month, YearMonthField::Month)
        );
        assert_eq!(
            parse_ddl("interval year to month").unwrap(),
            T::YearMonthInterval(YearMonthField::Year, YearMonthField::Month)
        );
        assert_eq!(
            parse_ddl("interval day to second").unwrap(),
            T::DayTimeInterval(DayTimeField::Day, DayTimeField::Second)
        );
        assert_eq!(
            parse_ddl("interval hour to minute").unwrap(),
            T::DayTimeInterval(DayTimeField::Hour, DayTimeField::Minute)
        );
        assert_eq!(
            parse_ddl("a interval year to month, b time(3)").unwrap(),
            T::Struct(vec![
                f("a", T::YearMonthInterval(YearMonthField::Year, YearMonthField::Month), true),
                f("b", T::Time(3), true),
            ])
        );
        assert!(
            parse_ddl("time(10)").unwrap_err().message().contains("UNSUPPORTED_TIME_PRECISION")
        );
        // Grammar-rejected forms in Spark 4.3.0 SqlBaseParser.g4 -> PARSE_SYNTAX_ERROR
        for syntax_bad in [
            "time(-0)",
            "time(-1)",
            "interval month to year",
            "interval year to second",
            "interval second to day",
            "interval minute to day",
        ] {
            let err = parse_ddl(syntax_bad).unwrap_err();
            assert!(
                err.message().contains("[PARSE_SYNTAX_ERROR]"),
                "{syntax_bad}: expected PARSE_SYNTAX_ERROR, got {err}"
            );
        }
        // Grammar-accepted but AstBuilder-rejected reversed/equal from-to pairs
        for ast_bad in ["interval month to month", "interval minute to hour", "interval second to hour"] {
            let err = parse_ddl(ast_bad).unwrap_err();
            assert!(
                err.message().contains("INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION"),
                "{ast_bad}: expected UNSUPPORTED_FROM_TO_EXPRESSION, got {err}"
            );
        }
    }

    #[test]
    fn ddl_preserves_field_type_errors() {
        for (ddl, condition) in [
            ("a decimal(39,1)", "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION"),
            ("`a`: decimal(39,1)", "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION"),
            ("k int, d variant", "U-type"),
            ("k int, d time(10)", "UNSUPPORTED_TIME_PRECISION"),
            ("time with time zone", "PARSE_SYNTAX_ERROR"),
            ("timestamp with time zone", "PARSE_SYNTAX_ERROR"),
            ("a timestamp(-1)", "PARSE_SYNTAX_ERROR"),
            ("a timestamp(10)", "INVALID_TIMESTAMP_PRECISION"),
            ("a timestamp_ltz(5)", "INVALID_TIMESTAMP_PRECISION"),
            ("string collate", "PARSE_SYNTAX_ERROR"),
            ("string collate UTF8_BS", "COLLATION_INVALID_NAME"),
            ("string collate en_US", "U-collation"),
            ("a char(3) collate UTF8_LCASE", "U-collation"),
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
        // Spark 4.3.0 `DataType.fromDDL`; precision 6 is the microsecond type.
        for (ddl, ty) in [
            ("timestamp with local time zone", T::Timestamp),
            ("timestamp without time zone", T::TimestampNtz),
            ("timestamp(6)", T::Timestamp),
            ("timestamp_ntz(6)", T::TimestampNtz),
            ("timestamp(9) with local time zone", T::TimestampNanos { precision: 9, ntz: false }),
            ("timestamp(8) without time zone", T::TimestampNanos { precision: 8, ntz: true }),
            ("timestamp_ltz(7)", T::TimestampNanos { precision: 7, ntz: false }),
        ] {
            assert_eq!(parse_ddl(ddl).unwrap(), ty, "{ddl}");
        }
        assert_eq!(
            parse_ddl("a timestamp_ntz(9)").unwrap(),
            T::Struct(vec![f("a", T::TimestampNanos { precision: 9, ntz: true }, true)])
        );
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
