//! Resolved read stages. Each input feeds a sequence of unary operators. An id denotes
//! one definition; several output positions can refer to the same definition.
use crate::ir::{DataType as T, Literal};
use crate::scalar::{Bound, Test};
use std::{collections::HashSet, sync::Arc};
use tonic::Status;

pub type Id = u32;
pub type CteId = u32;
pub type Result<A> = std::result::Result<A, Status>;
pub type Items = Vec<(Id, Expr)>;

#[derive(Clone, Debug, PartialEq)]
pub struct Attr {
    pub id: Id,
    pub name: String,
    pub ty: T,
    pub nullable: bool,
    pub qualifier: Option<String>,
}

impl Attr {
    pub fn reference(&self) -> Expr {
        Expr { kind: Kind::Ref(self.id), ty: self.ty.clone(), nullable: self.nullable }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Ansi,
    Legacy,
    Try,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ctx {
    pub mode: Mode,
    pub tz: Arc<str>,
    // The query's single current instant (ComputeCurrentTime), in microseconds.
    pub now: i64,
    // spark.sql.legacy.sizeOfNull, effective only with ANSI off.
    pub legacy_size_of_null: bool,
    // spark.sql.mapKeyDedupPolicy == "LAST_WIN" (default: false -> "EXCEPTION").
    pub map_key_dedup_last_win: bool,
    // spark.sql.optimizer.insertMapSortInDistinctAggregates.enabled (default: true).
    pub insert_map_sort_in_distinct_aggregates: bool,
    // spark.sql.legacy.negativeIndexInArrayInsert (default: false).
    pub legacy_negative_index_in_array_insert: bool,
    // spark.sql.timeType.enabled (default: true, matching Spark testing mode / Golden).
    pub time_type_enabled: bool,
    // spark.sql.timestampNanosTypes.enabled (default: false, Spark's production default).
    pub timestamp_nanos_enabled: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: Kind,
    pub ty: T,
    pub nullable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Ref(Id),
    OuterRef {
        depth: u32,
        id: Id,
    },
    Lit(Literal),
    Call(Arc<Bound>, Vec<Expr>),
    // Analysis only. The body references the typed definition by its fresh id.
    With(Id, Box<Expr>, Box<Expr>),
    // The guard condition is an atom from an earlier evaluation step.
    Guard(Id, Test, Box<Expr>),
    ScalarSubquery {
        subquery: Box<Stage>,
        outer_refs: Vec<Id>,
        body_fallible: bool,
    },
    Exists {
        subquery: Box<Stage>,
        negated: bool,
        outer_refs: Vec<Id>,
        body_fallible: bool,
    },
    InSubquery {
        expr: Box<Expr>,
        subquery: Box<Stage>,
        negated: bool,
        outer_refs: Vec<Id>,
        body_fallible: bool,
    },
}

impl Expr {
    pub fn lit(l: Literal) -> Result<Self> {
        let value = crate::types::literal(&l)?;
        Ok(Self { kind: Kind::Lit(l), ty: value.ty, nullable: value.nullable })
    }
    pub fn null(ty: T) -> Self {
        Self { kind: Kind::Lit(Literal::Null(ty.clone())), ty, nullable: true }
    }
    pub fn id(&self) -> Option<Id> {
        if let Kind::Ref(id) = self.kind { Some(id) } else { None }
    }
    pub fn atom(&self) -> bool {
        matches!(self.kind, Kind::Ref(_) | Kind::Lit(_))
    }
    pub fn call(&self, id: crate::scalar::Func) -> Option<&[Expr]> {
        match &self.kind {
            Kind::Call(f, a) if f.def.id == id => Some(a),
            _ => None,
        }
    }
    pub fn any(&self, check: fn(&Bound) -> bool) -> bool {
        match &self.kind {
            Kind::Call(b, a) => check(b) || a.iter().any(|e| e.any(check)),
            Kind::With(_, c, x) => c.any(check) || x.any(check),
            Kind::Guard(_, _, x) => x.any(check),
            Kind::InSubquery { expr, .. } => expr.any(check),
            Kind::Ref(_)
            | Kind::OuterRef { .. }
            | Kind::Lit(_)
            | Kind::ScalarSubquery { .. }
            | Kind::Exists { .. } => false,
        }
    }
    pub fn has_subquery(&self) -> bool {
        match &self.kind {
            Kind::ScalarSubquery { .. } | Kind::Exists { .. } | Kind::InSubquery { .. } => true,
            Kind::Call(_, a) => a.iter().any(Self::has_subquery),
            Kind::With(_, c, x) => c.has_subquery() || x.has_subquery(),
            Kind::Guard(_, _, x) => x.has_subquery(),
            Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => false,
        }
    }
    // A reference can depend on a draw (Fact::volatile) without evaluating one.
    pub fn produces_draw(&self) -> bool {
        self.any(|b| b.def.stability == crate::scalar::Stability::Volatile)
    }
    pub fn fallible(&self) -> bool {
        fn walk(e: &Expr) -> bool {
            match &e.kind {
                Kind::Call(b, a) => b.fallible || a.iter().any(walk),
                Kind::With(_, c, x) => walk(c) || walk(x),
                Kind::Guard(_, _, x) => walk(x),
                Kind::InSubquery { expr, body_fallible, .. } => *body_fallible || walk(expr),
                Kind::ScalarSubquery { subquery, body_fallible, .. } => {
                    *body_fallible || !stage_at_most_one_row(subquery)
                }
                Kind::Exists { body_fallible, .. } => *body_fallible,
                Kind::Ref(_) | Kind::OuterRef { .. } | Kind::Lit(_) => false,
            }
        }
        walk(self)
    }
    pub fn foldable(&self) -> bool {
        fn scoped(e: &Expr, constants: &mut Vec<Id>) -> bool {
            match &e.kind {
                Kind::Lit(_) => true,
                Kind::Ref(id) => constants.contains(id),
                Kind::Call(b, _) if constants.is_empty() => b.foldable,
                Kind::Call(b, args) => b.def.can_fold && args.iter().all(|a| scoped(a, constants)),
                Kind::With(id, value, body) if scoped(value, constants) => {
                    constants.push(*id);
                    let result = scoped(body, constants);
                    constants.pop();
                    result
                }
                _ => false,
            }
        }
        scoped(self, &mut Vec::new())
    }
    /// Foldability as Spark's analyzer sees it when it checks a constant-only argument: a
    /// function it keeps non-foldable until optimization, anywhere inside, makes the
    /// expression non-foldable there.
    pub fn spark_foldable(&self) -> bool {
        self.foldable() && self.spark_fold() == crate::scalar::SparkFold::Plain
    }
    /// A column, outer reference, subquery or draw: never foldable in Spark.
    pub fn row_dependent(&self) -> bool {
        fn walk(e: &Expr, scoped: &mut Vec<Id>) -> bool {
            match &e.kind {
                Kind::Lit(_) => false,
                Kind::Ref(id) => !scoped.contains(id),
                Kind::Call(b, a) => {
                    b.def.stability == crate::scalar::Stability::Volatile || a.iter().any(|x| walk(x, scoped))
                }
                Kind::With(id, value, body) => {
                    walk(value, scoped) || {
                        scoped.push(*id);
                        let r = walk(body, scoped);
                        scoped.pop();
                        r
                    }
                }
                Kind::Guard(id, _, x) => !scoped.contains(id) || walk(x, scoped),
                Kind::OuterRef { .. } | Kind::ScalarSubquery { .. } | Kind::Exists { .. } | Kind::InSubquery { .. } => {
                    true
                }
            }
        }
        walk(self, &mut Vec::new())
    }
    /// Whether Spark's `ConstantFolding` evaluates `self` before any rule that could drop a
    /// part of it. Unlike `foldable`, this does not depend on which calls Goose can fold
    /// (`can_fold`): every call over constants counts, except the ones Spark keeps
    /// non-foldable (`raise_error`, a draw, a call it defers until optimization).
    pub fn spark_constant(&self) -> bool {
        !self.row_dependent()
            && self.spark_fold() == crate::scalar::SparkFold::Plain
            && !self.any(|b| b.def.id == crate::scalar::Func::RaiseError)
    }
    /// The strongest deferral mark anywhere inside.
    pub fn spark_fold(&self) -> crate::scalar::SparkFold {
        use crate::scalar::SparkFold;
        if self.any(|b| b.spark_fold == SparkFold::DeferredWith) {
            SparkFold::DeferredWith
        } else if self.any(|b| b.spark_fold != SparkFold::Plain) {
            SparkFold::Deferred
        } else {
            SparkFold::Plain
        }
    }
    pub fn refs(&self, ids: &mut HashSet<Id>) {
        match &self.kind {
            Kind::Ref(id) => {
                ids.insert(*id);
            }
            Kind::OuterRef { .. } => {}
            Kind::Call(_, a) => {
                for e in a {
                    e.refs(ids)
                }
            }
            Kind::Guard(id, _, x) => {
                ids.insert(*id);
                x.refs(ids);
            }
            Kind::With(_, c, x) => {
                c.refs(ids);
                x.refs(ids);
            }
            Kind::ScalarSubquery { outer_refs, .. } | Kind::Exists { outer_refs, .. } => {
                ids.extend(outer_refs.iter().copied());
            }
            Kind::InSubquery { expr, outer_refs, .. } => {
                expr.refs(ids);
                ids.extend(outer_refs.iter().copied());
            }
            Kind::Lit(_) => {}
        }
    }
    pub fn size(&self) -> usize {
        1 + match &self.kind {
            Kind::Call(_, a) => a.iter().map(Self::size).sum(),
            Kind::With(_, c, x) => c.size() + x.size(),
            Kind::Guard(_, _, x) => x.size(),
            Kind::InSubquery { expr, .. } => expr.size(),
            Kind::Lit(Literal::String(s)) => s.len(),
            _ => 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SortKey {
    pub id: Id,
    pub desc: bool,
    pub first: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AggFunc {
    CountStar,
    Count,
    Min,
    Max,
    Sum,
    Avg,
    TrySum,
    TryAvg,
    First { ignore_nulls: bool },
    Last { ignore_nulls: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub struct AggCall {
    pub func: AggFunc,
    pub arg: Option<Expr>,
    pub distinct: bool,
    pub filter: Option<Expr>,
    pub ty: T,
    pub nullable: bool,
    pub ansi: bool,
}

// Only an ordered source supplies the private column _0 for seeded
// expressions and slice tie-breaking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ordinal;

impl Ordinal {
    pub fn id(self) -> Id {
        0
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AggregateStage {
    pub bound_keys: usize,
    // The inner grouping of a tuple COUNT must have total inputs, even via aliases.
    pub tuple_keys: usize,
    // Keep only the ids for FILTER totality after normalizing MIN/MAX.
    pub distinct_extrema: Vec<Id>,
    pub private_count: Option<Id>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalBounds {
    AllNull,
    Values(i64, i64),
    DecimalMagnitude(u128),
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CteDef {
    pub id: CteId,
    pub plan: Stage,
    pub materialized: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowFunc {
    RowNumber,
    Rank,
    DenseRank,
    Ntile,
    PercentRank,
    CumeDist,
    Lag,
    Lead,
    FirstValue,
    LastValue,
    CountStar,
    Count,
    Min,
    Max,
    Sum,
    Avg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowBound {
    UnboundedPreceding,
    Preceding(u64),
    CurrentRow,
    Following(u64),
    UnboundedFollowing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeOffset {
    Exact { value: i128, scale: i8 },
}

#[derive(Clone, Debug, PartialEq)]
pub enum RangeBound {
    UnboundedPreceding,
    Preceding(RangeOffset),
    CurrentRow,
    Following(RangeOffset),
    UnboundedFollowing,
}

#[derive(Clone, Debug, PartialEq)]
pub enum WindowFrame {
    Rows { start: RowBound, end: RowBound },
    Range { start: RangeBound, end: RangeBound },
}

#[derive(Clone, Debug, PartialEq)]
pub struct WindowSortKey {
    pub expr: Expr,
    pub desc: bool,
    pub first: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WindowCall {
    pub func: WindowFunc,
    pub args: Vec<Expr>,
    pub frame: Option<WindowFrame>,
    pub filter: Option<Expr>,
    pub ignore_nulls: bool,
    pub ty: T,
    pub nullable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Leaf {
    Range { id: Id, start: i64, end: i64, step: i64, partitions: Option<i32> },
    One,
    Scan(crate::sources::Scan),
    Local { import: ImportId, columns: Vec<Id>, ord: Id, rows: u64, ranges: Vec<LocalBounds> },
    Values { columns: Vec<Id>, ord: Id, rows: Vec<Vec<Expr>> },
    Empty(Vec<(Id, T)>),
    CteRef { id: CteId, columns: Vec<Attr> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetOp {
    UnionAll,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub static_min_rows: u64,
    // u64::MAX denotes an unknown upper bound, including overflow.
    pub static_max_rows: u64,
}

// Set order belongs to the new domain. Neither key is a child ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetOrder {
    pub branch: Id,
    pub position: Id,
}

impl SetOrder {
    pub fn keys(self) -> [SortKey; 2] {
        [self.branch, self.position].map(|id| SortKey { id, desc: false, first: true })
    }
}

// A CROSS join has no condition; INNER has an equi or theta condition;
// OUTER, SEMI, and ANTI joins may be unconditional (emitted with ON TRUE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinKind {
    Inner,
    Cross,
    LeftOuter,
    RightOuter,
    FullOuter,
    LeftSemi,
    LeftAnti,
}

impl JoinKind {
    pub fn pads_left(self) -> bool {
        matches!(self, Self::RightOuter | Self::FullOuter)
    }
    pub fn pads_right(self) -> bool {
        matches!(self, Self::LeftOuter | Self::FullOuter)
    }
    pub fn drops_right(self) -> bool {
        matches!(self, Self::LeftSemi | Self::LeftAnti)
    }
}

// Both keys are child outputs of the same comparable type, already coerced.
// Floating keys are canonicalized only in the comparison, never in outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinCond {
    pub left: Id,
    pub right: Id,
    pub null_safe: bool,
    pub ty: T,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Leaf(Leaf),
    Set {
        op: SetOp,
        left: Box<Stage>,
        right: Box<Stage>,
        columns: Vec<Attr>,
        rows: Option<Rows>,
        order: Option<SetOrder>,
    },
    // Fresh columns, positional over the visible prefixes left.output[..split]
    // ++ right.output[..columns.len() - split] (empty right prefix for SEMI/ANTI).
    // Equi-join keys in `on` and optional total theta `filter` reference child ids.
    Join {
        kind: JoinKind,
        left: Box<Stage>,
        right: Box<Stage>,
        on: Vec<JoinCond>,
        filter: Option<Expr>,
        columns: Vec<Attr>,
        split: usize,
        rows: Option<Rows>,
    },
    WithCtes {
        ctes: Vec<CteDef>,
        body: Box<Stage>,
        columns: Vec<Attr>,
        rows: Option<Rows>,
    },
}

// A projection binds a group of expressions together. Placement lowers it
// to individual slots and materializes the last slot of a volatile group.
#[derive(Clone, Debug, PartialEq)]
pub enum Binding {
    Project(Items),
    Slot { id: Id, expr: Expr, materialize: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Let(Binding),
    Aggregate { keys: Items, calls: Vec<(Id, AggCall)> },
    Window { partition: Vec<Expr>, order: Vec<WindowSortKey>, calls: Vec<(Id, WindowCall)> },
    Filter(Expr),
    Sort(Vec<SortKey>),
    Limit { count: Option<u64>, offset: u64, order: Vec<SortKey> },
}

impl Op {
    pub fn slot(id: Id, expr: Expr) -> Self {
        Self::Let(Binding::Slot { id, expr, materialize: false })
    }

    pub fn exprs(&self) -> Vec<&Expr> {
        match self {
            Self::Let(Binding::Project(items)) => items.iter().map(|(_, x)| x).collect(),
            Self::Aggregate { keys, calls } => keys
                .iter()
                .map(|(_, x)| x)
                .chain(calls.iter().flat_map(|(_, call)| call.filter.iter().chain(&call.arg)))
                .collect(),
            Self::Window { partition, order, calls } => partition
                .iter()
                .chain(order.iter().map(|k| &k.expr))
                .chain(calls.iter().flat_map(|(_, call)| call.filter.iter().chain(&call.args)))
                .collect(),
            Self::Filter(e) | Self::Let(Binding::Slot { expr: e, .. }) => vec![e],
            Self::Sort(_) | Self::Limit { .. } => vec![],
        }
    }
    #[cfg(test)]
    pub fn fallible(&self) -> bool {
        self.exprs().iter().any(|e| e.fallible())
    }
}

// Count the root as one stage. Unary operators do not consume depth.
// Check on entry to each stage pass, before descending into its input.
pub const MAX_STAGE_DEPTH: usize = 32;

pub fn check_stage_depth(depth: usize) -> Result<()> {
    if depth > MAX_STAGE_DEPTH {
        return Err(crate::unsupported("expansion", "stage depth budget"));
    }
    Ok(())
}

/// Returns true only when `stage` is statically guaranteed to emit at most one
/// row (so a `ScalarSubquery` wrapping it cannot raise `SCALAR_SUBQUERY_TOO_MANY_ROWS`).
pub fn stage_at_most_one_row(stage: &Stage) -> bool {
    if stage.ops.iter().any(|op| {
        matches!(op, Op::Limit { count: Some(n), .. } if *n <= 1)
            || matches!(op, Op::Aggregate { keys, .. } if keys.is_empty())
    }) {
        return true;
    }
    match &stage.input {
        Input::Leaf(Leaf::One | Leaf::Empty(_)) => true,
        Input::Leaf(Leaf::Values { rows, .. }) => rows.len() <= 1,
        Input::Leaf(Leaf::Range { start, end, step, .. }) => {
            if *step == 0 {
                return false;
            }
            let diff = i128::from(*end) - i128::from(*start);
            let s = i128::from(*step);
            let count = if (s > 0 && diff <= 0) || (s < 0 && diff >= 0) {
                0
            } else {
                let abs_diff = diff.unsigned_abs();
                let abs_step = s.unsigned_abs();
                abs_diff.div_ceil(abs_step)
            };
            count <= 1
        }
        Input::Leaf(Leaf::Local { rows, .. }) => *rows <= 1,
        Input::WithCtes { body, .. } => stage_at_most_one_row(body),
        _ => false,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub input: Input,
    pub ops: Vec<Op>,
    pub output: Vec<Attr>,
    pub aggregates: Vec<AggregateStage>,
    pub order: Vec<SortKey>,
}

// Drain a tree without recursively dropping its boxes, including malformed
// trees that failed the depth check before reaching a leaf.
impl Drop for Stage {
    fn drop(&mut self) {
        if matches!(self.input, Input::Leaf(_)) {
            return;
        }
        let mut pending = vec![std::mem::replace(&mut self.input, Input::Leaf(Leaf::One))];
        while let Some(input) = pending.pop() {
            match input {
                Input::Set { mut left, mut right, .. } | Input::Join { mut left, mut right, .. } => {
                    for child in [&mut left, &mut right] {
                        pending.push(std::mem::replace(&mut child.input, Input::Leaf(Leaf::One)));
                    }
                }
                Input::WithCtes { mut ctes, mut body, .. } => {
                    for cte in &mut ctes {
                        pending.push(std::mem::replace(&mut cte.plan.input, Input::Leaf(Leaf::One)));
                    }
                    pending.push(std::mem::replace(&mut body.input, Input::Leaf(Leaf::One)));
                }
                Input::Leaf(_) => {}
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Import {
    pub data: Option<Vec<u8>>,
    pub fields: Vec<crate::ir::Field>,
}

#[derive(Clone)]
pub struct Read {
    pub plan: Stage,
    pub imports: Vec<Import>,
    pub rules: Rules,
    pub budget: Budget,
}

/// The session settings and the single query instant visible to analysis.
#[derive(Default)]
pub struct Snapshot {
    pub settings: std::collections::HashMap<String, String>,
    pub now: i64,
}

#[derive(Clone)]
pub struct Rules {
    pub ctx: Ctx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OccurrenceId(pub u32);

#[derive(Clone, Default)]
pub struct Budget {
    next: Id,
    next_cte: CteId,
    occurrence: u32,
    cost: usize,
}

impl Budget {
    pub const LIMIT: usize = 1_048_576;

    pub fn cte_id(&mut self) -> Result<CteId> {
        if self.next_cte >= 256 {
            return Err(crate::unsupported("expansion", "CTE budget"));
        }
        let id = self.next_cte;
        self.next_cte += 1;
        Ok(id)
    }

    pub fn occurrence(&mut self) -> Result<OccurrenceId> {
        self.charge(1)?;
        self.occurrence += 1;
        Ok(OccurrenceId(self.occurrence))
    }

    pub fn charge(&mut self, n: usize) -> Result<()> {
        self.cost = self.cost.saturating_add(n);
        if self.cost > Self::LIMIT {
            return Err(crate::unsupported("expansion", "expansion budget"));
        }
        Ok(())
    }
    pub fn id(&mut self) -> Result<Id> {
        if self.next >= 4096 {
            return Err(crate::unsupported("expansion", "column budget"));
        }
        self.next += 1;
        Ok(self.next)
    }
}
