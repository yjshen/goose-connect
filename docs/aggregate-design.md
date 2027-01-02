# GROUP BY & Aggregate Operators Design Specification (Approved — Track B, Slice 2A)

Status: **Approved** (Design Roundtable: Lead + Claude Fable 5.2 + GPT-6.3 Astra; Fable 5.2 Gate `APPROVE-WITH-MINOR-NOTES`, all binding conditions C1–C6 incorporated).
Principle: **Match Spark's contract, not its implementation artifacts.**

---

## 1. Unified Logical Operator (`Op::Aggregate`) & Scope Model

Add one unary logical operator to `src/logical.rs`:
```rust
Op::Aggregate {
    keys: Items,                 // fresh result Id -> child-domain grouping expression
    calls: Vec<(Id, AggCall)>,   // fresh result Id -> aggregate call
}

pub enum AggFunc {
    CountStar,
    Count,
    Min,
    Max,
    Sum,
    Avg,
}

pub struct AggCall {
    pub func: AggFunc,
    pub arg: Option<Expr>,       // None iff CountStar; placed form is always an atom (Ref or Lit)
    pub distinct: bool,          // lowered directly to PlanAggExpr::External { distinct } for SUM/AVG/TRY_SUM/TRY_AVG
    pub filter: Option<Expr>,    // optional Boolean filter predicate; placed form is an atom
    pub ty: T,
    pub nullable: bool,
    pub ansi: bool,
}
```
- **Minimal single-argument IR**: `AggCall` carries `distinct`, `filter`, and `ansi` on a single `arg: Option<Expr>` (multi-arg `COUNT(DISTINCT a, b)` is rewritten into two `Op::Aggregate` stages in `analyze`). Represent `COUNT(*)` as `AggFunc::CountStar` (not an empty `Vec<Expr>` sentinel).
- **Key-preservation invariant (C2)**: Global vs grouped aggregation is distinguished by `keys.is_empty()`. Rule S and `simplify` MUST NEVER delete or fold grouping keys (constant keys such as `GROUP BY 1` or `GROUP BY 'a'` remain keys so empty input yields 0 rows, not 1 global row!). `verify_placed` asserts key count is preserved from bind to placed plan. Zero-column `DISTINCT` is rejected in Slice 2A.
- **Two-scope resolution (`src/analyze/mod.rs`)**:
  - Detect non-window aggregate calls recursively inside a `Project` (excluding subqueries and window bodies) and promote that `SELECT` to a global aggregate. Route SQL no-`FROM` `Empty { one_row: true }` to `Op::One`.
  - Resolve `GROUP BY` ordinals (integers only, checking out-of-range `GROUP_BY_POS_OUT_OF_RANGE` and aggregate refs `GROUP_BY_POS_AGGREGATE`) at bind time against the `SELECT` list.
  - Resolve `HAVING` with explicit precedence: (1) legal grouped input / whole-expression key match before descending into children (`g_having_7`, `c_rt4_having`), then (2) `SELECT` output alias fallback (`c_r2_having`). Lower `HAVING` to `Op::Filter` over the aggregate output scope (with private aggregate calls as needed).
  - Resolve `ORDER BY` over output aliases and private grouped/aggregate slots only — never exposing raw ungrouped child rows.
  - Lower full-row `SELECT DISTINCT` / `df.distinct()` / `df.dropDuplicates()` (all columns; reject subset dedup in 2A) by grouping all projected visible columns after projection.

---

## 2. Empty Input, Facts, Anchor vs Ordinal, and Placement

- **Empty input — dead-prefix replacement ONLY (C3)**:
  - When a `Filter(FALSE)` or `LIMIT 0` produces `static_max_rows == 0`, do NOT collapse the whole plan to `Op::Empty` if any global `Op::Aggregate` (`keys.is_empty()`) appears downstream!
  - Instead, replace ONLY the dead prefix up to that point with a typed `Op::Empty` carrying only the downstream live column IDs (genuinely truncating any fallible expressions in the dead prefix!), and let the global aggregate run over the empty input to emit its 1 default row (`COUNT` = 0, others = `NULL`).
  - `LIMIT 0` *above* the aggregate still collapses the plan to `Op::Empty`.
- **Facts & `SourceProperties` transfer (`src/analyze/facts.rs`)**:
  - **Global aggregate** (`keys.is_empty()`): `rows = Rows::exact(1)`, `has_ordinal = false`, `unique = true` (1 row).
  - **Grouped aggregate** (`!keys.is_empty()`): `rows = Rows { min: 0, max: child.max }`, `has_ordinal = false`, `unique = false` (clear physical order).
  - `HAVING` (`Op::Filter`) lowers `static_min_rows` to `0`.
  - Rebuild column facts with ONLY the fresh aggregate output IDs (`COUNT*`/`COUNT` non-null and bounded by `[0, child.max]`; `MIN`/`MAX` inherit safe bounds, nullable; `SUM`/`AVG` always nullable).
  - Post-aggregate `LIMIT` is deterministic only when preceded by an `ORDER BY` covering the complete grouping key tuple (or single-row global aggregate); otherwise unsorted/tied `LIMIT` sets `peer_rows = true` (rejecting fallible post-agg expressions with `U-peer-limit`).
- **Separate `Ordinal` vs `Anchor` capabilities (C4)**:
  - `Ordinal` (unique stable source ordinal `_0`, authorizing seeded draws and `LIMIT` tie-breaking) is NEVER produced by `Op::Aggregate` or `Op::Scan`. A seeded draw after a grouped aggregate rejects with `U-seed-source`; after a global aggregate (followed only by projections and filters) it draws from Spark partition 0 of the single row, with no ordinal needed.
  - `Anchor` (non-null scalar preventing GooseDB constant folding of `Tpl::Raise`) is stage-local: after an `Op::Aggregate`, if any downstream `Tpl::Raise` needs an anchor, use a live `COUNT`/`COUNT(*)` slot or add an internal hidden `COUNT(*)` marked as anchor (exempt from liveness pruning, omitted from output schema, verified by `verify_placed`). Because `COUNT(*)` is non-null even on empty global aggregates, `SELECT 1 DIV COUNT(*) FROM range(0)` safely raises `DIVIDE_BY_ZERO`.
- **Direct External UDAF lowering (Track A Tier 2 / GooseDB `96af3959`)**:
  - `SUM`, `AVG`, `TRY_SUM`, and `TRY_AVG` (both non-DISTINCT and DISTINCT, across all integral, fractional, Decimal, and `VOID`/`Null` inputs) lower directly to `PlanAggExpr::External { distinct }` using Spark-exact UDAF kernels (`spark_sum_*`, `spark_avg_*`, `spark_try_sum_*`, `spark_try_avg_*`) with native ANSI overflow / Legacy wrap / Try NULL semantics and float `-0.0`/`NaN` canonicalization. The earlier Slice 2A/2B `AggProof` enum and builtin fallback path have been removed.
- **`verify_placed` scope reset**:
  - Track globally seen IDs separately from currently visible IDs. At `Op::Aggregate`, verify incoming refs & dominance, key count preservation, atom args, valid signatures, fresh output IDs, then reset visible scope to `{key IDs, call IDs}` and clear `has_ordinal`, `filter_barrier`, and prior sort order.

---

## 3. Current Aggregate Admission Matrix (Updated through Track A Tier 2 / GooseDB `96af3959`)

| Feature | Contract |
|---|---|
| `COUNT(*)` | Admitted (`AggFunc::CountStar`). Labels: SQL `count(1)`, Connect `count`. Non-null `Long`. |
| `COUNT(x)` | Single argument (`COUNT()` rejected; multi-arg `COUNT(DISTINCT a, b)` rewritten into two `Op::Aggregate` stages). Non-nullable non-DISTINCT fallible arguments rejected (Spark elides them). |
| `MIN` / `MAX` | Signed integers (`Byte`/`Short`/`Int`/`Long`), `Boolean`, `String` (default binary collation), `Date`, microsecond `Timestamp`, `Decimal`, and `Float`/`Double` (when signed-zero ties are provably impossible). |
| `SUM` / `TRY_SUM` | All integral (`Byte`/`Short`/`Int`/`Long` → `Long`), fractional (`Float`/`Double` → `Double`), `Decimal(p, s)`, and `VOID`/`Null` inputs, both non-DISTINCT and DISTINCT, lowered directly to `PlanAggExpr::External { distinct }` with Spark-exact ANSI overflow / Legacy wrap / Try NULL semantics. |
| `AVG` / `MEAN` / `TRY_AVG` | All integral, fractional, `Decimal(p, s)`, and `VOID`/`Null` inputs, both non-DISTINCT and DISTINCT, lowered directly to `PlanAggExpr::External { distinct }` with Spark-exact precision/scale and ANSI/Legacy/Try semantics. |
| `GROUP BY` keys & `DISTINCT` | Signed integers, `Boolean`, `String` (binary collation), `Date`, microsecond `Timestamp`, `Decimal`, and canonicalized `Float`/`Double` (`-0.0 -> +0.0`, canonical `NaN`). |
| `HAVING` | `Op::Filter` over aggregate output scope + private aggregate slots. |
| Spark Wire Errors (`src/errors.rs`) | `MISSING_GROUP_BY`, `MISSING_AGGREGATION` (`42803`), `GROUP_BY_AGGREGATE`, `GROUP_BY_POS_AGGREGATE` (`42903`), `GROUP_BY_POS_OUT_OF_RANGE` (`42805`), `NESTED_AGGREGATE_FUNCTION` (`42607`), `AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION` (`42845`), `UNSUPPORTED_EXPR_FOR_OPERATOR` (`42K0E`). |

---

## 4. Historical Slice 2A / 2B Evolution Notes

(Superseded for `SUM`/`AVG`/`TRY_SUM`/`TRY_AVG` by direct `PlanAggExpr::External { distinct }` lowering on GooseDB `96af3959`, which removed the `AggProof` enum and builtin fallback path.)

1. **Slice 2A**: Introduced `Op::Aggregate`, multiset-aware `scripts/diff/compare`, and basic `COUNT`/`MIN`/`MAX`/bounded `SUM`/`AVG`.
2. **Slice 2B**: Added `FILTER (WHERE ...)`, `COUNT(DISTINCT)` (single + multi-arg logical rewrite), float key canonicalization, and `Decimal` aggregates.
3. **Track A Tier 2 (`96af3959`)**: Replaced all numeric `AggProof` / builtin fallback paths with direct `PlanAggExpr::External { distinct }` for `SUM`, `AVG`, `TRY_SUM`, and `TRY_AVG` (including unbounded ANSI overflow, `Decimal` `AVG`, and `DISTINCT` across all numeric types).

---

## 5. `FILTER`, Multi-Arg `COUNT(DISTINCT)`, and Float Key Rules

### 5.1 Minimal IR Evolution (Fable #12)
Keep `AggCall` single-argument (`arg: Option<Expr>`, NEVER `Vec<Expr>`, because multi-arg `COUNT(DISTINCT a, b)` is rewritten logically in `analyze` into two `Op::Aggregate` stages before placement!):
```rust
pub struct AggCall {
    pub func: AggFunc,
    pub arg: Option<Expr>,       // None iff CountStar; placed form is always an atom
    pub distinct: bool,          // true only for single-arg COUNT/SUM/AVG/TRY_SUM/TRY_AVG DISTINCT (MIN/MAX normalized to false at bind)
    pub filter: Option<Expr>,    // optional Boolean filter predicate; placed form is an atom
    pub ty: T,
    pub nullable: bool,
    pub ansi: bool,
}
```
- Normalize `MIN(DISTINCT x)` and `MAX(DISTINCT x)` to `distinct = false` at bind time while preserving Spark display names.
- Include `(func, arg, distinct, filter)` in aggregate slot CSE keys so different `FILTER` predicates never share a slot.
- Lower `SUM`, `AVG`, `TRY_SUM`, and `TRY_AVG` directly via `PlanAggExpr::External { distinct }` (GooseDB `96af3959` natively handles `distinct: true` with spill and float canonicalization, superseding the removed `AggProof` enum).

### 5.2 `FILTER (WHERE ...)` Rules (Fable #1–#4)
1. **Spark codegen CSE guard (Fable #1)**: Spark can hoist shared update expressions above `FILTER`. Reject fallible arguments where Spark codegen can evaluate them unguarded; aggregate window functions support `FILTER (WHERE ...)` cleanly (non-aggregate window functions and nested aggregates/windows inside `FILTER` are rejected under `[U-window-call]` / `[U-agg-filter]`).
2. **Explicit `CASE` guard (Fable #2)**: Always place fallible `FILTER`-guarded aggregate arguments under `Test::True(predicate_slot)` (`IS TRUE` semantics — `NULL` predicate skips argument evaluation), emitting native GooseDB `FILTER (WHERE ...)` around the guarded argument. Never rely on GooseDB's internal mask-first evaluation order alone.
3. **Competing error priority (Fable #3)**: A filtered stage may have at most one failure site across keys, predicates and arguments. A fallible parent and child count separately because extracting the child can change which row fails first.
4. **Liveness and totality (Fable #4)**: Prune dead calls with their predicates. Require total non-nullable non-DISTINCT `COUNT` arguments. For every aggregate with a fallible predicate, reject input-independent arguments unless proven non-null (constant folding can otherwise remove the predicate). Require total arguments when combining `FILTER` with `DISTINCT` where order could differ.

### 5.3 Multi-Argument `COUNT(DISTINCT a, b)` Logical Rewrite (Fable #5)
5. Rewrite multi-argument `COUNT(DISTINCT a, b)` strictly inside `analyze` into TWO full `Op::Aggregate` stages (both passing through `facts`, `place`, and `verify_placed`; never an emitter string/JSON/hash hack!):
   - Allow at most ONE multi-arg distinct tuple per stage.
   - Inner keys are `[outer_group_keys..., distinct_tuple_args...]`. Only the tuple suffix can contain `NullType`. A separate `COUNT(DISTINCT c)` requires `c` to be determined by those keys. Reduce `MIN` and `MAX` on raw inputs within each tuple and combine the partial extrema in the outer stage.
   - Project constant keys into slots to avoid ordinal interpretation. On statically empty input, retain the inner grouping for a global finalizer so `count(DISTINCT 3, 2)` returns zero. Prune both stages if the outer aggregate is grouped.
   - Outer stage counts non-null tuple rows (`COUNT(*) FILTER (WHERE a IS NOT NULL AND b IS NOT NULL)` or equivalent guarded count matching Spark's rule that a tuple with ANY `NULL` element is excluded from `COUNT(DISTINCT a, b)`!).
   - Float/Double tuple args apply Condition #7 canonicalization on inner keys; fallible tuple args are rejected.
   - Preserve Spark display names (`count(DISTINCT 3, 2)`).

### 5.4 Float / Double & Decimal Rules
6. **Float / Double `MIN` / `MAX` (Fable #6)**: NEVER normalize `-0.0` to `+0.0` in `MIN`/`MAX` output (Spark preserves `-0.0` when only `-0.0` is present!). Admit `Float`/`Double` `MIN`/`MAX` ONLY when zero-sign ties are provably impossible (interval excludes 0, source is integer/Decimal cast, source is already a canonicalized key, or `N <= 1`); refuse otherwise.
7. **Canonical Float / Double grouping keys (Fable #7)**: Normalize `Float`/`Double` grouping keys (`GROUP BY`, `DISTINCT`, inner multi-arg `COUNT(DISTINCT)`) using explicit `CASE WHEN x = CAST(0 AS ...) THEN CAST(0 AS ...) WHEN is_nan(x) THEN CAST('NaN' AS ...) ELSE x END` (using `REAL` for `Float32`, `DOUBLE` for `Float64`; never `x + 0.0`). Post-agg references use the normalized key slot; measures still read the raw unnormalized input column.
8. **External `SUM` / `AVG` / `TRY_SUM` / `TRY_AVG` (Track A Tier 2)**: All integral, fractional, `Decimal(p, s)`, and `VOID` inputs (both DISTINCT and non-DISTINCT) execute through Spark-exact `PlanAggExpr::External` kernels in `src/spark_kernels/agg.rs`, with ANSI overflow fallibility tracked via `facts::agg_call_can_overflow` (no static `AggProof` gate required).
10. **String→Double aggregate coercion (Fable #10)**: Perform Spark numeric coercion (`sum('2')`, `mean('2')`) in the analyzer using Spark-verified cast lowering (never GooseDB's raw `CAST(str AS DOUBLE)` which diverges on `1d`/hex/`Infinity`), or accept analysis-foldable verified string literals with general Spark naming (`sum(2)`, `mean(2)`).
11. **Diff comparator opt-in (Fable #11)**: Keep `c_r3_randomgroup` unordered opt-in explicit in `scripts/diff/compare` only after verifying `local[1]` vs `local[4]` snapshots are valid permuted group rows; do not add spurious `ORDER BY` to emitted SQL.
