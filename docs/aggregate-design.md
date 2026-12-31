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
    pub ty: T,
    pub nullable: bool,
    pub proof: Option<AggProof>, // required for Sum and Avg in Slice 2A
}
```
- **Slice 2A minimalism (C6)**: Omit unused `filter`, `distinct`, and `mode` fields until Slice 2B (`FILTER` and `COUNT(DISTINCT)`). Represent `COUNT(*)` as `AggFunc::CountStar` (not an empty `Vec<Expr>` sentinel).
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
  - `Ordinal` (unique stable source ordinal `_0`, authorizing `Tpl::Seeded` and `LIMIT` tie-breaking) is NEVER produced by `Op::Aggregate` or `Op::Scan`. Post-aggregate `Tpl::Seeded` always rejects with `U-seed-source`.
  - `Anchor` (non-null scalar preventing GooseDB constant folding of `Tpl::Raise`) is stage-local: after an `Op::Aggregate`, if any downstream `Tpl::Raise` needs an anchor, use a live `COUNT`/`COUNT(*)` slot or add an internal hidden `COUNT(*)` marked as anchor (exempt from liveness pruning, omitted from output schema, verified by `verify_placed`). Because `COUNT(*)` is non-null even on empty global aggregates, `SELECT 1 DIV COUNT(*) FROM range(0)` safely raises `DIVIDE_BY_ZERO`.
- **No internal aggregate failures in Slice 2A (C4)**:
  - Every `SUM` and `AVG` in Slice 2A carries a verified `AggProof` guaranteeing no overflow and exact double representation; `COUNT`/`MIN`/`MAX` are total. Thus `verify_placed` enforces that every `SUM`/`AVG` has a valid `AggProof`, and no GooseDB aggregate overflow text decoding is needed in 2A.
- **`verify_placed` scope reset**:
  - Track globally seen IDs separately from currently visible IDs. At `Op::Aggregate`, verify incoming refs & dominance, key count preservation, atom args, valid signatures & proofs, fresh output IDs, then reset visible scope to `{key IDs, call IDs}` and clear `has_ordinal`, `filter_barrier`, and prior sort order.

---

## 3. Slice 2A Admission Matrix & Binding Conditions

| Feature | Slice 2A Contract |
|---|---|
| `COUNT(*)` | Admitted (`AggFunc::CountStar`). Labels: SQL `count(1)`, Connect `count`. Non-null `Long`. |
| `COUNT(x)` | Single argument only (`COUNT()` and multi-arg rejected). Argument closure MUST be total (C5: reject fallible `COUNT` arguments such as `COUNT(1 DIV id)` rather than implementing Spark's nullability-sensitive elision). |
| `MIN` / `MAX` | Signed integers (`Byte`/`Short`/`Int`/`Long`), `Boolean`, `String` (default binary collation, include non-ASCII byte-order test), `Date`, microsecond `Timestamp`. Reject `Float`, `Double`, `Decimal` in 2A. |
| `SUM` | Signed integers (`Byte`/`Short`/`Int`/`Long` → `Long`, nullable) with static overflow proof (`N * min(l, 0) >= i64::MIN` and `N * max(h, 0) <= i64::MAX` using input row-count & interval facts from `range`/`VALUES`/`LocalRelation`). Unproved/unbounded `SUM` and `Float`/`Double`/`Decimal` `SUM` rejected cleanly in 2A. |
| `AVG` / `MEAN` | Lowered unconditionally to `AVG(CAST(arg AS DOUBLE))` (C6: never emit native `AVG(BIGINT)`, never emit `SUM/COUNT`) with static exact-double proof (`N <= 2^53` and `N * max(|l|, |h|) <= 2^53`). Reject unproved/unbounded and `Float`/`Double`/`Decimal` `AVG` in 2A. |
| `GROUP BY` keys & `DISTINCT` | Explicit type whitelist: signed integers, `Boolean`, `String` (binary collation), `Date`, microsecond `Timestamp`. Reject `Float`/`Double` keys and `DISTINCT` over float columns in 2A (C5). |
| `HAVING` | `Op::Filter` over aggregate output scope + private aggregate slots. |
| Spark Wire Errors (`src/errors.rs`) | Add `MISSING_GROUP_BY`, `MISSING_AGGREGATION` (`42803`), `GROUP_BY_AGGREGATE`, `GROUP_BY_POS_AGGREGATE` (`42903`), `GROUP_BY_POS_OUT_OF_RANGE` (`42805`), `NESTED_AGGREGATE_FUNCTION` (`42607`), `AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION` (`42845`), `UNSUPPORTED_EXPR_FOR_OPERATOR` (`42K0E`). |

---

## 4. Implementation Sequence & Acceptance Criteria

1. **C1 (First commit)**: Fix `scripts/diff/compare` with explicit per-case unordered multiset opt-in (preserving schema, duplicates, and `-0.0` vs `+0.0`; never inferring from SQL text) + add `compare(ref, ref)` self-test in `scripts/diff/test_diff.py`.
2. **Pre-check proof coverage on the 42 targets (C6)**: Verify `LocalRelation` / `VALUES` / `range()` interval facts cover the `SUM`/`AVG` cases in the 22 Golden + 20 Diff acceptance list before coding (extending `LocalRelation` scalar min/max tracking at bind/import if needed).
3. **Slice 2A Implementation**: `Op::Aggregate` across `ir.rs`, `from_proto.rs`, `from_sql.rs`, `errors.rs`, `logical.rs`, `analyze/{mod,facts,place,simplify}.rs`, `emit.rs`, with comprehensive Rust tests + live Spark Connect 4.3.0 verification against the 22 Golden + 20 Diff targets + Parquet `COUNT(*)`/`GROUP BY`/`MIN`/`MAX`/`SUM`/`AVG` + golden ratchet bump.
4. **Slice 2B (Follow-up)**: `FILTER`, `COUNT(DISTINCT)` (single + tuple), float key normalization + `AVG(DOUBLE)` / `SUM(DOUBLE)` / `MIN`/`MAX(DOUBLE)`, `Decimal` `SUM`/`AVG`, and checked-overflow support.

---

## 5. Slice 2B Design Addendum (Approved — Extended Aggregates, Zero-Hack Subset)

Status: **Approved** (Design Roundtable: Lead + Claude Fable 5.2 + GPT-6.3 Astra; all 12 Fable binding conditions incorporated; Spark 4.3.0 `AggregateCodegenSupport` CSE behavior live-verified).
Explicitly excluded without hacks (tracked as GooseDB upstream capabilities): unbounded ANSI integer `SUM` intermediate overflow (`c_pd_sum`, since stock GooseDB accumulates in `i128` and checks only at finalization), `AVG(Decimal)` (stock GooseDB converts through binary64 and Spark's `adjustPrecisionScale` differs from arbitrary precision HALF_UP), and unproved multi-row floating-point reductions.

### 5.1 Minimal IR Evolution (Fable #12)
Keep `AggCall` single-argument (`arg: Option<Expr>`, NEVER `Vec<Expr>`, because multi-arg `COUNT(DISTINCT a, b)` is rewritten logically in `analyze` into two `Op::Aggregate` stages before placement!):
```rust
pub struct AggCall {
    pub func: AggFunc,
    pub arg: Option<Expr>,       // None iff CountStar; placed form is always an atom
    pub distinct: bool,          // true only for single-arg COUNT/SUM/AVG DISTINCT (MIN/MAX normalized to false at bind)
    pub filter: Option<Expr>,    // optional Boolean filter predicate; placed form is an atom
    pub ty: T,
    pub nullable: bool,
    pub proof: Option<AggProof>, // typed enum verified fail-closed by (func, ty) in verify_placed
}
```
- Normalize `MIN(DISTINCT x)` and `MAX(DISTINCT x)` to `distinct = false` at bind time while preserving Spark display names.
- Include `(func, arg, distinct, filter)` in aggregate slot CSE keys so different `FILTER` predicates never share a slot.
- Make `AggProof` a typed enum (`IntSum`, `IntAvg`, `DoubleSum`, `DoubleAvg`, `DecimalSum`, `FloatExtremum`) and enforce fail-closed `(func, ty)` validation in `verify_placed`.

### 5.2 `FILTER (WHERE ...)` Rules (Fable #1–#4)
1. **Spark codegen CSE guard (Fable #1, live-verified on Spark 4.3.0)**: Spark's `AggregateCodegenSupport` CSE hoists shared fallible subexpressions above `FILTER` predicates. In Slice 2B, admit a fallible expression inside a `FILTER`-guarded aggregate argument ONLY when that fallible subexpression does not appear in any other aggregate update expression in the same stage; otherwise fail closed (`U-agg-filter`).
2. **Explicit `CASE` guard (Fable #2)**: Always place fallible `FILTER`-guarded aggregate arguments under `Test::True(predicate_slot)` (`IS TRUE` semantics — `NULL` predicate skips argument evaluation), emitting native GooseDB `FILTER (WHERE ...)` around the guarded argument. Never rely on GooseDB's internal mask-first evaluation order alone.
3. **Competing error priority (Fable #3)**: Apply existing competing-failure rules across predicates and arguments within the same stage; refuse ambiguous error races rather than letting column-major predicate-first evaluation change which error fires first.
4. **Liveness, totality & proofs (Fable #4)**: Pruned aggregates must not evaluate fallible predicates; keep `COUNT(x)` argument totality (`COUNT(fallible_x) FILTER (...)` refused; `COUNT(NULL) FILTER (WHERE fallible_p)` refused); `FILTER` proofs use child row bounds only (no ad-hoc matched-row-count inference). Reject non-total expressions when `FILTER` is combined with `DISTINCT`.

### 5.3 Multi-Argument `COUNT(DISTINCT a, b)` Logical Rewrite (Fable #5)
5. Rewrite multi-argument `COUNT(DISTINCT a, b)` strictly inside `analyze` into TWO full `Op::Aggregate` stages (both passing through `facts`, `place`, and `verify_placed`; never an emitter string/JSON/hash hack!):
   - Allow at most ONE multi-arg distinct tuple per stage.
   - Inner stage keys = `[outer_group_keys..., distinct_tuple_args...]`. Any co-occurring aggregates in the same stage must be duplicate-insensitive (`COUNT(DISTINCT c)` where `c` is a function of inner keys, `MIN`, `MAX`) — otherwise refuse cleanly!
   - Inner stage MUST NEVER fold constant keys or degrade into a global aggregate (so `SELECT count(DISTINCT 3, 2) FROM range(0)` yields `0`, not `1`!). Constant keys are always projected through slots (never bare `GROUP BY 3, 2` ordinals).
   - Outer stage counts non-null tuple rows (`COUNT(*) FILTER (WHERE a IS NOT NULL AND b IS NOT NULL)` or equivalent guarded count matching Spark's rule that a tuple with ANY `NULL` element is excluded from `COUNT(DISTINCT a, b)`!).
   - Float/Double tuple args apply Condition #7 canonicalization on inner keys; fallible tuple args are rejected.
   - Preserve Spark display names (`count(DISTINCT 3, 2)`).

### 5.4 Float / Double & Decimal Rules (Fable #6–#11)
6. **Float / Double `MIN` / `MAX` (Fable #6)**: NEVER normalize `-0.0` to `+0.0` in `MIN`/`MAX` output (Spark preserves `-0.0` when only `-0.0` is present!). Admit `Float`/`Double` `MIN`/`MAX` ONLY when zero-sign ties are provably impossible (interval excludes 0, source is integer/Decimal cast, source is already a canonicalized key, or `N <= 1`); refuse otherwise.
7. **Canonical Float / Double grouping keys (Fable #7)**: Normalize `Float`/`Double` grouping keys (`GROUP BY`, `DISTINCT`, inner multi-arg `COUNT(DISTINCT)`) using explicit `CASE WHEN x = CAST(0 AS ...) THEN CAST(0 AS ...) WHEN is_nan(x) THEN CAST('NaN' AS ...) ELSE x END` (using `REAL` for `Float32`, `DOUBLE` for `Float64`; never `x + 0.0`). Post-agg references use the normalized key slot; measures still read the raw unnormalized input column.
8. **Decimal scope (Fable #8)**: Admit `Decimal` in `GROUP BY`, `DISTINCT`, `MIN`, `MAX`, and bounded `SUM` (`N * M < 10^P` proof with Spark return type `Decimal(min(38, p + 10), s)` emitted with explicit `CAST(... AS DECIMAL(P, s))`). Defer `AVG(Decimal)` completely out of Slice 2B.
9. **Double `SUM` / `AVG` proofs (Fable #9)**: Admit ONLY two strict proofs: (a) `N <= 2` (covers `c_pd_agg_filter_div` cleanly), or (b) existing integer-origin `2^53` exactness proof (`N <= 2^53 && N * max(|l|, |h|) <= 2^53`). Refuse all other unproved float reductions.
10. **String→Double aggregate coercion (Fable #10)**: Perform Spark numeric coercion (`sum('2')`, `mean('2')`) in the analyzer using Spark-verified cast lowering (never GooseDB's raw `CAST(str AS DOUBLE)` which diverges on `1d`/hex/`Infinity`), or accept analysis-foldable verified string literals with general Spark naming (`sum(2)`, `mean(2)`).
11. **Diff comparator opt-in (Fable #11)**: Keep `c_r3_randomgroup` unordered opt-in explicit in `scripts/diff/compare` only after verifying `local[1]` vs `local[4]` snapshots are valid permuted group rows; do not add spurious `ORDER BY` to emitted SQL.
