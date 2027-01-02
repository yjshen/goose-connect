# Evaluation Semantics, Wire Error Identity, and Placement Contract

Status: **Approved** (Design Roundtable: Lead + Fable 5.2 + GPT-6.3 Astra; Fable final gate `APPROVE-WITH-MINOR-NOTES`, all E1–E6 edits folded in).
Prior art: `tmp/lead/prior-art-eval-semantics.md`, `tmp/lead/prior-art-eval-local.md`, `tmp/lead/prior-art-functions.md`.

---

## 0. Problem Framing and Convergence Invariant

### Guiding Principle: Match Spark's Contract, Not Its Implementation Artifacts
`goose-connect` follows three operational criteria:
1. **Specified semantics and wire identity — strict Spark 4.3.0 parity**: Data types, nullability, row values, ANSI/legacy/`TRY` rules, and Spark Connect gRPC `ErrorInfo` (`reason`, `classes`, `errorClass`, `sqlState`, `messageParameters`) match Spark 4.3.0's documented and tested contract verbatim.
2. **Unspecified evaluation, optimizer, and physical artifacts — sound, deterministic own semantics**: Evaluation order, short-circuiting, constant-folding failure visibility, and algebraic rewrites are governed by Rule S + Rule E rather than Spark's codegen flags, CSE hoisting, partition count, or Scala runtime quirks (such as boxed `-0.0 == 0.0` in Catalyst's `Literal.equals`).
3. **Asymmetric migration safety**: Never silently produce wrong values or break a working Spark query. When GooseDB cannot yet realize Rule E (or when a Spark quirk changes observable behavior in a way that cannot be proved safe), fail closed with a narrow, numbered `UNIMPLEMENTED` (`U-...`) rejection and track the underlying kernel requirement.

### Three-Contract Convergence Architecture
1. **Value Contract (Rule V)** — Owned by Analyzer + Function Registry: match Spark 4.3.0's documented/tested types, nullability, values, error identities, and per-call evaluation contracts.
2. **Evaluation Contract (Rule S + Rule E)** — A finite, terminating, versioned normalization pass (Rule S) followed by need-based operational semantics (Rule E). Independent of Spark codegen, CSE, partition count, and batch size.
3. **Admission Contract** — If GooseDB + the clean emitter cannot realize Rule E for a plan shape (or a proven Spark migration hazard cannot yet be safely preserved), emit a precise numbered `UNIMPLEMENTED` (`U-...`) and record a semantic GooseDB kernel requirement (**K item**).

### Hard Anti-Regression Rules
- **No counterexample-driven rules**: A new differential probe NEVER creates a bespoke placement patch. Every finding maps to one of: (a) Value/binder bug, (b) Rule E violation in placement/emitter, (c) independently justified Rule S rewrite (with proof & tests), (d) narrow `U-...` admission rejection + K item, or (e) witnessed Spark over-evaluation (`B-verified`).
- **Coverage gate**. Run the [golden comparison](../scripts/golden/README.md) with `--strict --min-pass 553 --ratchet scripts/golden/ratchet.json`. Only `equal` and `equivalent-error` contribute to the floor. Each rejection ID has its own cap. Unlisted IDs have a cap of zero. A passing floor cannot excuse mismatches or C regressions.

---

## 1. Scope

The [server](compatibility.md) uses the same analyzer and emitter for all reads.

- Sources include `Range`, `One`, `VALUES`, `LocalRelation`, local Parquet `Scan` and typed `Empty`.
- Unary operators: `Project`, `Filter`, `Sort`, `Limit`, `Offset`.
- Expressions: scalar functions bound in `src/functions/`.
- Out-of-scope operators, types and functions stop at binding with numbered `UNIMPLEMENTED` errors. The [divergence ledger](divergences.md) lists the active IDs and their executable repros.
- Resolve unit keywords before scalar arguments (`U-timestamp-unit`). Refuse unsupported extended-year date and timestamp literals (`U-literal`), generator alias references (`U-generator`) and nested field extraction (`U-field-extract`) before reporting a syntax or missing-column error.
- The [additional differential probes](../scripts/diff/probes.py) check these paths, unsupported DDL and named arguments, TRY coercion, scalar signature restrictions, sort and alias hazards, and the runtime guards `U-round-double-range` and `U-element-at-null-index`. These checks do not add Spark agreements.

---

## 2. Values (Rule V)

For every successful query, the following guarantees apply.
- Positional column names, Spark data types, nullability, row multiplicity, and top-level `ORDER BY` ordering match Spark 4.3.0's documented and tested specification (default `spark.sql.ansi.enabled=true`, plus explicit legacy and `TRY` modes).
- Sort ties may appear in any order for successful result comparison (peer-aware comparator). Queries without top-level `ORDER BY` are compared as multisets (except where `LIMIT`/`OFFSET` constrains an ordered prefix).
- Specified Spark semantics are preserved verbatim: decimal precision/rounding, `NaN = NaN`, `-0.0`, whitespace-trimming casts, ANSI overflow/cast rules.
- **Value-changing Spark optimizer/execution quirks (rejected, never imitated)**:
  - `U-range-overflow`: extreme `Range` bounds whose end depends on codegen / partitioning.
  - `U-element-at-null-index`: `element_at` with NULL index where Spark's non-nullable path diverges between codegen and interpreted mode.
- **Documented Spark 4.3.0 arithmetic, cast, & canonicalization bugs (never imitated; sound contract semantics preserved)**:
  - Spark `SimplifyCasts` collapsing lossy `INT`/`LONG -> FLOAT -> DOUBLE` cast chains (`expressions.scala:1157-1180`, `isWiderCast`); Goose preserves exact IEEE-754 single-precision narrowing.
  - Spark `ReorderAssociativeOperator` on ANSI/TRY integral `Add`/`Multiply` (including mixed-`evalMode` overwrite `TODO` bug) — see §3 below (`D10-ansi-overflow-reassoc`).
  - Spark `Add.canonicalized` / `Multiply.canonicalized` asserting associativity for IEEE-754 floats and ANSI/TRY integers — see §3 below.
  - Spark `SimplifyConditionals` signed-zero folding via Scala boxed `Literal.equals` — see §3 below (`D9-signed-zero-fold`).

---

## 3. Normalization Pass (Rule S)

### Bright Line & Completeness Obligation
An algebraic or plan rewrite belongs in Rule S **if and only if** all five hold:
1. Defined on typed, bound expressions (`Bound` / `Op`).
2. Preserves Rule V values and analyzed public schema.
3. **Never introduces a new observable failure** (strictly shrinks or preserves the needed-evaluation set).
4. Preserves volatile and `OccurrenceId` identity.
5. Strictly decreases a well-founded termination measure (expression/plan size, Filter-above-Sort inversion count for S3 commute, or missing-guard count for S9), so **running Rule S to a fixed point terminates by construction** (expansion budget remains a secondary safety cap).

**Completeness exit criterion**: Every Spark 4.3.0 optimizer rule arm in `docs/plan-rule-audit.md` must be classified as one of: `need-implied`, `annihilator`, `fact-source`, `mover` (with written no-C argument), or `physical`.

### Admitted Rule S Rewrites (audited against Spark `v4.3.0`)
| # | Rewrite | Exact Spark `v4.3.0` basis & termination measure |
|---|---|---|
| S1 | **Unused projection pruning & liveness** | Drop unreferenced `Project` items (tracking bound IDs, hidden sort inputs, and shared `With` defs); recompute volatile barriers after pruning. Measure: node count. |
| S2 | **Empty relation, `LIMIT 0`, redundant `LIMIT`/`OFFSET`** | `Limit 0`, `Offset >= static_max_rows`, `Filter(FALSE \| NULL)` → typed empty relation preserving analyzed schema; compose adjacent `Limit`/`Offset`. Invariant: `static_max_rows <= spark.maxRows` everywhere, and `static_min_rows` is computed conservatively (`Range`/`One`/`VALUES`/`LocalRelation` exact; `Filter` drops `min` to `0`; `Limit n Offset m` gives `min(n, max(0, min - m))`). Measure: operator count. |
| S3 | **Sort elimination and Filter-Sort commutation** | Remove redundant sorts and constant keys. A deterministic predicate may cross a sort when the predicate is total or all passing rows are demanded. Under full demand even a partial key stays lazy until after filtering. Preserve filter order, refine integral domains, refresh pending definitions and apply D1-B to the surviving keys. Under a counted limit or offset, a partial predicate stays above the sort for D2-A. Each step removes a sort or a Filter-above-Sort inversion. |
| S4 | **Null propagation & null-test elimination** | After S8 folding and alias resolution: `Bound.null_intolerant` call with literal `NULL` → typed `NULL`; `COALESCE` drops all literal `NULL`s and truncates after first non-nullable child; `IsNull(nonNull)` → `FALSE`, `IsNotNull(nonNull)` → `TRUE`, `EqualNullSafe(x, NULL)` → `IsNull(x)`. Measure: expr size. |
| S5 | **Boolean absorption and predicate NULL rewrite** | Fold Boolean constants while preserving observable draws. Before splitting filter conjuncts, split both OR arms into conjuncts or both AND arms into disjuncts. A deterministic singleton included in the other arm absorbs it. Reject unproved common factors with partial terms as `U-boolean-factor`. After analysis, a Boolean NULL predicate becomes false. Only `IF` coerces a NullType predicate to Boolean. Each rewrite removes expression nodes. |
| S6 | **Conditional pruning & equal branches** | Drop `WHEN FALSE \| NULL`; truncate after `WHEN TRUE`; `IF(c, a, a)` → `a` (deterministic `c`); `CASE` drops trailing deterministic conditions whose results are **contextually (bit-exact) equivalent** to the explicit/implicit `ELSE` (`expressions.scala:645-700`, tightened per Signed-Zero Contextual Equivalence below). Measure: expr size. |
| S7 | **Exact integral algebraic identities & zero annihilation** | Same-type integral `x + 0` / `0 + x` → `x` and `x * 1` / `1 * x` → `x` (preserving analyzed output nullability), plus deterministic **non-nullable** integral `Mul` containing literal `0` → `0` (annihilator, which may elide an unused sibling failure). Never reassociates checked ANSI/TRY chains, never extends to nullable `* 0`, decimal, float (`-0.0 + 0.0 = +0.0`), or `x - x`. Measure: expr size. |
| S8 | **Self-comparison & safe constant folding** | `e <=> e` → `TRUE` (deterministic `e`); `e = e` / `e <= e` / `e >= e` → `TRUE`, `e != e` / `e < e` / `e > e` → `FALSE` when deterministic and non-nullable (`expressions.scala:577-609`). Bottom-up constant folding runs ONLY on `Bound.foldable == true` expressions and **never raises**; failed folds remain unfolded. Measure: expr size. |
| S9 | **Safe `IsNotNull` filter guard inference** | Prepend `IsNotNull(a)` before a null-intolerant top-level filter conjunct whenever `a`'s definition is **total or already pinned/evaluated** (covering source columns, volatile-Project items, AND total deterministic Project items). If `a` is a fallible unpinned deterministic item, prepending `IsNotNull(a)` would enlarge the need set (breaking condition 3), so reject narrowly (`U-notnull-guard`) rather than evaluate `a` eagerly. Measure: absent guard count (fires at most once per `(filter, attr)`). |

S9 follows null-intolerant inputs of a top-level IsNotNull expression. It preserves the order of explicit attribute tests. A pending partial input may skip the inferred guard only when the first term already needs it unconditionally, even in a one-term filter. Private With keys retain the filter context of their bodies.

Normalization decreases the lexicographic measure of live operator count, sort/filter inversions, deterministic project/slice inversions, Boolean operators under negation, expression node count and remaining atomic alias depth. Pushing negation inward reduces the fourth component even when it adds a NOT node. S9 runs once after convergence.

### Signed-Zero Contextual Equivalence in S6 (`-0.0` vs `0.0`)
S6 equal-branch elimination (`IF(c, a, a) -> a` and `CASE` trailing branch pruning) requires **contextual (bit-exact) equivalence** (`f32::to_bits` / `f64::to_bits` in `Literal::eq` in `src/ir.rs`), **not** SQL value equality (`=`). Accordingly, `IF(c, -0e0, 0e0)` and `CASE WHEN c THEN -0e0 ELSE 0e0 END` (using `DOUBLE` literals; plain `-0.0` is `DECIMAL(1,1)` in Spark SQL) are **not** folded: each branch retains its IEEE 754 sign bit. SQL equality (`=`), `ORDER BY`, and (once implemented) `GROUP BY`/`JOIN` continue to equate `-0.0 = 0.0` per Spark's `NormalizeFloatingNumbers` contract.

**Why (source-verified Spark 4.3.0 implementation artifact, not a contract)**:
- In Spark `v4.3.0` (`sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/expressions/literals.scala:567-576`), `Literal.equals` compares boxed values using Scala `Any ==` (`-0.0 == 0.0` is `true`) while `hashCode` hashes raw IEEE bits—violating Java/Scala's `equals`/`hashCode` invariant.
- Because `SimplifyConditionals` (`sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/optimizer/expressions.scala:645-700`) calls `semanticEquals` (which delegates to `Literal.equals`), Spark folds `-0e0` and `0e0` inconsistently depending on syntax: `IF(c, -0e0, 0e0)` keeps `trueValue` and outputs `[-0.0, -0.0]`, whereas the semantically identical `CASE WHEN c THEN -0e0 ELSE 0e0 END` drops the `WHEN` arm and keeps `ELSE`, outputting `[0.0, 0.0]`.
- That fold corrupts downstream sign-observing expressions (`CAST(x AS STRING)` flips between `"-0.0"` and `"0.0"`, and `atan2(x, -1e0)` flips between `-π` and `+π`), directly contradicting Spark's own `NormalizeFloatingNumbers` (`sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/optimizer/NormalizeFloatingNumbers.scala:30-35`), which restricts `-0.0 -> 0.0` normalization to equality/grouping/ordering keys and explicitly preserves signed zero in general expression outputs.
- **Prior art alignment**: Apache DataFusion (`datafusion/common/src/scalar/mod.rs:325-326`) compares floating-point literals by `to_bits()` in structural equality.
- **Differential suite accounting**: Five historical probes (`c_cr3_negative_zero`, `c_cr3_negzero_df`, `c_cr3_negzero_if`, `c_cr3_sort_neg_zero`, `c_cr4_opus_case_nested_else_negz`) trigger this exact Spark `SimplifyConditionals` artifact; `goose-connect` preserves exact per-row IEEE sign bits (`D9-signed-zero-fold`) instead of imitating the broken fold.

### Spark 4.3.0 Arithmetic Reassociation & Canonicalization Bugs (Not Imitated)
`goose-connect` evaluates integral (`ANSI`, `TRY`, `LEGACY`) and floating-point (`FLOAT`, `DOUBLE`) `Add`/`Multiply` chains strictly left-to-right according to their written AST, applying only exact identities (`+ 0`, `* 1`, non-nullable `* 0` for integral types) and per-node commutativity in equivalence checks (never associative flattening). We deliberately **do not** imitate three source-verified Spark `v4.3.0` Catalyst bugs inherited from pre-ANSI wrapping arithmetic:

1. **Bug Q1 — `ReorderAssociativeOperator` assumes associativity for non-associative ANSI/TRY integer arithmetic** (`sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/optimizer/expressions.scala:272-340`):
   - Two's-complement wrapping arithmetic (`LEGACY` mode) is associative modulo $2^n$, so regrouping literals was sound when legacy mode was Spark's default. Checked overflow arithmetic (`ANSI` and `TRY`) is **not** associative, yet Spark `v4.3.0` still rewrites any deterministic integral `Add`/`Multiply` chain whenever `literals.nonEmpty`.
   - Spark contradicts itself on semantically equivalent expressions:
     - `SELECT (id + 9223372036854775807) + (-1) FROM range(1, 2)` returns `9223372036854775807` in Spark, while `SELECT (id + 9223372036854775807) - 1 FROM range(1, 2)` raises `ARITHMETIC_OVERFLOW`.
     - `SELECT x + (-1) FROM (SELECT id + 9223372036854775807 AS x FROM range(1, 2))` returns `9223372036854775807` in Spark, while adding a second use `SELECT x + (-1), x FROM ...` disables `CollapseProject` and raises `ARITHMETIC_OVERFLOW`.
     - `SELECT (id + 9223372036854775807) + 1 FROM range(-1, 0)` (and even on empty `range(0)`!) raises `ARITHMETIC_OVERFLOW` at plan time in Spark instead of returning `9223372036854775807` (or 0 rows).
     - `SELECT try_add(try_add(id, 9223372036854775807), 1) FROM range(-1, 0)` returns `NULL` for every row in Spark instead of `9223372036854775807`.
     - Single-literal regrouping: `(x + 1) + y` is rewritten to `(x + y) + 1`, altering intermediate overflow on `(x = INT_MAX, y = -1)`.
   - **Live corroboration**: Running Spark 4.3.0 with `spark.sql.optimizer.excludedRules=org.apache.spark.sql.catalyst.optimizer.ReorderAssociativeOperator` makes `c_cr2_p4_12` and `c_cr2_p4_14` raise `ARITHMETIC_OVERFLOW` and makes `try_add(try_add(id, MAX), 1)` on `range(-1, 0)` return `9223372036854775807` — matching `goose-connect` verbatim.
   - **Differential suite accounting**: Two historical probes (`c_cr2_p4_12`, `c_cr2_p4_14`) rely on Spark's overflow-bypassing reassociation; `goose-connect` raises `ARITHMETIC_OVERFLOW` (`SQLSTATE: 22003`) per the ANSI contract (`D10-ansi-overflow-reassoc`). Note that the reverse direction (`(id + MAX) + 1` or `try_add(try_add(id, MAX), 1)` on `id = -1`, where Spark fails/returns `NULL` and `goose-connect` returns `MAX`) also holds under left-to-right semantics.

2. **Bug Q2 — `ReorderAssociativeOperator` overwrites inner `evalMode` across mixed ANSI/TRY/LEGACY chains** (`expressions.scala:276, 284, 306`):
   - Spark's source contains an explicit `// TODO: do not reorder consecutive Add's or Multiply's with different failOnError flags`, because `flattenAdd`/`flattenMultiply` matches `Add(l, r, _)` ignoring inner `evalContext` and rebuilds the entire chain with the outer node's mode.
   - `SELECT try_add(id + 9223372036854775807, 1) FROM range(-1, 0)` silently overwrites the inner ANSI `+` with `TRY` and folds to `NULL`; `SELECT try_add(id, 9223372036854775807) + 1 FROM range(-1, 0)` overwrites the inner `TRY` with ANSI and throws `ARITHMETIC_OVERFLOW` at plan time. `goose-connect` preserves every node's own `evalMode`.

3. **Bug Q3 — `Add.canonicalized` / `Multiply.canonicalized` falsely assert associativity for IEEE-754 floats and checked/TRY integers** (`arithmetic.scala:482-495, 661-668`, `Expression.scala:1396-1448`):
   - Both `Add` and `Multiply` mix in `CommutativeExpression.buildCanonicalizedPlan`, which flattens nested same-mode trees and sorts all leaves by `hashCode`, treating differently parenthesized chains as `semanticEquals` in `SimplifyBinaryComparison`, `SimplifyConditionals`, and `BooleanSimplification`.
   - Live-verified wrong answers in Spark 4.3.0:
     - Floating-point rounding: `((1e16 + (-1e16)) + 1.0) = (1e16 + ((-1e16) + 1.0))` evaluates to `1.0 = 0.0 = FALSE` under IEEE-754, yet Spark folds `=` to `TRUE`.
     - Floating-point underflow (`PushFoldableIntoBranches` + `Multiply.canonicalized`): `(IF(x > 0e0, x * 1e-200, 0e0) * 1e200) = (IF(x > 0e0, x * 1e200, 0e0) * 1e-200)` at `x = 1e-200` evaluates to `0.0 = 1e-200 = FALSE`, yet Spark folds `=` to `TRUE`.
     - Checked/TRY integers: `try_add(try_add(x, y), z) <=> try_add(x, try_add(y, z))` at `(2147483647, 1, -1)` evaluates to `NULL <=> 2147483647 = FALSE`, yet Spark folds `<=>` to `TRUE` (and collapses `IF(id > 0, left_assoc, right_assoc)` at `id = 0` to `left_assoc = NULL` instead of `2147483647`).
   - `goose-connect`'s rewrite matchers (`same()` and `same_pred_with(..., Some(cols))`) allow only sound per-node commutativity (`a + b` vs `b + a` when all referenced facts are known and evaluation/failure order is provably unchanged), never associative flattening; unrestricted per-node `same_pred()` is confined to the fail-closed `U-boolean-factor` rejection check. Stock GooseDB preserves exact IEEE-754 evaluation order without reassociating floating-point arithmetic.

**Explicitly excluded from Rule S**: Catalyst's 6-batch physical schedule, `ConvertToLocalRelation`, `CollapseProject`, `ConstantPropagation`, `PushFoldableIntoBranches`, `ReorderAssociativeOperator` chain regrouping, CSE hoisting, and codegen flags. Unproved Boolean factoring remains behind its narrow rejection (`U-boolean-factor`).

---

## 4. Need-Based Operational Semantics (Rule E)

### 4.1 The `⊥` World, Failure Propagation, and Runtime Rejection Precedence
Every evaluation of an expression on a row produces either a Spark value or `⊥(c)` (failure with Spark error descriptor `c`).
- **Absorption**: If an argument needed by a call yields `⊥(c)`, the parent call yields `⊥(c)` without evaluating later arguments or generating a second failure.
- **Filter**: A row whose predicate yields `⊥(c)` records `c` in `N` and counts as **non-passing** for downstream row demand (`Filter` continues demanding child rows until `K` passing rows are found or the child ends; `N` collects every `⊥` encountered up to and including the `K`-th passing row).
- **Sort**: If any needed sort key yields `⊥(c)`, the Sort outputs **no rows**, so nothing above the Sort is needed.
- **Rule E & `N ∪ R` precedence**: Let `N` be the needed Spark error descriptors and `R` be the needed runtime rejection IDs (`U-...`). If `N ∪ R` is non-empty, **any element of `N ∪ R` is admissible** (matching fail-fast batch execution; never infer a runtime rejection from an unevaluated arm). If `N ∪ R` is empty, Goose returns the exact rows of Rule V.

### 4.2 Source Order and Row Demand

- `Range`, `VALUES`, `LocalRelation` and `One` have exact cardinality and a private
  zero-based ordinal in step or input order. Slicing uses this ordinal when
  unsorted or to break ties after a non-unique sort.
- `Scan` starts with bounds `[0, u64::MAX]` and no ordinal, uniqueness or
  non-null guarantees. Its slices use only the nearest explicit sort keys.
  Without a sort, any input rows can be peers. A binding limit or positive
  offset makes peer selection observable across all subsequent operators.
  Reject a failure that depends on this selection with `U-peer-limit` and a
  partial filter before an unproved stopping row with `U-limit-prefix`.
- `Empty` registers its typed columns with zero rows and no ordinal. Rule S
  eliminates undemanded work before scheduling. A sort supplies no ordinal
  for seeded draws (`U-seed-source`). Live volatile scan projections would
  require unbounded materialization and give `U-draw-scan`. The single row of
  a global aggregate, followed only by projections and filters, needs neither:
  Spark evaluates it in partition 0, so its draws use the one-row stream.
- GooseDB's `ConstantFolding` never folds `ExternalScalar` (`spark.raise_error`),
  and zero-column scans retain physical row multiplicity (known-empty files lower
  to a zero-row `Values`, non-empty scans project a physical column for row count).
  No separate scan row-anchor gate is needed.
- For unordered `LIMIT n`, check cardinality `min(n, full_len)` and multiset
  inclusion in the full result. With ties, also compare the ordered key prefix
  against Spark, allowing different rows with equal keys.
- Top-down row demand: Root = `all`; `Project` = `d`; `Filter` = `none` / `all` / child rows up to the `K`-th passing row; `Limit n Offset m` = `none` if `d = none` or `n = 0`, else `first (m + min(n, d))`; `Sort` = `all` if `d != none`, else `none`.

### 4.3 Operator Value Need & Decisions D1 / D2
- **Root**: all output columns on all output rows.
- A **`Project`** pins only items whose syntax contains a volatile call (`produces_draw`). A materialized CTE protects those occurrences. A deterministic computation over a bound draw stays lazy and visible to cast-chain checks. Its transitive `Fact::volatile` still participates in `U-random-guard` admission.
- **`Filter`**: top-level conjuncts evaluated strictly left-to-right; `c_j` is needed on row `r` iff `c_1 .. c_{j-1}` all evaluated to `TRUE` on `r`.
- **`VALUES` / inline tables**: Spark evaluates inline-table cells upfront at analysis (`EvaluateUnresolvedInlineTable.scala:44-104`, `finishAnalysis.scala:92-106`), wrapping failures as `INVALID_INLINE_TABLE.FAILED_SQL_EXPRESSION_EVALUATION` (`42000`). The analyzer admits proven valid literal cells and rejects fallible inline cells with **`U-local`**.
- **Volatility admission (`U-random-guard`)**: Any fallible evaluation whose need or input depends (directly or transitively across operators) on a `Volatile` expression is rejected with `U-random-guard`.

#### Decision D1 (Sort Keys) — D1-B Semantics + Narrow `U-sort-key-lazy` + K5
- **Semantics**: 0 or 1 actual row needs no private sort key; `k_1` is needed when `|R| >= 2`; `k_j` (`j >= 2`) is needed only on rows tied on `k_1 .. k_{j-1}` under Spark sort equality (`NULL = NULL`, `NaN = NaN`, `-0.0 = 0.0`). *(Provisional Top-K refinement: tie groups strictly past a `LIMIT` prefix need no suffix keys once K5 exists; before K5, fallible suffixes are rejected.)*
- **Admission on GooseDB (zero nested window SQL)**:
  - All keys total → native GooseDB sort.
  - `static_max_rows <= 1` → Sort eliminated by S3.
  - Fallible `k_1` with **`static_min_rows >= 2`** (e.g. `SELECT id FROM range(10) ORDER BY 10 DIV id`) and all later keys total → **admitted natively** (eager `k_1` is exact Rule E!).
  - Proven unique earlier prefix (e.g. `Range` ID key) → drop unnecessary suffix keys.
  - Unproved fallible `k_1` with `static_min_rows < 2` (dynamic singleton possible, e.g. after `Filter`) OR unproved fallible secondary key `k_j` (`j >= 2`) → reject cleanly with **`U-sort-key-lazy`** and track under **K5**.

#### Decision D2 (Fallible Filter/Project under `LIMIT`) — D2-A (`U-limit-prefix` + K4)
- **Single-query execution (invariant I7 restored)**: No multi-statement window probes and no `emit.rs` materialized-CTE probes.
- **Narrowing before `U-limit-prefix`**:
  1. Run Rule S (eliminating `Limit 0`, redundant limits, unused projections).
  2. Skip if `m + n >= static_max_rows`.
  3. Skip if a surviving `Sort` sits below the `Limit`.
  4. Lift deterministic output-only fallible projections **above** the `Limit`.
  5. Compute totality using range & type facts (`id + 1 > 5` on bounded `Range`, widening casts, total comparisons).
  6. Clamp `Range` directly when only `Project` sits between `Range` and `Limit`.
  7. Reject with **`U-limit-prefix`** ONLY when a binding counted `Limit` still has a surviving fallible `Filter` (or unliftable volatile-pinned fallible `Project`) beneath it. Track under **K4** (deferred per-row errors / prefix commitment in GooseDB).

### 4.4 Inside an Expression (`EvalContract` — Frozen 6-Arm `Policy`)
Coupled directly to `Policy` in `src/functions/mod.rs` (zero drift between spec and registry):
1. `Always`: left-to-right across all arguments.
2. `StrictRight` (**n-ary**): evaluates arguments left-to-right, stopping immediately on the first `NULL` (or `⊥`).
3. `DivisorFirst`: evaluates divisor first; evaluates dividend iff divisor is not `NULL` (ANSI) or not `NULL` and not `0` (legacy). Under ANSI, evaluates dividend even on non-nullable paths (no `nullable_path` codegen branch).
4. `RightIf(Test::NotFalse)` (`AND`) / `RightIf(Test::NotTrue)` (`OR`): left first, right iff left did not settle.
5. `Branches` (`IF`, `CASE`): conditions in order until first `TRUE`, then selected branch only.
6. `Coalesce`: arguments in order until first non-`NULL`.

(`elt` and `IN` expand in Analyzer Expansion into `CASE`/`With` + `OR` chains, so `Policy` stays frozen at 6 arms.)
- **Shared inputs (`With` / `BETWEEN`)**: evaluated at most once per row at first needed use; emitter enforces guard dominance (never duplicating a fallible/volatile operand except via `Ref`). If GooseDB cannot preserve guarded single evaluation, reject with `U-shared-guard` and track under **K1**.

---

## 5. Wire Error Identity (Rule W — Spark `v4.3.0:ErrorUtils.scala:219-280`)

1. **gRPC status**: `tonic::Code::Internal`. Outer gRPC code and message MUST equal the serialized `google.rpc.Status` code and message verbatim.
2. **`grpc-status-details-bin`**: serialized `google.rpc.Status` containing `google.protobuf.Any` wrapping `google.rpc.ErrorInfo`:
   - `domain`: `"org.apache.spark"`
   - `reason`: concrete JVM exception class name
   - `metadata["classes"]`: JSON array of full JVM hierarchy ending in `"java.lang.Object"`
   - `metadata["errorClass"]`: exact Spark condition (including subclass)
   - `metadata["sqlState"]`: Spark SQLSTATE via `ErrorClassesJSONReader` (subclass → parent → omitted if Spark defines none)
   - `metadata["messageParameters"]`: JSON object matching Spark's parameter key set, rendered via Spark 4.3.0 `error-conditions.json` templates
3. **Operation-keyed error descriptors**: `SparkError { condition, exception_kind, sql_state, params }` (NOT condition-only lookup, since `CAST_INVALID_INPUT` maps to three JVM exception classes). Resolution emits plain `AnalysisException` for `AMBIGUOUS_REFERENCE` and `FAILED_FUNCTION_CALL`. CheckAnalysis uses `ExtendedAnalysisException`. A protobuf Range with step zero retains plain JVM `IllegalArgumentException` without Spark metadata. A condition-bearing argument exception uses `SparkIllegalArgumentException`.
4. **Size limits & `FetchErrorDetails`**: Omit `errorId` in step 2 (no `FetchErrorDetails` RPC). Enforce safe UTF-8 truncation on message (2048 B) and parameter values (1024 B metadata budget) while ALWAYS preserving valid JSON, `classes`, `errorClass`, and `sqlState`.
5. **Interim runtime marker (until K3 lands)**: Per-query `SparkErrorSite` table indexed by `site_id`; emitted marker carries `(nonce, site_id)` plus bounded dynamic values, failing closed on corruption. Unclassified scan failures give `U-scan-runtime`. Other kernel-native fallthrough surfaces as Spark `INTERNAL_ERROR` (`XX000`, `SparkException`) and fails the gate. Both emission and decoding enforce a 200-byte budget for the site ID and encoded dynamic fields. A NULL source ordinal cannot null out a marker.
6. **`UNIMPLEMENTED` (`U-...`) separation**: `tonic::Code::Unimplemented` with `[U-<id>]` message + `ErrorInfo { domain: "goose-connect", reason: "UNIMPLEMENTED", metadata: { "rejectionId": "U-<id>" } }`, strictly outside Spark's exception hierarchy.

---

## 6. GooseDB Kernel Requirements (K1–K5, unposted until sound + user approval)

| ID | Kernel requirement | Semantic origin |
|---|---|---|
| **K1** | Documented expression evaluation contract (lazy `CASE`/`AND`/`OR`/`COALESCE`, no CSE hoisting across conditional positions / `U-shared-guard`, failed constant folding never throws, ordered fallible filter barriers) | §4.4 |
| **K2** | Volatile/stateful projection boundary (prevent both direct predicate pushdown and indirect derived CTE restrictions at `cte.rs:329-342`) + no-spurious-errors guarantee | §4.3 + Track B E1 |
| **K3** | Structured caller-raised error `error(condition, message, ...)` (`user_raised`, preserved across Rust query stream `query.rs:582-590` and Arrow C stream `export.rs:152-155`, reconciled with `TryEval` & E1 `UdfError::Raised` + non-recoverable `internal` contract violations) | §5 + Track B U3 |
| **K4** | Prefix-bounded evaluation under `LIMIT`/`OFFSET` (deferred per-row errors / prefix commitment so failures past the stopping row cannot escape across parallel batches) | §4.3 D2-A (`U-limit-prefix`) |
| **K5** | Cardinality-sensitive & peer-sensitive lazy sort-key evaluation (0/1 row skips keys; `k_j` evaluates only on `k_1..k_{j-1}` ties + Top-K prefix relevance) | §4.3 D1-B (`U-sort-key-lazy`) |

---

## 7. Sound Gate & Testing Architecture

### Combining Spark `local[1]` and `local[4]`
Classify each differential case **per master**:
- **Pass** iff each master is `equal`, `equivalent-error`, or `B-verified`.
- A successful default `local[1]` run matching Goose's schema, nullability and rows can verify a `local[4]` runtime failure.
- **`C-regression`** (blocking, 0 allowed): Goose raises where **both** `local[1]` and `local[4]` return values (except the explicitly audited closed-set `D10-ansi-overflow-reassoc` cases where Spark's `ReorderAssociativeOperator` bug bypassed ANSI overflow).
- **`mismatch`** (blocking, 0 allowed; never waived by ledger): value, type, or nullability difference, or kernel-native `INTERNAL_ERROR` fallthrough.
- **Analysis errors are NEVER `B`** (always blocking).

### Needness Witness (ANSI-off is corroborating only, never sufficient)
When Spark raises a runtime error and Goose returns values (or both raise different classes because Spark raised an unneeded error):
1. Run Spark **with ANSI ON** across the fixed witness matrix (`local[1]`, `subexpressionElimination=false`, `codegen.wholeStage=false`, excluding `ConstantFolding`/`ConvertToLocalRelation` where needed).
2. If any ANSI-on witness matches Goose's rows (with schema + nullability) or Goose's error class → **`B-verified`** (auto-pass; cross-check ANSI-off when semantically comparable).
3. Otherwise → **`B-unverifiable`** (blocking!) until verified by an ANSI-on sentinel/paired-control witness or signed in the ledger with a closed-enum mechanism tag.

### Golden suite checks
1. `extract.py`: preserve exception hierarchy, `SQLSTATE`, and parameters from `.sql.out`.
2. `runner.py`: inspect wire `getCondition()`, `getSqlState()`, exception class (no text regexing).
3. `runner.py`: record full schema **including nullability** (not `simpleString()`).
4. `golden.py`: typed JSON row comparison (distinguish SQL `NULL` from string `"NULL"`, avoid delimiter ambiguity).
5. `golden.py`: peer-aware tie comparison on top-level `ORDER BY`.
6. `compare`: separate coverage report from CI gate; require full manifests in CI; prevent ledger entries from turning value mismatches into green passes.
