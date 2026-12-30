# Spark 4.3.0 Function Registry Design (`FuncDef` / `Bound`) & GooseDB E1/K1–K5 Alignment

Status: **Approved** (Design Roundtable: Lead + Fable 5.2 + GPT-6.3 Astra; Fable final gate `APPROVE-WITH-MINOR-NOTES`, all pins 1–8, Astra §3.5/§3.7 trace items, and upstream notes U1–U7 folded in).

---

## 0. Four-Layer Architecture & Freeze Scope

| Layer | Owns | Frozen in this milestone? |
|---|---|---|
| **1. Scalar `FuncDef`** | Identity, `aliases`, arity, `ConstSpec`, declarative `InputSpec`, `Stability`, `positional`, `null_intolerant`, frozen 6-arm `Policy`, `errors: &[(&str, SparkExceptionKind)]`, `rejections`, canonical `Bind` | **YES — scalar rows only** |
| **2. Analyzer Expansion & Resolution** | `RuntimeReplaceable` / `InheritAnalysisRules`, `With` shared definitions (owning `Budget`), overload selection, ANSI/legacy coercion helpers, `SQLConf` default-deny capture (`Ctx`), invoked alias preservation (`Attr.name`), cardinality-changing expansions (e.g. `window(ts, duration, slide)`) | **Interface frozen**; rules grow additively |
| **3. Scalar `Bound`** | Resolved signature, per-call `Params` (including per-call `eval_mode`), `Bound.null_intolerant`, `Bound.fallible`, `Bound.foldable`, `Bound.context_independent_foldable`, `Bound.positional`, `OccurrenceId`, `StateKind`, `EvalContract`, physical lowering (`Tpl` / E1) | **YES — scalar `Bound` only** |
| **4. Non-scalar families (`AggDef`/`AggCall`, `WinDef`/`WinCall`, `GeneratorDef`, `HofDef`)** | Separate definition/call tables; unified name-lookup stubs only for diagnostics (e.g. nested generator error, missing `OVER`, `U-aggregate-call` / `U-window-call`) | **NO — out of freeze scope** |

---

## 1. Frozen Scalar Contracts (Pins 1–8 & Astra §3.1–§3.8)

1. **Stability, positional identity, foldability, and state**:
   - `Stability::{Immutable, Stable, Volatile}`; `StateKind::{None, Scratch, OrderedStream}`.
   - `Bound::positional()`: true for inherently positional leaves (`monotonically_increasing_id`, `spark_partition_id`) OR any call carrying a `Seed` (distinct from unseeded `rand()`, which does not inherit `U-seed-guard`).
   - Explicit `Bound.foldable: bool` and `Bound.context_independent_foldable: bool` (never derived solely from `!volatile`; Spark defaults `foldable = false`).
   - Deleted dead fields: `FuncDef.throwable`, `FuncDef.expensive`, `Ctx.codegen`, `EvalContract.nullable_path`, `Tpl::Agg`, `U-sum-order`.
2. **Logical `OccurrenceId` (Pin 1)**:
   - Every `OrderedStream` / positional call gets a fresh `OccurrenceId(u32)` from `Budget`.
   - **Critical invariant**: `OccurrenceId` identifies distinct mutable stream state, and **NEVER enters seed derivation** — in Spark, `SELECT rand(7), rand(7)` returns two equal columns with independent state initialized from `(seed, partitionIndex)`. Add `SELECT rand(7), rand(7)` as a conformance witness.
   - Sharing occurs ONLY via explicit `Kind::With` / `Kind::Ref`.
3. **Generalized `ConstSpec` & typed `Params`**:
   - `ConstRole::{Literal(Need), Seed(Need), TargetType}`; `ConstSpec::{None, Positions, EvenPositions, TailFrom}`; `Need::{SparkLiteral, SparkFoldable, LoweringRequired, LoweringOptional}`.
   - `Params { eval_mode: Option<Mode>, target: Option<T>, seed: Option<i64>, literals: Vec<(usize, Literal)>, options: Vec<(String, String)> }` (source-position indexed, preserving omitted vs explicit `NULL`).
   - `Bound::verify` is data-driven from `ConstSpec`.
4. **Per-call `EvalMode` & `TryEval` (Pin 3)**:
   - `Ctx.mode` is immutable session mode; per-call `TRY` override lives in `Params.eval_mode = Some(Mode::Try)`.
   - **Lowering invariant**: `Mode::Try` recovers ONLY the call's own body failure; argument subtrees (and nested implicit casts) NEVER sit inside an engine TRY scope. Witness: `try_add(CAST('x' AS INT), 1)` raises under ANSI.
   - Subtree-scoped `TryEval` (e.g. non-numeric `try_add`) ships as **`U-try-eval`** until K3 settles subtree recovery.
5. **Analyzer-owned Expansion (Pin 4)**:
   - Expansion-only defs (`nvl`, `nullif`, `between`, `try_*`, `elt`, `IN`) expand during Analyzer Expansion (with `&mut Budget`, allocating `Kind::With` IDs) and **never produce a `Bound`** of their own.
   - `Bind` stays pure and allocation-free.
   - Verifier invariant: no fallible or volatile operand appears twice after expansion except through `Kind::Ref`.
6. **Frozen 6-arm `Policy` (Pin 2)**:
   - `Policy::{Always, StrictRight, DivisorFirst, RightIf, Branches, Coalesce}` — see [evaluation semantics](eval-semantics.md) §4.4. `elt` and `IN` lower in Expansion (`CASE`/`With` + `OR` chain).
   - Partial strictness (e.g. `concat_ws` NULL separator vs NULL subsequent arg; Astra §3.5) is modeled accurately via `Bound.null_intolerant = false` + custom contract/expansion.
7. **Declarative coercion, `SparkError` descriptors & analyzer sequencing (Pins 5–8, Astra §3.5/§3.7)**:
   - `FuncDef.errors: &'static [(&'static str, SparkExceptionKind)]` (operation-keyed for Rule W).
   - Declarative `InputSpec` backed by shared `types::implicit_cast(expr, target, ctx.mode)` (ANSI/legacy coercion matrices, `NullType` literal coercion, `TypeCollection` order, decimal precision, complex-type merging).
   - Default-deny `SQLConf` invariant (`U-configuration`); session identity (`current_user`, `current_database`, `current_catalog`) additive on `Ctx`.
   - **Porting checklist (Pin 6)**: (a) list every `SQLConf` key the v4.3.0 expression reads and confirm default behavior; (b) pass `ctx.tz` explicitly in every zone-sensitive template (never rely on GooseDB session zone); (c) cross-check `null_intolerant` against Spark v4.3.0 `Expression.nullIntolerant`.
   - **New `U-` IDs & `java.lang.Math` (Pins 7–8)**: Every new `U-` ID (`U-try-eval`, `U-named-arg`, `U-collation`, etc.) lands with a reachable witness in the same commit. `java.lang.Math` functions (`sin`, `cos`, `tan`, `cbrt`, `atan2`, `hypot`) default to numbered rejection until a ULP tolerance policy exists.

---

## 2. Rejection coverage

Every unsupported signature must use `crate::unsupported` with a literal ID.
Declare runtime rejection IDs in the function registry. Each ID needs a
repro in the [divergence ledger](divergences.md) backed by a Spark snapshot
case or a [standalone probe](../scripts/diff/probes.py). The
[differential gate](../scripts/diff/README.md) checks all Rust source files
and compares the observed rejection IDs and phases.

---

## 3. Upstream GooseDB Drafts (E1 + K1–K5 — all unposted until sound + user approval)

All drafts will be re-verified on a single pinned GooseDB commit (`bf1a482`):
- **K1**: Expression evaluation contract (lazy `CASE`/`AND`/`OR`/`COALESCE`, no CSE hoisting across conditional positions including `U-shared-guard`, failed constant folding never throws, ordered fallible filter barriers).
- **K2**: Volatile/stateful projection boundary (preventing both direct pushdown and consumer-side `MATERIALIZED` CTE derived restrictions at `cte.rs:329-342`) + no-spurious-errors guarantee.
- **K3**: Structured caller-raised `error(condition, message, ...)` (`user_raised`, preserved across `query.rs:582-590` and `export.rs:152-155`). Explicit subtree `TRY` (for Spark `TryEval`) must recover classes 1 (engine value errors — re-confirm `TypeMismatch`/`InvalidSql` on `bf1a482`) and 2 (`user_raised`) and NEVER class 3 (`internal` contract violations), while keeping `Expr::Try` fallible in `properties.rs:376-391` whenever a non-recoverable error can escape.
- **K4**: Prefix-bounded evaluation under `LIMIT`/`OFFSET` (deferred per-row errors / prefix commitment).
- **K5**: Cardinality-sensitive & peer-sensitive lazy sort-key evaluation.
- **E1**: Keep single uniform `partition_state` trait (drop/measure lock claim); keep `UdfError::Raised` as an optional extension so E1 is postable independently of K3; state the `VALUES`-to-`UnionExec` multi-pipeline state reset as a hypothesis until isolated by the U2 counter-UDF experiment; include partial-batch retry (`project.rs:103-121`) replay safety; update `plan-layer-design.md` §8.5.
