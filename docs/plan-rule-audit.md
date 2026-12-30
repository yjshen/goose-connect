# Spark optimizer rule audit

This audit records the Spark 4.3.0 rules and physical evaluation risks
considered when designing the planner. The [evaluation contract](eval-semantics.md)
defines current behavior, including where evaluation differs from Spark.
The [ledger](divergences.md) lists active rejection IDs and repros.
[Expression arms](#expression-arms-in-the-admitted-slice) lists the matches
behind the optimizer summary.

## Placement decisions

**Filter order (NP 4 and NP 9).** After merging Filters, propagate constants
and rebind changed expressions. Refuse residual equality inference that can
change where a shared attribute throws. The three QueryPlanConstraints helpers
below run inside the constraint computation, outside the list of registered
rules. Treating this as null inference alone would miss Spark 4.3 literal
substitution into predicates such as `IS NULL`.

Spark 4.3.0 `execution/basicPhysicalOperators.scala:140–148,181–232,242–249`
classifies `IsNotNull` using strict calls with attribute leaves only. A literal
leaf keeps the expression among ordinary predicates. Normalize negated null
tests before classification. Whole-stage FilterExec emits a direct check at
first reference, refines that attribute, then runs unused or complex checks
last. Only TRUE advances. Without whole-stage codegen, checks come first and
scalar AND continues on NULL. A P2 local predicate retains its original scalar
expression. Predicate factory mode separately controls generated division.
Projects in both local batches and P4 constant evaluation use interpreted division.

**Prefix demand (NP 7).** Check the full chain before pruning and again
after sort elimination and Project motion. A pending fallible projection
requires a proof of [prefix demand](eval-semantics.md) under Decision D2.
Merge adjacent deterministic plain limits by minimum at every depth.
Filters retain separate counters. Check mixed and volatile segments for
`U-limit-chain` before composing slices.
Each child supplies an upper bound, including an inner LIMIT 0.
A direct local Limit retains P2 eligibility. OFFSET blocks the early batch.
Move deterministic Projects across positive offsets in P3, after pruning.
Retry local evaluation after convergence, including when P3 has removed
an explicit zero offset. A plain prefix normally projects skipped rows.
Top-K discards those rows first and pins the projection. Refuse explicit
multi-partition Range prefixes (`U-partition-prefix`) and unproved filtered
stopping rows (`U-prefix`). For deterministic Range, use the first full
counter and the generated batch boundary.

**Cardinality and order.** Apply FoldablePropagation before EliminateSorts
and OptimizeOneRowPlan. Evaluate or reject discarded constant failures under
`D6-fold`, including empty, one-row and replaced inner sorts. A converted
local predicate changes the materialized count. An ordinary Range Filter
retains its logical bound unless proved false.
EliminateOffsets applies even when LIMIT is present. Place an exhausted
prefix below row expressions while keeping both the eager local work and
the scalar checks. Bound the Range end at the first proven physical demand.

**Comparator demand.** After eliminating logical sorts, `check_sort_keys`
tracks distinct Range ids, distinct integral VALUES columns and their
injective transforms. Simplified `+id`, `id+0` and
`id*1` recover that id. Top-K skips all comparisons for a proven singleton
and skips keys after an untied prefix. Standalone SortExec still computes
the first prefix and requires proof that no shuffle projects the suffix.
Check endpoints for negation, translation, nonzero multiplication and
exact INT, BIGINT or DOUBLE conversion. A matching Range partition prefix
can satisfy the distribution without a surviving count. Preserve P4 scalars
and With producers. Reject other uncertain comparator demand with
`U-sort-key-lazy`. See Decision D1 in the [evaluation contract](eval-semantics.md).

**Whole-stage consumers (N1).** After identifying Top-K candidates, remove a
standalone satisfied Range sort before deciding OFFSET fusion in NP 7. Preserve a real Sort, Top-K or Eager as a boundary. Spark
`execution/basicPhysicalOperators.scala:65–96,164–175,265–267` forces volatile
outputs and multiply referenced Project inputs. For a fused Filter, delay
deterministic fallible outputs until their first consuming conjunct or until
the row passes. A fused Project can inline a single use. With whole-stage off
the producer evaluates first. Reject wide stages above
`spark.sql.codegen.maxFields` (default 100) as `U-wide-schema`. Check after With
expansion and after convergence. Before assigning a physical prefix, reject
a multiply referenced fallible Range producer that can be forced ahead of
the generated counter as `U-limit-shared`.
A local[4] exchange can force work a local[1] pipeline skips. The differential
gate checks the observed result against each master independently.

**Seeded draws (Q6).** Share a draw only for identical seeds in unconditional
positions within one Project. Cross-Project reuse, conditional draws and
non-Project draws use `U-seed-scope`, `U-seed-guard` and `U-seed-position`.
Keep equal-seed checks strict. Observable output, filtering and sorting by
the stream are `D8-seeded-random` until E1 implements Spark's partition seed.

**Evaluation order (N3).** Schedule preceding fallible operands and output
expressions before extracting a later argument. Retain its guard and the
contract's evaluation order, including the division path selected after a
successful divisor fold. Two failures on the same row stay outside D7.
A CSE-disabled Spark run can supply an independent ANSI-on witness. D9
applies only to the signed-zero cases in the [ledger](divergences.md).

**D7 error choice.** Both engines raise, with distinct classes from at least
two independently failing sites on different rows. Spark stops at the first
failing row. GooseDB can reach the other site first during column evaluation.
The comparator requires the named repro and its demonstrated class pair.
A success, an unrelated error or a single failing site never qualifies.

| Repro | Spark local[1] | goose-connect | Independent failures |
|---|---|---|---|
| `c_cr2_choice_rows` | DIVIDE_BY_ZERO | ARITHMETIC_OVERFLOW | Zero divisor on id 1 and overflowing numerator on id 2 |
| `c_cr2_choice_cols` | ARITHMETIC_OVERFLOW | DIVIDE_BY_ZERO | Integer subtraction on id 0 and zero divisor on id 1 |
| `c_cr2_choice_cast` | DIVIDE_BY_ZERO | CAST_INVALID_INPUT | Zero divisor on id 0 and invalid conversion on id 2 |

## Spark 4.3.0 rule audit for supported reads

The source is Spark tag `v4.3.0` at `98bc0212c94705434471627068f41e374ccab143`.
O denotes `sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/optimizer/Optimizer.scala`.
S denotes `sql/core/src/main/scala/org/apache/spark/sql/execution/SparkOptimizer.scala`.
The numbers locate rule registrations. Repeated registrations share one row.
O101–163 runs before and after inference. O347–368 expands FinishAnalysis,
and O2490–2492 expands PushDownPredicates. S38–111 includes the scan rules
and the batches after the base optimizer. The stock pre-operator, extended
operator, pre-optimization and post-hoc hooks are empty. The reference session
installs no experimental optimizer rules.

The decision applies to evaluation demand in the admitted unary slice.
Replicated means the indicated mechanism handles the relevant effect.
It makes no claim of general Catalyst equivalence. No effect identifies a
missing prerequisite. Rejection IDs record the guards considered in this audit.
Use the [ledger](divergences.md) for current IDs. A request with several
unsupported features can fail at an earlier guard.
D7 concerns the choice between errors after placement and never permits a
change in row demand.

| Spark rule | Registration | Decision | Reason or implementation |
|---|---|---|---|
| `PushProjectionThroughUnion` | O104 | U-multi | No set operator in the unary read plan. |
| `PushProjectionThroughLimitAndOffset` | O105, S99 | Replicated / U-limit-chain | Check nested slice demand before motion and again after moving deterministic Projects. Preserve early local limits and empty bounds. See PushProjectionThroughLimitAndOffset.scala:31–41. |
| `ReorderJoin` | O106 | U-multi | Join inputs and residuals stop at binding. |
| `EliminateOuterJoin` | O107 | U-multi | Join inputs and residuals stop at binding. |
| `PushDownPredicates` | O108, O175, S77 | Replicated | NP 2 applies the three component rules below until stable. A P2 boundary ends pushdown. |
| `PushDownLeftSemiAntiJoin` | O109 | U-multi | Join inputs and residuals stop at binding. |
| `PushLeftSemiLeftAntiThroughJoin` | O110 | U-multi | Join inputs and residuals stop at binding. |
| `OptimizeJoinCondition` | O111 | U-multi | Join inputs and residuals stop at binding. |
| `LimitPushDown` | O112, O292, S97, S103 | Replicated / U-prefix / U-partition-prefix | NP 7 delays 1:1 work. Measure the first full counter for filtered deterministic Range and account for batch resumption. Reject unproved stops and explicit multi-partition Range under a prefix. |
| `LimitPushDownThroughWindow` | O113, S104 | U-window-call | Window expressions stop before placement. |
| `ColumnPruning` | O114, O293, S96 | Replicated | N0 follows live ids backwards through aliases and internal sort keys. Stop at P2. Deleted fallible constants use D6-fold. |
| `GenerateOptimization` | O115 | U-generator | No row-generating scalar in the registry. |
| `CollapseRepartition` | O117 | U-repartition / U-partition-columns | Partition reshaping is outside this slice. |
| `CollapseProject` | O118, O294 | Replicated | NP 1 substitutes eligible producers, accounting for use count and volatility. A volatile sibling keeps its own definition. |
| `OptimizeWindowFunctions` | O119 | U-window-call | Window expressions stop before placement. |
| `CollapseWindow` | O120 | U-window-call | Window expressions stop before placement. |
| `EliminateOffsets` | O121 | Replicated / U-limit-chain | Compose offsets only within the admitted slice shapes. An offset at or beyond the child bound produces an empty relation. Preserve earlier P2 work. |
| `EliminateLimits` | O122, S106 | Replicated / U-limit-chain | Fold adjacent counts by minimum after Project motion (Optimizer.scala:2890–2915). Keep independent counters across Filters and early local materializations. Keep an outer CollectLimit separate from a GlobalLimit with an intervening Offset and local prefix. Preserve scalar demand when an offset exhausts a positive limit. |
| `CombineUnions` | O123, O202 | U-multi | No set operator in the unary read plan. |
| `OptimizeRepartition` | O125 | U-repartition / U-partition-columns | Partition reshaping is outside this slice. |
| `EliminateWindowPartitions` | O126 | U-window-call | Window expressions stop before placement. |
| `TransposeWindow` | O127 | U-window-call | Window expressions stop before placement. |
| `PullUpProjectAliasThroughWindow` | O128 | U-window-call | Window expressions stop before placement. |
| `NullPropagation` | O129, O290 | Replicated | Fold strict null operands, non-null tests and unreachable coalesce tails. Keep analyzed output nullability. |
| `RewriteNonCorrelatedExists` | O132, O354 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `NullDownPropagation` | O133 | Replicated | Split null tests over NOT and deterministic ordered comparisons. Casts keep their own nullability. |
| `ConstantPropagation` | O134 | Comparison subset / U-transitive | Within each AND, the last existing literal binding wins before O138. Protect its defining equality, including null-safe equality. Substitute in other comparisons subject to null context. Revisit after O138 folds new literals. |
| `FoldablePropagation` | O135 | Replicated | Propagate safe constant aliases into private keys before O264 and O284. Keep surviving failures at P4. Check discarded definitions for D6. |
| `OptimizeIn` | O136 | U-sql-expr / U-in-subquery | No membership expression in the bound scalar table. |
| `OptimizeRand` | O137 | Replicated | Fold ordered comparisons outside the half-open random domain. Seed checks run before collapse. |
| `ConstantFolding` | O138, S105 | Typed subset / D6-fold | Fold successful typed operations, including decimal scale reduction, division, float arithmetic and pmod. Keep an unproved call for the original eager or guarded evaluation. Refuse deletion of a potentially failing constant. |
| `EliminateAggregateFilter` | O139 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `ReorderAssociativeOperator` | O140 | Replicated / U-reassociate | Apply deterministic integral +0, 0+, *1 and 1*. Absorb zero only for non-null multiplication. Fold representable same-width, same-sign literal sums with one input after Project collapse. Refuse other mixed fallible chains. Simplified aliases participate in constraint inference. |
| `LikeSimplification` | O141 | U-function-name / U-sql-expr | The required string functions or parser expressions cannot bind. |
| `BooleanSimplification` | O142, S81 | Replicated / U-boolean-factor | Retain grouped conjunctions, handle negation and complements before NP 9, and refuse common factoring across fallible branches. |
| `SimplifyConditionals` | O143 | Replicated | Truncate a later true branch before considering the equal-ELSE rule on a subsequent pass. IF has separate rewrites. |
| `PushFoldableIntoBranches` | O144 | Replicated | Distribute supported unary calls and binary calls with a foldable sibling into at most one nonfoldable result plus constant results. An earlier unconditional failing fold stays in P4. |
| `SimplifyBinaryComparison` | O145 | Replicated | Use semantic equality, direct non-null conjuncts, and Boolean literal identities on either side. Null-safe comparison with Boolean literals requires a non-null other operand. |
| `ReplaceNullWithFalseInPredicate` | O146 | Replicated | Replace Boolean NULL at predicate roots and descend through IF, AND and OR. Stop at NOT. |
| `PruneFilters` | O147, S82 | Replicated | Drop TRUE. FALSE or NULL rejects all rows. Foldable failures still follow NP 6. |
| `SimplifyCasts` | O148 | Replicated | Keep cast identity for analysis. Remove identical types and collapse successive numeric upcasts during placement. |
| `SimplifyCaseConversionExpressions` | O149 | U-function-name / U-sql-expr | The required string functions or parser expressions cannot bind. |
| `SimplifyDateTimeConversions` | O150 | No effect | Only epoch conversions and typed timestamps are supported. No date formatting or parsing chain. |
| `RewriteCorrelatedScalarSubquery` | O151 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `RewriteLateralSubquery` | O152 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `EliminateSerialization` | O153 | No effect | No JVM object serializer, typed Dataset or lambda node. |
| `RemoveRedundantAliases` | O154, O295 | Replicated | Resolve qualifiers before placement and represent alias identity by ids. Output position and spelling remain separate. |
| `RemoveRedundantAggregates` | O155 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `UnwrapCastInBinaryComparison` | O156 | Numeric subset | Normalize reversed comparisons, check source bounds and move safe casts to the literal by a round trip. Refuse unsupported comparison types. Decimal threshold coercion is a separate analyzer rule. |
| `RemoveNoopOperators` | O157, O201, O296, S100 | Replicated | Remove identity Projects while preserving the public column vector and sort ids. |
| `OptimizeUpdateFields` | O158 | U-collection-call / U-sql-expr | No nested field update or extraction is bound. |
| `SimplifyExtractValueOps` | O159 | U-collection-call / U-sql-expr | No nested field update or extraction is bound. |
| `OptimizeCsvJsonExprs` | O160 | U-function-name / U-sql-expr | The required string functions or parser expressions cannot bind. |
| `CombineConcats` | O161 | U-function-name / U-sql-expr | The required string functions or parser expressions cannot bind. |
| `PushdownPredicatesAndPruneColumnsForCTEDef` | O162 | U-multi | NP 5 has no CTE definition or reference in this slice. |
| `InferFiltersFromGenerate` | O169 | U-generator | No row-generating scalar in the registry. |
| `InferFiltersFromConstraints` | O170 | Partial / U-transitive | NP 4 examines the merged Filter after constant propagation. See the three QueryPlanConstraints.scala helpers below. |
| `inferAdditionalConstraints` | O170 helper, lines 65–84 | U-transitive | Attribute and cast-attribute equalities can copy predicates ahead of their guards. Refuse a fallible conjunct sharing an affected attribute. |
| `inferConstraintsFromLiteralBindings` | O170 helper, lines 98–127 | U-transitive | Spark 4.3 substitutes binary-stable literal bindings beyond comparisons. Refuse remaining fallible targets such as IS NULL, including across adjacent Filters. |
| `constructIsNotNullConstraints` | O170 helper, lines 156–182 | Replicated | Descend through strict children and explicit null checks to infer direct checks on nullable attributes. |
| `PushExtraPredicateThroughJoin` | O174 | U-multi | Join inputs and residuals stop at binding. |
| `ConvertToCatalyst` | O184 | No effect | No Python UDF or UDTF node can be constructed by the read binder. |
| `FinishAnalysis` | O185 | Replicated | Bind names, types, casts and local input before P2. Individual finish rules are listed separately. |
| `RewriteWithExpression` | O188 | Replicated | Before P2, rewrite Project outputs, Filter predicates and Sort key definitions one With level per iteration. Inline cheap inputs and conditional arms. For each level, one child Project carries the live input and all retained definitions for the consumer, including all keys of a Sort. Check the expanded width. |
| `EliminateDistinct` | O192 | U-multi | No grouping or deduplication node. |
| `InlineCTE` | O199 | U-multi | NP 5 has no CTE definition or reference in this slice. |
| `RemoveNoopUnion` | O203 | U-multi | No set operator in the unary read plan. |
| `ConvertToLocalRelation` | O210, O279 | Replicated | P2 handles immediately adjacent local shapes. OFFSET stops conversion, including OFFSET 0. After P3 converges, retry only surviving eligible shapes before computing physical prefix demand. |
| `PropagateEmptyRelation` | O211, O280 | Replicated / D6-fold | Place empty input below dependent row expressions, retaining P2 boundaries, output types and independent scalar work. |
| `UpdateAttributeNullability` | O214, O283 | Replicated | Rebind substitutions and folded children. Propagate physical Filter refinements to later calls without mutating the analyzed result schema. |
| `OptimizeOneRowRelationSubquery` | O216, O223 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `PullOutNestedDataOuterRefExpressions` | O217 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `PullupCorrelatedPredicates` | O218 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `OptimizeSubqueries` | O222, S70 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `ReplaceDeduplicateWithAggregate` | O229 | U-multi | No grouping or deduplication node. |
| `RewriteExceptAll` | O230 | U-multi | No set operator in the unary read plan. |
| `RewriteIntersectAll` | O231 | U-multi | No set operator in the unary read plan. |
| `ReplaceIntersectWithSemiJoin` | O232 | U-multi | No set operator in the unary read plan. |
| `ReplaceExceptWithFilter` | O233 | U-multi | No set operator in the unary read plan. |
| `ReplaceExceptWithAntiJoin` | O234 | U-multi | No set operator in the unary read plan. |
| `ReplaceDistinctWithAggregate` | O235 | U-multi | No grouping or deduplication node. |
| `RemoveLiteralFromGroupExpressions` | O237 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `RemoveRepetitionFromGroupExpressions` | O238 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `CleanUpTempCTEInfo` | O244 | U-multi | NP 5 has no CTE definition or reference in this slice. |
| `UpdateCTERelationStats` | O252 | U-multi | NP 5 has no CTE definition or reference in this slice. |
| `CostBasedJoinReorder` | O256 | U-multi | Join inputs and residuals stop at binding. |
| `PushDownJoinThroughUnion` | O262 | U-multi | Join inputs and residuals stop at binding. |
| `EliminateSorts` | O264 | Replicated | Restore the source id for simplified identity keys. After O135, remove foldable and superseded keys together with their private definitions. Apply D6 to each discarded expression. |
| `RemoveRedundantSorts` | O265 | Replicated / U-partition-sort / U-sort-key-lazy | Preserve the full sort boundary when skipping unreachable private keys. Refuse unproved comparator demand. Reserve Top-K first. Require matching identity, direction and null placement before removing a satisfied Range Sort for OFFSET fusion. |
| `DecimalAggregates` | O267 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `RewriteDistinctAggregates` | O271, S75 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `OptimizeExpand` | O272 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `EliminateMapObjects` | O274 | No effect | No JVM object serializer, typed Dataset or lambda node. |
| `CombineTypedFilters` | O275 | No effect | No JVM object serializer, typed Dataset or lambda node. |
| `ObjectSerializerPruning` | O276 | No effect | No JVM object serializer, typed Dataset or lambda node. |
| `ReassignLambdaVariableID` | O277 | No effect | No JVM object serializer, typed Dataset or lambda node. |
| `OptimizeOneRowPlan` | O284 | Replicated | Use the folded child bound or guard private keys on the actual early or late local result count. Apply D6 before removing a key. |
| `CheckCartesianProducts` | O287, S88 | U-multi | Join inputs and residuals stop at binding. |
| `RewritePredicateSubquery` | O289 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `PushPredicateThroughJoin` | O291, O2492 | U-multi | Join inputs and residuals stop at binding. |
| `NormalizeFloatingNumbers` | O298 | No effect | No grouping, distribution, window or equi-join keys. Scalar comparisons handle NaN and signed zero separately. |
| `ReplaceUpdateFieldsExpression` | O299 | U-collection-call / U-sql-expr | No nested field update or extraction is bound. |
| `EliminateResolvedHint` | O348 | U-hint / U-sql-hint | Hints stop in the frontend. |
| `EliminateSubqueryAliases` | O349 | Replicated | Resolve qualifiers before placement and represent alias identity by ids. Output position and spelling remain separate. |
| `EliminatePipeOperators` | O350 | No effect | The unary input has no pipe, SQL function wrapper or transpose. |
| `EliminateView` | O351 | U-source | Range and in-memory inputs expose no file scan, catalog metadata or view. |
| `EliminateSQLFunctionNode` | O352 | No effect | The unary input has no pipe, SQL function wrapper or transpose. |
| `ReplaceExpressions` | O353 | Replicated | BETWEEN is RuntimeReplaceable. Its replacement is a With input and two comparisons in Spark. Bind both comparisons against the shared reference, apply decimal thresholds independently and use their AND for both the result and its ordinary shortcut contract. |
| `PullOutGroupingExpressions` | O355 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `InsertMapSortInAggregate` | O359 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| `InsertMapSortInRepartitionExpressions` | O360 | U-repartition / U-partition-columns | Partition reshaping is outside this slice. |
| `ComputeCurrentTime` | O361 | No effect | Clock, catalog and special date expressions are absent. Typed wall times bind with the session zone. |
| `ReplaceCurrentLike` | O362 | No effect | Clock, catalog and special date expressions are absent. Typed wall times bind with the session zone. |
| `SpecialDatetimeValues` | O363 | No effect | Clock, catalog and special date expressions are absent. Typed wall times bind with the session zone. |
| `RewriteAsOfJoin` | O364 | U-multi | Join inputs and residuals stop at binding. |
| `RewriteNearestByJoin` | O365 | U-multi | Join inputs and residuals stop at binding. |
| `EvalInlineTables` | O366 | Replicated | VALUES builds typed literal rows before P2. No deferred expression is evaluated after pruning. |
| `ReplaceTranspose` | O367 | No effect | The unary input has no pipe, SQL function wrapper or transpose. |
| `RewriteCollationJoin` | O368 | U-multi | Join inputs and residuals stop at binding. |
| `CombineFilters` | O2490 | Replicated | Merge deterministic neighbors in child-first order before NP 4 constraint checks. |
| `PushPredicateThroughNonJoin` | O2491, S98 | Replicated | Split eligible conjuncts over deterministic Project and Sort, including sort-key definitions. Keep volatile predicates above Sort. Preserve the throwable and expensive Project checks. |
| `PullOutVariantExtractions` | S44 | U-source | Range and in-memory inputs expose no file scan, catalog metadata or view. |
| `SchemaPruning` | S45, S52 | U-source | Range and in-memory inputs expose no file scan, catalog metadata or view. |
| `GroupBasedRowLevelOperationScanPlanning` | S46 | No effect | A read plan cannot contain a write or row-level operation. |
| File source writes | S47 | No effect | A read plan cannot contain a write or row-level operation. |
| Connector scan pushdown | S48 | U-source | Range and in-memory inputs expose no file scan, catalog metadata or view. |
| `CollapseGroupedSumOfCount` | S51 | U-multi / U-aggregate-call | Grouping and aggregate evaluation require a separate input scope. |
| Connector scan partitioning and ordering | S53 | U-source | Range and in-memory inputs expose no file scan, catalog metadata or view. |
| Connector writes | S54 | No effect | A read plan cannot contain a write or row-level operation. |
| `PruneFileSourcePartitions` | S55 | U-source | Range and in-memory inputs expose no file scan, catalog metadata or view. |
| `PushVariantIntoScan` | S56 | U-source | Range and in-memory inputs expose no file scan, catalog metadata or view. |
| `OptimizeMetadataOnlyDeleteFromTable` | S59 | No effect | A read plan cannot contain a write or row-level operation. |
| `OptimizeMetadataOnlyQuery` | S64 | U-source | Range and in-memory inputs expose no file scan, catalog metadata or view. |
| `PartitionPruning` | S66 | U-source / U-multi | No partitioned table scan or dynamic join filter. |
| `RowLevelOperationRuntimeGroupFiltering` | S70 | No effect | A read plan cannot contain a write or row-level operation. |
| `InjectRuntimeFilter` | S72 | U-source / U-multi | No partitioned table scan or dynamic join filter. |
| `MergeSubplans` | S74 | U-subquery / U-in-subquery | Expression subqueries cannot enter P2. A derived table is a unary child. |
| `CleanupDynamicPruningFilters` | S79 | U-source / U-multi | No partitioned table scan or dynamic join filter. |
| `ExtractPythonUDFFromJoinCondition` | S85 | No effect | No Python UDF or UDTF node can be constructed by the read binder. |
| `ExtractPythonUDFFromAggregate` | S89 | No effect | No Python UDF or UDTF node can be constructed by the read binder. |
| `ExtractGroupingPythonUDFFromAggregate` | S91 | No effect | No Python UDF or UDTF node can be constructed by the read binder. |
| `ExtractPythonUDFs` | S92 | No effect | No Python UDF or UDTF node can be constructed by the read binder. |
| `ExtractPythonUDTFs` | S93 | No effect | No Python UDF or UDTF node can be constructed by the read binder. |
| `InferWindowGroupLimit` | S102 | U-window-call | Window expressions stop before placement. |
| `ReplaceCTERefWithRepartition` | S108 | U-multi | NP 5 has no CTE definition or reference in this slice. |
| `MarkSingleTaskExecution` | S111 | No effect | Only scan planning metadata is affected. Neither Range nor local rows use a file scan. |


## Expression arms in the admitted slice

Each line number identifies one Scala match arm, including helper matches.
Files are in `sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/optimizer`
unless noted. See [evaluation semantics](eval-semantics.md) for the current placement rules.
A replicated arm preserves the observable operation on admitted inputs. It can
use a typed call, an equivalent rewrite, or deferred evaluation at the same
demand site. Rejected arms identify their admission constraints. N/A identifies a helper
whose caller cannot occur in this IR or an internal Spark representation.
Line numbers are relative to the pinned tag above.

The implementation points are `src/analyze/place.rs` for placement,
`src/functions/mod.rs` for typed templates and `src/types.rs` for shared
signature tests. The fixed point rebinds new children. Analysis names and
output nullability remain fixed. Failure to converge is U-expansion and
overriding the optimizer iteration budget is U-max-iterations.


### ReplaceExpressions

`finishAnalysis.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 53 | `plan` | Replicated | Walk each plan expression before local conversion. |
| 57 | `RuntimeReplaceable` | Replicated | Keep the replacement contract of SQL BETWEEN, including its shared input. |
| 58 | `fallback` | Replicated | Recurse into child expressions. |

### RewriteWithExpression

`RewriteWithExpression.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 47 | `physical aggregate` | Rejected U-aggregate-call | Aggregation has no scalar projection scope. |
| 56 | `aggregate reference` | Rejected U-aggregate-call | Aggregation has no scalar projection scope. |
| 64 | `plan with common expressions` | Replicated | Visit roots with a common definition before P2. |
| 72 | `common reference` | Replicated | Count both references to the BETWEEN input. |
| 81 | `input and definitions` | Replicated | Carry every child attribute and append the shared definitions for the entire consumer. Collapse retains referenced child ids. |
| 110 | `top-level With` | Replicated | Process one nesting level per pass. Project, Filter and Sort share one visitor. A non-cheap common input gets its own producer below its consumer. |
| 118 | `common definition` | Replicated | Allocate a fresh id for each retained input. |
| 171 | `resolved reference` | Replicated | Both bound comparisons refer to the typed id. The AND guard consumes their existing results. |
| 179 | `conditional expression` | Replicated | Only the always evaluated input crosses the conditional. |
| 186 | `branch-local With` | Replicated | Inline within the conditional branch and retain its guard. |
| 191 | `branch-local reference` | Replicated | Inline within the conditional branch and retain its guard. |
| 195 | `ordinary call` | Replicated | Descend through other calls. |

### ConstantFolding

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 56 | `Attribute` | N/A | The side-effect helper is used only for the size of constructed collections. |
| 57 | `Literal` | N/A | The side-effect helper is used only for the size of constructed collections. |
| 58 | `Cast` | N/A | The side-effect helper is used only for the size of constructed collections. |
| 59 | `NoThrow` | N/A | The side-effect helper is used only for the size of constructed collections. |
| 60 | `fallback` | N/A | The side-effect helper is used only for the size of constructed collections. |
| 67 | `NonFatal` | Replicated | A failed conditional fold stays guarded. Do not raise during binding. |
| 79 | `ConditionalExpression` | Replicated | Descend into nonconstant conditional children with guarded failure. |
| 85 | `Literal` | Replicated | Keep an existing literal unchanged. |
| 87 | `Size(CreateArray, _)` | Rejected U-constructor | No inline collection constructor reaches folding. |
| 89 | `Size(CreateMap, _)` | Rejected U-constructor | No inline collection constructor reaches folding. |
| 92 | `previously failed fold` | Replicated | An unproved fold keeps its bound expression without speculative evaluation. |
| 95 | `foldable expression` | Replicated | Use constant and comparison for proven folds. P4 forces unresolved fallible constants. Deletion requires proof or D6-fold. |
| 98 | `ScalarSubquery(_, _, _, _, _, mayHaveCountBug, _)` | Rejected U-subquery | Scalar subqueries cannot reach this pass. |
| 104 | `ScalarSubquery` | Rejected U-subquery | Scalar subqueries cannot reach this pass. |
| 107 | `other expression` | Replicated | Fold children and rebind the enclosing call. |
| 117 | `LogicalPlan` | Replicated | Visit surviving operator roots. Local eager boundaries end traversal. |

### ConstantPropagation

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 138 | `Filter` | Replicated | Start on Filter only. |
| 168 | `no literal or comparison` | Replicated | Return no bindings. |
| 170 | `EqualTo(AttributeReference, Literal)` | Replicated | Record a direct equality in either orientation if null is false or the attribute is non-null. |
| 173 | `EqualTo(Literal, AttributeReference)` | Replicated | Record a direct equality in either orientation if null is false or the attribute is non-null. |
| 176 | `EqualNullSafe(AttributeReference, Literal)` | Replicated | Track null-safe definitions in either orientation with the same null-context guard. |
| 179 | `EqualNullSafe(Literal, AttributeReference)` | Replicated | Track null-safe definitions in either orientation with the same null-context guard. |
| 182 | `And` | Replicated | Merge right-biased attribute bindings. Preserve the original AND grouping. |
| 199 | `Or` | Replicated | Start fresh islands under OR. Do not export bindings. |
| 209 | `Not` | Replicated | Disable null-as-false beneath NOT. |
| 213 | `fallback` | Replicated | Other expression roots contribute no definitions. |
| 227 | `(attr, (lit, _))` | Replicated | Keep the last defining predicate per id. |
| 232 | `AttributeReference` | Replicated | Substitute a bound reference and rebind parents. |
| 238 | `non-defining comparison` | Replicated | Only comparisons consume substitutions. Protect defining comparisons. |
| 258 | `string attribute with literal` | Replicated | The admitted string collation is binary. |
| 261 | `collation key` | N/A | No CollationKey expression in the slice. |
| 264 | `fallback` | Replicated | Use ordinary typed equality for non-string operands. |

### ReorderAssociativeOperator

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 276 | `flatten Add` | Replicated | Identify nested additions. Same-sign literals with one input can combine if the sum fits. Other mixed fallible chains stop at U-reassociate. |
| 278 | `fallback` | Replicated | Retain a non-Add term. |
| 284 | `flatten Multiply` | Replicated | Identify nested products. Mixed fallible chains with constants stop at U-reassociate. |
| 286 | `fallback` | Replicated | Retain a non-Multiply term. |
| 290 | `grouping keys` | Rejected U-multi | No grouping keys in the unary plan. |
| 292 | `fallback` | Replicated | Use the empty grouping set. |
| 296 | `Literal` | Replicated | Test a typed integer literal. |
| 297 | `fallback` | Replicated | A nonliteral is never the identity. |
| 302 | `LogicalPlan` | Replicated | Apply to deterministic integral expressions. |
| 309 | `deterministic integral Add` | Replicated | Drop zero on either side and combine constants. U-reassociate protects intermediate overflow. |
| 324 | `deterministic integral Multiply` | Replicated | Drop one on either side. Zero absorbs only non-null products. Retain the null path otherwise. |

### BooleanSimplification

`expressions.scala`

The complement test uses semantic equality against a negation. Include
reversed inequalities such as `id<=0` and `0<id`. Paired IS NULL and IS NOT
NULL calls do not justify dropping their argument. BETWEEN has already
become two comparisons, so a later negation sees the AND structure. Fold
supported floating pmod and decimal remainder before predicate absorption.
See `conditional_rule_precedence_and_comparison_identity` and `c_gen_boolean_0013`.

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 395 | `LogicalPlan` | Replicated | Simplify child expressions first. |
| 402 | `TrueLiteral And e` | Replicated | Return the other operand. |
| 403 | `e And TrueLiteral` | Replicated | Return the other operand. |
| 404 | `FalseLiteral Or e` | Replicated | Return the other operand. |
| 405 | `e Or FalseLiteral` | Replicated | Return the other operand. |
| 407 | `FalseLiteral And _` | Replicated | Return the absorbing Boolean. Check removed constants for D6-fold. |
| 408 | `_ And FalseLiteral` | Replicated | Return the absorbing Boolean. Check removed constants for D6-fold. |
| 409 | `TrueLiteral Or _` | Replicated | Return the absorbing Boolean. Check removed constants for D6-fold. |
| 410 | `_ Or TrueLiteral` | Replicated | Return the absorbing Boolean. Check removed constants for D6-fold. |
| 412 | `a And b` | Replicated | Contradiction is false on a non-null input and null otherwise. |
| 414 | `a And b` | Replicated | Contradiction is false on a non-null input and null otherwise. |
| 417 | `a Or b` | Replicated | Tautology is true on a non-null input and null otherwise. |
| 419 | `a Or b` | Replicated | Tautology is true on a non-null input and null otherwise. |
| 422 | `a And b` | Replicated | Use deterministic semantic equality, including commutative operands. |
| 423 | `a Or b` | Replicated | Use deterministic semantic equality, including commutative operands. |
| 440 | `a And (b Or c)` | Replicated | Drop the opposite disjunct only when the outside conjunct is non-null. |
| 442 | `a And (b Or c)` | Replicated | Drop the opposite disjunct only when the outside conjunct is non-null. |
| 444 | `(a Or b) And c` | Replicated | Drop the opposite disjunct only when the outside conjunct is non-null. |
| 446 | `(a Or b) And c` | Replicated | Drop the opposite disjunct only when the outside conjunct is non-null. |
| 449 | `a Or (b And c)` | Replicated | Drop the opposite conjunct only when the outside disjunct is non-null. |
| 451 | `a Or (b And c)` | Replicated | Drop the opposite conjunct only when the outside disjunct is non-null. |
| 453 | `(a And b) Or c` | Replicated | Drop the opposite conjunct only when the outside disjunct is non-null. |
| 455 | `(a And b) Or c` | Replicated | Drop the opposite conjunct only when the outside disjunct is non-null. |
| 458 | `AND of disjunctions` | Replicated | Factor common disjuncts and remove duplicate conjuncts. Fallible factoring is U-boolean-factor. |
| 496 | `OR of conjunctions` | Replicated | Factor common conjuncts and remove duplicate disjuncts. Fallible factoring is U-boolean-factor. |
| 533 | `negation` | Replicated | Dispatch to negation simplification. |
| 542 | `Not(TrueLiteral)` | Replicated | Invert the literal. |
| 543 | `Not(FalseLiteral)` | Replicated | Invert the literal. |
| 545 | `Not(a GreaterThan b)` | Replicated | Use the complementary ordered comparison. |
| 546 | `Not(a GreaterThanOrEqual b)` | Replicated | Use the complementary ordered comparison. |
| 548 | `Not(a LessThan b)` | Replicated | Use the complementary ordered comparison. |
| 549 | `Not(a LessThanOrEqual b)` | Replicated | Use the complementary ordered comparison. |
| 552 | `Not(a Or b)` | Replicated | De Morgan produces AND. Revisit each negation before NP 9. |
| 554 | `Not(a And b)` | Replicated | De Morgan produces OR. Revisit each negation before NP 9. |
| 557 | `Not(Not(e))` | Replicated | Remove both negations. |
| 559 | `Not(IsNull(e))` | Replicated | Invert the null test. |
| 560 | `Not(IsNotNull(e))` | Replicated | Invert the null test. |
| 562 | `fallback` | Replicated | Retain the negation. |

### SimplifyBinaryComparison

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 590 | `LogicalPlan` | Replicated | Visit all supported plan expressions. |
| 592 | `Filter(fc, _)` | Replicated | Collect direct Filter conjuncts. |
| 594 | `IsNotNull` | Replicated | A direct non-null child qualifies for self comparison. |
| 596 | `fallback` | Replicated | No sibling checks on other operators. |
| 601 | `a EqualNullSafe b` | Replicated | An identical deterministic pair is null-safe equal. |
| 602 | `a EqualTo b` | Replicated | Equal operands yield true if proven non-null. |
| 603 | `a GreaterThanOrEqual b` | Replicated | Equal operands yield true if proven non-null. |
| 605 | `a LessThanOrEqual b` | Replicated | Equal operands yield true if proven non-null. |
| 608 | `a GreaterThan b` | Replicated | Strict inequality on identical proven non-null operands yields false. |
| 609 | `a LessThan b` | Replicated | Strict inequality on identical proven non-null operands yields false. |
| 612 | `a EqualTo TrueLiteral` | Replicated | Return the Boolean expression. |
| 613 | `TrueLiteral EqualTo b` | Replicated | Return the Boolean expression. |
| 614 | `a EqualTo FalseLiteral` | Replicated | Negate the Boolean expression. |
| 615 | `FalseLiteral EqualTo b` | Replicated | Negate the Boolean expression. |
| 616 | `a EqualNullSafe TrueLiteral` | Replicated | Unwrap the non-null other operand. |
| 617 | `TrueLiteral EqualNullSafe b` | Replicated | Unwrap the non-null other operand. |
| 618 | `a EqualNullSafe FalseLiteral` | Replicated | Negate the non-null other operand. |
| 619 | `FalseLiteral EqualNullSafe b` | Replicated | Negate the non-null other operand. |

### SimplifyConditionals

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 630 | `FalseLiteral` | Replicated | Recognize an unreachable WHEN. |
| 631 | `Literal(null, _)` | Replicated | Recognize an unreachable WHEN. |
| 632 | `fallback` | Replicated | Keep a nonconstant condition. |
| 637 | `LogicalPlan` | Replicated | Visit the full ordered group. |
| 638 | `If(TrueLiteral, trueValue, _)` | Replicated | Select the true value. |
| 639 | `If(FalseLiteral, _, falseValue)` | Replicated | Select the false value. |
| 640 | `If(Literal(null, _), _, falseValue)` | Replicated | Select the false value. |
| 641 | `If(cond, TrueLiteral, FalseLiteral)` | Replicated | Use the condition or a null-safe truth test. |
| 643 | `If(cond, FalseLiteral, TrueLiteral)` | Replicated | Negate the corresponding truth test. |
| 645 | `If(cond, trueValue, falseValue)` | Replicated | Eliminate a deterministic IF condition only when values agree semantically. |
| 647 | `IF(c, NULL, false)` | Replicated / D6-fold | Expose the equality in AND before replacing predicate NULL. If propagation exposes a failing constant about to be discarded, reject it. See `c_cr5_checks_111` and `c_cr5_checks_112`. |
| 648 | `IF(c, NULL, true)` | Replicated | Preserve three-valued logic with AND or OR only for a non-null condition. |
| 649 | `IF(c, false, NULL)` | Replicated | Preserve three-valued logic with AND or OR only for a non-null condition. |
| 650 | `IF(c, true, NULL)` | Replicated | Preserve three-valued logic with AND or OR only for a non-null condition. |
| 652 | `WHEN c THEN true ELSE false` | Replicated | Apply the truth-test shortcut only to a single WHEN with opposite Boolean results. |
| 654 | `WHEN c THEN false ELSE true` | Replicated | Apply the truth-test shortcut only to a single WHEN with opposite Boolean results. |
| 657 | `unreachable WHEN` | Replicated | Remove false and null tests. If none survive, use ELSE or typed null. |
| 669 | `first test true` | Replicated | The first true test selects its value. |
| 675 | `later test true` | Replicated | Truncate at the first true test and remove the old ELSE. Stop here for this pass, before the equal-ELSE arm. See `conditional_rule_precedence_and_comparison_identity`. |
| 681 | `all values equal ELSE` | Replicated | Every result must equal ELSE before dropping deterministic trailing tests. Keep any volatile prefix. |
| 702 | `null ELSE` | Replicated | Represent an absent ELSE as the same typed null in the n-ary node. |

### PushFoldableIntoBranches and SupportedBinaryExpr

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 723 | `null test` | Replicated | Distribute IS NULL and IS NOT NULL. |
| 724 | `unary math` | N/A | No admitted math or string transformation in this family. |
| 725 | `string transform` | N/A | No admitted math or string transformation in this family. |
| 727 | `Cast` | Replicated | Rebind the cast separately in each arm. |
| 728 | `TryEval` | N/A | TRY_CAST binds as Cast, with no TryEval wrapper. |
| 729 | `date field` | N/A | No such unary expression in the admitted scalar table. |
| 730 | `interval part` | N/A | No such unary expression in the admitted scalar table. |
| 731 | `array set operation` | N/A | No such unary expression in the admitted scalar table. |
| 732 | `extraction` | N/A | No such unary expression in the admitted scalar table. |
| 733 | `other unary operator` | Replicated | Leave other unary parents outside. |
| 738 | `LogicalPlan` | Replicated | Traverse upward. Charge expansion before copying a sibling. |
| 740 | `unary over IF` | Replicated | Copy the unary parent to results only, with at most one nonconstant result. |
| 746 | `unary over CASE` | Replicated | Copy the unary parent to results only, with at most one nonconstant result. |
| 753 | `IF as left operand` | Replicated | Retain operand orientation. Distribute a successful constant sibling over results, including implicit ELSE. A failing unconditional sibling remains eager. |
| 759 | `IF as right operand` | Replicated | Retain operand orientation. Distribute a successful constant sibling over results, including implicit ELSE. A failing unconditional sibling remains eager. |
| 765 | `CASE as left operand` | Replicated | Retain operand orientation. Distribute a successful constant sibling over results, including implicit ELSE. A failing unconditional sibling remains eager. |
| 772 | `CASE as right operand` | Replicated | Retain operand orientation. Distribute a successful constant sibling over results, including implicit ELSE. A failing unconditional sibling remains eager. |
| 784 | `comparison or string predicate` | Replicated | Admit binary comparisons. String predicates and regex calls are outside the table. |
| 786 | `BinaryArithmetic` | Replicated | Admit bound binary arithmetic, including division. |
| 787 | `BinaryMathExpression` | N/A | No admitted member of this expression family. |
| 788 | `date or timestamp arithmetic` | N/A | No admitted member of this expression family. |
| 791 | `FindInSet / RoundBase` | N/A | No admitted member of this expression family. |
| 792 | `BinaryPredicate(expr)` | N/A | No admitted member of this expression family. |
| 794 | `fallback` | Replicated | Do not distribute other binary parents. |

### NullPropagation

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 904 | `Literal(null, _)` | Replicated | Match only typed null literals. |
| 905 | `fallback` | Replicated | Match only typed null literals. |
| 911 | `LogicalPlan` | Replicated | Simplify children before the parent null test. |
| 914 | `WindowExpression(Cast(Literal(0L, _), _, _, _), _)` | Rejected U-window-call | No window expression enters scalar placement. |
| 916 | `AggregateExpression(Count(exprs), _, _, _, _)` | Rejected U-aggregate-call | COUNT needs an aggregate operator. |
| 918 | `AggregateExpression(Count(exprs), _, false, _, _)` | Rejected U-aggregate-call | COUNT needs an aggregate operator. |
| 922 | `IsNull(c)` | Replicated | Use physical expression nullability and check deletion of a fallible constant. |
| 923 | `IsNotNull(c)` | Replicated | Use physical expression nullability and check deletion of a fallible constant. |
| 925 | `EqualNullSafe(Literal(null, _), r)` | Replicated | Replace null-safe comparison against NULL by a null test. |
| 926 | `EqualNullSafe(l, Literal(null, _))` | Replicated | Replace null-safe comparison against NULL by a null test. |
| 928 | `AssertNotNull(c, _)` | N/A | The object encoder assertion is absent. |
| 931 | `Coalesce(children)` | Replicated | Drop null arguments and all arguments past the first non-null value. Empty COALESCE after pruning is a typed null. |
| 947 | `In(_, list)` | N/A | No scalar IN in this registry. |
| 954 | `In(Literal(null, _), list)` | N/A | No scalar IN in this registry. |
| 957 | `InSubquery(Seq(Literal(null, _)), _)` | Rejected U-in-subquery | No subquery evaluation. |
| 960 | `IN subquery with null input` | Rejected U-in-subquery | No subquery evaluation. |
| 967 | `strict call with null child` | Replicated | Return typed null for a strict null input. D6-fold protects deleted eager sites. |

### NullDownPropagation

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 988 | `Not` | Replicated | NOT passes the null test to its child. |
| 989 | `ordered comparison` | Replicated | Accept deterministic ordered comparisons. |
| 991 | `fallback` | Replicated | Keep other null tests intact, especially cast results. |
| 996 | `LogicalPlan` | Replicated | Revisit newly exposed tests before constraint inference. |
| 998 | `IsNull(e)` | Replicated | Use OR of child null tests. |
| 1000 | `IsNotNull(e)` | Replicated | Use AND of non-null tests. |

### FoldablePropagation

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 1027 | `Project` | Replicated | Save safe constant expressions by output id. Keep fallible sites for P4. |
| 1041 | `Aggregate` | Rejected U-aggregate-call | No aggregate list. |
| 1050 | `Expand` | N/A | No Expand or grouping-set projections. |
| 1057 | `AttributeReference` | N/A | No Expand or grouping-set projections. |
| 1067 | `UnaryNode` | Replicated | Carry constants across the permitted unary operators. |
| 1085 | `Join` | Rejected U-multi | No join output or null-extension map. |
| 1092 | `InnerLike / LeftExistence` | Rejected U-multi | No join output or null-extension map. |
| 1093 | `LeftOuter / LeftSingle` | Rejected U-multi | No join output or null-extension map. |
| 1094 | `RightOuter` | Rejected U-multi | No join output or null-extension map. |
| 1095 | `FullOuter` | Rejected U-multi | No join output or null-extension map. |
| 1096 | `fallback` | Rejected U-multi | No join output or null-extension map. |
| 1099 | `(attr, _)` | Rejected U-multi | No join output or null-extension map. |
| 1105 | `fallback` | Replicated | End propagation at unsupported boundaries and new inputs. |
| 1116 | `AttributeReference` | Replicated | Replace only references whose ids are in the alias map. |
| 1123 | `Alias` | Replicated | Collect proven foldable aliases. Keep unproved calls at their original site. |
| 1132 | `Filter` | Replicated | Expose constants to filter normalization. |
| 1133 | `SubqueryAlias` | Replicated | Qualifier changes preserve ids. |
| 1135 | `Window` | Rejected U-window-call | Window input is outside the slice. |
| 1136 | `Sample` | Rejected U-sample | Sample changes the demanded rows. |
| 1137 | `GlobalLimit` | Replicated | Carry constant definitions across the row-count operator. |
| 1138 | `LocalLimit` | Replicated | Carry constant definitions across the row-count operator. |
| 1139 | `Offset` | Replicated | Carry constant definitions across the row-count operator. |
| 1140 | `Generate` | Rejected U-generator | No expanded rows. |
| 1141 | `Distinct` | Rejected U-multi | Distinct needs grouping. |
| 1142 | `AppendColumns` | N/A | No object column append. |
| 1143 | `AppendColumnsWithObject` | N/A | No object column append. |
| 1144 | `RepartitionByExpression` | Rejected U-repartition-expr | No partition expression scopes. |
| 1145 | `Repartition` | Rejected U-repartition | No explicit exchanges. |
| 1146 | `RebalancePartitions` | N/A | No rebalance hint. |
| 1147 | `Sort` | Replicated | Propagate into key definitions and remove constant keys. |
| 1148 | `TypedFilter` | N/A | No typed Dataset closures. |
| 1149 | `fallback` | Replicated | Stop on other plan families. |

### SimplifyCasts

`expressions.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 1160 | `Cast(NamedExpression, StringType, _, _)` | N/A | CHAR and VARCHAR metadata are not present in the admitted scalar schema. |
| 1162 | `Cast(e, dataType, _, _)` | Replicated | Remove the same-type cast only after analysis. |
| 1163 | `Cast(Cast(e, NumericType, _, _), NumericType, _, _)` | Replicated | Collapse two widening numeric conversions using the shared upcast relation. |
| 1166 | `Cast(e, dataType, _, _)` | Replicated | Keep a general cast with its evaluation mode. |
| 1167 | `(ArrayType(from, false), ArrayType(to, true))` | Rejected U-nested | No nested nullability-only cast. |
| 1168 | `map nullability` | Rejected U-nested | No nested nullability-only cast. |
| 1170 | `fallback` | Replicated | Retain other casts. |
| 1172 | `IsNotNull(Cast(e, NumericType, _, _))` | Replicated | Move a non-null test below a widening numeric cast. |

### OptimizeRand

`OptimizeRand.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 37 | `Comparison(DoubleLiteral, Rand)` | Replicated | Normalize orientation of a rand and DOUBLE literal comparison. |
| 38 | `Comparison(Rand, DoubleLiteral)` | Replicated | Normalize orientation of a rand and DOUBLE literal comparison. |
| 45 | `a LessThan b` | Replicated | Reverse the ordered comparison when the literal is on the left. |
| 46 | `a LessThanOrEqual b` | Replicated | Reverse the ordered comparison when the literal is on the left. |
| 47 | `a GreaterThan b` | Replicated | Reverse the ordered comparison when the literal is on the left. |
| 48 | `a GreaterThanOrEqual b` | Replicated | Reverse the ordered comparison when the literal is on the left. |
| 49 | `fallback` | Replicated | Do not swap other predicates. |
| 53 | `GreaterThan(Rand, DoubleLiteral(value))` | Replicated | Use the half-open domain [0,1) with the specific strict or inclusive boundary. |
| 55 | `GreaterThanOrEqual(Rand, DoubleLiteral(value))` | Replicated | Use the half-open domain [0,1) with the specific strict or inclusive boundary. |
| 57 | `LessThan(Rand, DoubleLiteral(value))` | Replicated | Use the half-open domain [0,1) with the specific strict or inclusive boundary. |
| 59 | `LessThanOrEqual(Rand, DoubleLiteral(value))` | Replicated | Use the half-open domain [0,1) with the specific strict or inclusive boundary. |
| 61 | `fallback` | Replicated | Keep the original random comparison. |

### ReplaceNullWithFalseInPredicate

`ReplaceNullWithFalseInPredicate.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 57 | `Filter(cond, _)` | Replicated | Set the null-as-false context at the filter root. |
| 58 | `Join(_, _, _, Some(cond), _)` | Rejected U-multi | Join predicates have no unary input scope. |
| 59 | `ReplaceData(_, cond, _, _, _, groupFilterCond, _)` | Rejected U-command | No row-level mutation operator. |
| 63 | `WriteDelta(_, cond, _, _, _, groupFilterCond, _)` | Rejected U-command | No row-level mutation operator. |
| 67 | `DeleteFromTable(_, cond)` | Rejected U-command | No row-level mutation operator. |
| 68 | `UpdateTable(_, _, Some(cond))` | Rejected U-command | No row-level mutation operator. |
| 69 | `MergeIntoTable` | Rejected U-command | No row-level mutation operator. |
| 75 | `LogicalPlan` | Replicated | Apply predicate context within scalar expressions. |
| 79 | `EqualNullSafe(left, TrueLiteral)` | Replicated | The opposite operand of null-safe equality to TRUE is a predicate. |
| 81 | `EqualNullSafe(TrueLiteral, right)` | Replicated | The opposite operand of null-safe equality to TRUE is a predicate. |
| 83 | `If(pred, _, _)` | Replicated | IF always tests its condition as a predicate. |
| 84 | `CaseWhen(branches, _)` | Replicated | Visit every WHEN condition. |
| 85 | `(cond, value)` | Replicated | Visit every WHEN condition. |
| 89 | `ArrayFilter` | N/A | No lambda body in this slice. |
| 92 | `ArrayExists` | N/A | No lambda body in this slice. |
| 95 | `MapFilter` | N/A | No lambda body in this slice. |
| 110 | `Literal(null, BooleanType)` | Replicated | A null Boolean in predicate position becomes false. |
| 118 | `Not(In(value, list))` | N/A | No scalar IN or IN set. |
| 120 | `Not(InSet(value, list))` | N/A | No scalar IN or IN set. |
| 123 | `And(left, right)` | Replicated | Recurse on both sides with predicate context. |
| 125 | `Or(left, right)` | Replicated | Recurse on both sides with predicate context. |
| 127 | `CaseWhen` | Replicated | Visit Boolean CASE values and ELSE, including implicit null. |
| 128 | `(cond, value)` | Replicated | Visit Boolean CASE values and ELSE, including implicit null. |
| 133 | `If(pred, trueVal, falseVal)` | Replicated | Visit both Boolean IF results. |
| 135 | `expression` | Replicated | Stop at all other Boolean boundaries, including NOT. |
| 137 | `expression` | N/A | The analyzer requires a Boolean predicate. |
| 155 | `UpdateAction(Some(cond), _, _)` | Rejected U-command | No MERGE action. |
| 157 | `UpdateStarAction(Some(cond))` | Rejected U-command | No MERGE action. |
| 158 | `DeleteAction(Some(cond))` | Rejected U-command | No MERGE action. |
| 159 | `InsertAction(Some(cond), _)` | Rejected U-command | No MERGE action. |
| 160 | `InsertStarAction(Some(cond))` | Rejected U-command | No MERGE action. |
| 161 | `fallback` | Rejected U-command | No MERGE action. |
| 166 | `Literal(null, _)` | N/A | The null-list helper only serves IN predicates. |
| 167 | `fallback` | N/A | The null-list helper only serves IN predicates. |

### UnwrapCastInBinaryComparison

`UnwrapCastInBinaryComparison.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 105 | `LogicalPlan` | Replicated | Visit plan expression roots. |
| 108 | `(Comparison(_, _) / In(_, _) / InSet(_, _))` | Replicated | Dispatch binary comparisons. Membership is outside the registry. |
| 116 | `Comparison(Literal, Cast)` | Replicated | Normalize a cast on the right. |
| 118 | `GreaterThan(left, right)` | Replicated | Swap inputs and reverse the ordered direction where needed. |
| 119 | `GreaterThanOrEqual(left, right)` | Replicated | Swap inputs and reverse the ordered direction where needed. |
| 120 | `EqualTo(left, right)` | Replicated | Swap inputs and reverse the ordered direction where needed. |
| 121 | `EqualNullSafe(left, right)` | Replicated | Swap inputs and reverse the ordered direction where needed. |
| 122 | `LessThanOrEqual(left, right)` | Replicated | Swap inputs and reverse the ordered direction where needed. |
| 123 | `LessThan(left, right)` | Replicated | Swap inputs and reverse the ordered direction where needed. |
| 124 | `fallback` | Replicated | Leave other shapes unchanged. |
| 131 | `numeric cast` | Replicated | Use unwrap_numeric on an injective upcast and non-null numeric literal. |
| 136 | `timestamp to date` | Rejected U-comparison-type | No temporal comparator. Unsupported temporal conversions can stop earlier at U-cast-pair. |
| 141 | `date to timestamp` | Rejected U-comparison-type | No temporal comparator. Unsupported temporal conversions can stop earlier at U-cast-pair. |
| 148 | `timestamp zone conversion` | Rejected U-comparison-type | No temporal comparator. Unsupported temporal conversions can stop earlier at U-cast-pair. |
| 170 | `IN on cast` | N/A | No scalar IN or IN set. |
| 185 | `InSet(Cast(fromExp, NumericType, _, _), hset)` | N/A | No scalar IN or IN set. |
| 196 | `fallback` | Replicated | Keep unmatched casts. |
| 226 | `equal, greater, or at least` | Replicated | Above maximum gives false on non-null input. |
| 228 | `LessThan(_, _) / LessThanOrEqual(_, _)` | Replicated | Above maximum gives true on non-null input. |
| 231 | `EqualNullSafe(_, _)` | Replicated | Deterministic null-safe equality outside range is false. |
| 233 | `fallback` | Replicated | Retain a volatile null-safe test. |
| 237 | `GreaterThan(_, _)` | Replicated | Nothing is greater than the maximum. |
| 239 | `LessThanOrEqual(_, _)` | Replicated | Every non-null value is at most the maximum. |
| 241 | `LessThan(_, _)` | Replicated | Rewrite to inequality at the maximum. |
| 243 | `GreaterThanOrEqual(_, _) / EqualTo(_, _)` | Replicated | Use equality at the maximum. |
| 245 | `EqualNullSafe(_, _)` | Replicated | Use null-safe equality at the maximum. |
| 247 | `fallback` | Replicated | Preserve the default. |
| 251 | `GreaterThan(_, _) / GreaterThanOrEqual(_, _)` | Replicated | Below minimum gives true on non-null input. |
| 253 | `less, at most, or equal` | Replicated | Below minimum gives false on non-null input. |
| 256 | `EqualNullSafe(_, _)` | Replicated | Deterministic null-safe equality outside range is false. |
| 258 | `fallback` | Replicated | Retain a volatile null-safe test. |
| 262 | `LessThan(_, _)` | Replicated | Nothing is less than the minimum. |
| 264 | `GreaterThanOrEqual(_, _)` | Replicated | Every non-null value is at least the minimum. |
| 266 | `GreaterThan(_, _)` | Replicated | Rewrite to inequality at the minimum. |
| 268 | `LessThanOrEqual(_, _) / EqualTo(_, _)` | Replicated | Use equality at the minimum. |
| 270 | `EqualNullSafe(_, _)` | Replicated | Use null-safe equality at the minimum. |
| 272 | `fallback` | Replicated | Preserve the default. |
| 293 | `GreaterThan(_, _)` | Replicated | The literal round trip is exact. Compare in the original type. |
| 294 | `GreaterThanOrEqual(_, _)` | Replicated | The literal round trip is exact. Compare in the original type. |
| 295 | `EqualTo(_, _)` | Replicated | The literal round trip is exact. Compare in the original type. |
| 296 | `EqualNullSafe(_, _)` | Replicated | The literal round trip is exact. Compare in the original type. |
| 297 | `LessThan(_, _)` | Replicated | The literal round trip is exact. Compare in the original type. |
| 298 | `LessThanOrEqual(_, _)` | Replicated | The literal round trip is exact. Compare in the original type. |
| 299 | `fallback` | Replicated | Leave the default unchanged. |
| 304 | `rounded-up equality` | Replicated | Rounded-up equality is false unless null. |
| 305 | `EqualNullSafe(_, _)` | Replicated | Rounded-up deterministic null-safe equality is false. |
| 306 | `GreaterThan(_, _) / GreaterThanOrEqual(_, _)` | Replicated | Include the rounded-up lower bound. |
| 307 | `LessThan(_, _) / LessThanOrEqual(_, _)` | Replicated | Exclude the rounded-up upper bound. |
| 308 | `fallback` | Replicated | Keep other comparisons. |
| 313 | `rounded-down equality` | Replicated | Rounded-down equality is false unless null. |
| 314 | `EqualNullSafe(_, _)` | Replicated | A rounded-down null-safe equality cannot match. |
| 315 | `GreaterThan(_, _) / GreaterThanOrEqual(_, _)` | Replicated | Exclude the rounded-down lower bound. |
| 316 | `LessThan(_, _) / LessThanOrEqual(_, _)` | Replicated | Include the rounded-down upper bound. |
| 317 | `fallback` | Replicated | Keep other comparisons. |
| 335 | `GreaterThan` | Rejected U-comparison-type | Timestamp to date comparisons have no admitted temporal signature. |
| 337 | `GreaterThanOrEqual` | Rejected U-comparison-type | Timestamp to date comparisons have no admitted temporal signature. |
| 339 | `EqualTo` | Rejected U-comparison-type | Timestamp to date comparisons have no admitted temporal signature. |
| 342 | `EqualNullSafe(left, _)` | Rejected U-comparison-type | Timestamp to date comparisons have no admitted temporal signature. |
| 345 | `LessThan` | Rejected U-comparison-type | Timestamp to date comparisons have no admitted temporal signature. |
| 347 | `LessThanOrEqual` | Rejected U-comparison-type | Timestamp to date comparisons have no admitted temporal signature. |
| 349 | `fallback` | Rejected U-comparison-type | Timestamp to date comparisons have no admitted temporal signature. |
| 365 | `GreaterThan` | Rejected U-comparison-type | Date to timestamp comparisons have no admitted temporal signature. |
| 369 | `LessThanOrEqual` | Rejected U-comparison-type | Date to timestamp comparisons have no admitted temporal signature. |
| 373 | `GreaterThanOrEqual` | Rejected U-comparison-type | Date to timestamp comparisons have no admitted temporal signature. |
| 382 | `LessThan` | Rejected U-comparison-type | Date to timestamp comparisons have no admitted temporal signature. |
| 391 | `EqualTo` | Rejected U-comparison-type | Date to timestamp comparisons have no admitted temporal signature. |
| 401 | `EqualNullSafe` | Rejected U-comparison-type | Date to timestamp comparisons have no admitted temporal signature. |
| 411 | `fallback` | Rejected U-comparison-type | Date to timestamp comparisons have no admitted temporal signature. |
| 442 | `Literal(null, _)` | N/A | No literal IN list. |
| 443 | `NonNullLiteral(value, _)` | N/A | No literal IN list. |
| 477 | `(BooleanType, _)` | Rejected U-cast-pair | Boolean to numeric conversion is outside this table. |
| 480 | `(IntegerType, FloatType)` | Replicated | Do not unwrap this non-injective integer to floating conversion. |
| 481 | `(LongType, FloatType)` | Replicated | Do not unwrap this non-injective integer to floating conversion. |
| 482 | `(LongType, DoubleType)` | Replicated | Do not unwrap this non-injective integer to floating conversion. |
| 483 | `guarded fallback` | Replicated | Use numeric upcast precedence. |
| 484 | `fallback` | Replicated | No other narrowing rewrite. |
| 488 | `BooleanType` | N/A | Boolean to numeric cast is unavailable. |
| 489 | `ByteType` | Replicated | Use exact source-width minimum and maximum. |
| 490 | `ShortType` | Replicated | Use exact source-width minimum and maximum. |
| 491 | `IntegerType` | Replicated | Use exact source-width minimum and maximum. |
| 492 | `LongType` | Replicated | Use exact source-width minimum and maximum. |
| 493 | `FloatType` | Replicated | Use negative infinity and NaN in Spark floating order. |
| 494 | `DoubleType` | N/A | No wider target for a DOUBLE input. |
| 495 | `fallback` | Replicated | For decimal, use a checked round trip without integral endpoints. |

### Constraint inference helpers

Catalyst `plans/logical/QueryPlanConstraints.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 70 | `EqualTo(Attribute, Attribute)` | Rejected U-transitive | Guard attribute or cast equalities that allow substitution into a fallible sibling. Total substitutions cannot introduce an error. |
| 76 | `cast on left attribute` | Rejected U-transitive | Guard attribute or cast equalities that allow substitution into a fallible sibling. Total substitutions cannot introduce an error. |
| 78 | `cast on right attribute` | Rejected U-transitive | Guard attribute or cast equalities that allow substitution into a fallible sibling. Total substitutions cannot introduce an error. |
| 80 | `fallback` | Replicated | No new equality. |
| 103 | `EqualTo(Attribute, Literal)` | Replicated | Recognize either orientation of an attribute to literal binding. |
| 104 | `EqualTo(Literal, Attribute)` | Replicated | Recognize either orientation of an attribute to literal binding. |
| 115 | `EqualTo(Attribute, Attribute)` | Rejected U-transitive | Refuse unresolved fallible equality propagation after comparison substitution. |
| 116 | `EqualTo(Cast(Attribute, _, _, _), Attribute)` | Rejected U-transitive | Refuse unresolved fallible equality propagation after comparison substitution. |
| 117 | `EqualTo(Attribute, Cast(Attribute, _, _, _))` | Rejected U-transitive | Refuse unresolved fallible equality propagation after comparison substitution. |
| 118 | `EqualNullSafe / IsNotNull` | Replicated | Do not use null-safe or non-null predicates as ordinary equality definitions. |
| 119 | `fallback` | Replicated | Check residual fallibility before permitting inference. |
| 123 | `(attr, lit)` | Replicated | Inspect each surviving equality against the other conjuncts. |
| 135 | `Expression` | Rejected U-transitive | Conservatively reject unresolved fallible replacement. Scalar strings use binary comparison. |
| 139 | `BinaryComparison` | Rejected U-transitive | Conservatively reject unresolved fallible replacement. Scalar strings use binary comparison. |
| 178 | `IsNotNull(expr)` | Replicated | Scan the argument of an explicit check. |
| 182 | `fallback` | Replicated | Start at other conjunct roots. |
| 187 | `GetStructField` | Rejected U-nested | No nested extract scope. |
| 188 | `GetArrayStructFields` | Rejected U-nested | No nested extract scope. |
| 189 | `Attribute` | Replicated | A reference is a leaf. |
| 190 | `fallback` | Replicated | Other expressions fail the extract-only test. |
| 199 | `ExtractValue` | Rejected U-nested | No complex field access. |
| 200 | `Attribute` | Replicated | Record a nullable attribute once. |
| 201 | `expression` | Replicated | Recurse through strict children. |
| 202 | `fallback` | Replicated | Stop at a non-strict call. |

### ConvertToLocalRelation

`Optimizer.scala`

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 3074 | `Project over LocalRelation` | Replicated | Interpret a directly adjacent local Project. |
| 3081 | `Limit over LocalRelation` | Replicated | Retain local eligibility after a direct prefix. OFFSET stops this match. |
| 3084 | `LocalLimit over LocalRelation` | Replicated | Retain local eligibility after a direct prefix. OFFSET stops this match. |
| 3087 | `Filter over LocalRelation` | Replicated | Use the local predicate factory, without FilterExec reordering. |

### Analyzer prerequisite for numeric rewrites

Catalyst `analysis/DecimalPrecisionTypeCoercion.scala` runs before optimization.
The comparison thresholds below use an integral operand i and a decimal
literal d. An out-of-BIGINT threshold is rejected as U-decimal-threshold.
A unary plus remains a nonliteral expression during coercion. Its name and
input category are fixed before P3 removes the operator.

| Line | Arm | Verdict | Treatment |
| --- | --- | --- | --- |
| 54 | `i > d` | Replicated | Use floor(d). |
| 63 | `i >= d` | Replicated | Use ceil(d). |
| 72 | `i < d` | Replicated | Use ceil(d). |
| 81 | `i <= d` | Replicated | Use floor(d). |
| 90 | `d > i` | Replicated | Use ceil(d). |
| 99 | `d >= i` | Replicated | Use floor(d). |
| 108 | `d < i` | Replicated | Use floor(d). |
| 117 | `d <= i` | Replicated | Use ceil(d). |
| 138 | Unequal decimal types | Replicated | Reserve the larger integral width before allocating the scale within 38 digits. Use the same wider type for IF, CASE and COALESCE. |
| 154 | Mixed binary operands | Replicated | Classify the original operands before binding the physical operation. |
| 166 | Integral literal on the left | Replicated | Use the literal digit count. |
| 171 | Integral literal on the right | Replicated | Use the literal digit count. |
| 178 | Integral expression on the left | Replicated | Use the declared integral type width. |
| 180 | Integral expression on the right | Replicated | Use the declared width, including the divisor in `1.0 / +3`. |
| 182 | Floating expression on the left | Replicated | Convert the decimal to DOUBLE. |
| 184 | Floating expression on the right | Replicated | Convert the decimal to DOUBLE. |
| 186 | Remaining pairs | Replicated | No decimal-specific rewrite. |

### Shared references, decimal targets and Connect attributes

SQL BETWEEN first binds its input as a typed `CommonExpressionRef`, even
for a literal. This preserves expression-width coercion and nullability on
that side. Each bound still undergoes the ordinary decimal threshold rule
above. `Between.scala:44–54` combines the two comparisons with AND. The
guard uses the lower comparison that was actually bound. There is no
second comparison binding during extraction. See `c_cr5_exprs_010`,
`c_cr5_exprs_006`, `c_cr5_fable_s34` and
`shared_inputs_precede_local_batches_and_comparison_guards`.

| Position | Spark v4.3.0 source | Decision and evidence |
| --- | --- | --- |
| Decimal to TINYINT, SMALLINT or INT | `expressions/Cast.scala:1173–1329`, `sql/api/.../types/Decimal.scala:272–319` | Replicated for ANSI and TRY. Expanded decimals use the Double path before checked narrowing. A compact integer in the target range has an exact Double representation. The folding and execution paths agree. `decimal_narrowing_and_float_zero`, `c_gen_decimal_0001` |
| Decimal to BIGINT | `expressions/Cast.scala:1138–1172`, `sql/api/.../types/Decimal.scala:327–350` | Replicated. Use the exact integer part. Legacy narrowing remains `U-legacy-narrowing`. `c_gen_decimal_0007` |
| Decimal Connect literal | `sql/connect/common/.../LiteralValueProtoConverter.scala:563–577` | Replicated. Take the maximum of the wire and parsed scale and precision, then ensure precision covers scale. Preserve trailing zeros. `c_cr5_fable_lit_dec`, `c_cr5_fable_d5` |
| Connect column or star with a plan id | `analysis/ColumnResolutionHelper.scala:613–718,730–744`, `resolveDataFrameColumnByPlanId` and `resolveDataFrameStarByPlanId` | Replicated for visible unary outputs. Keep the source qualifier on the projected attribute after checking visibility by id. Test both qualified columns and stars in `c_gen_planid_0001` through `c_gen_planid_0060`. |
| Negative zero and floating output names | `expressions/literals.scala`, `Literal.toString` | Replicated for the tested conversion and naming boundaries. Emit FLOAT as the engine's 32-bit type. `decimal_narrowing_and_float_zero`, `c_cr5_frames_274`, `c_cr5_literals_056` |

### SQL admission and ORDER BY resolution

The SQL adapter uses [SqlBaseParser.g4 at v4.3.0](https://github.com/apache/spark/blob/v4.3.0/sql/api/src/main/antlr4/org/apache/spark/sql/catalyst/parser/SqlBaseParser.g4).
`read::numbered` runs for analysis and execution. The following table is
the complete allowlist for returning `PARSE_SYNTAX_ERROR`. Other parser
failures become `U-sql-syntax` or a narrower existing refusal such as
`U-suffix`, `U-sql-token` or `U-sql-clause`. Read relations containing a
command use `U-command`. A TABLE query requires a catalog and uses `U-source`.

| Proven shape | Grammar and consequence | Witness |
| --- | --- | --- |
| Reversed OFFSET and LIMIT after a completed operand at the same depth | queryOrganization, lines 816–824, allows a count only before the skip. A possible keyword or name before OFFSET is insufficient evidence. | `c_cr4_offset_first`, `c_cr5_literals_075`, `c_cr5_literals_076` |
| ROW or ROWS after an OFFSET expression | The same rule ends after the expression. | `c_cr6_sql_0265`, `c_cr6_sql_0266` |
| Consecutive unparenthesized predicates such as IS NULL IS NULL or BETWEEN followed by IS NULL | booleanExpression permits one predicate on a valueExpression, lines 1402–1425. Parentheses start a new expression. | `c_cr6_fable_x_143`, `c_cr6_opus_p10` |
| Fractional long suffix | BIGINT_LITERAL in SqlBaseLexer.g4:632–634 requires digits only before L. A fractional part cannot supply that token in the numeric production. | `c_cr6_sql_0154`, `c_cr6_sql_0155` |

The upper bound of BETWEEN is a valueExpression (1411), including equality
and null-safe equality (1427–1436, 1540–1543). Reassociate the unparenthesized
comparison chain up to a Boolean connective. Keep explicit parentheses.
See `c_cr6_opus_p0`, `c_cr6_opus_p9` and the nested `c_gen_shared` family.
The grammar also permits shifts. FROM-first queries, pipes, IDENTIFIER,
shift operators and a trailing FROM are examples where the adapter declines
to infer a Spark error. An unclosed bracketed comment and an unquoted
non-ASCII identifier use their specific Spark classes. Timestamp literals
beyond microseconds use `U-timestamp-precision`. Named zones use
`U-literal-zone`. A simple unquoted `offset` can name a column, as in
`c_cr6_focused_0031`.

`analysis/ResolveReferencesInSort.scala:77–98` resolves against the
selected outputs, then recovers missing attributes. Keep the current
SELECT's input separately from plan-id history. Prefer a unique selected
alias. If the selected name is ambiguous, try the immediate input. Carry
the needed attributes once below private keys and hide them from the
result. A subquery boundary ends recovery. DataFrame references requiring
a pruned attribute retain `U-missing-reference`. See
`sort_name_resolution_stops_at_the_current_select` and `c_gen_scope_0001`–`0030`.

**Decimal pmod and VALUES.** Spark `expressions/arithmetic.scala:1183–1191,1301–1304`
checks the adjusted decimal remainder against the declared precision and
scale. A negative remainder can fit before adding the divisor and taking
the second remainder, then overflow when narrowed. In ANSI mode check that
result and raise `NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION`. Each admitted
VALUES row goes through normal argument extraction in its own scope. See
`values_extract_repeated_arguments_and_pmod_checks_the_adjusted_decimal`.

### SQL token boundaries

The reference grammar is [SqlBaseLexer.g4 at v4.3.0](https://github.com/apache/spark/blob/v4.3.0/sql/api/src/main/antlr4/org/apache/spark/sql/catalyst/parser/SqlBaseLexer.g4).
The comparison used Spark's `SqlBaseLexer` over `UpperCaseCharStream`
with default-channel tokens. The table gives the token boundaries that
must survive normalization before sqlparser. `spark_quoted_tokens_and_clause_order`
checks the adapter. The differential fixtures also check the resulting
analysis classes, aliases, values and names.

| Input | Spark tokens or parser consequence | Handling |
| --- | --- | --- |
| `1a`, `1_000`, `1e5x`, `1id`, `1L2`, `0x1F` | One IDENTIFIER each, lines 672–679. The longest match wins. | Preserve one identifier, including an alias named `1id`. `c_cr5_fable_x14` |
| `1e-4`, `1L`, `1e2F`, `1.2BD` | EXPONENT_VALUE, BIGINT_LITERAL, FLOAT_LITERAL and BIGDECIMAL_LITERAL, lines 632–670. Equal-length numeric tokens precede IDENTIFIER. | Parse supported numbers. Reject unsupported suffixes as `U-suffix`. |
| `1.5a`, `.1e` | INTEGER_VALUE DOT IDENTIFIER and DOT IDENTIFIER. `isValidDecimal` at lines 42–50 disallows the numeric match. | `INVALID_EXTRACT_BASE_FIELD_TYPE` and `U-sql-syntax` respectively. `c_cr5_fable_x6`, `c_cr5_fable_x19` |
| `1e-x`, `1e+` | IDENTIFIER followed by MINUS and the X token, or IDENTIFIER followed by PLUS. | Keep incomplete exponents out of numeric conversion. `c_cr5_fable_x21` |
| `r'a''b'`, `'a' /* ... */ 'b'` | Two STRING_LITERAL tokens, lines 615–627 and 710–725. A raw quote ends the raw token. | Join the decoded Java UTF-16 units before UTF-8 conversion. Comments and whitespace permit adjacency. `c_cr5_literals_004`, `c_cr5_literals_006`, `c_cr5_literals_022` |
| Unicode escapes and unpaired surrogates | `sql/api/.../util/SparkParserUtils.scala:129–146` appends Java chars for both escape widths. | Preserve pairs across literal boundaries. Apply replacement only to remaining unmatched units. `c_cr5_literals_019`, `c_cr5_literals_020`, `c_cr5_literals_023` |
| `X'zz'`, `B'11'`, `E'a'`, `DATE 'x'` | BINARY_HEX, identifier or DATE followed by STRING_LITERAL. | Invalid hex and date give `INVALID_TYPED_LITERAL`. Unsupported introducers give `UNSUPPORTED_TYPED_LITERAL`. Valid binary stays `U-binary-literal`. |
| `CASE END`, `OFFSET (2) LIMIT 1` | CASE END can be an identifier and alias. Parentheses enclose the offset operand. | Resolve the name normally. Diagnose the reversed clauses at the same nesting depth. `c_cr5_fable_c73`, `c_cr5_literals_075` |
| `unary_plus(id)`, `unary_minus(id)` | Named calls differ from sign tokens followed by an expression. | `UNRESOLVED_ROUTINE` for the calls. Only the operator spelling constructs the internal unary call. |
| `1$abc`, `1@x` or ambiguous numeric adjacency | UNRECOGNIZED or AT_SIGN at the boundary, outside the admitted expression tokens. | Reject as `U-sql-token` before sqlparser can reinterpret a token as an alias. |
