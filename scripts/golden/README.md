# Spark 4.3.0 SQL goldens

Run from the worktree root with Python 3.11. The manifest is already included.
Regeneration reads only Git objects at `v4.3.0` in `/Volumes/WorkSSD/code/spark`.

```sh
python3 -B scripts/golden/test_golden.py
python3 -B scripts/golden/extract.py
```

Start the server from the repository root.

```sh
cargo +1.101 build
TZ=UTC GOOSE_CONNECT_ADDR=127.0.0.1:15440 target/debug/goose-connect
```

Once the server is listening, run the suite in a second terminal.

```sh
scripts/golden/run sc://localhost:15440 tmp/golden.jsonl
scripts/golden/compare tmp/golden.jsonl --strict --min-pass 557 --ratchet scripts/golden/ratchet.json
```

The wrapper uses `tmp/compat/venv-4.3.0` and creates a session per query. Like
SQLQueryTestSuite, each session sets `spark.sql.session.timeZone` to
`America/Los_Angeles` and enables `spark.sql.timestampNanosTypes.enabled`,
which Spark's tests turn on by default. DATE and TIMESTAMP results are recorded as epoch days and
microseconds and rendered in that zone. The comparator rejects timestamps observed
in any other zone. Zone offsets come from Python's `zoneinfo` tzdb, not the JDK's,
so far-future or rarely changed rules can differ. Valid region IDs are those in
`zoneinfo.available_timezones()`, which differ slightly from the JDK's set (for
example `SystemV/*` and `Factory`). Observation and `--ansi-witness`
files recorded with string dates or timestamps must be re-recorded. Append
case names after the output path to run a subset, e.g. `g_cast_1 g_nonansi_cast_1`.
The comparator reports coverage and checks the supplied observations. It uses
the full manifest for matching ANSI-off results. Both suites use the same
[divergence ledger](../../docs/divergences.md) by default.

Case IDs contain the sanitized relative file stem and original 1-based block
number. Extraction skips commands, fixture-dependent reads, queries after
session changes and files that configure any key besides `spark.sql.ansi.enabled`.
Top-level ORDER BY keys that resolve to names or ordinals permit permutations
within equal-key groups. Unresolved ordering expressions require exact order.
Wire refusals require a structured goose-connect rejection ID. Error comparison
checks the condition, SQLSTATE and JVM class. The runner preserves parameter
maps and nullable fields for inspection. The source files expose simpleString
schemas without nullability, so nullability comparisons require a typed witness.

Use --strict in CI. It rejects partial manifests, invalid records, mismatches,
error-class differences and B-unverifiable results regardless of the ledger.
The optional --ansi-witness argument takes trusted Spark runner output with
the same SQL, an explicit ANSI-on configuration and the case's session zone.
ANSI-off oracles from another session zone are ignored. An ANSI-off match alone
never supplies evidence that a runtime failure was unnecessary.


The default-build coverage baseline is 557 of 4,627 cases. The integer
`--min-pass` counts only equal results and equivalent errors. Strict mode
requires at least one pass when no floor is supplied. The optional
`--ratchet` file maps each rejection ID to its maximum count. An omitted ID
has cap zero. Review changes to [the baseline](ratchet.json) against actual
per-case observations. The caps and floor are independent of the correctness
checks. A listed mismatch still blocks strict mode.
