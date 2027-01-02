"""Fast checks for the comparison gate and stream completion."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import runpy
import time
import unittest
from unittest.mock import Mock, patch

from tempfile import TemporaryDirectory

import cases
import probes
from parquet_scan import check_limit
import runner

diff = runpy.run_path(str(Path(__file__).with_name("compare")))


def rows(*values, ordered=False, dtype="double", name="x", nullable=True):
    return {"result": {"schema": [[name, dtype, nullable]], "rows": [[v] for v in values]}, "ordered": ordered}


def error(code, message="example"):
    return {"error": code, "message": message}


class Gate(unittest.TestCase):
    def classify(self, goose, spark, other=None, name="test"):
        return diff["classify"](name, goose, spark, other or spark)

    def test_scan_limit_preserves_multiplicity_and_ordered_keys(self):
        a, b, c = (1, "a"), (1, "b"), (2, "c")
        full = [a, a, b, c]
        check_limit(full, [c, a], 2)
        check_limit(full, [a, b], 2, [a, a])
        check_limit(full, full, 10)
        for actual in [[a], [b, b], [a, (3, "x")]]:
            with self.assertRaises(AssertionError):
                check_limit(full, actual, 2)
        with self.assertRaises(AssertionError):
            check_limit(full, [a, c], 2, [a, b])
        with self.assertRaises(AssertionError):
            check_limit(full, [c, a], 2, [a, c])

    def test_parquet_scan_distinguishes_signed_zero_and_boolean(self):
        for before, after in [(-0.0, 0.0), (True, 1), (1, 1.0)]:
            with self.subTest(before=before, after=after), self.assertRaises(AssertionError):
                check_limit([(before,)], [(after,)], 1)
        check_limit([(-0.0,), (0.0,)], [(0.0,)], 1, [(-0.0,)])

    def test_parquet_scan_independent_nan_values_and_null_prefix(self):
        full = [(None,), (1.0,), (float("nan"),)]
        check_limit(full, [(None,), (1.0,), (float("nan"),)], 3, full)
        check_limit(full, [(None,), (1.0,)], 2, full[:2])
        with self.assertRaises(AssertionError):
            check_limit(full, [(1.0,), (None,)], 2, full[:2])

    def test_observed_refusal_phase_is_independent_of_reason(self):
        rpc = Mock()
        rpc.details.return_value = "UNIMPLEMENTED [U-scan-runtime]: before execution"
        rpc.code.return_value.name = "UNIMPLEMENTED"
        rpc.trailing_metadata.return_value = [("goose-phase", "plan")]
        exc = Mock()
        exc.__context__ = rpc
        exc.getCondition.return_value = None
        exc.getMessage.return_value = ""
        with patch.object(cases, "out", "/tmp"):
            observed = runner.error(exc)
        self.assertEqual(diff["rejection"]("scan", observed), ("plan", "U-scan-runtime"))
        with self.assertRaisesRegex(ValueError, "ledger"):
            with redirect_stdout(io.StringIO()):
                diff["compare"]({"scan": observed}, {"scan": rows(1)}, {"scan": rows(1)},
                                {"scan": ("runtime", "U-scan-runtime")})
        del observed["phase"]
        with self.assertRaisesRegex(ValueError, "phase"):
            diff["rejection"]("scan", observed)

    def test_client_uses_utc(self):
        self.assertEqual(time.localtime(0)[:6], (1970, 1, 1, 0, 0, 0))

    def test_rows(self):
        a = rows(1, 1, 2)
        self.assertEqual(self.classify(a, rows(2, 1, 1))[0], "equal")
        for left, right in [
            (a, rows(1, 2, 2)),
            (a, rows(1, 1, 2, name="X")),
            (a, rows(1, 1, 2, nullable=False)),
            (a, rows(1, 1, 2, dtype="bigint")),
            (rows([1, 2]), rows([2, 1])),
            (rows(-0.0), rows(0.0)),
            (rows(1, 2, ordered=True), rows(2, 1, ordered=True)),
        ]:
            self.assertEqual(self.classify(left, right)[0], "mismatch")

    def test_errors(self):
        e = error("DIVIDE_BY_ZERO")
        self.assertEqual(self.classify(e, error("DIVIDE_BY_ZERO", "other"))[0], "equivalent-error")
        self.assertEqual(self.classify(e, error("INTERNAL"))[0], "error-class")
        with self.assertRaisesRegex(ValueError, "unnumbered"):
            self.classify(error("UNIMPLEMENTED"), e)
        for reason, phase in [("U-function", "plan"), ("U-round-double-range", "runtime"),
                              ("U-element-at-null-index", "runtime"), ("U-nested-nonfinite", "runtime"), ("U-signed-zero", "runtime"), ("D6-eager", "plan")]:
            u = dict(error("UNIMPLEMENTED", f"UNIMPLEMENTED [{reason}]: example"), phase=phase)
            self.assertEqual(self.classify(u, e), (phase, reason))

    def test_per_master_success_requires_exact_ansi_on_witness(self):
        a, b, c = rows(1), error("DIVIDE_BY_ZERO"), rows(2)
        for g, four, kind in [(a, a, "equal"), (a, b, "B-verified"), (b, b, "mismatch"), (c, b, "mismatch")]:
            self.assertEqual(self.classify(g, a, four, "c_pd_limit_extra")[0], kind)
        self.assertEqual(self.classify(b, a, b, "c_pd_sum")[0], "mismatch")
        self.assertEqual(self.classify(a, a, error("PARSE_SYNTAX_ERROR"))[0], "mismatch")
        self.assertEqual(self.classify(a, a, error("DATATYPE_MISMATCH.FILTER_NOT_BOOLEAN"))[0], "mismatch")

    def test_ansi_off_never_verifies_a_required_error(self):
        fail = error("DIVIDE_BY_ZERO")
        overflow = error("ARITHMETIC_OVERFLOW")
        value = rows(-0.0, 1, ordered=True)

        def classify(g, off=None, spark=fail, witness=None):
            return diff["classify"]("probe", g, spark, spark, off, witness=witness)[0]

        self.assertEqual(classify(value, value), "B-unverifiable")
        self.assertEqual(classify(value, witness=dict(value, ansi=False)), "B-unverifiable")
        self.assertEqual(classify(value, witness=dict(value, ansi=True)), "B-verified")
        self.assertEqual(classify(overflow, overflow), "B-unverifiable")
        self.assertEqual(classify(overflow, witness=dict(overflow, ansi=True)), "B-verified")
        self.assertEqual(classify(fail, fail), "equivalent-error")
        self.assertEqual(classify(fail, spark=value), "C-regression")
        for bad in (overflow, rows(0.0, 1, ordered=True), rows(1, -0.0, ordered=True),
                    rows(-0.0, 1, name="y", ordered=True), rows(-0.0, 1, nullable=False, ordered=True),
                    rows(-0.0, 1)):
            self.assertEqual(classify(value, witness=dict(bad, ansi=True)), "B-unverifiable")
        for name in ("PARSE_SYNTAX_ERROR", "UNRESOLVED_COLUMN.WITH_SUGGESTION", "INTERNAL_ERROR"):
            self.assertEqual(classify(value, spark=error(name), witness=dict(value, ansi=True)), "mismatch")

    def test_ledger_cannot_waive_correctness(self):
        a = rows(1)
        fail = error("DIVIDE_BY_ZERO")
        internal = error("INTERNAL_ERROR")
        for actual, ref, kind in [(rows(2), a, "mismatch"), (internal, internal, "mismatch"),
                                  (fail, a, "C-regression"), (a, fail, "B-unverifiable")]:
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, kind):
                diff["compare"]({"x":actual}, {"x":ref}, {"x":ref}, {"x":(kind, "M-test")})

    def test_complete_peers_use_multisets_and_exact_key_sequence(self):
        def key(r):
            return None if r[0] is None else r[0] % 2

        spark = rows(2, 4, 1, 1, None, ordered=True)
        for values, ok in [
            ((4, 2, 1, 1, None), True), ((2, 4, 1, 3, None), False),
            ((4, 2, 1, None, 1), False), ((2, 2, 1, 1, None), False),
        ]:
            self.assertEqual(diff["peer_match"](key, 0, False, rows(*values, ordered=True), spark), ok)

    def test_cut_peers_check_multiplicity_even_at_both_ends(self):
        def key(r):
            return r[0] // 10

        spark = rows(1, 2, 11, 12, 20, ordered=True)
        full = rows(1, 2, 3, 12, 11, 20, 21, ordered=True)
        spark["uncut"] = full

        def check(*values, pool=full):
            goose = dict(rows(*values, ordered=True), uncut=pool)
            return diff["peer_match"](key, 1, True, goose, spark)

        self.assertTrue(check(3, 1, 12, 11, 21))
        self.assertFalse(check(9, 1, 12, 11, 21, pool=rows(1, 2, 9, 12, 11, 20, 21, ordered=True)))
        self.assertFalse(check(3, 3, 11, 12, 21))
        self.assertFalse(check(3, 1, 11, 11, 21))
        self.assertFalse(check(3, 1, 12, 11, 22))
        self.assertFalse(check(3, 1, 12, 11))
        self.assertFalse(check(3, 1, 12, 11, 21, pool=error("INTERNAL")))
        self.assertFalse(check(3, 1, 12, 11, 21, pool=rows(3, 1, 12, 11, 21, ordered=True)))

    def test_single_cut_group_cannot_borrow_rows_across_a_break(self):
        def key(r):
            return r[0] % 2

        spark = dict(rows(2, 4, ordered=True), uncut=rows(2, 4, 6, 8, 1, ordered=True))
        bad = rows(1, 2, 4, ordered=True)
        self.assertFalse(diff["peer_match"](key, 0, False, bad, bad))

        def check(pool):
            actual = dict(rows(6, 8, ordered=True), uncut=pool)
            return diff["peer_match"](key, 1, True, actual, spark)

        self.assertTrue(check(rows(2, 4, 6, 8, 1, ordered=True)))
        self.assertFalse(check(rows(2, 4, 6, 1, 8, ordered=True)))
        self.assertFalse(check(rows(2, 4, 6, 8, 1, ordered=False)))
        self.assertFalse(check(rows(2, 4, 6, 1, ordered=True)))

    def test_peer_reference_cannot_omit_or_invent_a_witness(self):
        with self.assertRaisesRegex(ValueError, "invalid Spark peer"):
            self.classify(rows(1), error("INTERNAL"), name="c_cr4_tie_limit")
        bad = dict(rows(1, 15, 20, ordered=True), uncut=rows(1, 11, 20, 21, ordered=True))
        self.assertFalse(diff["peer_match"](lambda r: r[0] // 10, 0, True, bad, bad))

    def test_standing_matrix_covers_snapshots_without_duplicate_sql(self):
        import review

        previous = set(cases.SQL.values())
        seen = {n for n in vars(cases) if n.startswith("c_cr")}
        for name, probe in review.cases():
            self.assertNotIn(name, seen)
            seen.add(name)
            if isinstance(probe, str):
                if name.startswith(("c_gen_", "c_cr5_", "c_cr6_")):
                    self.assertNotIn(probe, previous)
                previous.add(probe)
        for master in ("local1", "local4"):
            reference = diff["read"](Path(__file__).with_name("snapshots") / f"{master}.jsonl")
            self.assertEqual(seen, {n for n in reference if n.startswith(("c_cr", "c_gen_"))})

    def test_shared_local_witnesses_require_a_default_failure(self):
        for suffix in ("local_late_filter", "local_sort_then_filter", "df_between_guard",
                       "df_between_filter_local", "df_between_sort_local"):
            name = "c_cr6_opus_w_" + suffix
            ref, result = error("DIVIDE_BY_ZERO"), rows(1)
            self.assertEqual(diff["classify"](name, result, ref, ref, witness=dict(result, ansi=True))[0], "B-verified")
            self.assertEqual(diff["classify"](name, result, ref, ref, rows(2))[0], "B-unverifiable")
            self.assertEqual(diff["classify"](name, result, rows(2), rows(2), result)[0], "mismatch")

    def test_random_suffix_can_only_permute_peers(self):
        with patch.object(cases, "sql"), patch.object(cases, "values") as values:
            values.return_value = [[2], [4], [0], [3], [1]]
            self.assertEqual(cases.c_cr6_random_sort(), [[i] for i in range(5)])
            values.return_value = [[2], [3], [0], [4], [1]]
            with self.assertRaisesRegex(AssertionError, "invalid parity order"):
                cases.c_cr6_random_sort()

    def test_two_references_never_silently_choose_one(self):
        a, b = rows(1), error("DIVIDE_BY_ZERO")
        self.assertEqual(self.classify(a, a, b)[0], "B-verified")
        self.assertEqual(self.classify(b, b, a)[0], "mismatch")
        self.assertEqual(self.classify(a, a, b, "c_cr2_p4_28")[0], "B-verified")

    def test_generated_limit_splits_require_the_local_one_prefix(self):
        one, four = rows(-5, -10), error("DIVIDE_BY_ZERO")
        for name in ("c_gen_chain_0173", "c_gen_chain_0926", "c_gen_df_0170", "c_cr6_controls_20", "c_cr5_fable_l117"):
            self.assertEqual(self.classify(one, one, four, name)[0], "B-verified")
            self.assertEqual(self.classify(four, one, four, name)[0], "mismatch")
            self.assertEqual(self.classify(rows(-10, -5), one, four, name)[0], "mismatch")
            self.assertEqual(self.classify(four, one, one, name)[0], "C-regression")

    def test_random_column_keeps_values_and_order(self):
        def observe(data):
            with patch.object(cases, "values", return_value=data):
                return cases.random_column(None, 0)
        good = observe([(0.1, -2.0), (0.3, -2.5)])
        self.assertEqual(good, observe([(0.4, -2.0), (0.5, -2.5)]))
        self.assertNotEqual(good, observe([(0.4, 0.0), (0.5, 0.0)]))
        self.assertNotEqual(good, observe([(0.4, -2.5), (0.5, -2.0)]))

    def test_d8_is_narrow_even_when_draws_coincide(self):
        def classify(g, s, name="c_cr3_rand_seed_val"):
            return self.classify(g, s, name=name)[0]
        self.assertEqual(classify(rows(0.2), rows(0.2)), "D8")
        for bad in (rows(1.1), rows(0.2, 0.3), rows(0.2, dtype="int"), error("INTERNAL")):
            self.assertEqual(classify(bad, rows(0.1)), "C-regression" if "error" in bad else "mismatch")
        self.assertEqual(classify(rows(2, 1), rows(1, 2), "c_cr3_seed_df"), "mismatch")
        self.assertEqual(classify(rows(2, 1), rows(*range(6)), "c_cr3_seed_sort"), "mismatch")

    def test_source_ids_require_live_ledger_repros(self):
        with TemporaryDirectory() as folder:
            src = Path(folder)
            f = src / "emit.rs"
            f.write_text('unsupported(\n  "probe", "a"); Raise("U-runtime", vec![]);')
            entries = {"one": ("plan", "U-probe"), "two": ("runtime", "U-runtime")}
            check = diff["check_reasons"]
            check(src, entries, entries.keys())
            with self.assertRaisesRegex(ValueError, "U-runtime"):
                check(src, entries, {"one"})
            with self.assertRaisesRegex(ValueError, "U-probe"):
                check(src, {}, entries.keys())
            for reason in ("reason", "get_reason()"):
                f.write_text(f'unsupported({reason}, "a")')
                with self.assertRaisesRegex(ValueError, "nonliteral"):
                    check(src, {}, set())

    def test_no_raw_status_or_session_bypass(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for bad in [
                'Status::new(tonic::Code::from_i32(12), "x")', 's.execute(plan)', 'sess.analyze(q)',
                'Status::unimplemented("x")', 'Status::new(Code::Unimplemented, "x")',
                'use crate::{resolve as old, ir}', 'crate::functions::call()', 'mod text;', 'show::run()',
                'let refuse = crate::unsupported;', 'use crate::unsupported as refuse', 'use tonic::Status as S; S::unimplemented("x")',
            ]:
                (root / "read.rs").write_text("#[cfg(test)]\nmod tests {}\n" + bad)
                with self.assertRaises(ValueError, msg=bad):
                    list(diff["source_reasons"](root))

    def test_current_structured_constructors_and_literals(self):
        root = Path(__file__).resolve().parents[2] / "src"
        reasons = {reason for _, reason in diff["source_reasons"](root)}
        self.assertTrue({"U-round-double-range", "U-element-at-null-index"} <= reasons)
        with TemporaryDirectory() as folder:
            src = Path(folder)
            (src/"s.rs").write_text('let s = "use the functions below";')
            self.assertEqual(list(diff["source_reasons"](src)), [])
            (src/"s.rs").write_text('crate::errors::unsupported_status(id, "example");')
            with self.assertRaisesRegex(ValueError, "bypass"):
                list(diff["source_reasons"](src))

    def test_no_source_file_is_exempt_from_rejection_checks(self):
        for path in ("main.rs", "resolve.rs", "resolve/window.rs", "functions.rs", "text.rs",
                     "functions/mod.rs", "analyze/place/tests.rs", "nested/errors.rs", "nested/reject.rs"):
            with self.subTest(path=path), TemporaryDirectory() as folder:
                root = Path(folder)
                module = root / path
                module.parent.mkdir(parents=True, exist_ok=True)
                for bad in ('Status::unimplemented("x")', 'Sess::execute(&s, plan)', 'crate::resolve::plan()'):
                    module.write_text(bad)
                    with self.assertRaises(ValueError, msg=bad):
                        list(diff["source_reasons"](root))
                module.write_text('crate::unsupported("missing", "x")')
                with self.assertRaisesRegex(ValueError, "U-missing"):
                    diff["check_reasons"](root, {}, set())

    def test_range_actions_require_exact_membership_and_ordered_takes(self):
        self.assertEqual(cases.exact_range(iter([3, 0, 2, 1]), range(4)), 0)
        for bad in [[0, 1, 1, 3], [0, 1, 2], [0, 1, 2, 4], [0, True, 2, 3], [0, 1, 2, 3, 1]]:
            with self.assertRaises(AssertionError):
                cases.exact_range(iter(bad), range(4))
        with patch.object(cases, "spark") as session, patch.object(cases, "schema", return_value=[]), \
                patch.object(cases, "summaries", []), patch.object(cases, "exact_range", return_value=0):
            df, rev = Mock(), Mock()
            session.range.side_effect = [df, rev]
            df.toLocalIterator.return_value = iter(())
            df.take.return_value = [Mock(id=v) for v in [1, 0, 2]]
            rev.take.return_value = [Mock(id=v) for v in [10, 7, 4]]
            observed = cases.c_range_take()
            df.take.assert_called_once_with(3)
            rev.take.assert_called_once_with(3)
            self.assertEqual(observed, [[1, 0, 2], [10, 7, 4], 0])
            self.assertEqual(self.classify({"result": observed, "ordered": True},
                                           {"result": [[0, 1, 2], [10, 7, 4], 0], "ordered": True})[0], "mismatch")

    def test_range_collect_checks_the_entire_multiset(self):
        data = [(i,) for i in range(499999, 0, -2)]
        with patch.object(cases, "spark"), patch.object(cases, "values", return_value=data):
            self.assertTrue(cases.c_r2_rcollect()[-1])
            # Preserve length and both ends of the range.
            data[100000] = data[100001]
            self.assertFalse(cases.c_r2_rcollect()[-1])

    def test_live_rejection_inventory(self):
        root = Path(__file__).resolve().parents[2]
        entries = diff["ledger"](root / "docs/divergences.md")
        names = diff["read"](root / "scripts/diff/snapshots/local1.jsonl")
        diff["check_reasons"](root / "src", entries, names)
        del entries["c_probe_peer_limit"]
        with self.assertRaisesRegex(ValueError, "U-peer-limit"):
            diff["check_reasons"](root / "src", entries, names)

    @patch.dict("os.environ", {"DIFF_NO_CSE": ""})
    def test_runner_includes_standalone_probes_by_default_and_by_name(self):
        reference = diff["read"](Path(__file__).with_name("snapshots") / "local1.jsonl")
        standalone = probes.REASONS.keys() | probes.CONTROLS.keys()
        self.assertEqual(len(standalone), 64)
        self.assertEqual(probes.REASONS["c_probe_agg_filter"], "U-agg-filter")
        self.assertEqual(probes.REASONS["c_probe_collation"], "U-collation")
        self.assertNotIn("c_probe_source_root", standalone)
        with TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            out = Path(folder) / "observations.jsonl"
            for names in ([], ["c_probe_peer_limit"], ["c_probe_random_alias"]):
                with patch("sys.argv", ["run", "target", str(out), *names]), \
                        patch.object(runner, "run", lambda *args: rows(1)):
                    runner.main()
                self.assertEqual(diff["read"](out).keys(), set(names) or reference.keys() | standalone)

    def test_probes_require_fresh_exact_observations(self):
        expected = {name: diff["refusal"](reason) for name, reason in probes.REASONS.items()}
        actual = {name: dict(error("UNIMPLEMENTED", f"UNIMPLEMENTED [{reason}]: probe"), phase=expected[name][0])
                  for name, reason in probes.REASONS.items()}
        actual.update({name: {"result": {"rows": values}} for name, (_, values) in probes.CONTROLS.items()})
        check = diff["check_probes"]
        check(actual, expected)
        reference = {"example": rows(1)}
        with redirect_stdout(io.StringIO()):
            diff["compare"]({**reference, **actual}, reference, reference, expected)
            with self.assertRaisesRegex(ValueError, "missing or incorrect"):
                diff["compare"](reference, reference, reference, expected)
        with self.assertRaisesRegex(ValueError, "U-scan-runtime"):
            check(dict(actual, c_probe_scan_runtime=dict(actual["c_probe_scan_runtime"], phase="plan")), expected)
        for bad in [rows(1), dict(error("UNIMPLEMENTED", "UNIMPLEMENTED [U-type]: changed"), phase="plan")]:
            with self.assertRaisesRegex(ValueError, "U-peer-limit"):
                check(dict(actual, c_probe_peer_limit=bad), expected)
        with self.assertRaisesRegex(ValueError, "incorrect control"):
            check(dict(actual, c_probe_random_alias=rows(1)), expected)
        with self.assertRaisesRegex(ValueError, "ledger"):
            check(actual, dict(expected, c_probe_round_double_range=("plan", "U-round-double-range")))
        del actual["c_probe_peer_limit"]
        with self.assertRaisesRegex(ValueError, "U-peer-limit"):
            check(actual, expected)

    def test_ordered_prefix(self):
        self.assertEqual(self.classify(rows(2, 1), rows(1, 2), error("DIVIDE_BY_ZERO"), "c_pd_limit_extra")[0], "mismatch")
        self.assertEqual(self.classify(rows(2, 1, ordered=True), rows(1, 2, ordered=True), name="c_r2_rfilter")[0], "mismatch")

    def test_d7_is_limited_to_the_demonstrated_pair(self):
        a, b = error("DIVIDE_BY_ZERO"), error("ARITHMETIC_OVERFLOW")
        for left, right, kind in [(a, b, "D7"), (b, b, "equivalent-error"), (a, rows(1), "C-regression"),
                                  (error("INTERNAL"), b, "error-class")]:
            self.assertEqual(self.classify(left, right, name="c_cr2_choice_rows")[0], kind)
        self.assertEqual(self.classify(a, b)[0], "B-unverifiable")

    def test_slice_counts_include_rejections_and_reject_stale_names(self):
        ref = {"example": rows(1), "outside": rows(2)}
        actual = dict(ref, example=dict(error("UNIMPLEMENTED", "UNIMPLEMENTED [D6-fold]: removed"), phase="plan"))
        entry = {"example": ("plan", "D6-fold")}
        with redirect_stdout(io.StringIO()) as report:
            diff["compare"](actual, ref, ref, entry, ["example"])
        self.assertIn("read slice (1): equal=0 equivalent-error=0 error-class=0 plan=1", report.getvalue())
        for names in [["unknown"], ["example", "example"]]:
            with self.assertRaisesRegex(ValueError, "stale read slice"):
                diff["compare"](actual, ref, ref, entry, names)

    def test_missing_changed_and_stale_entries(self):
        ref = {"case": rows(1)}
        actual = {"case": rows(2)}
        entry = {"case": ("mismatch", "M-example")}
        u = {"case": dict(error("UNIMPLEMENTED", "UNIMPLEMENTED [U-new]: changed"), phase="plan")}
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                diff["compare"](actual, ref, ref, entry)
            for data, ledger in [(actual, {}), (ref, entry), ({}, entry), (u, {"case": ("plan", "U-old")})]:
                with self.assertRaises(ValueError):
                    diff["compare"](data, ref, ref, ledger)

    @patch.dict("os.environ", {"DIFF_SPARK": "0"})
    def test_terminal_marker(self):
        batch, end = Mock(), Mock()
        batch.HasField.return_value = False
        end.HasField.return_value = True
        self.assertEqual(list(runner.checked(lambda: [batch, end])()), [batch, end])
        with self.assertRaisesRegex(RuntimeError, "after ResultComplete"):
            next(runner.checked(lambda: [end, batch])())
        for replies in ([], [batch], [end, batch], [end, end]):
            with self.assertRaises(RuntimeError):
                list(runner.checked(lambda: replies)())

    def test_d9_signed_zero_fold_and_mechanisms(self):
        ref = {"result": {"schema": [["x", "double", False]], "rows": [[0.0], [0.0]]}, "ordered": True}
        good = {"result": {"schema": [["x", "double", False]], "rows": [[-0.0], [0.0]]}, "ordered": True}
        bad_sign = {"result": {"schema": [["x", "double", False]], "rows": [[0.0], [0.0]]}, "ordered": True}
        self.assertEqual(diff["classify"]("c_cr3_negzero_df", good, ref, ref), ("D9", "D9-signed-zero-fold"))
        self.assertEqual(diff["classify"]("c_cr3_negzero_df", bad_sign, ref, ref), ("mismatch", None))
        # If Spark ever fixes the fold, D9 becomes equal (triggering stale ledger)
        self.assertEqual(diff["classify"]("c_cr3_negzero_df", good, good, good), ("equal", None))

        # D10: strict ANSI overflow where Spark ReorderAssociativeOperator bypasses it
        ovf = {**error("ARITHMETIC_OVERFLOW", "[ARITHMETIC_OVERFLOW] overflow. Use 'try_add'."), "sqlstate": "22003"}
        ovf_wrong_state = {**ovf, "sqlstate": "22012"}
        ovf_no_state = error("ARITHMETIC_OVERFLOW", "[ARITHMETIC_OVERFLOW] overflow. Use 'try_add'.")
        ovf_div_msg = {**error("ARITHMETIC_OVERFLOW", "[ARITHMETIC_OVERFLOW] overflow. Use 'try_divide'."), "sqlstate": "22003"}
        wrong_err = {**error("DIVIDE_BY_ZERO", "[DIVIDE_BY_ZERO] div0."), "sqlstate": "22012"}
        spark_12 = {
            "result": {"schema": [["((id + 9223372036854775807) + -1)", "bigint", False]], "rows": [[9223372036854775807]]},
            "ordered": True,
        }
        spark_14 = {
            "result": {"schema": [["((9223372036854775807 + id) + CAST(-1 AS BIGINT))", "bigint", False]], "rows": [[9223372036854775807]]},
            "ordered": True,
        }
        spark_wrong_val = {**spark_12, "result": {**spark_12["result"], "rows": [[17]]}}
        spark_empty = {**spark_12, "result": {**spark_12["result"], "rows": []}}
        spark_wrong_schema = {**spark_12, "result": {**spark_12["result"], "schema": [["x", "bigint", True]]}}
        self.assertEqual(diff["classify"]("c_cr2_p4_12", ovf, spark_12, spark_12), ("D10", "D10-ansi-overflow-reassoc"))
        self.assertEqual(diff["classify"]("c_cr2_p4_14", ovf, spark_14, spark_14), ("D10", "D10-ansi-overflow-reassoc"))
        self.assertEqual(diff["classify"]("c_cr2_p4_12", ovf_wrong_state, spark_12, spark_12), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_cr2_p4_12", ovf_no_state, spark_12, spark_12), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_cr2_p4_12", ovf_div_msg, spark_12, spark_12), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_cr2_p4_12", wrong_err, spark_12, spark_12), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_cr2_p4_12", ovf, spark_12, spark_wrong_val), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_cr2_p4_12", ovf, spark_12, spark_empty), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_cr2_p4_12", ovf, spark_12, spark_wrong_schema), ("mismatch", None))
        # Non-whitelisted case must still fail as C-regression
        self.assertEqual(diff["classify"]("c_cr2_p4_99", ovf, spark_12, spark_12), ("C-regression", None))
        # If Spark ever fixes ReorderAssociativeOperator, D10 becomes equivalent-error
        self.assertEqual(diff["classify"]("c_cr2_p4_12", ovf, ovf, ovf), ("equivalent-error", None))
        # If Goose ever returns Spark's value, D10 becomes equal (stale ledger, not mismatch)
        self.assertEqual(diff["classify"]("c_cr2_p4_12", spark_12, spark_12, spark_12), ("equal", None))

        idem_err = error("_LEGACY_ERROR_TEMP_2172", "Once strategy's idempotence is broken for batch Infer window group limit")
        ok_row = rows(1)
        ansi_wit = {**ok_row, "ansi": True}
        self.assertEqual(diff["classify"]("c_cr5_placement_445", ok_row, idem_err, idem_err), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_cr5_placement_445", ok_row, idem_err, idem_err, witness=ansi_wit), ("B-verified", None))

        div_err = error("DIVIDE_BY_ZERO", "div0")
        mech = {"mechanism": "between-with-hoist", "provenance": "no-ansi.jsonl", "expected": ok_row}
        self.assertEqual(diff["classify"]("c_demo", ok_row, div_err, div_err, mechanism=mech), ("B-mechanism", None))
        self.assertEqual(diff["classify"]("c_demo", rows(2), div_err, div_err, mechanism=mech), ("mismatch", None))
        # eager-scalar-subquery permits ONLY the exact SubqueryExec awaitResult INTERNAL wrapper,
        # and rejects other RUNTIME_ERRORS (e.g. CAST_INVALID_INPUT, ARITHMETIC_OVERFLOW).
        subq_err = error("INTERNAL", "Exception thrown in awaitResult: ")
        subq_mech = {"mechanism": "eager-scalar-subquery", "provenance": "no-ansi.jsonl", "expected": ok_row}
        self.assertEqual(diff["classify"]("c_subq", ok_row, subq_err, subq_err, mechanism=subq_mech), ("B-mechanism", None))
        self.assertEqual(diff["classify"]("c_subq", rows(2), subq_err, subq_err, mechanism=subq_mech), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_subq", ok_row, subq_err, subq_err, mechanism=mech), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_subq", ok_row, error("INTERNAL", "other"), error("INTERNAL", "other"), mechanism=subq_mech), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_subq", ok_row, error("INTERNAL", "Exception thrown in awaitResult: unrelated timeout"), error("INTERNAL", "Exception thrown in awaitResult: unrelated timeout"), mechanism=subq_mech), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_subq", ok_row, error("INTERNAL", "prefix Exception thrown in awaitResult: "), error("INTERNAL", "prefix Exception thrown in awaitResult: "), mechanism=subq_mech), ("mismatch", None))
        cast_err = error("CAST_INVALID_INPUT", "bad cast")
        ovf_err = error("ARITHMETIC_OVERFLOW", "overflow")
        self.assertEqual(diff["classify"]("c_subq", ok_row, cast_err, cast_err, mechanism=subq_mech), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_subq", ok_row, ovf_err, ovf_err, mechanism=subq_mech), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_subq", ok_row, subq_err, cast_err, mechanism=subq_mech), ("mismatch", None))
        self.assertEqual(diff["classify"]("c_subq", ok_row, subq_err, ovf_err, mechanism=subq_mech), ("mismatch", None))
        # Stale witness / stale mechanism fails closed if Goose regresses to Spark's error
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "stale ansi-witness"):
                diff["compare"]({"c_demo": div_err}, {"c_demo": div_err}, {"c_demo": div_err}, {}, witnesses={"c_demo": ansi_wit})
            with self.assertRaisesRegex(ValueError, "stale b-mechanism"):
                diff["compare"]({"c_demo": div_err}, {"c_demo": div_err}, {"c_demo": div_err}, {}, mechanisms={"c_demo": mech})

    def test_unordered_grouped_opt_in_and_self_check(self):
        one = diff["read"](Path(__file__).with_name("snapshots") / "local1.jsonl")
        four = diff["read"](Path(__file__).with_name("snapshots") / "local4.jsonl")
        names = ("c_r3_group", "c_r3_groupmod", "c_r2_identity", "c_pd_join_using")
        one, four = ({k: ref[k] for k in names} for ref in (one, four))
        # Verify runner metadata (`cases.UNORDERED`) matches checked-in snapshots.
        import cases as diff_cases
        for name in names:
            self.assertEqual(name not in diff_cases.UNORDERED, one[name]["ordered"])
            self.assertEqual(name not in diff_cases.UNORDERED, four[name]["ordered"])
        with redirect_stdout(io.StringIO()):
            diff["compare"](one, one, four, {})
            diff["compare"](four, one, four, {})
        for name in names:
            self.assertEqual(diff["classify"](name, one[name], one[name], four[name]), ("equal", None))
            self.assertEqual(diff["classify"](name, four[name], one[name], four[name]), ("equal", None))
        # Permuted FULL OUTER JOIN rows for c_r2_identity classify as equal.
        perm = dict(one["c_r2_identity"])
        perm["result"] = [
            {**one["c_r2_identity"]["result"][0], "rows": list(reversed(one["c_r2_identity"]["result"][0]["rows"]))},
            *one["c_r2_identity"]["result"][1:],
        ]
        self.assertEqual(diff["classify"]("c_r2_identity", perm, one["c_r2_identity"], four["c_r2_identity"]), ("equal", None))
        # Opt-in unordered grouped comparison still checks duplicates, schema, and signed zero.
        a = {"result": {"schema": [["k", "double", True]], "rows": [[-0.0], [1.0], [1.0]]}, "ordered": True}
        b = {"result": {"schema": [["k", "double", True]], "rows": [[1.0], [-0.0], [1.0]]}, "ordered": True}
        self.assertEqual(diff["classify"]("c_r3_group", a, b, b), ("equal", None))
        self.assertEqual(diff["classify"]("c_other_ordered", a, b, b), ("mismatch", None))
        for bad in (
            {"result": {"schema": [["k", "double", True]], "rows": [[0.0], [1.0], [1.0]]}, "ordered": True},
            {"result": {"schema": [["k", "double", True]], "rows": [[-0.0], [1.0]]}, "ordered": True},
            {"result": {"schema": [["x", "double", True]], "rows": [[-0.0], [1.0], [1.0]]}, "ordered": True},
        ):
            self.assertEqual(diff["classify"]("c_r3_group", bad, b, b), ("mismatch", None))


if __name__ == "__main__":
    unittest.main()
