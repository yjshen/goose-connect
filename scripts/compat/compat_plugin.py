"""Runtime glue for the upstream Spark 4.3.0 test fixtures."""
import doctest
import os
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest
from pyspark.sql.udf import UserDefinedFunction as ClassicUDF

REMOTE = os.environ["COMPAT_REMOTE"]
STREAMING = {
    "test_stream_reader_name_persists_through_query", "test_observe_str",
    "DataFrame.writeStream", "DataFrame.withWatermark", "DataFrame.observe",
    "SparkSession.readStream", "SparkSession.streams",
}
# See the _test() functions in the Connect wrappers.
CLASSIC_DOCS = {"SparkSession", "SparkSession.Builder.master", "DataFrame.rdd", "DataFrame.toJSON"}
SEPARATE = {
    "test_error_stack_trace": "requires restarting the server with a 128-byte gRPC metadata limit",
    "test_start_seeds_static_conf_on_the_server": "expects a launcher-specific warehouse on the target",
    "test_release_sessions": "counts active RPCs through the local JVM execution manager",
    "test_create_global_temp_view": "checks a Connect global view in the classic catalog",
    "test_garbage_collection_checkpoint": "reads the local JVM's checkpoint cache",
    "test_garbage_collection_derived_checkpoint": "reads the local JVM's derived checkpoint cache",
}


@pytest.hookimpl(tryfirst=True)
def pytest_xdist_make_scheduler(config, log):
    from xdist.scheduler import LoadFileScheduling

    class Once(LoadFileScheduling):
        def remove_node(self, node):
            # Thread timeouts kill the worker. xdist 3.9 requeues the crashed
            # item with its unfinished file; report it once and resume after it.
            for group in self.assigned_work[node].values():
                for nodeid, done in group.items():
                    if not done:
                        group[nodeid] = True
                        super().remove_node(node)
                        return nodeid
            return super().remove_node(node)

    return Once(config, log)


def pytest_configure(config):
    from pyspark.testing.objects import ExamplePointUDT

    ExamplePointUDT.module = classmethod(lambda cls: cls.__module__)
    if os.environ.get("COMPAT_UNORDERED") == "1":
        unordered()
    if REMOTE != "local":
        redirect()
        mirror_tables()


def redirect():
    # Keep local[4] for ReusedMixedTestCase's classic JVM. Redirect the
    # resolved endpoint, including explicit localhost ports and bad tokens.
    from pyspark.sql.connect.client import DefaultChannelBuilder

    connect = DefaultChannelBuilder.toChannel

    def channel(builder):
        if builder.host == "localhost":
            builder._port = urlsplit(REMOTE).port
        return connect(builder)

    DefaultChannelBuilder.toChannel = channel


def sort_tables(text):
    # Sort only body lines between Spark show() borders. Preserve the column
    # names, delimiters, multiplicities, truncation notices and surrounding text.
    return re.sub(r"(?m)(^\+(?:-+\+)+\n^\|.*\|\n^\+(?:-+\+)+\n)((?:^\|.*\|\n)+)(?=^\+(?:-+\+)+$)",
                  lambda m: m[1] + "".join(sorted(m[2].splitlines(True))), text)


def unordered():
    from pyspark.sql import Row

    lists = unittest.TestCase.assertListEqual
    strings = unittest.TestCase.assertMultiLineEqual
    check = doctest.OutputChecker.check_output

    # assertEqual dispatches to these methods for lists and strings. Upstream
    # tests also call assertListEqual directly.
    def assert_lists(self, first, second, msg=None):
        if (isinstance(first, list) and isinstance(second, list)
                and all(isinstance(x, Row) for x in first + second)):
            return self.assertCountEqual(first, second, msg)
        return lists(self, first, second, msg)

    def assert_strings(self, first, second, msg=None):
        return strings(self, sort_tables(first), sort_tables(second), msg)

    def check_output(self, want, got, optionflags):
        return check(self, want, got, optionflags) or check(
            self, sort_tables(want), sort_tables(got), optionflags)

    unittest.TestCase.assertListEqual = assert_lists
    unittest.TestCase.assertMultiLineEqual = assert_strings
    doctest.OutputChecker.check_output = check_output


def mirror_tables():
    from pyspark.sql.tests.connect.test_connect_basic import SparkConnectSQLTestCase as base

    load = base.spark_connect_load_test_data.__func__
    clean = base.spark_connect_clean_up_test_data.__func__

    def seed(cls):
        load(cls)
        # Replay upstream rows and schema. Connect accepts [] instead of an empty RDD.
        remote = SimpleNamespace(sparkContext=SimpleNamespace(emptyRDD=list),
                                 createDataFrame=cls.connect.createDataFrame)
        with patch.object(cls, "spark", remote):
            load(cls)

    def drop(cls):
        clean(cls)
        with patch.object(cls, "spark", cls.connect):
            clean(cls)

    base.spark_connect_load_test_data = classmethod(seed)
    base.spark_connect_clean_up_test_data = classmethod(drop)


def pytest_collection_modifyitems(config, items):
    excluded = []
    keep = []
    for item in items:
        if hasattr(item, "dtest"):
            name = item.name.removeprefix(item.parent.obj.__name__ + ".")
            omit = name in CLASSIC_DOCS or name in STREAMING
        else:
            omit = item.name in STREAMING or (item.cls and item.cls.__module__ != item.module.__name__)
            if REMOTE != "local" and item.name in SEPARATE:
                item.add_marker(pytest.mark.skip(reason=SEPARATE[item.name]))
            if (REMOTE != "local" and item.cls and item.cls.__name__ == "ArtifactTests"
                    and item.name in {"test_add_archive", "test_add_file"}):
                item.add_marker(pytest.mark.skip(reason="looks up the remote artifact UUID in the local JVM"))
        (excluded if omit else keep).append(item)
    config.hook.pytest_deselected(items=excluded)
    items[:] = keep


@pytest.fixture(scope="session", autouse=True)
def workdir(tmp_path_factory):
    work = tmp_path_factory.mktemp("classic")
    for name in ("python", "data"):
        (work / name).symlink_to(Path(os.environ["SPARK_HOME"]) / name)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(work)
        yield


@pytest.fixture(scope="module", autouse=True)
def examples(request, doctest_namespace, workdir):
    from pyspark.sql.connect.session import SparkSession as ConnectSession

    # Spark runs each module in a new interpreter. Launcher and client tests
    # can leave closed clients in both slots, blocking the next active session.
    ConnectSession._default_session = None
    ConnectSession._active_session.session = None
    if request.node.__class__.__name__ != "DoctestModule":
        yield
        return
    from pyspark.sql import SparkSession

    master = "local[4]" if REMOTE == "local" else REMOTE
    spark = SparkSession.builder.remote(master).getOrCreate()
    doctest_namespace.update(spark=spark, SparkSession=SparkSession)
    try:
        yield
    finally:
        spark.stop()


@pytest.fixture(autouse=True)
def isolate(request):
    item = request.node
    with pytest.MonkeyPatch.context() as env:
        if item.path.name == "test_connect_dataframe_property.py":
            # test_parity_udf replaces this symbol at import time. The mixed
            # tests need the original factory for their classic map operations.
            env.setattr("pyspark.sql.udf.UserDefinedFunction", ClassicUDF)
        if item.name in {"test_sensible_defaults", "test_properties"}:
            # These parser-only tests check the defaults for fictitious hosts.
            env.delenv("SPARK_CONNECT_AUTHENTICATE_TOKEN", raising=False)
        if REMOTE == "local" and item.name == "test_timeout_util_with_udf":
            # Spark's one-second alarm can interrupt local's one-second
            # stream reattach, leaving the next setUp blocked on the channel.
            client = item.instance.spark.client
            client.disable_reattachable_execute()
            request.addfinalizer(client.enable_reattachable_execute)
        if item.name == "test_arrow_batch_result_chunking":
            # Its split_into_batches loop advances by this field. A zero
            # would append empty lists until OOM instead of failing the test.
            from pyspark.sql.connect.proto import ExecutePlanResponse

            client = item.instance.connect.client
            verify = client._verify_response_integrity

            def check_chunk(response):
                verify(response)
                if isinstance(response, ExecutePlanResponse) and response.HasField("arrow_batch"):
                    assert response.arrow_batch.num_chunks_in_batch > 0, "nonpositive num_chunks_in_batch"

            env.setattr(client, "_verify_response_integrity", check_chunk)
        if REMOTE != "local" and item.name == "test_concurrent_startup_reuses_one_server":
            # The launcher test runs its clients in three fresh Python processes.
            child = Path.cwd() / "clients"
            child.mkdir()
            (child / "sitecustomize.py").write_text("from compat_plugin import redirect\nredirect()\n")
            env.setenv("PYTHONPATH", str(child), prepend=os.pathsep)
        if REMOTE != "local" and item.name.endswith(("_with_logging", "_with_pyspark_logger")):
            # ReusedConnectTestCase.tearDown only clears logs in its own JVM.
            # Start a clean session with the class's original SQL configuration.
            request.cls.tearDownClass()
            request.cls.setUpClass()
        yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    # Both examples leave permanent catalog objects. Clean up only after
    # success, so a server that cannot create them keeps its original failure.
    if item.name == "pyspark.sql.connect.catalog.Catalog.getFunction":
        spark = item.dtest.globs["spark"]
        cleanup = "DROP FUNCTION IF EXISTS default.my_func1"
    elif item.name == "test_write_operations" and item.path.name == "test_connect_readwriter.py":
        spark = item.instance.connect
        cleanup = "DROP TABLE IF EXISTS parquet_test"
    else:
        return (yield)
    result = yield
    item.addfinalizer(lambda: spark.sql(cleanup))
    return result


def pytest_runtest_logreport(report):
    if report.failed and report.when in ("setup", "teardown"):
        global harness_error
        harness_error = True


def pytest_collectreport(report):
    if report.failed:
        global harness_error
        harness_error = True


harness_error = False


def pytest_sessionfinish(session):
    if harness_error and session.exitstatus == pytest.ExitCode.TESTS_FAILED:
        session.exitstatus = pytest.ExitCode.INTERNAL_ERROR
