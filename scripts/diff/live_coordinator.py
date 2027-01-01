"""Opt-in stock Coordinator acceptance. See scripts/diff/README.md for invocation."""

from contextlib import ExitStack, closing, contextmanager
from http.client import HTTPConnection, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import sys
from subprocess import Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
import uuid

import grpc
import pyarrow as pa
import pyspark
from pyspark.errors import AnalysisException
from pyspark.errors.exceptions.connect import SparkConnectGrpcException
from pyspark.sql.connect import functions as F
from pyspark.sql.connect import proto as pb
from pyspark.sql.connect.session import SparkSession

import cases
import runner

GOOSE = os.getenv("GOOSE_TEST_BIN")
CONNECT = Path(os.getenv("GOOSE_CONNECT_BIN", "target/debug/goose-connect")).resolve()
TOKEN = secrets.token_hex(24)
ARROW = "application/vnd.apache.arrow.stream"
HOST = "127.0.0.1"
JOBS = "/api/v1/jobs"
PLAN = "/api/v1/plan"
DESCRIBE = "/api/v1/catalog/describe"
OWNER = "X-Goose-Coordinator-Id"


def setUpModule():
    if GOOSE:
        try:
            with socket.socket() as sock:
                sock.bind((HOST, 0))
        except OSError as error:
            raise RuntimeError(f"loopback bind denied on {HOST}: {error}") from error


def listening_port(proc, log):
    # Each service binds port zero itself, so no other process can take its port.
    deadline = time.monotonic() + 20
    while proc.poll() is None and time.monotonic() < deadline:
        for line in log.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue  # Retry partial writes on the next poll.
            if line.startswith(b"goose-connect listening on "):
                address = line.decode().split()[-1]
            elif line.lstrip().startswith(b"{") and (event := json.loads(line)).get("event") == "startup":
                address = event["listen_addr"]
            else:
                continue
            host, port = address.rsplit(":", 1)
            if host != HOST or not 0 < int(port) <= 65535:
                raise RuntimeError(f"unexpected listen address {address}")
            return int(port)
        time.sleep(0.05)
    raise RuntimeError(f"{Path(proc.args[0]).name} did not start (exit status {proc.poll()})")


@contextmanager
def process(argv, cwd, *, log=None, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GOOSE_")}
    with Popen(argv, cwd=cwd, env={**env, "TZ": "UTC", **settings}, start_new_session=True,
               stdout=log, stderr=log) as proc:
        try:
            yield proc
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except TimeoutExpired:
                    # Force the entire process group down below.
                    pass
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                # The group has already exited.
                pass
            proc.wait(timeout=5)


@contextmanager
def service(argv, cwd, **settings):
    log = cwd / f"{Path(argv[0]).name}-{uuid.uuid4().hex}.log"
    with log.open("wb") as output, process(argv, cwd, log=output, **settings) as proc:
        try:
            yield listening_port(proc, log)
        except BaseException:
            print(log.read_text(errors="replace").replace(TOKEN, "[redacted]"), file=sys.stderr)
            raise


def coordinator(root, read_only=False, catalog=None):
    scratch = root / uuid.uuid4().hex
    scratch.mkdir()
    args = [Path(GOOSE).resolve(), "serve", "--no-config", "--http", f"{HOST}:0",
            "--log-format", "json", "--log-level", "info",
            "--token", TOKEN, "--threads", "1", "--scratch-dir", scratch,
            "--result-cache-bytes", "0"]
    if read_only:
        args.append("--read-only")
    if catalog:
        # A writable warehouse mounted as "main". Stock denies it inside the scratch dir.
        args += ["--catalog", catalog]
    return service(args, root)


def gateway(root, upstream=None, token=TOKEN):
    settings = {"GOOSE_CONNECT_ADDR": f"{HOST}:0"}
    if upstream:
        settings.update(GOOSE_CONNECT_COORDINATOR_URL=f"http://{HOST}:{upstream}",
                        GOOSE_CONNECT_TOKEN=token, GOOSE_CONNECT_TIMEOUT_MS="30000",
                        GOOSE_CONNECT_CATALOG_MAP="main=main")
    return service([CONNECT], root, **settings)


@contextmanager
def spark(listen):
    session = SparkSession.builder.remote(f"sc://localhost:{listen}").create()
    session.client._stub.ExecutePlan = runner.checked(session.client._stub.ExecutePlan)
    try:
        yield session
    finally:
        session.stop()


@contextmanager
def execute(listen, sql):
    with grpc.insecure_channel(f"{HOST}:{listen}") as channel:
        req = pb.ExecutePlanRequest(session_id=str(uuid.uuid4()),
                                    plan=pb.Plan(root=pb.Relation(sql=pb.SQL(query=sql))))
        yield pb.SparkConnectServiceStub(channel).ExecutePlan(req, timeout=35)


@contextmanager
def request(upstream, path, *, job=None, payload=None, token=TOKEN):
    headers = {"Authorization": "Bearer " + token, "Accept": ARROW}
    if job:
        headers[OWNER] = job["coordinator_id"]
    body = None
    if payload:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    with closing(HTTPConnection(HOST, upstream, timeout=15)) as conn:
        conn.request("POST" if body else "GET", path, body, headers)
        with conn.getresponse() as reply:
            yield reply


def jobs(upstream):
    with request(upstream, JOBS) as reply:
        if reply.status != 200:
            raise RuntimeError(f"job listing failed with HTTP {reply.status}")
        return json.load(reply)["jobs"]


@contextmanager
def attach(upstream, job):
    path = f"{JOBS}/{job['job_id']}/results?wait_ms=1000"
    for _ in range(15):
        with request(upstream, path, job=job) as reply:
            if reply.status == 202:
                continue
            yield reply
            return
    raise TimeoutError("no result stream")


def terminal(upstream, job):
    for _ in range(10):
        with request(upstream, f"{JOBS}/{job['job_id']}?wait_ms=1000", job=job) as reply:
            record = json.load(reply)
            if record["state"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
                return record
    raise TimeoutError("job did not finish")


def write(upstream, sql):
    payload = dict(sql=sql, read_only=False, wait_ms=5000, limits={"timeout_ms": 30000})
    with request(upstream, JOBS, payload=payload) as reply:
        if reply.status not in (200, 202):
            raise RuntimeError(f"write failed with HTTP {reply.status}")
        record = json.load(reply)
    if record["state"] not in ("SUCCEEDED", "FAILED", "CANCELLED"):
        record = terminal(upstream, record)
    if record["state"] != "SUCCEEDED":
        raise RuntimeError(f"write {sql!r} ended {record['state']}")


def missing_table_envelope(events):
    """Stock's structured table_not_found, from a sync error, /results error or job record."""
    for _, _, _, data in reversed(events):
        try:
            record = json.loads(data)
        except ValueError:
            continue  # Arrow payloads are not control records.
        for envelope in (record.get("error"), record.get("error_envelope")):
            if isinstance(envelope, dict) and envelope.get("code") == "table_not_found":
                return envelope
    raise AssertionError("no structured table_not_found from stock")


@unittest.skipUnless(GOOSE, "set GOOSE_TEST_BIN to a stock goose executable")
class Coordinator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(TemporaryDirectory(prefix="gc-live-")))
        cls.stock = stack.enter_context(coordinator(cls.root))
        cls.embedded = stack.enter_context(gateway(cls.root))
        cls.remote = stack.enter_context(gateway(cls.root, cls.stock))

    def test_pyspark_parity(self):
        # Use the repository's exact Spark reference and stream-completion checks.
        names = ("c_local_relation_schema", "c_np_local_order", "c_r2_rfilter", "c_pd_empty", "c_div_zero")
        for master in ("local1", "local4"):
            snapshot = Path(__file__).with_name("snapshots") / f"{master}.jsonl"
            with snapshot.open() as f:
                reference = {r["case"]: r for r in map(json.loads, f) if r["case"] in names}
            for name in names:
                case = cases.SQL[name] if name in cases.SQL else getattr(cases, name)
                for backend in (self.embedded, self.remote):
                    actual = runner.run(f"sc://localhost:{backend}", name, case)
                    expected = reference[name]
                    if "error" in expected:
                        self.assertEqual(actual.get("error"), expected["error"])
                    else:
                        self.assertEqual(actual["result"], expected["result"])
        queries = (
            "SELECT id, id+2 AS n FROM range(100000) ORDER BY id DESC LIMIT 12",
            "SELECT id FROM range(0)",
            "SELECT 1.25 AS d, TIMESTAMP '2020-01-01 12:00:00' AS t",
            "SELECT SUM(DISTINCT x), AVG(DISTINCT x), TRY_SUM(DISTINCT x), TRY_AVG(DISTINCT x) "
            "FROM VALUES (1L), (1L), (3L), (NULL) t(x)",
            "SELECT SUM(DISTINCT d), AVG(DISTINCT d), TRY_SUM(DISTINCT d), TRY_AVG(DISTINCT d) "
            "FROM VALUES (CAST(1.50 AS DECIMAL(10, 2))), (CAST(1.50 AS DECIMAL(10, 2))), "
            "(CAST(2.50 AS DECIMAL(10, 2))) t(d)",
            "SELECT TRY_SUM(DISTINCT x), TRY_AVG(DISTINCT x) "
            "FROM VALUES (9223372036854775807L), (9223372036854775807L), (1L) t(x)",
            "SELECT SUM(DISTINCT x) FILTER (WHERE p), AVG(DISTINCT x) FILTER (WHERE p) "
            "FROM VALUES (true, 10L), (true, 10L), (true, 20L), (false, 9223372036854775807L) t(p, x)",
        )
        with spark(self.embedded) as embedded, spark(self.remote) as remote:
            for query in queries:
                left, right = embedded.sql(query), remote.sql(query)
                self.assertEqual(left.schema, right.schema)
                self.assertEqual(left.collect(), right.collect())
        self.assertTrue(any(j["routing_mode"] == "LocalScaleUp" for j in jobs(self.stock)))

    def test_real_pre_and_post_batch_errors(self):
        for sql, late in [("SELECT 1/id FROM range(1)", False),
                          ("SELECT 10 DIV (id-999999) FROM range(1000000)", True)]:
            for backend in (self.embedded, self.remote):
                with execute(backend, sql) as call:
                    rows = 0
                    with self.assertRaises(grpc.RpcError) as error:
                        for item in call:
                            self.assertTrue(item.HasField("arrow_batch"))
                            rows += item.arrow_batch.row_count
                    self.assertIn("[DIVIDE_BY_ZERO]", error.exception.details())
                    if backend == self.remote:
                        self.assertEqual(rows > 0, late)

    def test_disconnect_cancels_live_job(self):
        previous = {j["job_id"] for j in jobs(self.stock)}
        with execute(self.remote, "SELECT id FROM range(100000000)") as call:
            self.assertGreater(next(call).arrow_batch.row_count, 0)
            self.assertTrue(call.cancel())
        new = [j for j in jobs(self.stock) if j["job_id"] not in previous]
        self.assertEqual(len(new), 1)
        self.assertEqual(terminal(self.stock, new[0])["state"], "CANCELLED")

    def test_single_consumer_and_consumed_stream(self):
        for rows, expected in [(100000000, 409), (1, 410)]:
            payload = dict(sql=f"SELECT * FROM range({rows})", read_only=True,
                           result_mode="stream_arrow", wait_ms=0, limits={"timeout_ms": 30000})
            with request(self.stock, JOBS, payload=payload) as reply:
                self.assertIn(reply.status, (200, 202))
                job = json.load(reply)
            with attach(self.stock, job) as first:
                self.assertEqual(first.status, 200)
                if expected == 410:
                    self.assertEqual(pa.ipc.open_stream(first.read()).read_all().num_rows, 1)
                    self.assertEqual(terminal(self.stock, job)["state"], "SUCCEEDED")
                with attach(self.stock, job) as second:
                    self.assertEqual(second.status, expected)
            if expected == 409:
                self.assertEqual(terminal(self.stock, job)["state"], "CANCELLED")

    def test_read_only_and_authentication(self):
        with coordinator(self.root, read_only=True) as node, gateway(self.root, node) as listen:
            with spark(listen) as s:
                for rows in [[], [(1,), (None,), (3,)]]:
                    self.assertEqual(s.createDataFrame(rows, "v BIGINT").collect(), rows)
                before = len(jobs(node))
                # Inspect the gateway's first response without retrying UNAVAILABLE.
                s.client.set_retry_policies([])
                auth_error = "Coordinator authentication or gateway access failure"
                with self.assertRaisesRegex(SparkConnectGrpcException, auth_error) as denied:
                    s.createDataFrame([(n,) for n in range(33)], "v BIGINT").collect()
                self.assertEqual(denied.exception.getGrpcStatusCode(), grpc.StatusCode.UNAVAILABLE)
                self.assertEqual(len(jobs(node)), before)
        with gateway(self.root, self.stock, "invalid") as listen, execute(listen, "SELECT 1") as call:
            with self.assertRaises(grpc.RpcError) as error:
                list(call)
            self.assertEqual(error.exception.code(), grpc.StatusCode.UNAVAILABLE)
            self.assertEqual(error.exception.details(), "Coordinator authentication or gateway access failure")
            self.assertNotIn(TOKEN, error.exception.details())

    def test_refusals_do_not_submit(self):
        with spark(self.remote) as s:
            before = len(jobs(self.stock))
            with self.assertRaisesRegex(SparkConnectGrpcException, "U-local"):
                s.createDataFrame([([1, 2],)], "v ARRAY<BIGINT>").collect()
            for path in [str(self.root), self.root.as_uri()]:
                with self.assertRaisesRegex(SparkConnectGrpcException, "U-source"):
                    s.read.schema("x INT").parquet(path).collect()
            self.assertEqual(len(jobs(self.stock)), before)

    def test_execute_time_missing_table_is_attributed_by_table_name(self):
        # Drop one table after discovery and before Execute. Stock's structured
        # table_not_found message identifies the missing plan scan target.
        warehouse = self.root / f"warehouse-{uuid.uuid4().hex}"
        warehouse.mkdir()
        sql = "SELECT 'é€' AS s, x FROM main.t_left UNION ALL SELECT 'é€', x FROM main.t_right"
        with coordinator(self.root, catalog=warehouse) as node, relay(node) as proxy, \
                gateway(self.root, proxy.server_port) as listen, spark(listen) as s:
            for victim in ("t_left", "t_right"):
                with self.subTest(victim=victim):
                    for table in ("t_left", "t_right"):
                        write(node, f"DROP TABLE IF EXISTS {table} PURGE")
                        write(node, f"CREATE TABLE {table} AS SELECT CAST(1 AS BIGINT) AS x")
                    self.assertEqual(s.sql(sql).collect(), [("é€", 1), ("é€", 1)])
                    proxy.events.clear()
                    proxy.before_execute = lambda: write(node, f"DROP TABLE {victim} PURGE")
                    with self.assertRaises(AnalysisException) as missing:
                        s.sql(sql).collect()
                    self.assertIsNone(proxy.before_execute, "Execute was not intercepted")
                    self.assertEqual(missing.exception.getCondition(), "TABLE_OR_VIEW_NOT_FOUND")
                    self.assertEqual(missing.exception.getMessageParameters()["relationName"],
                                     f"`main`.`{victim}`")
                    scans = proxy.submitted["plan"]["scans"]
                    self.assertEqual([scan["name"] for scan in scans], ["main.t_left", "main.t_right"])
                    envelope = missing_table_envelope(proxy.events)
                    self.assertEqual(envelope["message"], f"Table 'main.{victim}' not found")

    def test_upload_and_cleanup(self):
        rows = [(i, f"value-{i}") for i in range(500, 0, -1)]
        with relay(self.stock) as proxy, gateway(self.root, proxy.server_port) as listen:
            with spark(self.embedded) as embedded, spark(listen) as remote:
                left = embedded.createDataFrame(rows, "i BIGINT, s STRING")
                right = remote.createDataFrame(rows, "i BIGINT, s STRING")
                self.assertEqual(left.schema, right.schema)
                self.assertFalse(proxy.events, "schema analysis must not stage inputs")
                self.assertEqual(right.collect(), left.collect())
            events = proxy.events
            self.assertEqual(events[0][:3], ("POST", "/api/v1/uploads?format=arrow", 201))
            receipt = json.loads(events[0][3])
            self.assertEqual(events[1][:2], ("POST", PLAN))
            job = json.loads(events[1][3])
            self.assertEqual(receipt["coordinator_id"], job["coordinator_id"])
            scans = proxy.submitted["plan"]["scans"]
            self.assertEqual(scans, [dict(kind="upload_ref", upload_id=receipt["upload_id"])])
            self.assertEqual(proxy.submitted, dict(plan=proxy.submitted["plan"],
                             result_mode="stream_arrow", wait_ms=0, limits={"timeout_ms": 30000}))
            self.assertEqual(events[-2][:3], ("GET", f"{JOBS}/{job['job_id']}?wait_ms=1000", 200))
            final = json.loads(events[-2][3])
            self.assertEqual(final["state"], "SUCCEEDED")
            self.assertEqual(final["total_rows"], len(rows))
            self.assertEqual(events[-1][:3], ("DELETE", "/api/v1/uploads/" + receipt["upload_id"], 204))
            self.assertFalse(list(self.root.rglob(receipt["upload_id"] + ".parquet")))

    def test_rebatch_and_pending_attach(self):
        # A single 10 MiB PySpark batch needs multiple batches on the wire once
        # the Coordinator's decoded vector charge is included. Project small output.
        rows = [(i, "a" * (1 << 20)) for i in range(10)]
        with relay(self.stock) as proxy, gateway(self.root, proxy.server_port) as listen:
            proxy.fault = "pending"
            with spark(listen) as remote, spark(self.embedded) as embedded:
                def collect(s):
                    return s.createDataFrame(rows, "i BIGINT, s STRING").select("i").collect()
                self.assertEqual(collect(remote), collect(embedded))
            self.assertEqual(proxy.upload_batches, [5, 5])
            results = [code for _, path, code, _ in proxy.events if "/results?" in path]
            self.assertGreaterEqual(len(results), 2)
            self.assertTrue(all(code == 202 for code in results[:-1]))
            self.assertEqual(results[-1], 200)
            self.assertEqual(proxy.events[-1][::2], ("DELETE", 204))

    def test_delivery_faults_on_stock_results(self):
        # Corrupt just the response, leaving the stock job and terminal status intact.
        with relay(self.stock) as proxy, gateway(self.root, proxy.server_port) as listen:
            for fault, sql in [
                ("no_eos", "SELECT id FROM range(3)"),
                ("empty_schema", "SELECT id FROM range(0)"),
                ("unit", "SELECT TIMESTAMP '2020-01-01 00:00:00' AS t"),
                ("zone", "SELECT TIMESTAMP '2020-01-01 00:00:00' AS t"),
                ("category", "SELECT 1/id FROM range(1)"),
                ("truncated", "SELECT 1/id FROM range(1)"),
                ("cause", "SELECT 1/id FROM range(1)"),
            ]:
                with self.subTest(fault=fault), execute_fault(proxy, fault, listen, sql) as call:
                    rows = 0
                    with self.assertRaises(grpc.RpcError) as error:
                        for item in call:
                            self.assertTrue(item.HasField("arrow_batch"))
                            rows += item.arrow_batch.row_count
                    self.assertTrue(proxy.changed, "fault injection was not exercised")
                    if fault == "truncated":
                        # Truncation only trims the message text; intact structured user_error must still decode.
                        self.assertIn("DIVIDE_BY_ZERO", error.exception.details())
                    else:
                        self.assertNotIn("DIVIDE_BY_ZERO", error.exception.details())
                        if fault in ("no_eos", "empty_schema", "unit", "zone"):
                            self.assertEqual(error.exception.code(), grpc.StatusCode.DATA_LOSS)
                            self.assertEqual(rows, 3 if fault == "no_eos" else 0)
                        else:
                            self.assertIn("INTERNAL_ERROR", error.exception.details())


@contextmanager
def execute_fault(proxy, fault, listen, sql):
    proxy.fault, proxy.changed = fault, False
    with execute(listen, sql) as call:
        yield call


class Relay(BaseHTTPRequestHandler):
    """Only small fault/receipt fixtures use this relay. Live streaming tests go direct."""

    def forward(self):
        if self.headers.get("Authorization") != "Bearer " + TOKEN:
            return self.send_error(401)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection")}
        request_body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.command == "POST" and self.path == PLAN:
            self.server.submitted = json.loads(request_body)
            hook = self.server.before_execute
            if hook and not self.server.submitted.get("ephemeral", False):
                self.server.before_execute = None
                hook()
        elif self.command == "POST" and self.path == JOBS:
            self.server.submitted = json.loads(request_body)
        elif self.command == "POST" and self.path.startswith("/api/v1/uploads"):
            import hashlib
            if self.headers["X-Content-SHA256"] != hashlib.sha256(request_body).hexdigest():
                return self.send_error(422)
            self.server.upload_batches = [b.num_rows for b in pa.ipc.open_stream(request_body)]
        has_upload_ref = (
            self.path == PLAN
            and any(s.get("kind") == "upload_ref" for s in self.server.submitted.get("plan", {}).get("scans", []))
        )
        needs_owner = self.command != "POST" or has_upload_ref
        if needs_owner and (not self.server.owner or self.headers.get(OWNER) != self.server.owner):
            return self.send_error(409)

        if self.server.fault == "pending" and "/results?" in self.path:
            # Repeat the stock submission record before allowing the single live attachment.
            self.server.fault = None
            code, mime, data = 202, "application/json", self.server.events[-1][3]
        else:
            with closing(HTTPConnection(HOST, self.server.stock, timeout=15)) as conn:
                conn.request(self.command, self.path, request_body or None, headers)
                with conn.getresponse() as upstream:
                    code, mime, data = upstream.status, upstream.getheader("Content-Type", ""), upstream.read()
                    upstream_owner = upstream.getheader(OWNER)
        if self.command == "POST" and code in (200, 201, 202):
            parsed = json.loads(data)
            owner = parsed.get("coordinator_id") or upstream_owner
            if owner:
                self.server.owner = owner
        self.server.events.append((self.command, self.path, code, data))
        data = self.mutate(mime, data)
        self.send_response(code)
        if mime:
            self.send_header("Content-Type", mime)
        if self.server.owner and self.path == DESCRIBE and code == 200:
            self.send_header(OWNER, self.server.owner)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET = do_DELETE = forward

    def mutate(self, mime, data):
        fault = self.server.fault
        if mime.startswith(ARROW) and fault:
            if self.headers.get("Accept") != ARROW:
                raise AssertionError("missing live result Accept header")
            self.server.changed = True
            if fault == "no_eos":
                if data[-8:] != b"\xff" * 4 + bytes(4):
                    raise AssertionError("missing stock EOS")
                return data[:-8]
            table = pa.ipc.open_stream(data).read_all()
            wrong = {"unit": pa.timestamp("ms", "UTC"), "zone": pa.timestamp("us", "America/New_York"),
                     "empty_schema": pa.int32()}[fault]
            table = table.cast(pa.schema([(table.column_names[0], wrong)]))
            output = pa.BufferOutputStream()
            with pa.ipc.new_stream(output, table.schema) as writer:
                writer.write_table(table)
            return output.getvalue().to_pybytes()
        if data and fault in ("category", "truncated", "cause"):
            record = json.loads(data)
            envelope = record.get("error_envelope") or record.get("error")
            if (isinstance(envelope, dict) and isinstance(envelope.get("detail"), dict)
                    and "user_error" in envelope["detail"]):
                if fault == "cause":
                    envelope["detail"]["causes"] = [dict(code=envelope["code"], message=envelope["message"])]
                    envelope["detail"].pop("user_error", None)
                    envelope["message"] = "redacted"
                else:
                    envelope["detail"][fault] = True if fault == "truncated" else "internal"
                self.server.changed = True
                return json.dumps(record).encode()
        return data


@contextmanager
def relay(stock):
    with ThreadingHTTPServer((HOST, 0), Relay) as server:
        server.stock, server.owner, server.events, server.fault = stock, None, [], None
        server.before_execute = None
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


# Stock c2f8d660: goose-sample/src/lib.rs plans a deterministic list of
# SampleMorsels. This source has no worker files, host page cache or memory
# table, so cluster/coordinator/work_lease.rs cannot create a dynamic lease.
# goose-exec/src/engine/pipeline/source.rs instead keeps index % width == shard.
# With 275 splits both workers have work. The four MAX inputs bring the estimate
# above 3 * the 256 MiB worker target in goose-control/src/pool.rs.
ORDERS = ("SELECT COUNT(*) AS n, MAX(o_orderkey) AS k, MAX(o_custkey) AS c, "
          "MAX(o_orderstatus) AS s, MAX(o_comment) AS cm FROM ")
EXPECTED = dict(n=18_000_000, k=71_999_976, c=1_799_999, s="P",
                cm="Updated inventories will arrive tomorrow.")
WORKERS = ("w1", "w2")


@contextmanager
def cluster(root):
    client_file, cluster_file = root / "client", root / "cluster"
    cluster_token = secrets.token_hex(24)
    for path, value in [(client_file, TOKEN), (cluster_file, cluster_token)]:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(value)
    logs = {name: root / f"{name}.log" for name in ("serve", *WORKERS)}
    command = [Path(GOOSE).resolve(), "--log-format", "json", "--log-level", "info"]
    common = ["--no-config", "--cluster-token-file", cluster_file, "--threads", "2"]
    processes = {}

    def launch(stack, name, args):
        log = stack.enter_context(logs[name].open("wb"))
        processes[name] = stack.enter_context(process(command + args, root, log=log))

    def starting():
        for name, proc in processes.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited with status {proc.returncode}")
        return time.monotonic() < deadline

    try:
        with ExitStack() as stack:
            launch(stack, "serve", ["serve", *common, "--http", f"{HOST}:0",
                                    "--token-file", client_file, "--catalog", "sample://tpch?sf=12",
                                    "--scale-out-threshold", "0", "--max-local-scan", "0",
                                    "--default-max-scan", "4GiB", "--result-cache-bytes", "0"])
            listen = listening_port(processes["serve"], logs["serve"])
            base = f"http://{HOST}:{listen}"
            deadline = time.monotonic() + 30
            while starting():
                try:
                    with request(listen, "/readyz") as reply:
                        if reply.status == 200:
                            break
                except (ConnectionRefusedError, ConnectionResetError, RemoteDisconnected):
                    # The listener can open before the HTTP service is ready.
                    pass
                time.sleep(0.05)
            else:
                raise TimeoutError("Coordinator did not become ready")
            for worker in WORKERS:
                launch(stack, worker, ["worker", *common, "--join", base, "--id", worker,
                                      "--transport", "direct", "--direct-bind", f"{HOST}:0"])
            while starting():
                with request(listen, "/api/v1/cluster") as reply:
                    if reply.status != 200:
                        raise RuntimeError(f"cluster status failed with HTTP {reply.status}")
                    workers = {w["worker_id"]: w["rpc_addr"] for w in json.load(reply)["workers"]
                               if w["state"] == "Healthy"}
                if set(workers) == set(WORKERS) and len(set(workers.values())) == 2:
                    break
                time.sleep(0.05)
            else:
                raise TimeoutError("two distinct healthy workers did not register")
            yield listen, workers, logs
    except BaseException:
        # ExitStack has stopped all writers, including on partial startup.
        for name, log in logs.items():
            data = log.read_text(errors="replace") if log.exists() else "(not started)"
            data = data.replace(TOKEN, "[redacted]").replace(cluster_token, "[redacted]")
            print(f"--- {name} ---\n{data}", file=sys.stderr)
        raise


def completed_fragments(log, worker, execution, stage, scan):
    completed = []
    for line in log.read_bytes().splitlines(keepends=True):
        # Ignore console banners and a partial final write until the next poll.
        if not line.endswith(b"\n") or not line.lstrip().startswith(b"{"):
            continue
        event = json.loads(line)
        if (event.get("event") == "fragment_finished" and event.get("outcome") == "completed"
                and event.get("worker_id") == worker and event.get("execution_id") == execution
                and event.get("stage") == stage and event.get("fragment") == scan["shard"]
                and event.get("attempt") == int(scan["attempt"])):
            completed.append(event)
    return completed


@unittest.skipUnless(GOOSE, "set GOOSE_TEST_BIN to a stock goose executable")
class DistributedCoordinator(unittest.TestCase):
    @contextmanager
    def isolated(self):
        with TemporaryDirectory(prefix="gc-cluster-") as tmp:
            self.root = Path(tmp)
            with cluster(self.root) as (self.stock, self.workers, self.logs):
                yield

    def visible_jobs(self):
        return {j["job_id"]: j for j in jobs(self.stock) if not j.get("ephemeral", False)}

    def http(self, sql, ephemeral):
        payload = dict(sql=sql, ephemeral=ephemeral, read_only=True, result_mode="stream_arrow",
                       wait_ms=0, limits={"timeout_ms": 30000})
        with request(self.stock, JOBS, payload=payload) as reply:
            self.assertIn(reply.status, (200, 202))
            job = json.load(reply)
        with attach(self.stock, job) as reply:
            self.assertEqual(reply.status, 200)
            self.assertEqual(reply.getheader("Content-Type").split(";")[0], ARROW)
            data = reply.read()
            self.assertTrue(data.endswith(b"\xff" * 4 + bytes(4)), "missing Arrow EOS")
            with pa.BufferReader(data) as reader:
                table = pa.ipc.open_stream(reader).read_all()
                self.assertEqual(reader.tell(), len(data), "bytes after Arrow EOS")
        record = terminal(self.stock, job)
        self.assertEqual(record["job_id"], job["job_id"])
        self.assertEqual(record["state"], "SUCCEEDED")
        self.assertEqual(record.get("ephemeral", False), ephemeral)
        self.assertEqual(record["total_rows"], table.num_rows)
        return table, record

    def distributed(self, record, rows, expected=(EXPECTED,), scanned=EXPECTED["n"], heavy=True, stage_rows=None):
        self.assertEqual(rows, list(expected))
        self.assertIs(record.get("ephemeral", False), False)
        self.assertEqual(record["state"], "SUCCEEDED")
        self.assertEqual(record["total_rows"], len(expected))
        self.assertEqual(record["routing_mode"], "DistributedCluster")
        self.assertIs(record["result_cache_hit"], False)
        progress = record["progress"]
        if heavy:
            self.assertGreater(progress["estimated_scan_bytes"], 3 * 256 * 1024**2)
            self.assertGreaterEqual(progress["charged_scan_bytes"], 1_000_000_000)
        else:
            self.assertGreater(progress["charged_scan_bytes"], 0)
        self.assertEqual(progress["rows_scanned"], scanned)
        self.assertGreaterEqual(progress["splits_done"], len(WORKERS))
        # Every non-root (distributed) stage must run on both shards, untruncated,
        # so its slowest list covers both attempts. Without `stage_rows` the
        # stages only scan, reading `scanned` rows in total; otherwise each
        # stage's input rows (both shards) must match one `stage_rows` entry.
        stages = [s for s in record["profile"]["shuffle"]["stages"] if not s["is_root"]]
        self.assertTrue(stages)
        by_addr = {address: worker for worker, address in self.workers.items()}
        scans = {}
        for stage in stages:
            self.assertIs(stage["truncated"], False)
            self.assertEqual(stage["input_rows"]["n"], len(WORKERS))
            attempts = {}
            for attempt in stage["slowest"]:
                self.assertIs(attempt["success"], True)
                self.assertGreater(attempt["input_rows"], 0)
                self.assertIn(attempt["worker"], by_addr)
                worker = by_addr[attempt["worker"]]
                self.assertNotIn(worker, attempts)
                attempts[worker] = attempt
            self.assertEqual(set(attempts), set(WORKERS))
            self.assertEqual({a["shard"] for a in attempts.values()}, {0, 1})
            scans[int(stage["stage"])] = attempts
        per_stage = sorted(sum(a["input_rows"] for a in s.values()) for s in scans.values())
        if stage_rows is None:
            self.assertEqual(sum(per_stage), scanned)
        else:
            self.assertEqual(per_stage, sorted(stage_rows))
        # JobProgressDto serializes u64 IDs as decimal strings. Worker logs use JSON integers.
        execution = int(progress["distributed_execution_id"])
        deadline = time.monotonic() + 5
        while True:
            fragments = {f"{w}/{stage}": completed_fragments(self.logs[w], w, execution, stage, attempts[w])
                         for stage, attempts in scans.items() for w in WORKERS}
            if all(fragments.values()) or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        # Keep the exact terminal record (including absent/empty attempts) and matched logs.
        default_archive = Path(__file__).resolve().parents[2] / "tmp/distributed-coordinator"
        archive = Path(os.environ.get("GOOSE_TEST_ARCHIVE", default_archive))
        archive.mkdir(parents=True, exist_ok=True)
        evidence = dict(job=record, workers=self.workers, fragments=fragments, rows=rows)
        path = archive / f"{self._testMethodName}-{uuid.uuid4().hex}.json"
        path.write_text(json.dumps(evidence, indent=2) + "\n")
        for key, events in fragments.items():
            self.assertTrue(events, f"{key} did not finish its scan for execution {execution}")
        attempts = progress.get("fragment_attempts", [])
        if attempts:
            scanned_by = {a["worker"] for a in attempts if a["committed"] and a["scanned_splits"] > 0}
            self.assertEqual({by_addr.get(w, w) for w in scanned_by}, set(WORKERS))

    def collect_job(self, df):
        """Collect one read and return its rows with the single new stock job record."""
        before = self.visible_jobs()
        rows = [row.asDict() for row in df.collect()]
        after = self.visible_jobs()
        new = after.keys() - before.keys()
        self.assertEqual(len(new), 1)
        job_id, = new
        record = terminal(self.stock, after[job_id])
        self.assertEqual(record["job_id"], job_id)
        return rows, record

    def test_http(self):
        with self.isolated():
            empty, record = self.http('SELECT * FROM "main"."orders" LIMIT 0', True)
            self.assertEqual(empty.num_rows, 0)
            self.assertEqual(empty.num_columns, 9)
            self.assertNotIn(record["job_id"], self.visible_jobs())
            self.assertTrue(all(not f.nullable for f in empty.schema))
            extra, types = self.http(
                "SELECT TRUE AS b, CAST(1 AS TINYINT) AS i8, CAST(1 AS SMALLINT) AS i16, "
                "CAST(1 AS REAL) AS f, CAST(1 AS DOUBLE) AS d, CAST('x' AS BINARY) AS bin "
                'FROM "main"."orders" LIMIT 0', True)
            self.assertEqual(extra.num_rows, 0)
            self.assertEqual(extra.num_columns, 6)
            sql_types = {pa.int32(): "INTEGER", pa.int64(): "BIGINT", pa.string(): "VARCHAR",
                         pa.decimal128(15, 2): "DECIMAL(15,2)", pa.date32(): "DATE",
                         pa.bool_(): "BOOLEAN", pa.int8(): "TINYINT", pa.int16(): "SMALLINT",
                         pa.float32(): "REAL", pa.float64(): "DOUBLE", pa.binary(): "BINARY"}
            for table, job in [(empty, record), (extra, types)]:
                self.assertEqual(job["schema"], [
                    dict(name=f.name, data_type=sql_types[f.type], nullable=f.nullable) for f in table.schema
                ])
            executions = set()
            for _ in range(2):
                table, record = self.http(ORDERS + '"main"."orders"', False)
                self.distributed(record, table.to_pylist())
                executions.add(record["progress"]["distributed_execution_id"])
            self.assertEqual(len(executions), 2)

    def test_pyspark(self):
        self.assertEqual(pyspark.__version__, "4.3.0")
        with self.isolated(), gateway(self.root, self.stock) as listen, spark(listen) as s:
            for api in ("sql", "table"):
                before = self.visible_jobs()
                if api == "sql":
                    df = s.sql(ORDERS + "main.orders")
                else:
                    df = s.table("main.orders").agg(
                        F.count("*").alias("n"), F.max("o_orderkey").alias("k"),
                        F.max("o_custkey").alias("c"), F.max("o_orderstatus").alias("s"),
                        F.max("o_comment").alias("cm"))
                rows, record = self.collect_job(df)
                self.assertEqual(len(self.visible_jobs()), len(before) + 1, api)
                self.distributed(record, rows)

    def test_multi_table(self):
        # SF12: orders has 18,000,000 rows (max key 71,999,976), customer 1,800,000.
        union = ("SELECT COUNT(*) AS n, MAX(k) AS k FROM (SELECT o_orderkey AS k FROM main.orders "
                 "UNION ALL SELECT c_custkey FROM main.customer)")
        values = ("SELECT COUNT(*) AS n, MAX(k) AS k FROM (SELECT o_orderkey AS k FROM main.orders "
                  "UNION ALL SELECT * FROM VALUES (CAST(1 AS BIGINT)), (CAST(72000000 AS BIGINT)))")
        orders = 18_000_000
        # Every result here is one row, so the relay can record the exact submissions.
        with self.isolated(), relay(self.stock) as proxy, gateway(self.root, proxy.server_port) as listen, \
                spark(listen) as s:
            both = dict(n=orders + 1_800_000, k=71_999_976)
            frame = s.table("main.orders").select(F.col("o_orderkey").alias("k")).union(
                s.table("main.customer").select("c_custkey")).agg(
                F.count("*").alias("n"), F.max("k").alias("k"))
            self_union = union.replace("main.customer", "main.orders").replace("c_custkey", "o_orderkey")
            for name, df, expected in [
                ("sql", s.sql(union), both),
                ("dataframe", frame, both),
                ("self", s.sql(self_union), dict(n=2 * orders, k=71_999_976)),
            ]:
                with self.subTest(name):
                    rows, record = self.collect_job(df)
                    self.distributed(record, rows, (expected,), expected["n"], heavy=False)

            # Discovery probes each table once, so a missing side is named before Execute.
            for left, right, victim in [("orders", "missing_right", "missing_right"),
                                        ("missing_left", "orders", "missing_left")]:
                with self.subTest(victim=victim):
                    before = self.visible_jobs()
                    with self.assertRaises(AnalysisException) as missing:
                        s.sql(f"SELECT o_orderkey FROM main.{left} UNION ALL "
                              f"SELECT o_orderkey FROM main.{right}").collect()
                    self.assertEqual(missing.exception.getCondition(), "TABLE_OR_VIEW_NOT_FOUND")
                    self.assertEqual(missing.exception.getMessageParameters()["relationName"],
                                     f"`main`.`{victim}`")
                    self.assertEqual(self.visible_jobs(), before)

            # Bounded inline VALUES beside a remote table stays one distributed job
            # under --max-local-scan 0, with nothing uploaded.
            rows, record = self.collect_job(s.sql(values))
            self.distributed(record, rows, (dict(n=orders + 2, k=72_000_000),), orders + 2, heavy=False)
            self.assertTrue(any(n.get("op") == "values" for n in proxy.submitted["plan"]["nodes"]))
            self.assertFalse([e for e in proxy.events if e[1].startswith("/api/v1/uploads")])

            # Fable #25: a bounded createDataFrame joins a remote table in the same
            # distributed job. The relation is inlined via InlineArrow, never uploaded.
            # Stock broadcasts the 3 inline rows from one shard, so distributed()
            # (two-shard scan stages only) does not apply; check the route directly.
            keys = s.createDataFrame([(1,), (71_999_976,), (1 << 40,)], "k BIGINT")
            table = s.table("main.orders")
            joined = keys.join(table, keys["k"] == table["o_orderkey"]).agg(
                F.count("*").alias("n"), F.max("o_orderkey").alias("k"))
            rows, record = self.collect_job(joined)
            self.assertEqual(rows, [dict(n=2, k=71_999_976)])
            self.assertEqual(record["state"], "SUCCEEDED")
            self.assertEqual(record["routing_mode"], "DistributedCluster")
            self.assertIs(record["result_cache_hit"], False)
            self.assertEqual(record["progress"]["rows_scanned"], orders + 3)
            self.assertTrue(any(sc.get("kind") == "inline_arrow" for sc in proxy.submitted["plan"]["scans"]))
            self.assertTrue(any(n.get("op") == "join" for n in proxy.submitted["plan"]["nodes"]))
            self.assertFalse([e for e in proxy.events if e[1].startswith("/api/v1/uploads")])

    def test_join(self):
        # SF12: each of the 72,000,000 lineitem rows has one order, so the inner
        # join keeps them all. Stock scans both tables (18M + 72M rows) on both
        # workers, then shuffles all 90M rows into the join stage.
        # GooseDB sample://tpch generates exactly 4 lineitems per order (72M = 4 * 18M).
        expected = dict(n=72_000_000, k=71_999_976, l=7)
        sql = ("SELECT COUNT(*) AS n, MAX(o_orderkey) AS k, MAX(l_linenumber) AS l "
               "FROM main.orders o JOIN main.lineitem l ON o.o_orderkey = l.l_orderkey")
        with self.isolated(), gateway(self.root, self.stock) as listen, spark(listen) as s:
            orders, lineitem = s.table("main.orders"), s.table("main.lineitem")
            frame = orders.join(lineitem, orders["o_orderkey"] == lineitem["l_orderkey"]).agg(
                F.count("*").alias("n"), F.max("o_orderkey").alias("k"), F.max("l_linenumber").alias("l"))
            for name, df in [("sql", s.sql(sql)), ("dataframe", frame)]:
                with self.subTest(name):
                    rows, record = self.collect_job(df)
                    self.distributed(record, rows, (expected,), 90_000_000,
                                     stage_rows=(18_000_000, 72_000_000, 90_000_000))

    def test_semi_anti_theta_joins(self):
        # SF12: 1.8M customers joined against 18M orders across two workers.
        # Exactly 2/3 of customers have orders (1.2M semi, 600K anti).
        semi_sql = ("SELECT COUNT(*) AS n, MAX(c_custkey) AS m "
                    "FROM main.customer c LEFT SEMI JOIN main.orders o ON c.c_custkey = o.o_custkey")
        anti_sql = ("SELECT COUNT(*) AS n, MAX(c_custkey) AS m "
                    "FROM main.customer c LEFT ANTI JOIN main.orders o ON c.c_custkey = o.o_custkey")
        theta_sql = ("SELECT COUNT(*) AS n, MAX(o_orderkey) AS m "
                     "FROM main.customer c INNER JOIN main.orders o "
                     "ON c.c_custkey = o.o_custkey AND o.o_totalprice > c.c_acctbal")
        with self.isolated(), gateway(self.root, self.stock) as listen, spark(listen) as s:
            cust, orders = s.table("main.customer"), s.table("main.orders")
            for name, df, expected, stages in [
                ("semi_sql", s.sql(semi_sql), dict(n=1_200_000, m=1_799_999), None),
                ("semi_df", cust.join(orders, cust["c_custkey"] == orders["o_custkey"], "left_semi")
                 .agg(F.count("*").alias("n"), F.max("c_custkey").alias("m")),
                 dict(n=1_200_000, m=1_799_999), None),
                ("anti_sql", s.sql(anti_sql), dict(n=600_000, m=1_800_000), None),
                ("anti_df", cust.join(orders, cust["c_custkey"] == orders["o_custkey"], "left_anti")
                 .agg(F.count("*").alias("n"), F.max("c_custkey").alias("m")),
                 dict(n=600_000, m=1_800_000), None),
                ("theta_sql", s.sql(theta_sql), dict(n=17_884_357, m=71_999_976),
                 (1_800_000, 18_000_000, 19_800_000)),
                ("theta_df", cust.join(orders, (cust["c_custkey"] == orders["o_custkey"]) &
                                       (orders["o_totalprice"] > cust["c_acctbal"]), "inner")
                 .agg(F.count("*").alias("n"), F.max("o_orderkey").alias("m")),
                 dict(n=17_884_357, m=71_999_976), (1_800_000, 18_000_000, 19_800_000)),
            ]:
                with self.subTest(name):
                    rows, record = self.collect_job(df)
                    if stages is not None:
                        self.distributed(record, rows, (expected,), 19_800_000,
                                         heavy=False, stage_rows=stages)
                    else:
                        # Stock GooseDB plans customer (1.8M) SEMI/ANTI orders (18M) as a
                        # single distributed root stage on a live worker; verify the stage
                        # profile, committed worker attempt, and archive the run record.
                        self.assertEqual(rows, [expected])
                        self.assertEqual(record["state"], "SUCCEEDED")
                        self.assertEqual(record["routing_mode"], "DistributedCluster")
                        self.assertIs(record["result_cache_hit"], False)
                        progress = record["progress"]
                        self.assertEqual(progress["rows_scanned"], 19_800_000)
                        self.assertEqual(progress["splits_done"], progress["splits_total"])
                        by_addr = {address: worker for worker, address in self.workers.items()}
                        profile_stages = record["profile"]["shuffle"]["stages"]
                        self.assertEqual(len(profile_stages), 1)
                        stage = profile_stages[0]
                        self.assertIs(stage["is_root"], True)
                        self.assertIs(stage["truncated"], False)
                        self.assertEqual(len(stage["slowest"]), 1)
                        slow = stage["slowest"][0]
                        self.assertIs(slow["success"], True)
                        self.assertEqual(slow["input_rows"], 19_800_000)
                        self.assertIn(slow["worker"], by_addr)
                        attempts = progress.get("fragment_attempts", [])
                        self.assertEqual(len(attempts), 1)
                        att = attempts[0]
                        self.assertIs(att["committed"], True)
                        self.assertEqual(att["scanned_splits"], progress["splits_total"])
                        self.assertEqual(
                            (int(stage["stage"]), slow["shard"], int(slow["attempt"]), slow["worker"]),
                            (att["stage"], att["shard"], int(att["attempt"]), att["worker"]),
                        )
                        default_archive = Path(__file__).resolve().parents[2] / "tmp/distributed-coordinator"
                        archive = Path(os.environ.get("GOOSE_TEST_ARCHIVE", default_archive))
                        archive.mkdir(parents=True, exist_ok=True)
                        evidence = dict(job=record, workers=self.workers, rows=rows)
                        path = archive / f"{self._testMethodName}-{name}-{uuid.uuid4().hex}.json"
                        path.write_text(json.dumps(evidence, indent=2) + "\n")

    def test_remote_errors(self):
        with self.isolated(), gateway(self.root, self.stock) as listen, spark(listen) as s:
            snapshot_error = "invalid remote table or Iceberg snapshot request"
            with self.assertRaisesRegex(SparkConnectGrpcException, snapshot_error) as invalid:
                s.read.format("iceberg").option("Snapshot-ID", "1").load("main.orders").collect()
            self.assertEqual(invalid.exception.getGrpcStatusCode(), grpc.StatusCode.INVALID_ARGUMENT)
            with self.assertRaises(AnalysisException) as missing:
                s.table("main.missing_orders").collect()
            self.assertEqual(missing.exception.getCondition(), "TABLE_OR_VIEW_NOT_FOUND")
            self.assertEqual(missing.exception.getSqlState(), "42P01")
            self.assertEqual(missing.exception.getMessageParameters()["relationName"], "`main`.`missing_orders`")
            with self.assertRaisesRegex(SparkConnectGrpcException, "unmapped Spark catalog") as unmapped:
                s.table("unmapped.orders").collect()
            self.assertEqual(unmapped.exception.getGrpcStatusCode(), grpc.StatusCode.UNIMPLEMENTED)
            self.assertEqual(self.visible_jobs(), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
