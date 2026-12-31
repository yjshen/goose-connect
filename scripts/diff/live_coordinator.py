"""Opt-in stock Coordinator acceptance. See scripts/diff/README.md for invocation."""

from contextlib import ExitStack, closing, contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
from subprocess import Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
import uuid

import grpc
import pyarrow as pa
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
OWNER = "X-Goose-Coordinator-Id"


def port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


@contextmanager
def service(argv, listen, cwd, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GOOSE_")}
    with Popen(argv, cwd=cwd, env={**env, "TZ": "UTC", **settings}) as proc:
        try:
            deadline = time.monotonic() + 20
            while proc.poll() is None and time.monotonic() < deadline:
                with socket.socket() as sock:
                    if sock.connect_ex((HOST, listen)) == 0:
                        break
                time.sleep(0.05)
            else:
                raise RuntimeError(f"{Path(argv[0]).name} did not start")
            yield listen
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except TimeoutExpired:
                    proc.kill()
                    proc.wait()


def coordinator(root, read_only=False):
    listen = port()
    scratch = root / str(listen)
    scratch.mkdir()
    args = [Path(GOOSE).resolve(), "serve", "--no-config", "--http", f"{HOST}:{listen}",
            "--token", TOKEN, "--threads", "1", "--scratch-dir", scratch,
            "--result-cache-bytes", "0"]
    if read_only:
        args.append("--read-only")
    return service(args, listen, root)


def gateway(root, upstream=None, token=TOKEN):
    listen = port()
    settings = {"GOOSE_CONNECT_ADDR": f"{HOST}:{listen}"}
    if upstream:
        settings.update(GOOSE_CONNECT_COORDINATOR_URL=f"http://{HOST}:{upstream}",
                        GOOSE_CONNECT_TOKEN=token, GOOSE_CONNECT_TIMEOUT_MS="30000")
    return service([CONNECT], listen, root, **settings)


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
        queries = ("SELECT id, id+2 AS n FROM range(100000) ORDER BY id DESC LIMIT 12",
                   "SELECT id FROM range(0)", "SELECT 1.25 AS d, TIMESTAMP '2020-01-01 12:00:00' AS t")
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
                with self.assertRaisesRegex(Exception, "query:write"):
                    s.createDataFrame([(n,) for n in range(33)], "v BIGINT").collect()
                self.assertEqual(len(jobs(node)), before)
        with gateway(self.root, self.stock, "invalid") as listen, execute(listen, "SELECT 1") as call:
            with self.assertRaises(grpc.RpcError) as error:
                list(call)
            self.assertEqual(error.exception.code(), grpc.StatusCode.UNAUTHENTICATED)
            self.assertNotIn(TOKEN, error.exception.details())

    def test_refusals_do_not_submit(self):
        with spark(self.remote) as s:
            before = len(jobs(self.stock))
            with self.assertRaisesRegex(Exception, "U-local"):
                s.createDataFrame([([1, 2],)], "v ARRAY<BIGINT>").collect()
            for path in [str(self.root), self.root.as_uri()]:
                with self.assertRaisesRegex(Exception, "U-source"):
                    s.read.schema("x INT").parquet(path).collect()
            self.assertEqual(len(jobs(self.stock)), before)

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
            self.assertEqual(events[1][:2], ("POST", JOBS))
            job = json.loads(events[1][3])
            self.assertEqual(receipt["coordinator_id"], job["coordinator_id"])
            alias, = proxy.submitted["inputs"]
            self.assertRegex(alias, r"^__gc_local_[A-Za-z0-9_]{1,53}$")
            self.assertIn(f" FROM {alias})", proxy.submitted["sql"])
            self.assertEqual(proxy.submitted["inputs"], {alias: "upload:" + receipt["upload_id"]})
            self.assertEqual(proxy.submitted, dict(sql=proxy.submitted["sql"], read_only=True,
                             result_mode="stream_arrow", wait_ms=0, limits={"timeout_ms": 30000},
                             inputs=proxy.submitted["inputs"]))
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
        if self.command == "POST" and self.path == JOBS:
            self.server.submitted = json.loads(request_body)
        elif self.command == "POST":
            import hashlib
            if self.headers["X-Content-SHA256"] != hashlib.sha256(request_body).hexdigest():
                return self.send_error(422)
            self.server.upload_batches = [b.num_rows for b in pa.ipc.open_stream(request_body)]
        needs_owner = self.command != "POST" or (self.path == JOBS and "inputs" in self.server.submitted)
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
        if self.command == "POST" and code in (200, 201, 202):
            self.server.owner = json.loads(data)["coordinator_id"]
        self.server.events.append((self.command, self.path, code, data))
        data = self.mutate(mime, data)
        self.send_response(code)
        if mime:
            self.send_header("Content-Type", mime)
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
            if isinstance(envelope, dict) and envelope.get("code") == "type_mismatch":
                if fault == "cause":
                    envelope["detail"]["causes"] = [dict(code=envelope["code"], message=envelope["message"])]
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
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    unittest.main(verbosity=2)
