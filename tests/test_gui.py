import json
import logging
import shutil
import socket
import ssl
import subprocess
import threading
import urllib.error
import urllib.request
from importlib import resources
from pathlib import Path

import pytest

from titoos import Agent, AuditLog, Kernel, Metrics, __version__
from titoos.audit import AuditSink
from titoos.gui import ApiToken, GUIError, KernelGUI, Role
from titoos.gui import server as gui_server
from titoos.gui.__main__ import (
    REPLAY_CSP,
    TOKEN_VARIABLES,
    demo_kernel,
    record_demo,
    replay_page,
    tokens_from_environment,
)
from titoos.gui.__main__ import main as gui_main


class Echo(Agent):
    def __init__(self, name):
        super().__init__(name)
        self.seen = []

    def step(self, ctx):
        self.seen.extend(m.payload for m in ctx.inbox)
        ctx.wait()


@pytest.fixture
def gui():
    kernel = Kernel()
    kernel.register(Echo("echo"))
    with KernelGUI(kernel).start() as gui:
        yield gui


def request(gui, method, path, body=None, headers=None, context=None):
    data = None
    all_headers = dict(headers or {})
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        all_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(gui.url + path.lstrip("/"), data=data, method=method, headers=all_headers)
    try:
        with urllib.request.urlopen(req, timeout=5, context=context) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def test_serves_dashboard_page(gui):
    status, headers, body = request(gui, "GET", "/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"TitoOS" in body
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert headers["Server"] == "TitoOS-GUI"  # no Python version


def test_state_lists_agents_and_tick(gui):
    status, _, body = request(gui, "GET", "/api/state")
    state = json.loads(body)
    assert status == 200
    assert state["tick"] == 0
    assert [a["name"] for a in state["agents"]] == ["echo"]
    assert state["agents"][0]["state"] == "ready"


def test_step_send_and_run_drive_the_kernel(gui):
    status, _, body = request(gui, "POST", "/api/step", {})
    assert status == 200
    assert json.loads(body)["ran"] == ["echo"]

    status, _, body = request(gui, "POST", "/api/send", {"to": "echo", "payload": {"job": 1}})
    assert status == 200
    assert json.loads(body)["sender"] == "gui"
    state = gui.state()
    assert state["mailboxes"]["echo"]["messages"][0]["payload"] == {"job": 1}
    assert state["agents"][0]["pending"] == 1

    status, _, body = request(gui, "POST", "/api/run", {"max_ticks": 10})
    result = json.loads(body)
    assert result["stop_reason"] == "quiescent"
    assert gui.kernel.get("echo").seen == [{"job": 1}]
    assert [r["tick"] for r in gui.state()["reports"]] == [2, 1]


def test_send_to_unknown_agent_is_a_bad_request(gui):
    status, _, body = request(gui, "POST", "/api/send", {"to": "nobody", "payload": 1})
    assert status == 400
    assert "unknown recipient" in json.loads(body)["error"]


def test_run_rejects_bad_tick_counts(gui):
    for value in (-1, "5", True, 10**9):
        status, _, _ = request(gui, "POST", "/api/run", {"max_ticks": value})
        assert status == 400


def test_post_requires_json_content_type(gui):
    status, _, _ = request(gui, "POST", "/api/step", headers={"Content-Type": "text/plain"}, body={})
    assert status == 415
    assert gui.kernel.tick == 0


# Unclosed, so it is invalid JSON whether or not the parser runs out of stack.
@pytest.mark.parametrize("body", [b"{", b"[" * 60_000], ids=["malformed", "deeply-nested"])
def test_a_body_that_is_not_json_is_a_bad_request(gui, body):
    status, _, response = request(gui, "POST", "/api/step", body)
    assert status == 400
    assert json.loads(response)["error"] == "body is not valid JSON"
    assert gui.kernel.tick == 0


def test_cross_origin_post_is_refused(gui):
    status, _, _ = request(gui, "POST", "/api/step", {}, headers={"Origin": "http://evil.example"})
    assert status == 403
    assert gui.kernel.tick == 0


def test_same_origin_post_is_accepted(gui):
    origin = f"http://127.0.0.1:{gui.port}"
    status, _, _ = request(gui, "POST", "/api/step", {}, headers={"Origin": origin})
    assert status == 200


def test_unknown_host_header_is_refused(gui):
    status, _, _ = request(gui, "GET", "/api/state", headers={"Host": f"attacker.example:{gui.port}"})
    assert status == 403


def test_non_json_payloads_are_shown_by_repr():
    kernel = Kernel()
    kernel.register(Echo("echo"))
    kernel.bus.post("someone", "echo", object())
    with KernelGUI(kernel) as gui:
        payload = gui.state()["mailboxes"]["echo"]["messages"][0]["payload"]
    assert payload.startswith("<object object")


@pytest.mark.parametrize(
    "payload",
    [float("nan"), float("inf"), {"nested": float("-inf")}],
)
def test_non_finite_payloads_are_shown_by_repr(payload):
    kernel = Kernel()
    kernel.register(Echo("echo"))
    kernel.bus.post("someone", "echo", payload)
    with KernelGUI(kernel) as gui:
        shown = gui.state()["mailboxes"]["echo"]["messages"][0]["payload"]
    assert shown == repr(payload)


def test_state_message_values_are_detached():
    kernel = Kernel()
    kernel.register(Echo("echo"))
    payload = {"nested": [1]}
    metadata = {"details": {"nested": [2]}}
    kernel.bus.post("someone", "echo", payload, **metadata)

    with KernelGUI(kernel) as gui:
        state = gui.state()
        message = state["mailboxes"]["echo"]["messages"][0]
        payload["nested"].append(3)
        metadata["details"]["nested"].append(4)

    assert message["payload"] == {"nested": [1]}
    assert message["metadata"] == {"details": {"nested": [2]}}


def test_send_builds_response_while_holding_lock(monkeypatch):
    kernel = Kernel()
    kernel.register(Echo("echo"))
    with KernelGUI(kernel) as gui:
        original_message = gui_server._message

        def checked_message(message):
            assert gui._lock.locked()
            return original_message(message)

        monkeypatch.setattr(gui_server, "_message", checked_message)
        response = gui.send("echo", {"nested": [1]})

    assert response["payload"] == {"nested": [1]}


def test_stop_without_serving_does_not_shutdown():
    with KernelGUI(Kernel()) as gui:
        gui._server.shutdown = lambda: pytest.fail("shutdown called before serving")
        gui.stop()


def test_stop_stops_caller_managed_server_thread():
    gui = KernelGUI(Kernel())
    thread = threading.Thread(target=gui.serve_forever)
    thread.start()
    assert gui._serving.wait(timeout=2)

    gui.stop()
    thread.join(timeout=2)

    assert not thread.is_alive()


def test_send_validates_arguments():
    with KernelGUI(Kernel()) as gui:
        with pytest.raises(GUIError):
            gui.send("")
        with pytest.raises(GUIError):
            gui.send("*", metadata=[1])


def test_snapshot_endpoint(gui):
    status, _, body = request(gui, "GET", "/api/snapshot")
    assert status == 200
    assert json.loads(body)["tick"] == 0


def test_demo_kernel_runs_to_quiescence_with_a_restart():
    with KernelGUI(demo_kernel()) as gui:
        result = gui.run(50)
        state = gui.state()
    assert result["stop_reason"] == "quiescent"
    restarts = {a["name"]: a["restarts"] for a in state["agents"]}
    assert restarts["worker-2"] == 1
    assert len(gui.kernel.get("collector").results) == 3


def test_recording_holds_what_a_live_run_reports():
    recording = record_demo()
    states, reports = recording["states"], recording["reports"]
    assert (recording["version"], recording["max_run_ticks"]) == (
        __version__, gui_server.MAX_RUN_TICKS
    )
    assert [s["tick"] for s in states] == list(range(len(reports) + 1))
    assert [s["quiescent"] for s in states] == [False] * len(reports) + [True]
    assert any(r["restarted"] == ["worker-2"] for r in reports)
    with KernelGUI(demo_kernel()) as gui:
        live = gui.run(gui_server.MAX_RUN_TICKS)
    assert live == {"reports": reports, "stop_reason": recording["stop_reason"]}
    assert recording["stop_reason"] == "quiescent"


def test_recording_refuses_a_kernel_still_busy():
    with pytest.raises(RuntimeError, match="still busy after 2 ticks"):
        record_demo(max_ticks=2)


def test_replay_page_embeds_the_recording_inertly():
    recording = {
        "version": "0", "max_run_ticks": 1, "stop_reason": "quiescent", "reports": [],
        "states": [{"tick": 0, "payload": "</script><script>alert(1)</script><!-- &amp;"}],
    }
    head, data, shim, app = replay_page(recording).split("<script")
    assert (
        f'<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy" content="{REPLAY_CSP}">'
        in head
    )
    assert "connect-src 'none'" in REPLAY_CSP
    attributes, _, data = data.partition(">")
    assert attributes == ' type="application/json" id="titoos-recording"'
    data = data.removesuffix("</script>\n")
    assert "<" not in data and json.loads(data) == recording
    replay_js = resources.files("titoos.gui").joinpath("static/replay.js").read_text("utf-8")
    assert replay_js in shim
    assert "fetch(" in app  # the dashboard's own script runs after the shim


def test_replay_page_needs_its_anchors_once_whatever_the_line_endings(monkeypatch):
    page = gui_server._page()
    monkeypatch.setattr("titoos.gui.__main__._page", lambda: page.replace(b"\n", b"\r\n"))
    assert '<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy"' in replay_page({})
    monkeypatch.setattr("titoos.gui.__main__._page", lambda: page + b"<script></script>")
    with pytest.raises(ValueError, match="exactly once"):
        replay_page({})


@pytest.mark.parametrize("scenario", ["replay", "dashboard", "action-overlap"])
def test_dashboard_javascript_behavior(scenario):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to exercise the dashboard JavaScript")
    subprocess.run(
        [node, str(Path(__file__).with_name("gui_dashboard_test.js")), scenario],
        check=True,
        timeout=10,
    )


def test_probes_answer_any_host_but_keep_details_local(gui):
    foreign = {"Host": f"10.1.2.3:{gui.port}"}
    status, _, body = request(gui, "GET", "/healthz", headers=foreign)
    assert (status, json.loads(body)) == (200, {"status": "ok"})
    status, _, body = request(gui, "GET", "/readyz", headers=foreign)
    assert (status, json.loads(body)) == (200, {"status": "ready"})
    status, _, body = request(gui, "GET", "/readyz")
    assert json.loads(body) == {"status": "ready", "checks": {}}


def test_metrics_need_a_registry(gui):
    assert request(gui, "GET", "/metrics")[0] == 404


class BrokenSink(AuditSink):
    def write(self, event):
        raise OSError("disk full")


def test_readiness_fails_while_a_check_or_the_audit_log_fails():
    healthy = {"db": True}
    with KernelGUI(Kernel(audit=AuditLog()), checks={"db": lambda: healthy["db"]}).start() as gui:
        status, _, body = request(gui, "GET", "/readyz")
        assert (status, json.loads(body)["checks"]) == (200, {"audit": True, "db": True})
        healthy["db"] = False
        status, _, body = request(gui, "GET", "/readyz")
        assert (status, json.loads(body)) == (
            503, {"status": "not ready", "checks": {"audit": True, "db": False}}
        )

    kernel = Kernel(audit=AuditLog(BrokenSink()))
    kernel.audit.record("test.event", actor="operator")
    with KernelGUI(kernel, checks={"cache": lambda: 1 / 0}) as gui:
        assert gui.readiness() == (False, {"audit": False, "cache": False})


OPERATOR_TOKEN = "operator-token-0123456789"
VIEWER_TOKEN = "viewer-token-0123456789"


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def secure_gui():
    kernel = Kernel(audit=AuditLog(), metrics=Metrics())
    kernel.register(Echo("echo"))
    tokens = [
        ApiToken("alice", OPERATOR_TOKEN, Role.OPERATOR),
        ApiToken("grafana", VIEWER_TOKEN, Role.VIEWER),
    ]
    with KernelGUI(kernel, tokens=tokens).start() as gui:
        yield gui


def audited(gui, action):
    return [e for e in gui.kernel.audit.recent() if e.action == action]


def test_api_needs_a_valid_bearer_token(secure_gui):
    status, headers, _ = request(secure_gui, "GET", "/api/state")
    assert status == 401
    assert headers["WWW-Authenticate"] == 'Bearer realm="titoos"'
    assert not audited(secure_gui, "gui.auth_failed")  # nothing presented, nothing to record

    for header in (f"Bearer {OPERATOR_TOKEN}x", f"Basic {OPERATOR_TOKEN}"):
        status, _, _ = request(secure_gui, "GET", "/api/state", headers={"Authorization": header})
        assert status == 401
    failures = audited(secure_gui, "gui.auth_failed")
    assert [(e.outcome, e.details) for e in failures] == [
        ("denied", {"path": "/api/state", "remote": "127.0.0.1"})
    ] * 2
    assert OPERATOR_TOKEN not in json.dumps([e.to_dict() for e in secure_gui.kernel.audit.recent()])

    status, _, body = request(secure_gui, "GET", "/api/whoami", headers=bearer(VIEWER_TOKEN))
    assert (status, json.loads(body)) == (200, {"name": "grafana", "role": "viewer", "auth": True})


def test_viewers_read_and_operators_act(secure_gui):
    status, _, body = request(secure_gui, "GET", "/api/state", headers=bearer(VIEWER_TOKEN))
    assert status == 200
    assert json.loads(body)["audit"]["enabled"] is True
    for method, path, body in (("POST", "/api/step", {}), ("GET", "/api/snapshot", None)):
        status, _, reply = request(secure_gui, method, path, body, headers=bearer(VIEWER_TOKEN))
        assert status == 403
        assert "has the viewer role" in json.loads(reply)["error"]
    assert secure_gui.kernel.tick == 0
    assert [e.actor for e in audited(secure_gui, "gui.forbidden")] == ["grafana", "grafana"]

    status, _, _ = request(secure_gui, "POST", "/api/step", {}, headers=bearer(OPERATOR_TOKEN))
    assert status == 200
    (step,) = audited(secure_gui, "gui.step")
    assert (step.actor, step.details) == ("alice", {"tick": 1})


def test_operator_actions_are_audited_without_payloads(secure_gui):
    status, _, _ = request(
        secure_gui, "POST", "/api/send", {"to": "echo", "payload": "s3cret"},
        headers=bearer(OPERATOR_TOKEN),
    )
    assert status == 200
    status, _, _ = request(secure_gui, "GET", "/api/snapshot", headers=bearer(OPERATOR_TOKEN))
    assert status == 200

    (send,) = audited(secure_gui, "gui.send")
    assert (send.actor, send.target, send.outcome) == ("alice", "echo", "ok")
    events = secure_gui.state()["audit"]["events"]
    assert [e["action"] for e in events[:2]] == ["gui.snapshot", "gui.send"]  # newest first
    assert "s3cret" not in json.dumps(events)


def test_with_tokens_the_page_and_probes_stay_open(secure_gui):
    assert request(secure_gui, "GET", "/")[0] == 200
    assert request(secure_gui, "GET", "/healthz")[0] == 200
    status, _, body = request(secure_gui, "GET", "/readyz")
    assert (status, json.loads(body)) == (200, {"status": "ready"})
    status, _, body = request(secure_gui, "GET", "/readyz", headers=bearer(VIEWER_TOKEN))
    assert json.loads(body) == {"status": "ready", "checks": {"audit": True}}


def test_operators_decide_on_approvals_under_their_own_name(secure_gui):
    gui, viewer, operator = secure_gui, VIEWER_TOKEN, OPERATOR_TOKEN
    decisions = []

    def step(ctx):
        decisions.append(ctx.request_approval("deploy", "Deploy?", {"version": 2}))
        ctx.exit()

    gui.kernel.spawn("deployer", step)
    assert gui.step()["paused"] == ["deployer"]
    _, _, body = request(gui, "GET", "/api/state", headers=bearer(viewer))
    (pending,) = json.loads(body)["approvals"]
    assert (pending["summary"], pending["details"]) == ("Deploy?", {"version": 2})

    decision = {"id": pending["id"], "granted": True, "reason": "ok", "approver": "mallory"}
    status, _, _ = request(gui, "POST", "/api/approve", decision, headers=bearer(viewer))
    assert status == 403
    for bad in ({"granted": "yes"}, {"granted": None}, {"id": ""}, {"id": "x"}, {"reason": 1}):
        status, _, _ = request(
            gui, "POST", "/api/approve", {**decision, **bad}, headers=bearer(operator)
        )
        assert status == 400
    status, _, body = request(gui, "POST", "/api/approve", decision, headers=bearer(operator))
    assert (status, json.loads(body)["status"]) == (200, "granted")
    status, _, _ = request(gui, "POST", "/api/approve", decision, headers=bearer(operator))
    assert status == 400  # already decided
    assert gui.state()["approvals"] == []
    gui.step()
    (approval,) = decisions
    assert (approval.granted, approval.approver, approval.reason) == (True, "alice", "ok")
    (event,) = audited(gui, "approval.decided")
    assert event.actor == "alice"


def test_approvals_are_visible_during_a_gui_run():
    approval_started = threading.Event()
    busy_started = threading.Event()
    release_busy = threading.Event()

    class RequestApproval(Agent):
        def step(self, ctx):
            approval_started.set()
            ctx.request_approval("deploy", "Deploy?")

    class BusyAgent(Agent):
        def __init__(self):
            super().__init__("busy")
            self.steps = 0

        def step(self, ctx):
            self.steps += 1
            if self.steps == 2:
                busy_started.set()
                release_busy.wait(timeout=10)

    kernel = Kernel()
    kernel.register(RequestApproval("deployer"))
    kernel.register(BusyAgent())
    with KernelGUI(kernel).start() as gui:
        run = threading.Thread(target=lambda: gui.run(max_ticks=2))
        run.start()
        try:
            assert approval_started.wait(timeout=2)
            assert busy_started.wait(timeout=2)
            assert run.is_alive()
            status, _, body = request(gui, "GET", "/api/approvals")
            assert status == 200
            (approval,) = json.loads(body)["approvals"]
            assert (approval["agent"], approval["key"], approval["status"]) == (
                "deployer", "deploy", "pending"
            )
            assert run.is_alive()
        finally:
            release_busy.set()
            run.join(timeout=2)
        assert not run.is_alive()


def test_sending_to_a_full_mailbox_is_a_bad_request(gui):
    gui.kernel.get("echo").max_mailbox = 1
    assert request(gui, "POST", "/api/send", {"to": "echo"})[0] == 200
    status, _, body = request(gui, "POST", "/api/send", {"to": "echo"})
    assert status == 400
    assert "full" in json.loads(body)["error"]


def test_metrics_endpoint_serves_the_kernel_series(secure_gui):
    secure_gui.step()
    assert request(secure_gui, "GET", "/metrics")[0] == 401
    status, headers, body = request(secure_gui, "GET", "/metrics", headers=bearer(VIEWER_TOKEN))
    assert status == 200
    assert headers["Content-Type"] == "text/plain; version=0.0.4; charset=utf-8"
    assert b"\ntitoos_ticks_total 1\n" in body


def test_other_addresses_need_tokens_or_an_explicit_opt_out(caplog):
    with pytest.raises(ValueError, match="without sign-in"):
        KernelGUI(Kernel(), host="0.0.0.0")
    with caplog.at_level(logging.WARNING, logger="titoos.gui.server"):
        with KernelGUI(Kernel(), host="0.0.0.0", insecure=True):
            pass
        with KernelGUI(Kernel(), host="0.0.0.0", tokens=[ApiToken("a", OPERATOR_TOKEN)]):
            pass
    assert "accepts every request" in caplog.text
    assert "travel in clear text" in caplog.text


@pytest.mark.parametrize(
    "tokens, error",
    [
        ([ApiToken("a", OPERATOR_TOKEN), ApiToken("a", VIEWER_TOKEN)], "two tokens are named"),
        ([ApiToken("a", OPERATOR_TOKEN), ApiToken("b", OPERATOR_TOKEN)], "same secret"),
    ],
)
def test_token_names_and_secrets_are_unique(tokens, error):
    with pytest.raises(ValueError, match=error):
        KernelGUI(Kernel(), tokens=tokens)


@pytest.mark.parametrize("secret", ["too-short", "contains a space-0123456789", "\u00e9" * 20])
def test_weak_or_unsendable_tokens_are_refused(secret):
    with pytest.raises(ValueError):
        ApiToken("a", secret)


def test_token_secrets_stay_out_of_repr():
    assert OPERATOR_TOKEN not in repr(ApiToken("a", OPERATOR_TOKEN))


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl is needed to make a test certificate")
    directory = tmp_path_factory.mktemp("tls")
    cert, key = directory / "cert.pem", directory / "key.pem"
    subprocess.run(
        [
            openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
            "-keyout", str(key), "-out", str(cert), "-subj", "/CN=127.0.0.1",
            "-addext", "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


def test_https_with_a_stalled_client_connected(certificate):
    cert, key = certificate
    server_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    server_context.minimum_version = ssl.TLSVersion.TLSv1_2
    server_context.load_cert_chain(cert, key)
    client = ssl.create_default_context(cafile=str(cert))
    client.verify_flags &= ~ssl.VERIFY_X509_STRICT  # a bare self-signed test certificate
    kernel = Kernel()
    kernel.register(Echo("echo"))

    with KernelGUI(kernel, ssl_context=server_context).start() as gui:
        assert gui.url == f"https://127.0.0.1:{gui.port}/"
        # A client that connects and never handshakes must not hold up others.
        with socket.create_connection(("127.0.0.1", gui.port)):
            status, _, _ = request(gui, "GET", "/api/state", context=client)
        assert status == 200
        # Same-origin checks expect the scheme the page is served over.
        for scheme, expected in (("https", 200), ("http", 403)):
            origin = {"Origin": f"{scheme}://127.0.0.1:{gui.port}"}
            status, _, _ = request(gui, "POST", "/api/step", {}, headers=origin, context=client)
            assert status == expected


def test_cli_https_needs_tls_1_2_whatever_python_defaults_to(certificate, monkeypatch):
    cert, key = certificate
    create = ssl.create_default_context

    def floorless(*args, **kwargs):
        # Like Ubuntu's Python, which leaves the floor to OpenSSL's settings.
        context = create(*args, **kwargs)
        context.minimum_version = ssl.TLSVersion.MINIMUM_SUPPORTED
        return context

    class Served(Exception):
        pass

    def fake_gui(*args, ssl_context=None, **kwargs):
        raise Served(ssl_context)

    for variable in TOKEN_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(ssl, "create_default_context", floorless)
    monkeypatch.setattr("titoos.gui.__main__.KernelGUI", fake_gui)
    with pytest.raises(Served) as served:
        gui_main(["--port", "0", "--certfile", str(cert), "--keyfile", str(key)])
    (context,) = served.value.args
    assert context.minimum_version == ssl.TLSVersion.TLSv1_2


def test_cli_prints_a_usable_token(capsys):
    gui_main(["--generate-token"])
    ApiToken("generated", capsys.readouterr().out.strip())


def test_cli_refuses_to_expose_the_dashboard_without_sign_in(monkeypatch, capsys):
    for variable in TOKEN_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    with pytest.raises(SystemExit) as exited:
        gui_main(["--host", "0.0.0.0", "--port", "0"])
    assert exited.value.code == 2
    assert "set TITOOS_GUI_OPERATOR_TOKEN" in capsys.readouterr().err


def test_cli_reads_tokens_from_the_environment():
    tokens = tokens_from_environment(
        {"TITOOS_GUI_VIEWER_TOKEN": VIEWER_TOKEN, "TITOOS_GUI_OPERATOR_TOKEN": ""}
    )
    assert [(t.name, t.role) for t in tokens] == [("viewer", Role.VIEWER)]


def test_cli_exports_a_replay_of_the_demo(tmp_path, capsys):
    gui_main(["--export", str(tmp_path / "site")])
    page = tmp_path / "site" / "index.html"
    assert capsys.readouterr().out == f"Wrote {page}\n"
    data = page.read_text("utf-8").split('id="titoos-recording">')[1].split("</script>")[0]
    assert json.loads(data)["stop_reason"] == "quiescent"
