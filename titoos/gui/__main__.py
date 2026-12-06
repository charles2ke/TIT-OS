"""``python -m titoos.gui`` - serve the dashboard for a small demo kernel.

Sign-in tokens come from the environment, never the command line, where other
users of the machine could read them::

    export TITOOS_GUI_OPERATOR_TOKEN="$(python -m titoos.gui --generate-token)"
    python -m titoos.gui --host 0.0.0.0 --certfile cert.pem --keyfile key.pem

``--export DIR`` instead writes a page that replays the demo without a server,
as the project's GitHub Pages site does.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import ssl
import threading
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import __version__
from ..agent import Agent, Context, RestartPolicy
from ..audit import AuditLog, JsonLinesAuditSink
from ..integrations import ClockIntegration
from ..kernel import Kernel, StopReason
from ..metrics import Metrics
from ..policy import AccessPolicy
from .auth import ApiToken, Role, generate_token
from .server import ANONYMOUS, MAX_RUN_TICKS, KernelGUI, _is_loopback, _page

#: Environment variables holding sign-in tokens, and the role each grants.
TOKEN_VARIABLES = {
    "TITOOS_GUI_OPERATOR_TOKEN": Role.OPERATOR,
    "TITOOS_GUI_VIEWER_TOKEN": Role.VIEWER,
}
#: Environment variable holding the key that HMAC-chains ``--audit-log``.
AUDIT_KEY_VARIABLE = "TITOOS_AUDIT_KEY"
#: What the page ``--export`` writes may load and connect to: nothing beyond itself.
REPLAY_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'none'; base-uri 'none'; form-action 'none'"
)


class Dispatcher(Agent):
    """Hands each job it receives to the workers in turn."""

    def __init__(self, name: str, workers: Sequence[str]) -> None:
        super().__init__(name)
        self.workers = tuple(workers)
        self.next = 0

    def step(self, ctx: Context) -> None:
        if ctx.tick == 1:
            for job in ("index", "resize", "upload"):
                ctx.send(self.name, job)
        for message in ctx.inbox:
            ctx.send(self.workers[self.next % len(self.workers)], message.payload)
            self.next += 1
        ctx.wait()


class Worker(Agent):
    """Processes a job and reports the result, with the time, to the collector."""

    restart_policy = RestartPolicy.ON_FAILURE

    def __init__(self, name: str, flaky: bool = False) -> None:
        super().__init__(name)
        self.flaky = flaky

    def step(self, ctx: Context) -> None:
        for message in ctx.inbox:
            if self.flaky:
                self.flaky = False
                raise RuntimeError(f"transient failure on {message.payload!r}")
            finished = ctx.call("clock", "now")
            ctx.send(
                "collector",
                f"{message.payload}: done by {self.name} at {finished:%H:%M:%S}",
            )
        ctx.wait()


class Collector(Agent):
    """Keeps every result it is sent."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.results: list[object] = []

    def step(self, ctx: Context) -> None:
        self.results.extend(m.payload for m in ctx.inbox)
        ctx.wait()


def demo_kernel(
    *, audit: AuditLog | None = None, metrics: Metrics | None = None
) -> Kernel:
    """A dispatcher, two workers (one fails once and is restarted) and a collector.

    Only the workers may use the clock, and only to read the time.
    """
    kernel = Kernel(
        policy=AccessPolicy({"worker-*": ["clock:now"]}), audit=audit, metrics=metrics
    )
    kernel.install(ClockIntegration())
    kernel.register(Dispatcher("dispatcher", ["worker-1", "worker-2"]))
    kernel.register(Worker("worker-1"), parent="dispatcher")
    kernel.register(Worker("worker-2", flaky=True), parent="dispatcher")
    kernel.register(Collector("collector"))
    return kernel


def tokens_from_environment(environ: Mapping[str, str] | None = None) -> list[ApiToken]:
    """The sign-in tokens set in :data:`TOKEN_VARIABLES`, named after their role."""
    environ = os.environ if environ is None else environ
    return [
        ApiToken(role.value, environ[variable], role)
        for variable, role in TOKEN_VARIABLES.items()
        if environ.get(variable)
    ]


def record_demo(max_ticks: int = 100) -> dict[str, Any]:
    """Run :func:`demo_kernel` until it stops, keeping what the dashboard saw.

    ``states`` holds what ``GET /api/state`` answered before the first tick
    and after each one, ``reports`` what ``POST /api/step`` answered for each
    tick, and ``stop_reason`` why :meth:`Kernel.run` would stop where the
    recording ends. Raises :class:`RuntimeError` if the kernel is still busy
    after ``max_ticks`` ticks.
    """
    kernel = demo_kernel(audit=AuditLog(), metrics=Metrics())
    try:
        with KernelGUI(kernel) as gui:
            states = [gui.state()]
            reports: list[dict[str, Any]] = []
            while True:
                if not any(agent.is_alive for agent in kernel.agents):
                    reason = StopReason.FINISHED
                    break
                if kernel.is_quiescent():
                    reason = StopReason.QUIESCENT
                    break
                if len(reports) == max_ticks:
                    raise RuntimeError(f"the demo kernel is still busy after {max_ticks} ticks")
                reports.append(gui.step(actor=ANONYMOUS))
                states.append(gui.state())
    finally:
        kernel.shutdown()
    return {
        "version": __version__,
        "max_run_ticks": MAX_RUN_TICKS,
        "stop_reason": reason.value,
        "states": states,
        "reports": reports,
    }


def _insert(page: str, anchor: str, text: str, *, before: bool = False) -> str:
    head, found, tail = page.partition(anchor)
    if not found or anchor in tail:
        raise ValueError(f"the dashboard page must contain {anchor!r} exactly once")
    return head + (text + anchor if before else anchor + text) + tail


def replay_page(recording: Mapping[str, Any]) -> str:
    """The dashboard page, playing back ``recording`` from :func:`record_demo`.

    It needs no server: a script in the page answers the dashboard's API calls
    from the recording, and its Content-Security-Policy lets it connect nowhere.
    """
    data = json.dumps(recording, allow_nan=False)
    # Inside <script>, "</script>" or "<!--" in a string would end the element.
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    shim = resources.files(__package__).joinpath("static/replay.js").read_text(encoding="utf-8")
    page = _page().decode("utf-8")
    page = _insert(
        page,
        '<meta charset="utf-8">',
        f'\n<meta http-equiv="Content-Security-Policy" content="{REPLAY_CSP}">',
    )
    return _insert(
        page,
        "<script>",
        f'<script type="application/json" id="titoos-recording">{data}</script>\n'
        f"<script>\n{shim}</script>\n",
        before=True,
    )


def export_demo(directory: str | os.PathLike[str]) -> Path:
    """Write the replay of :func:`record_demo` to ``directory/index.html``."""
    page = replay_page(record_demo())
    target = Path(directory) / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    return target


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m titoos.gui",
        description="Serve the TitoOS dashboard for a demo kernel.",
        epilog=(
            "Sign-in is on when TITOOS_GUI_OPERATOR_TOKEN or TITOOS_GUI_VIEWER_TOKEN "
            "is set; it is required for a --host other than a loopback address. "
            f"{AUDIT_KEY_VARIABLE} keys the --audit-log hash chain."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--allowed-host", action="append", default=[], metavar="NAME",
        help="another Host header name to accept while sign-in is off; repeatable",
    )
    parser.add_argument("--certfile", help="serve HTTPS with this PEM certificate chain")
    parser.add_argument("--keyfile", help="the private key, if not in --certfile")
    parser.add_argument(
        "--audit-log", metavar="PATH", help="append a hash-chained audit trail to PATH"
    )
    parser.add_argument(
        "--insecure", action="store_true",
        help="serve a non-loopback --host without sign-in; only behind an authenticating proxy",
    )
    parser.add_argument(
        "--generate-token", action="store_true", help="print a new random token and exit"
    )
    parser.add_argument(
        "--export", metavar="DIR",
        help="write DIR/index.html, a page that replays the demo without a server, and exit",
    )
    args = parser.parse_args(argv)
    if args.generate_token:
        print(generate_token())
        return
    if args.export is not None:
        print(f"Wrote {export_demo(args.export)}")
        return
    if args.keyfile and not args.certfile:
        parser.error("--keyfile needs --certfile")
    try:
        tokens = tokens_from_environment()
    except ValueError as exc:
        parser.error(str(exc))
    if not tokens and not args.insecure and not _is_loopback(args.host):
        parser.error(
            f"--host {args.host} needs sign-in: set TITOOS_GUI_OPERATOR_TOKEN (and serve "
            "HTTPS with --certfile), or pass --insecure if a proxy in front of the "
            "server authenticates every request"
        )
    ssl_context = None
    if args.certfile:
        ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        # Some Python builds, Ubuntu's among them, leave the oldest TLS version
        # to OpenSSL's settings, which can allow TLS 1.0.
        ssl_context.minimum_version = ssl.TLSVersion.TLSv1_2
        ssl_context.load_cert_chain(args.certfile, args.keyfile)

    audit = None
    if args.audit_log:
        key = os.environ.get(AUDIT_KEY_VARIABLE) or None
        audit = AuditLog(JsonLinesAuditSink(args.audit_log, key=key, fsync=True))
    kernel = demo_kernel(audit=audit, metrics=Metrics())
    previous = None
    try:
        try:
            gui = KernelGUI(
                kernel, args.host, args.port,
                allowed_hosts=args.allowed_host, tokens=tokens,
                ssl_context=ssl_context, insecure=args.insecure,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if threading.current_thread() is threading.main_thread():
            # Stop cleanly under service managers and containers too.
            previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
        with gui:
            sign_in = ", ".join(t.name for t in tokens) or "off"
            print(
                f"TitoOS GUI on {gui.url} (sign-in: {sign_in}) - Ctrl+C to stop", flush=True
            )
            try:
                gui.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        kernel.shutdown()
        if audit is not None:
            audit.close()


if __name__ == "__main__":  # pragma: no cover
    main()
