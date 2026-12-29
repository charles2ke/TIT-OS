// Answers the dashboard's API calls from a recording, so the page works as a
// static file such as the GitHub Pages demo. `python -m titoos.gui --export`
// puts this script and the recording in the page: what GET /api/state answered
// before the first tick and after each one, and what POST /api/step answered
// for each tick. Step and Run move through those ticks; nothing reaches a server.
"use strict";
(() => {
  const recording = JSON.parse(document.getElementById("titoos-recording").textContent);
  const { states, reports } = recording;
  let ticks = 0;
  // Like the kernel's stop reason: only Run sets it.
  let stopReason = null;

  const reply = (status, data) => new Response(JSON.stringify(data), {
    status, headers: { "Content-Type": "application/json; charset=utf-8" },
  });

  function step() {
    if (ticks === reports.length) {
      return reply(409, {
        error: `The recording ends at tick ${states[ticks].tick} (${recording.stop_reason}). ` +
          "Reload the page to replay it.",
      });
    }
    return reply(200, reports[ticks++]);
  }

  // Checks max_ticks as the server does, and stops where Kernel.run would.
  // JSON writes integers from 1e21 up with an exponent, which Python reads as
  // a float, so the server calls those not integers too.
  function run(body) {
    const max = body.max_ticks === undefined ? 100 : body.max_ticks;
    if (!Number.isInteger(max) || Math.abs(max) >= 1e21) {
      return reply(400, { error: "max_ticks must be an integer" });
    }
    if (max < 0 || max > recording.max_run_ticks) {
      return reply(400, { error: `max_ticks must be between 0 and ${recording.max_run_ticks}` });
    }
    const ran = reports.slice(ticks, ticks + max);
    ticks += ran.length;
    stopReason = ticks === reports.length ? recording.stop_reason : "max_ticks";
    return reply(200, { reports: ran, stop_reason: stopReason });
  }

  const routes = {
    "GET /api/whoami": () => reply(200, { name: "anonymous", role: "operator", auth: false }),
    "GET /api/state": () => reply(200, { ...states[ticks], stop_reason: stopReason }),
    "GET /api/approvals": () => reply(200, { approvals: states[ticks].approvals || [] }),
    "POST /api/step": step,
    "POST /api/run": run,
  };

  window.fetch = async (path, init = {}) => {
    const route = routes[`${init.method || "GET"} ${path}`];
    if (!route) return reply(404, { error: "not part of this recording" });
    return route(init.body ? JSON.parse(init.body) : {});
  };

  // A recording cannot take new messages, so the page says what it is instead.
  document.getElementById("send-form").hidden = true;
  const banner = document.createElement("p");
  banner.setAttribute("role", "note");
  banner.style.cssText = "margin: 0; padding: 10px 20px; background: #082f49; border-bottom: 1px solid #0369a1;";
  const title = document.createElement("b");
  title.textContent = "Recorded demo. ";
  const command = document.createElement("code");
  command.textContent = "python -m titoos.gui";
  banner.append(
    title,
    "This page replays the demo kernel that ", command,
    ` serves, recorded with TitoOS ${recording.version}. Step and Run move through its ` +
      `${reports.length} ticks; reload to start over. Run that command yourself for a live ` +
      "kernel you can also send messages to.",
  );
  document.body.prepend(banner);
})();
