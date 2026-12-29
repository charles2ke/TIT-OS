"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.join(__dirname, "..", "titoos", "gui", "static");

class Element {
  constructor() {
    this.children = [];
    this.style = {};
    this.dataset = {};
    this.checked = true;
    this.textContent = "";
  }
  append(...children) { this.children.push(...children); }
  prepend(...children) { this.children.unshift(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute() {}
  addEventListener() {}
  reset() {}
  focus() {}
}

function documentStub(recording) {
  const elements = new Map();
  return {
    body: new Element(),
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element());
      if (id === "titoos-recording") elements.get(id).textContent = JSON.stringify(recording);
      return elements.get(id);
    },
    createElement() { return new Element(); },
  };
}

async function replay() {
  const approval = { id: "request", agent: "agent" };
  const recording = {
    states: [{ tick: 0 }, { tick: 1, approvals: [approval] }, { tick: 2, approvals: [] }],
    reports: [{ tick: 1 }, { tick: 2 }],
    stop_reason: "quiescent",
    max_run_ticks: 2,
    version: "test",
  };
  const window = {};
  const document = documentStub(recording);
  vm.runInNewContext(fs.readFileSync(path.join(root, "replay.js"), "utf8"), {
    window, document, Response,
  });
  const getApprovals = async () => (await window.fetch("/api/approvals")).json();
  assert.deepEqual(await getApprovals(), { approvals: [] });
  await window.fetch("/api/step", { method: "POST" });
  assert.deepEqual(await getApprovals(), { approvals: [approval] });
  await window.fetch("/api/run", { method: "POST", body: '{"max_ticks":1}' });
  assert.deepEqual(await getApprovals(), { approvals: [] });
}

async function dashboard() {
  const document = documentStub();
  let interval;
  let stateRequests = 0;
  let approvals = [];
  const fetch = async (url) => {
    if (url === "/api/whoami") {
      return new Response(JSON.stringify({ role: "operator", name: "test", auth: false }));
    }
    if (url === "/api/state") {
      stateRequests++;
      return new Promise(() => {}); // The GUI run owns the state lock.
    }
    assert.equal(url, "/api/approvals");
    return new Response(JSON.stringify({ approvals }));
  };
  const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
  const script = html.split("<script>")[1].split("</script>")[0];
  vm.runInNewContext(script, {
    document, fetch, sessionStorage: { getItem: () => null },
    setInterval: (callback) => { interval = callback; },
  });
  const flush = () => new Promise((resolve) => setImmediate(resolve));
  await flush();
  assert.equal(stateRequests, 1);
  assert.equal(document.getElementById("approvals").children[0].textContent,
    "Nothing is waiting for approval.");

  approvals = [{ id: "request", agent: "deployer", key: "deploy", details: {} }];
  interval();
  await flush();
  const item = document.getElementById("approvals").children[0];
  assert.equal(item.children[0].textContent, "deployer");
  assert.equal(item.children[2].textContent, "deploy");
  assert.equal(stateRequests, 1); // No accumulation of blocked state requests.
}

(process.argv[2] === "replay" ? replay() : dashboard()).catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
