"""Local web page showing a Kev run while it trains, from the files synced to <live dir>:
train_loss.jsonl, val_loss.jsonl, hyperparameters.json and the run log (<name>.log).

    python3 GameTox/kev_scripts/dashboard.py GameTox/runs/gametox-kev4b-v1/live
    # then open http://127.0.0.1:8765

Standard library only; the page loads Chart.js from cdnjs and refreshes every 30 seconds. Binds to 127.0.0.1.
"""
import argparse
import json
import math
import re
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kev Training Monitor</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root { --bg: #fafaf9; --card: #ffffff; --text: #1c1917; --muted: #78716c; --line: #e7e5e4; --accent: #2563eb; --warn: #b45309; }
  @media (prefers-color-scheme: dark) { :root { --bg: #1c1917; --card: #292524; --text: #f5f5f4; --muted: #a8a29e; --line: #44403c; --accent: #60a5fa; --warn: #fbbf24; } }
  body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.45 -apple-system, system-ui, sans-serif; }
  main { max-width: 1100px; margin: 0 auto; padding: 20px 16px 40px; }
  h1 { font-size: 20px; margin: 0 0 4px; } .sub { color: var(--muted); margin-bottom: 18px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; }
  .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
  .value { font-size: 20px; font-weight: 600; margin-top: 2px; } .small { color: var(--muted); font-size: 13px; }
  .bar { height: 8px; background: var(--line); border-radius: 4px; margin-top: 8px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--accent); width: 0; }
  .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }
  .stale { color: var(--warn); }
</style></head>
<body><main>
  <h1 id="title">Kev training monitor</h1>
  <div class="sub" id="sub">Loading…</div>
  <div class="grid">
    <div class="card"><div class="label">Stage</div><div class="value" id="stage">-</div><div class="small" id="stage_at"></div></div>
    <div class="card"><div class="label">Started</div><div class="value" id="started">-</div><div class="small" id="elapsed"></div></div>
    <div class="card"><div class="label">Examples seen</div><div class="value" id="seen">-</div><div class="small" id="steps"></div>
      <div class="bar"><div id="bar"></div></div></div>
    <div class="card"><div class="label">Estimated finish (training)</div><div class="value" id="eta">-</div><div class="small" id="speed"></div></div>
    <div class="card"><div class="label">Validation loss</div><div class="value" id="val">-</div><div class="small" id="val_best"></div></div>
    <div class="card"><div class="label">Last update</div><div class="value" id="updated">-</div><div class="small" id="cost"></div></div>
  </div>
  <div class="charts">
    <div class="card"><div class="label">Loss (cross-entropy)</div><canvas id="loss"></canvas></div>
    <div class="card"><div class="label">Validation accuracy (raw, threshold 0.5)</div><canvas id="acc"></canvas></div>
  </div>
</main>
<script>
const WINDOW = 50;
function ma(v, w) { let out = [], s = 0, q = []; for (const x of v) { q.push(x); s += x; if (q.length > w) s -= q.shift(); out.push(s / q.length); } return out; }
function fmtDur(s) { if (s == null) return "-"; s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); return h ? `${h} h ${m} min` : `${m} min`; }
function fmtTime(t) { return t ? new Date(t * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "-"; }
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let lossChart, accChart;
function charts() {
  const common = { animation: false, parsing: false, scales: { x: { type: "linear", title: { display: true, text: "optimizer step" } } }, plugins: { legend: { labels: { boxWidth: 12 } } } };
  lossChart = new Chart(document.getElementById("loss"), { type: "line", data: { datasets: [
    { label: "train, per step", data: [], borderColor: "rgba(37,99,235,.18)", pointRadius: 0, borderWidth: 1 },
    { label: `train (${WINDOW}-step avg)`, data: [], borderColor: "#2563eb", pointRadius: 0, borderWidth: 2 },
    { label: `train, GameTox only (${WINDOW}-step avg)`, data: [], borderColor: "#16a34a", pointRadius: 0, borderWidth: 2 },
    { label: "validation", data: [], borderColor: "#dc2626", backgroundColor: "#dc2626", pointRadius: 4, borderWidth: 2 } ] }, options: common });
  accChart = new Chart(document.getElementById("acc"), { type: "line", data: { datasets: [
    { label: "validation accuracy", data: [], borderColor: "#dc2626", backgroundColor: "#dc2626", pointRadius: 4 } ] }, options: common });
}
async function refresh() {
  let d; try { d = await (await fetch("data.json", {cache: "no-store"})).json(); } catch (e) { document.getElementById("sub").textContent = "Dashboard server not reachable"; return; }
  document.getElementById("title").textContent = d.name;
  document.getElementById("sub").textContent = `${d.init_from} · ${d.training} · page refreshed ${new Date().toLocaleTimeString()}`;
  document.getElementById("stage").textContent = d.stage || "-";
  document.getElementById("stage_at").textContent = d.stage_at ? `since ${d.stage_at}` : "";
  document.getElementById("started").textContent = d.started ? new Date(d.started * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"}) : "-";
  document.getElementById("elapsed").textContent = d.started ? `${fmtDur(d.now - d.started)} ago` : "";
  document.getElementById("seen").textContent = `${d.seen.toLocaleString()} / ${d.total.toLocaleString()}`;
  document.getElementById("steps").textContent = `step ${d.step.toLocaleString()} of ${d.total_steps.toLocaleString()} (${(100 * d.step / d.total_steps).toFixed(1)}%) · lr ${d.lr != null ? d.lr.toExponential(2) : "-"}`;
  document.getElementById("bar").style.width = `${Math.min(100, 100 * d.step / d.total_steps)}%`;
  document.getElementById("eta").textContent = d.eta ? fmtTime(d.eta) : (d.step >= d.total_steps ? "done" : "-");
  document.getElementById("speed").textContent = d.sec_per_step ? `${d.sec_per_step.toFixed(2)} s/step · ${fmtDur(d.eta ? d.eta - d.now : null)} left` : "";
  const v = d.val.at(-1);
  document.getElementById("val").textContent = v ? `${v.loss.toFixed(4)} · acc ${(100 * v.accuracy).toFixed(1)}%` : "-";
  document.getElementById("val_best").textContent = d.val_best ? `best ${d.val_best.loss.toFixed(4)} at step ${d.val_best.step} · ${d.val.length} checks` : "";
  const age = d.updated ? d.now - d.updated : null, upd = document.getElementById("updated");
  upd.textContent = d.updated ? `${fmtDur(age)} ago` : "-"; upd.className = "value" + (age > 600 && d.stage === "training" ? " stale" : "");
  document.getElementById("cost").textContent = d.cost != null ? `≈ $${d.cost.toFixed(2)} since training started ($${d.hourly}/h)` : "";
  const t = d.train, losses = t.map(r => r.loss), g = t.filter(r => r.loss_gametox != null);
  lossChart.data.datasets[0].data = t.map(r => ({x: r.step, y: r.loss}));
  lossChart.data.datasets[1].data = ma(losses, WINDOW).map((y, i) => ({x: t[i].step, y}));
  lossChart.data.datasets[2].data = ma(g.map(r => r.loss_gametox), WINDOW).map((y, i) => ({x: g[i].step, y}));
  lossChart.data.datasets[3].data = d.val.map(r => ({x: r.step, y: r.loss}));
  accChart.data.datasets[0].data = d.val.map(r => ({x: r.step, y: r.accuracy}));
  lossChart.update(); accChart.update();
}
charts(); refresh(); setInterval(refresh, 30000);
</script></body></html>
"""


def read_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: pass   # a line still being copied
    return rows


def snapshot(live, hourly):
    train, val = read_jsonl(live / "train_loss.jsonl"), read_jsonl(live / "val_loss.jsonl")
    hyper = json.loads((live / "hyperparameters.json").read_text()) if (live / "hyperparameters.json").exists() else {}
    t = hyper.get("training", {})
    total = hyper.get("data", {}).get("train", {}).get("records", 0) + (t.get("replay_records") or 0)
    effective = t.get("effective_batch") or 8
    total_steps = math.ceil(total / effective) if total else 0
    if t.get("max_steps"): total_steps = min(total_steps, t["max_steps"])
    started = None
    if hyper.get("started"):   # "YYYY-MM-DD HH:MM:SS UTC" on the instance
        try: started = datetime.strptime(hyper["started"].rsplit(" ", 1)[0], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        except ValueError: started = None
    # the run log's stage lines: "=== HH:MM:SS <stage>" (instance clock, UTC)
    stage, stage_at = None, None
    logs = sorted(live.glob("*.log"))
    if logs:
        for line in logs[0].read_text(errors="replace").splitlines():
            m = re.match(r"=== (\d\d:\d\d:\d\d) (.*)", line)
            if m: stage_at, stage = m.group(1) + " UTC", m.group(2).split(" (")[0]
    stage = {"train": "training", "done": "done"}.get(stage, stage)
    step = train[-1]["step"] if train else 0
    recent = [r["seconds"] for r in train[-100:]]
    sec_per_step = sum(recent) / len(recent) if recent else None
    updated = (live / "train_loss.jsonl").stat().st_mtime if (live / "train_loss.jsonl").exists() else None
    eta = updated + sec_per_step * (total_steps - step) if sec_per_step and step < total_steps and updated else None
    now = time.time()
    return {"name": hyper.get("experiment", live.parent.name), "init_from": hyper.get("init_from", ""),
            "training": f"{t.get('epochs')} epoch · lr {t.get('lr')} · batch {t.get('batch')}×{t.get('accum')} · replay {t.get('replay_records')}" if t else "",
            "started": started, "started_label": hyper.get("started"), "now": now, "stage": stage, "stage_at": stage_at,
            "seen": round(sum(r["records"] for r in train)), "total": total, "step": step, "total_steps": total_steps,
            "lr": train[-1]["lr"] if train else None, "sec_per_step": sec_per_step, "eta": eta, "updated": updated,
            "cost": (now - started) / 3600 * hourly if started else None, "hourly": hourly,
            "train": [{k: r.get(k) for k in ("step", "loss", "loss_gametox")} for r in train],
            "val": val, "val_best": min(val, key=lambda r: r["loss"]) if val else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("live", type=Path, help="folder the sync job copies the run's files into")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--hourly", type=float, default=1.861, help="instance price per hour, for the cost estimate")
    a = ap.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/data.json"):
                body, kind = json.dumps(snapshot(a.live, a.hourly)).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                body, kind = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404); return
            self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *args): pass

    print(f"Kev training monitor for {a.live} at http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
