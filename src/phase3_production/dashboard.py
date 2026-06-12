"""
Phase 3.2 — FastAPI dashboard for the NBA prediction model.

Endpoints:
  GET /               — HTML dashboard (predictions, accuracy chart, scheduler status)
  GET /api/predictions — current predictions JSON
  GET /api/accuracy    — cumulative + rolling accuracy JSON
  GET /api/status      — scheduler last-run status JSON

Usage:
  python main.py --dashboard           # start on port 8000
  python main.py --dashboard --port 9000
"""

import json
import os
from datetime import datetime
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from src import config

app = FastAPI(title="NBA Prediction Model", docs_url=None, redoc_url=None)

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _read_predictions() -> list[dict]:
    """Load predictions_latest.csv → list of dicts."""
    try:
        import pandas as pd
        path = os.path.join(config.CHECKPOINTS_DIR, "predictions_latest.csv")
        if not os.path.isfile(path):
            return []
        df = pd.read_csv(path)
        df["game_date"] = df["game_date"].astype(str)
        if "P_home_win" in df.columns:
            df["P_home_win"] = df["P_home_win"].round(4)
        return df.to_dict(orient="records")
    except Exception:
        return []


def _read_accuracy() -> dict[str, Any]:
    """
    Return cumulative accuracy from evaluate_predictions + rolling 30-game.
    Falls back to empty stats if no data yet.
    """
    try:
        from src.phase2_continuous.evaluator import evaluate_predictions
        from src.phase1_build.runner import PREDICTIONS_PATH
        result = evaluate_predictions(PREDICTIONS_PATH)
        accuracy = result.get("accuracy")
        total = result.get("total", 0)
        correct = result.get("correct", 0)
        results = result.get("results", [])

        rolling_acc = None
        if len(results) >= 30:
            last_30 = results[-30:]
            rolling_acc = round(sum(1 for r in last_30 if r.get("correct")) / 30, 4)

        # Build per-date accuracy series for chart
        date_series: list[dict] = []
        running_correct = 0
        for i, r in enumerate(results):
            if r.get("correct"):
                running_correct += 1
            date_series.append({
                "game_date": r.get("game_date", ""),
                "cumulative_acc": round(running_correct / (i + 1), 4),
            })

        return {
            "accuracy": round(accuracy, 4) if accuracy is not None else None,
            "total": total,
            "correct": correct,
            "rolling_30": rolling_acc,
            "series": date_series,
        }
    except Exception:
        return {"accuracy": None, "total": 0, "correct": 0, "rolling_30": None, "series": []}


def _read_status() -> dict[str, Any]:
    """Load scheduler_status.json."""
    status_file = os.path.join(config.CHECKPOINTS_DIR, "scheduler_status.json")
    try:
        if os.path.isfile(status_file):
            with open(status_file) as f:
                return json.load(f)
    except Exception:
        pass
    return {}


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.get("/api/predictions", response_class=JSONResponse)
def api_predictions():
    return _read_predictions()


@app.get("/api/accuracy", response_class=JSONResponse)
def api_accuracy():
    return _read_accuracy()


@app.get("/api/status", response_class=JSONResponse)
def api_status():
    return _read_status()


# ---------------------------------------------------------------------------
# HTML dashboard
# ---------------------------------------------------------------------------

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NBA Prediction Model</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --green: #4ade80; --red: #f87171; --yellow: #fbbf24;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: system-ui, sans-serif; padding: 24px; }
  h1 { font-size: 1.5rem; font-weight: 700; color: var(--accent); margin-bottom: 4px; }
  .subtitle { color: var(--muted); font-size: 0.85rem; margin-bottom: 24px; }
  .grid3 { display: grid; grid-template-columns: repeat(3,1fr); gap: 16px; margin-bottom: 24px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px; }
  .stat-label { font-size: 0.75rem; text-transform: uppercase; color: var(--muted); letter-spacing: .05em; }
  .stat-value { font-size: 2rem; font-weight: 700; margin-top: 6px; }
  .stat-sub { font-size: 0.8rem; color: var(--muted); margin-top: 4px; }
  .section-title { font-size: 1rem; font-weight: 600; color: var(--accent); margin-bottom: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
  th { text-align: left; padding: 8px 12px; color: var(--muted); font-weight: 500;
       font-size: 0.75rem; text-transform: uppercase; border-bottom: 1px solid var(--border); }
  td { padding: 10px 12px; border-bottom: 1px solid var(--border); }
  tr:last-child td { border-bottom: none; }
  .winner { font-weight: 600; color: var(--green); }
  .prob-bar { display: flex; align-items: center; gap: 8px; }
  .bar-outer { flex: 1; background: var(--border); border-radius: 4px; height: 6px; }
  .bar-inner { background: var(--accent); border-radius: 4px; height: 6px; }
  .chart-wrap { position: relative; height: 220px; }
  .status-grid { display: grid; grid-template-columns: repeat(2,1fr); gap: 12px; }
  .status-item { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px; }
  .status-name { font-size: 0.75rem; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
  .status-time { font-size: 0.85rem; color: var(--text); }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
  .dot-ok { background: var(--green); }
  .dot-err { background: var(--red); }
  .dot-na { background: var(--muted); }
  .mb24 { margin-bottom: 24px; }
  .empty { color: var(--muted); font-size: 0.85rem; padding: 20px 0; }
  @media(max-width:700px){ .grid3{grid-template-columns:1fr;} .status-grid{grid-template-columns:1fr;} }
</style>
</head>
<body>
<h1>NBA Prediction Model</h1>
<p class="subtitle" id="ts">Loading…</p>

<!-- Stat cards -->
<div class="grid3">
  <div class="card">
    <div class="stat-label">Cumulative Accuracy</div>
    <div class="stat-value" id="cum-acc">—</div>
    <div class="stat-sub" id="cum-sub">—</div>
  </div>
  <div class="card">
    <div class="stat-label">Rolling 30-Game</div>
    <div class="stat-value" id="roll-acc">—</div>
    <div class="stat-sub" id="roll-sub">—</div>
  </div>
  <div class="card">
    <div class="stat-label">Predictions on File</div>
    <div class="stat-value" id="pred-count">—</div>
    <div class="stat-sub" id="pred-date">—</div>
  </div>
</div>

<!-- Accuracy chart -->
<div class="card mb24">
  <div class="section-title">Cumulative Accuracy Over Time</div>
  <div class="chart-wrap">
    <canvas id="accChart"></canvas>
  </div>
</div>

<!-- Predictions table -->
<div class="card mb24">
  <div class="section-title">Current Predictions</div>
  <div id="pred-table-wrap">
    <p class="empty">Loading predictions…</p>
  </div>
</div>

<!-- Scheduler status -->
<div class="card">
  <div class="section-title">Scheduler Status</div>
  <div class="status-grid" id="sched-grid">
    <p class="empty">No scheduler status yet. Start with <code>python main.py --scheduler</code></p>
  </div>
</div>

<script>
const fmt = v => v != null ? (v * 100).toFixed(1) + '%' : '—';

async function load() {
  document.getElementById('ts').textContent = 'Last refreshed: ' + new Date().toLocaleString();

  // Accuracy
  try {
    const acc = await fetch('/api/accuracy').then(r => r.json());
    document.getElementById('cum-acc').textContent = fmt(acc.accuracy);
    document.getElementById('cum-sub').textContent = acc.total > 0
      ? acc.correct + '/' + acc.total + ' games evaluated'
      : 'No evaluated games yet';
    const ra = acc.rolling_30;
    document.getElementById('roll-acc').textContent = fmt(ra);
    document.getElementById('roll-acc').style.color =
      ra == null ? 'var(--muted)' : ra >= 0.65 ? 'var(--green)' : 'var(--red)';
    document.getElementById('roll-sub').textContent =
      ra != null ? 'last 30 games' : 'need 30+ evaluated games';

    // Chart
    const series = acc.series || [];
    if (series.length > 0) {
      const ctx = document.getElementById('accChart').getContext('2d');
      new Chart(ctx, {
        type: 'line',
        data: {
          labels: series.map(s => s.game_date),
          datasets: [{
            label: 'Cumulative Accuracy',
            data: series.map(s => (s.cumulative_acc * 100).toFixed(1)),
            borderColor: '#38bdf8',
            backgroundColor: 'rgba(56,189,248,0.08)',
            borderWidth: 2,
            pointRadius: series.length > 50 ? 0 : 3,
            fill: true,
            tension: 0.3,
          }]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: '#94a3b8', maxTicksLimit: 8, font:{size:11} }, grid: { color: '#334155' } },
            y: { min: 0, max: 100, ticks: { color: '#94a3b8', callback: v => v + '%', font:{size:11} }, grid: { color: '#334155' } }
          }
        }
      });
    } else {
      document.getElementById('accChart').parentElement.innerHTML = '<p class="empty">No evaluated games yet — accuracy chart will appear after first evaluation.</p>';
    }
  } catch(e) {
    document.getElementById('cum-acc').textContent = 'Error';
  }

  // Predictions
  try {
    const preds = await fetch('/api/predictions').then(r => r.json());
    document.getElementById('pred-count').textContent = preds.length;
    if (preds.length > 0) {
      const dates = [...new Set(preds.map(p => p.game_date))].sort();
      document.getElementById('pred-date').textContent =
        dates.length === 1 ? dates[0] : dates[0] + ' – ' + dates[dates.length-1];
      const hasSpread = preds.some(p => p.predicted_margin != null);
      const rows = preds.map(p => {
        const prob = parseFloat(p.P_home_win) || 0.5;
        const pct = Math.round(prob * 100);
        const winner = p.predicted_winner || '';
        const home = p.home || '';
        const away = p.away || '';
        const homeWin = winner === home;
        const margin = p.predicted_margin;
        const total = p.predicted_total;
        const spreadCell = hasSpread
          ? `<td style="font-size:.85rem">${margin != null ? (margin >= 0 ? home + ' -' + Math.abs(margin).toFixed(1) : away + ' -' + Math.abs(margin).toFixed(1)) : '—'}</td>` +
            `<td style="font-size:.85rem;color:var(--muted)">${total != null ? 'O/U ' + (+total).toFixed(1) : '—'}</td>`
          : '';
        return `<tr>
          <td>${p.game_date}</td>
          <td>${away} <span style="color:var(--muted)">@</span> ${home}</td>
          <td class="winner">${winner}</td>
          <td>
            <div class="prob-bar">
              <span style="min-width:36px;font-size:.8rem;color:var(--muted)">${pct}%</span>
              <div class="bar-outer"><div class="bar-inner" style="width:${homeWin?pct:100-pct}%"></div></div>
            </div>
          </td>
          ${spreadCell}
        </tr>`;
      }).join('');
      const spreadHeaders = hasSpread ? '<th>Spread</th><th>O/U</th>' : '';
      document.getElementById('pred-table-wrap').innerHTML = `
        <table>
          <thead><tr><th>Date</th><th>Matchup</th><th>Predicted Winner</th><th>Home Win Prob</th>${spreadHeaders}</tr></thead>
          <tbody>${rows}</tbody>
        </table>`;
    } else {
      document.getElementById('pred-count').textContent = '0';
      document.getElementById('pred-date').textContent = 'no predictions on file';
      document.getElementById('pred-table-wrap').innerHTML = '<p class="empty">No predictions file found. Run <code>python main.py --cycle</code> to generate predictions.</p>';
    }
  } catch(e) {
    document.getElementById('pred-table-wrap').innerHTML = '<p class="empty">Error loading predictions.</p>';
  }

  // Scheduler status
  try {
    const status = await fetch('/api/status').then(r => r.json());
    const jobs = ['ingest','evaluate','predict','weekly_retrain'];
    const labels = {ingest:'Ingest (10am)',evaluate:'Evaluate (8am)',predict:'Predict (5pm)',weekly_retrain:'Weekly Retrain (Sun 3am)'};
    const items = jobs.map(j => {
      const s = status[j];
      if (!s) return `<div class="status-item"><div class="status-name">${labels[j]}</div><div class="status-time"><span class="dot dot-na"></span>Never run</div></div>`;
      const dotClass = s.success ? 'dot-ok' : 'dot-err';
      const detail = s.detail ? `<div style="font-size:.75rem;color:var(--muted);margin-top:4px">${s.detail.slice(0,80)}</div>` : '';
      return `<div class="status-item">
        <div class="status-name">${labels[j]}</div>
        <div class="status-time"><span class="dot ${dotClass}"></span>${s.last_run}</div>
        ${detail}
      </div>`;
    });
    if (Object.keys(status).length > 0) {
      document.getElementById('sched-grid').innerHTML = items.join('');
    }
  } catch(e) {}
}

load();
setInterval(load, 60000); // refresh every 60s
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(_HTML)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_dashboard(port: int = 8000, host: str = "127.0.0.1") -> None:
    """Start the FastAPI dashboard server (blocking)."""
    import uvicorn
    import logging
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    print(f"\nNBA Dashboard running at http://{host}:{port}/")
    print("Press Ctrl+C to stop.\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
