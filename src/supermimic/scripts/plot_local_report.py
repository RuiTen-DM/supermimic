"""Generate a zero-dependency standalone interactive HTML dashboard from metrics.jsonl."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys


def generate_html_report(run_dir: Path) -> Path:
  jsonl_path = run_dir / "metrics.jsonl"
  if not jsonl_path.exists():
    raise FileNotFoundError(f"No metrics.jsonl found in {run_dir}")

  rows = [
    json.loads(line)
    for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
  ]
  cfg_path = run_dir / "run_config.json"
  run_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
  eval_path = run_dir / "eval_summary.json"
  eval_cfg = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}

  videos = sorted(run_dir.glob("*.mp4"))
  size_tag = run_cfg.get("model_size") or eval_cfg.get("model_size") or "v1"
  params_m = (
    round(run_cfg["actor_params"] / 1e6, 3)
    if "actor_params" in run_cfg
    else eval_cfg.get("actor_params_millions", "")
  )
  title = html.escape(f"{run_cfg.get('task_id', run_dir.name)} [{size_tag} {params_m}M]")
  data_json = json.dumps(rows)
  eval_json = json.dumps(eval_cfg, indent=2)

  video_cards = ""
  if videos:
    v_items = "".join(
      f'<div style="flex:1;min-width:340px;"><div style="font-size:13px;color:#94a3b8;margin-bottom:6px;">{html.escape(v.name)}</div>'
      f'<video controls autoplay loop muted style="width:100%;max-width:780px;border-radius:8px;border:1px solid #334155;">'
      f'<source src="{html.escape(v.name)}" type="video/mp4"></video></div>'
      for v in videos
    )
    video_cards = (
      '<div class="card"><h2>Headless EGL Rollout Videos</h2>'
      f'<div style="display:flex;flex-wrap:wrap;gap:16px;">{v_items}</div></div>'
    )

  page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>SuperMimic Local Report — {title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }}
  h1 {{ margin:0 0 8px 0; font-size:22px; color:#f8fafc; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:16px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; margin-bottom:16px; }}
  .card h2 {{ margin:0 0 10px 0; font-size:14px; color:#38bdf8; }}
  canvas {{ width:100%; height:210px; background:#0b1120; border-radius:6px; }}
  pre {{ background:#0b1120; padding:12px; border-radius:6px; overflow:auto; font-size:12px; color:#a5f3fc; }}
</style>
</head>
<body>
  <h1>SuperMimic Local Training Report — {title}</h1>
  <div class="sub">Dir: {html.escape(str(run_dir))} | Logged points: {len(rows)} (100% offline, zero SSH tunnel needed)</div>
  {video_cards}
  {"<div class='card'><h2>Evaluation Summary</h2><pre>" + html.escape(eval_json) + "</pre></div>" if eval_cfg else ""}
  <div class="grid" id="charts"></div>
<script>
const ROWS = {data_json};
const KEYS = [
  "Train/mean_reward",
  "Train/mean_episode_length",
  "Policy/reward",
  "Loss/state",
  "Loss/joint_pos",
  "Loss/root_pos",
  "Episode/Metrics/twist/error_vel_xy",
  "Episode/Curriculum/terrain_levels/mean",
  "Episode/Curriculum/terrain_levels/pillars",
  "Episode/Curriculum/terrain_levels/stairs_with_pillars",
  "Perf/total_fps"
];
const container = document.getElementById("charts");
KEYS.forEach(key => {{
  const pts = ROWS.filter(r => typeof r[key] === "number").map(r => [r.tot_timesteps || r.step, r[key]]);
  if (!pts.length) return;
  const card = document.createElement("div");
  card.className = "card";
  const lastVal = pts[pts.length - 1][1];
  card.innerHTML = `<h2>${{key}} <span style="float:right;color:#f8fafc">${{lastVal.toFixed(4)}}</span></h2><canvas width="520" height="210"></canvas>`;
  container.appendChild(card);
  const cv = card.querySelector("canvas");
  const ctx = cv.getContext("2d");
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const xmin = Math.min(...xs), xmax = Math.max(...xs) || 1;
  let ymin = Math.min(...ys), ymax = Math.max(...ys);
  if (ymax - ymin < 1e-8) {{ ymax += 1; ymin -= 1; }}
  const padL = 52, padR = 14, padT = 14, padB = 26;
  const W = cv.width - padL - padR, H = cv.height - padT - padB;
  ctx.strokeStyle = "#334155"; ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {{
    const y = padT + (H * i) / 3;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + W, y); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "11px monospace";
    const val = ymax - ((ymax - ymin) * i) / 3;
    ctx.fillText(val.toFixed(3), 4, y + 4);
  }}
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach(([x, y], idx) => {{
    const px = padL + ((x - xmin) / (xmax - xmin || 1)) * W;
    const py = padT + (1 - (y - ymin) / (ymax - ymin)) * H;
    if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }});
  ctx.stroke();
  ctx.fillStyle = "#64748b"; ctx.font = "11px monospace";
  ctx.fillText("steps: " + xmin + " → " + xmax, padL, cv.height - 6);
}});
</script>
</body>
</html>"""

  out_html = run_dir / "report.html"
  out_html.write_text(page, encoding="utf-8")
  return out_html


def main() -> None:
  target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("remote_logs/checkpoints")
  if target.is_file() and target.name == "metrics.jsonl":
    dirs = [target.parent]
  elif (target / "metrics.jsonl").exists():
    dirs = [target]
  else:
    dirs = sorted(p.parent for p in target.rglob("metrics.jsonl"))
  if not dirs:
    raise SystemExit(f"No metrics.jsonl found under {target}")
  for d in dirs:
    out = generate_html_report(d)
    print(f"[INFO] Generated offline HTML dashboard -> {out}")


if __name__ == "__main__":
  main()
