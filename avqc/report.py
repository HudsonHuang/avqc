"""JSON / HTML / CSV export of a scan.

The HTML report is a single self-contained file (no CDN, no JS framework) so
it can be attached to a paper, a PR or a data-review ticket.  The CSV is the
leaderboard/submission format.
"""

from __future__ import annotations

import csv
import html
import json
import os
from datetime import datetime, timezone
from typing import Dict, List

_FLAG_STYLE = {
    "audio_missing": ("#7f1d1d", "#fee2e2"),
    "decode_error": ("#7f1d1d", "#fee2e2"),
    "silent": ("#7f1d1d", "#fee2e2"),
    "sync_offset_severe": ("#9a3412", "#ffedd5"),
    "sync_offset_large": ("#9a3412", "#ffedd5"),
    "clipping": ("#9a3412", "#ffedd5"),
    "polarity_inverted": ("#9a3412", "#ffedd5"),
    "mono_incompatible": ("#9a3412", "#ffedd5"),
    "dual_mono": ("#854d0e", "#fef9c3"),
    "bandwidth_limited": ("#854d0e", "#fef9c3"),
    "telephone_band": ("#854d0e", "#fef9c3"),
    "narrowband": ("#9a3412", "#ffedd5"),
    "internal_dropout": ("#854d0e", "#fef9c3"),
    "dc_offset": ("#854d0e", "#fef9c3"),
}


def _badge(flag: str) -> str:
    fg, bg = _FLAG_STYLE.get(flag, ("#1e3a8a", "#dbeafe"))
    return (
        f'<span class="badge" style="color:{fg};background:{bg}">'
        f"{html.escape(flag)}</span>"
    )


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def _metric_value(rep: dict, name: str, key: str = "value"):
    metric = rep.get("metrics", {}).get(name, {})
    return metric.get(key)


def _file_row(rep: dict) -> str:
    info = rep.get("info", {})
    flags = "".join(_badge(f) for f in rep.get("flags", []))
    score = rep.get("score")
    score_class = "good" if (score or 0) >= 80 else ("mid" if (score or 0) >= 50 else "bad")
    name = os.path.basename(rep.get("path", ""))
    return f"""
    <tr>
      <td class="name" title="{html.escape(rep.get('path', ''))}">
        <div>{html.escape(name)}</div>
        <div class="sub">{info.get('width', 0)}×{info.get('height', 0)} · {_fmt(info.get('duration_s'), 1)}s</div>
      </td>
      <td><span class="score {score_class}">{_fmt(score, 1)}</span></td>
      <td>{_fmt(rep.get('score_audio'), 1)}</td>
      <td>{_fmt(rep.get('score_av'), 1)}</td>
      <td>{_fmt(_metric_value(rep, 'loudness', 'details'), 0)}</td>
      <td>{_fmt(_metric_value(rep, 'bandwidth'), 0)}</td>
      <td>{_fmt(_metric_value(rep, 'stereo', 'details'), 0)}</td>
      <td>{_fmt(_metric_value(rep, 'sync'), 1)}</td>
      <td class="flags">{flags}</td>
    </tr>"""


def _file_details(rep: dict) -> str:
    metrics = json.dumps(rep.get("metrics", {}), ensure_ascii=False, indent=2)
    path = html.escape(rep.get("path", ""))
    flags = "".join(_badge(f) for f in rep.get("flags", []))
    return f"""
    <details class="file">
      <summary><span class="mono">{path}</span> {flags}</summary>
      <pre>{html.escape(metrics)}</pre>
    </details>"""


def render_html(report: Dict[str, object], title: str = "AVQC report") -> str:
    summary = report.get("summary", {})
    files: List[dict] = report.get("files", [])
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    top_flags = list((summary.get("flag_counts") or {}).items())[:8]
    flag_chips = "".join(
        f'<div class="chip">{_badge(flag)}<b>{count}</b></div>' for flag, count in top_flags
    )
    rows = "\n".join(_file_row(r) for r in files)
    details = "\n".join(_file_details(r) for r in files)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ color-scheme: light; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; color: #111827; background: #f8fafc; }}
main {{ max-width: 1120px; margin: 0 auto; padding: 32px 20px 64px; }}
h1 {{ font-size: 24px; margin: 0 0 4px; }}
.sub {{ color: #6b7280; font-size: 12px; }}
.meta {{ color: #6b7280; margin-bottom: 24px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }}
.card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px 16px; }}
.card .k {{ color: #6b7280; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
.card .v {{ font-size: 24px; font-weight: 650; margin-top: 2px; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 20px; }}
.chip {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 999px; padding: 4px 10px; display: flex; gap: 8px; align-items: center; }}
table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; overflow: hidden; }}
th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #f1f5f9; vertical-align: top; }}
th {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: #6b7280; background: #f9fafb; }}
tr:last-child td {{ border-bottom: none; }}
td.name {{ font-weight: 550; }}
.score {{ display: inline-block; min-width: 46px; text-align: center; border-radius: 6px; padding: 2px 6px; font-weight: 650; }}
.score.good {{ background: #dcfce7; color: #166534; }}
.score.mid {{ background: #fef9c3; color: #854d0e; }}
.score.bad {{ background: #fee2e2; color: #991b1b; }}
.badge {{ display: inline-block; font-size: 11px; padding: 1px 7px; border-radius: 999px; margin: 1px 3px 1px 0; white-space: nowrap; }}
td.flags {{ max-width: 300px; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
details.file {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 8px 12px; margin: 8px 0; }}
details.file summary {{ cursor: pointer; }}
details.file pre {{ overflow: auto; font-size: 11px; background: #f8fafc; padding: 12px; border-radius: 6px; }}
footer {{ color: #9ca3af; font-size: 12px; margin-top: 28px; }}
</style></head>
<body><main>
<h1>{html.escape(title)}</h1>
<div class="meta">avqc {html.escape(str(report.get('version', '')))} · generated {generated} · CPU-only, no pretrained models</div>
<div class="cards">
  <div class="card"><div class="k">Files</div><div class="v">{summary.get('num_files', 0)}</div></div>
  <div class="card"><div class="k">Flagged</div><div class="v">{summary.get('num_flagged', 0)}</div></div>
  <div class="card"><div class="k">Mean score</div><div class="v">{_fmt(summary.get('mean_score'), 1)}</div></div>
  <div class="card"><div class="k">Errors</div><div class="v">{summary.get('num_errors', 0)}</div></div>
</div>
<div class="chips">{flag_chips}</div>
<table>
<thead><tr><th>File</th><th>Score</th><th>Audio</th><th>AV penalty</th><th>LUFS</th><th>Bandwidth</th><th>Stereo dB</th><th>Sync ms</th><th>Flags</th></tr></thead>
<tbody>{rows}</tbody>
</table>
<h2 style="font-size:16px;margin:28px 0 4px">Per-file details</h2>
<p class="sub">Every number is traceable to the metric definition in docs/methodology.md.</p>
{details}
<footer>avqc · audio-video quality control · https://github.com/example/avqc</footer>
</main></body></html>"""


def write_json(report: Dict[str, object], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return path


def write_csv(report: Dict[str, object], path: str) -> str:
    """One row per file: the submission / leaderboard format."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    files = report.get("files", [])
    fields = [
        "path", "score", "score_audio", "score_audio_pair", "score_av",
        "duration_s", "has_video", "has_audio",
        "lufs", "true_peak_dbtp", "bandwidth_hz", "ild_db", "icc",
        "mono_sum_loss_db", "clip_ratio", "sync_offset_ms", "sync_confidence",
        "pair_flags", "flags",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rep in files:
            info = rep.get("info", {})
            loud = rep.get("metrics", {}).get("loudness", {}).get("details", {})
            band = rep.get("metrics", {}).get("bandwidth", {})
            stereo = rep.get("metrics", {}).get("stereo", {}).get("details", {})
            phase = rep.get("metrics", {}).get("phase", {}).get("details", {})
            art = rep.get("metrics", {}).get("artifacts", {}).get("details", {})
            sync = rep.get("metrics", {}).get("sync", {})
            writer.writerow({
                "path": rep.get("path"),
                "score": rep.get("score"),
                "score_audio": rep.get("score_audio"),
                "score_audio_pair": rep.get("score_audio_pair"),
                "score_av": rep.get("score_av"),
                "duration_s": info.get("duration_s"),
                "has_video": info.get("has_video"),
                "has_audio": info.get("has_audio"),
                "lufs": loud.get("integrated_lufs"),
                "true_peak_dbtp": loud.get("true_peak_dbtp"),
                "bandwidth_hz": band.get("value"),
                "ild_db": stereo.get("ild_db"),
                "icc": stereo.get("icc"),
                "mono_sum_loss_db": phase.get("mono_sum_loss_db"),
                "clip_ratio": (art.get("clipping") or {}).get("clip_ratio"),
                "sync_offset_ms": sync.get("value"),
                "sync_confidence": (sync.get("details") or {}).get("confidence"),
                "pair_flags": ",".join(rep.get("pair_flags", [])),
                "flags": ",".join(rep.get("flags", [])),
            })
    return path


def write_report(report: Dict[str, object], out_dir: str, title: str = "AVQC report") -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    json_path = write_json(report, os.path.join(out_dir, "report.json"))
    csv_path = write_csv(report, os.path.join(out_dir, "files.csv"))
    html_path = os.path.join(out_dir, "index.html")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(render_html(report, title=title))
    return {"json": json_path, "csv": csv_path, "html": html_path}
