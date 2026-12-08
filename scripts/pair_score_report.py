"""Per-pair scores for the three VAE round-trips (reference-aware).

Runs ``avqc.pipeline.analyze_pair`` on every ref/rec pair, so the reference-based
flags (``stereo_decorrelated`` today) actually reach a score:
``score_audio_pair``.  The reference-free ``score_audio`` of the same
reconstruction is reported alongside; the difference between the two is
exactly the reference-based penalty.

    python scripts/pair_score_report.py
"""

from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from avqc.flags import FLAG_SCOPE  # noqa: E402
from avqc.pipeline import PENALTIES, analyze_pair  # noqa: E402

ENCODERS = {
    "H3": "data/recon10_1020",
    "SAO": "data/recon_sao",
    "SA3": "data/recon_sa3",
}


def summarize(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "min": min(vals), "median": st.median(vals), "max": max(vals)}


def main() -> int:
    out = {"note": "score_audio is reference-free; score_audio_pair includes reference-based flags",
           "encoders": {}}
    print("| 编码器 | n | score_audio 中位 (min–max) | score_audio_pair 中位 (min–max) | Δ 中位 | 计分 pair flag 首数 |")
    print("|---|---|---|---|---|---|")
    for enc, rel in ENCODERS.items():
        rows = []
        for rec_path in sorted(glob.glob(os.path.join(ROOT, rel, "*", "rec.wav"))):
            ref_path = os.path.join(os.path.dirname(rec_path), "ref.wav")
            if not os.path.exists(ref_path):
                continue
            rep = analyze_pair(ref_path, rec_path)
            rows.append({
                "track": os.path.basename(os.path.dirname(rec_path)),
                "score_audio": rep.score_audio,
                "score_audio_pair": rep.score_audio_pair,
                "pair_flags": rep.pair_flags,
                "flags": rep.flags,
                "delta": (None if rep.score_audio is None or rep.score_audio_pair is None
                          else round(rep.score_audio_pair - rep.score_audio, 2)),
            })
        singles = summarize([r["score_audio"] for r in rows])
        pairs = summarize([r["score_audio_pair"] for r in rows])
        deltas = summarize([r["delta"] for r in rows])
        relative = {f for f, scope in FLAG_SCOPE.items() if scope == "relative"}
        scored = sum(1 for r in rows if any(f in relative for f in r["pair_flags"]))
        diagnostic = sum(1 for r in rows if r["pair_flags"] and not any(
            f in relative for f in r["pair_flags"]))
        out["encoders"][enc] = {
            "rows": rows,
            "score_audio": singles,
            "score_audio_pair": pairs,
            "delta": deltas,
            "scored_flags": scored,
            "diagnostic_only": diagnostic,
        }
        print(f"| {enc} | {len(rows)} | {singles['median']:.1f} ({singles['min']:.1f}–{singles['max']:.1f}) | "
              f"**{pairs['median']:.1f}** ({pairs['min']:.1f}–{pairs['max']:.1f}) | "
              f"{deltas['median']:+.1f} | {scored}/{len(rows)} scored"
              + (f" (+{diagnostic} diagnostic-only)" if diagnostic else "") + " |")

    print("\n逐曲目：")
    for enc, block in out["encoders"].items():
        print(f"\n### {enc}")
        print("| 曲目 | score_audio | score_audio_pair | Δ | pair flags |")
        print("|---|---|---|---|---|")
        for r in block["rows"]:
            print(f"| {r['track']} | {r['score_audio']} | {r['score_audio_pair']} | "
                  f"{r['delta']:+.1f} | {', '.join(r['pair_flags']) or '—'} |")

    path = os.path.join(ROOT, "data/fullmetrics/pair_scores.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\nwrote {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
