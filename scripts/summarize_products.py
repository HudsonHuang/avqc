#!/usr/bin/env python3
"""Product-level summary from an avqc report + a manifest mapping file -> product.

Usage:
    python scripts/summarize_products.py data/demos/avqc/report.json data/demos/manifest.json

Rules (docs/methodology.md §0.5):
  * one row per product, never per clip
  * always n / max / min / median for score_audio and score_av
  * n <= 2 is flagged: the median is not meaningful
"""
import json
import os
import statistics as st
import sys


def summarize(report_path, manifest_path):
    rep = json.load(open(report_path))
    manifest = {m["file"]: m["model"] for m in json.load(open(manifest_path))}
    groups = {}
    for f in rep["files"]:
        name = os.path.basename(f["path"])
        prod = manifest.get(name)
        if prod is None:
            raise SystemExit(f"no product mapping for {name}")
        groups.setdefault(prod, []).append(f)

    print("| 产品 | n | score_audio 最高 | 最低 | 中位 | score_av 最高 | 最低 | 中位 |")
    print("|---|---|---|---|---|---|---|---|")
    for prod, rows in sorted(groups.items()):
        a = [r["score_audio"] for r in rows]
        av = [r["score_av"] for r in rows]
        note = " ⚠️ n≤2，中位无意义" if len(rows) <= 2 else ""
        print(
            f"| {prod}{note} | {len(rows)} | {max(a):g} | {min(a):g} | {st.median(a):g} | "
            f"{max(av):g} | {min(av):g} | {st.median(av):g} |"
        )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    summarize(sys.argv[1], sys.argv[2])
