#!/usr/bin/env python3
"""Self-check for docs/latent-stats-*.json.

Asserts the report is internally consistent and that every measured VAE has
the fields the hand-off contract requires.  Exits non-zero on the first
broken contract, so it can be wired into CI or run by hand:

    .venv/bin/python scripts/verify_latent_stats.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED_VAE_FIELDS = (
    "name",
    "status",
    "n_vectors",
    "dim",
    "norm_mean",
    "norm_std",
    "norm_cv",
    "pr",
    "kappa",
    "effective_rank",
    "top_k_variance_ratio",
    "eigenvalue_spectrum_share",
    "sampling",
    "script",
)


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    raise SystemExit(1)


def check_vae(key: str, v: dict) -> None:
    for field in REQUIRED_VAE_FIELDS:
        if field not in v:
            fail(f"{key}: missing field {field}")
    dim = v["dim"]
    n = v["n_vectors"]
    if n <= 0 or n < dim:
        fail(f"{key}: n_vectors={n} is too small for dim={dim}")
    if not (1.0 <= v["pr"] <= dim + 1e-9):
        fail(f"{key}: pr={v['pr']} outside [1, dim]")
    if v["kappa"] < 1.0 - 1e-9:
        fail(f"{key}: kappa={v['kappa']} < 1")
    if not (0.0 < v["effective_rank"] <= dim + 1e-9):
        fail(f"{key}: effective_rank={v['effective_rank']} outside (0, dim]")
    if v["norm_mean"] <= 0 or v["norm_std"] < 0 or v["norm_cv"] < 0:
        fail(f"{key}: norm statistics are not positive")

    spectrum = v["eigenvalue_spectrum_share"]
    if len(spectrum) != dim:
        fail(f"{key}: eigenvalue spectrum has {len(spectrum)} entries for dim={dim}")
    if abs(sum(spectrum) - 1.0) > 1e-6:
        fail(f"{key}: eigenvalue shares sum to {sum(spectrum):.9f}, not 1")
    if any(a < b - 1e-9 for a, b in zip(spectrum, spectrum[1:])):
        fail(f"{key}: eigenvalue shares are not descending")

    top = v["top_k_variance_ratio"]
    ks = sorted(int(k) for k in top)
    if any(k < 1 or k > dim for k in ks):
        fail(f"{key}: top-k key outside [1, {dim}]: {ks}")
    values = [top[str(k)] for k in ks]
    if any(a > b + 1e-9 for a, b in zip(values, values[1:])):
        fail(f"{key}: top-k variance ratios are not monotonic in k")
    if str(dim) in top and abs(top[str(dim)] - 1.0) > 1e-9:
        fail(f"{key}: top-{dim} variance ratio should be 1.0")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--report", default=os.path.join(ROOT, "docs/latent-stats-2026-12-08.json")
    )
    args = ap.parse_args()
    with open(args.report, "r", encoding="utf-8") as f:
        report = json.load(f)

    for field in ("schema", "protocol", "vaes", "unavailable"):
        if field not in report:
            fail(f"report: missing top-level field {field}")
    if not report["vaes"]:
        fail("report: no VAE entries")

    ok = 0
    print(f"{'vae':<16} {'n':>6} {'dim':>4} {'pr':>8} {'kappa':>9} {'rank':>8} {'check':>8}")
    for key, v in report["vaes"].items():
        if v.get("status") != "ok":
            fail(f"{key}: status is {v.get('status')!r}, expected 'ok'")
        check_vae(key, v)
        cross = v.get("cross_check", {}).get("status", "absent")
        if cross == "mismatch":
            fail(f"{key}: cross-check against the reference implementation is a mismatch")
        print(
            f"{key:<16} {v['n_vectors']:>6} {v['dim']:>4} {v['pr']:>8.3f} "
            f"{v['kappa']:>9.3f} {v['effective_rank']:>8.3f} {cross:>8}"
        )
        ok += 1

    for key, v in report["unavailable"].items():
        if not v.get("reason"):
            fail(f"{key}: unavailable entry without a reason")
        print(f"{key:<16} unavailable: {v['reason'][:60]}...")

    if ok == 0:
        fail("report: no measured VAE")
    print(f"\nPASS: {ok} measured VAE(s), {len(report['unavailable'])} unavailable, "
          f"schema {report['schema']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
