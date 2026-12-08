#!/usr/bin/env python3
"""Demo-artifact evaluation pipeline (first layer only, no paid API).

Steps: manifest -> avqc scan -> Q12 filter -> markdown table.
Re-run:  python scripts/run_demo_eval.py
"""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, "data", "demos")
OUT = os.path.join(DEMO, "avqc")

def run_avqc():
    cmd = [sys.executable, "-m", "avqc", "scan", "-i", DEMO, "-o", OUT]
    # avqc is a console script; -m does not work, use the venv binary
    avqc = os.path.join(ROOT, ".venv", "bin", "avqc")
    cmd = [avqc, "scan", "-i", DEMO, "-o", OUT]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

def main():
    run_avqc()
    rep = json.load(open(os.path.join(OUT, "report.json")))
    manifest = {m["file"]: m for m in json.load(open(os.path.join(DEMO, "manifest.json")))}
    rows, dropped, near_mono = [], [], []
    for f in rep["files"]:
        name = os.path.basename(f["path"])
        info = f["info"]; m = f["metrics"]
        # Q12: only drop mono caused by distribution; model-side near-dual-mono is kept
        if info["channels"] == 1:
            dropped.append(name); continue
        flags = f["flags"]
        if "near_dual_mono" in flags:
            near_mono.append(name)
        rows.append(dict(
            name=name, model=manifest.get(name, {}).get("model", "?"),
            dur=info["duration_s"], codec=info["audio_codec"],
            kbps=round((info.get("audio_bit_rate") or 0) / 1000),
            sr=info["sample_rate"], ch=info["channels"],
            lufs=m["loudness"]["details"]["integrated_lufs"],
            tp=m["loudness"]["details"]["true_peak_dbtp"],
            roll=m["bandwidth"]["details"]["rolloff999_hz"],
            icc=m["stereo"]["details"]["icc"],
            conf=m.get("sync", {}).get("details", {}).get("confidence"),
            flags=flags))
    rows.sort(key=lambda r: (r["model"], r["name"]))
    print("| 片段 | 模型 | 时长 | 音频 | LUFS | 真峰值 | rolloff999 | ICC | sync 置信 | flags |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name']} | {r['model']} | {r['dur']:.1f}s | {r['codec']} {r['kbps']}kbps "
              f"{r['sr']//1000}k/{r['ch']}ch | {r['lufs']:.1f} | {r['tp']:.1f} | {r['roll']:.0f} Hz | "
              f"{r['icc']:.3f} | {r['conf']:.3f} | {', '.join(r['flags']) or '-'} |")
    print()
    print(f"clips={len(rows)}  dropped_mono_from_distribution={len(dropped)}  near_dual_mono_from_model={len(near_mono)}")
    json.dump(rows, open(os.path.join(DEMO, "demo_rows.json"), "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
