"""Command line interface.

    avqc scan --input examples/sample --out report/
    avqc scan --input clip.mp4 --workers 1 --progress
    avqc version
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__
from .metrics import compare_pair
from .pipeline import scan
from .report import write_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="avqc",
        description="Audio-Video Quality Control: interpretable sync and audio-quality screening.",
    )
    parser.add_argument("--version", action="version", version=f"avqc {__version__}")
    sub = parser.add_subparsers(dest="command")

    scan_p = sub.add_parser("scan", help="scan files or directories and write a report")
    scan_p.add_argument("--input", "-i", nargs="+", required=True, help="files, globs, or directories")
    scan_p.add_argument("--out", "-o", default="report", help="output directory (default: report)")
    scan_p.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="target sample rate; default keeps the file's native rate. "
        "Explicit resampling uses librosa when available.",
    )
    scan_p.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto",
                        help="array backend; torch enables CUDA/MPS for heavy matrix ops")
    scan_p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    scan_p.add_argument("--workers", type=int, default=4, help="parallel workers (ffmpeg subprocesses)")
    scan_p.add_argument("--progress", action="store_true", help="print progress")
    scan_p.add_argument("--quiet", action="store_true", help="only print the output paths")

    cmp_p = sub.add_parser("compare", help="compare a reference and a reconstruction (bug screening)")
    cmp_p.add_argument("--ref", nargs="+", required=True, help="reference wav file(s)")
    cmp_p.add_argument("--rec", nargs="+", required=True, help="reconstructed wav file(s), same order")
    cmp_p.add_argument("--out", "-o", default="compare.json", help="output JSON path")
    cmp_p.add_argument("--quiet", action="store_true", help="only write JSON")

    sub.add_parser("version", help="print version")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command in (None, "version"):
        print(f"avqc {__version__}")
        return 0

    if args.command == "compare":
        if len(args.ref) != len(args.rec):
            print("avqc: --ref and --rec must have the same number of files", file=sys.stderr)
            return 2
        rows = []
        for ref_path, rec_path in zip(args.ref, args.rec):
            results = compare_pair(ref_path, rec_path)
            rows.append({
                "ref": ref_path,
                "rec": rec_path,
                "metrics": {k: v.to_dict() for k, v in results.items()},
            })
            if not args.quiet:
                st = results["structure"]
                decor = results["stereo_decorrelation"]
                collapse = "FLAGGED" if "stereo_decorrelated" in decor.flags else "ok"
                ratio = "n/a" if decor.value is None else f"{decor.value:.2f}"
                print(
                    f"{ref_path} -> {rec_path}: "
                    f"structure={int(st.value)} mismatch(es), "
                    f"SNR={results['snr'].value:.2f} dB, "
                    f"r={results['correlation'].value:.3f}, "
                    f"mel={results['mel_distance'].value:.2f} dB, "
                    f"stereo_collapse={collapse} (min coh ratio={ratio})"
                )
        import json
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=1)
        if not args.quiet:
            print(f"avqc: compare -> {args.out}")
        return 0

    if args.command == "scan":
        report = scan(
            args.input,
            sample_rate=args.sample_rate,
            workers=args.workers,
            progress=args.progress,
            backend=args.backend,
            device=args.device,
        )
        paths = write_report(report, args.out)
        summary = report["summary"]
        if not args.quiet:
            print(
                f"avqc: {summary['num_files']} file(s), "
                f"{summary['num_flagged']} flagged, "
                f"mean score {summary['mean_score']}"
            )
            if summary["flag_counts"]:
                top = ", ".join(f"{k}={v}" for k, v in list(summary["flag_counts"].items())[:8])
                print(f"avqc: top flags: {top}")
            print(f"avqc: report -> {paths['html']}")
            print(f"avqc: json   -> {paths['json']}")
            print(f"avqc: csv    -> {paths['csv']}")
        else:
            print(paths["html"])
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
