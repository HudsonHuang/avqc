"""Inspect a safetensors checkpoint without downloading its weights.

Two modes:

    python scripts/probe_safetensors.py --url https://host/path/model.safetensors
    python scripts/probe_safetensors.py --local models/foo/model.safetensors

Remote mode uses HTTP Range to read only the 8-byte header length and the JSON
header (a few hundred KB at most); tensor data is never requested.  This is how
the SA3 codec was found inside a 9.2 GB bundle: the header alone tells you which
tensor groups exist and how many bytes each one owns.

The output answers, for a candidate VAE: is it one combined file, what are the
tensor groups (e.g. ``pretransform.model.*`` = codec, ``model.model.*`` = DiT),
and what would extracting one group cost in bytes.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Dict, Iterable, Optional, Tuple

MAX_HEADER_BYTES = 32 * 1024 * 1024
DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U8": 1, "BOOL": 1,
}
CODEC_HINTS = ("vae", "codec", "pretransform", "autoencoder", "encoder", "decoder", "audio")


def range_header(start: int, end: int) -> str:
    """HTTP Range header for inclusive byte offsets."""
    if start < 0 or end < start:
        raise ValueError(f"bad range {start}-{end}")
    return f"bytes={start}-{end}"


def parse_header_bytes(raw: bytes) -> Dict:
    if len(raw) < 2:
        raise ValueError("header too short")
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"header is not valid safetensors JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    return header


def tensor_entries(header: Dict) -> Dict[str, Dict]:
    return {k: v for k, v in header.items() if k != "__metadata__"}


def summarize_header(header: Dict, group_depth: int = 2, top: int = 12) -> Dict:
    tensors = tensor_entries(header)
    total_bytes = 0
    dtypes: Counter = Counter()
    groups: Dict[str, Dict] = defaultdict(lambda: {"tensors": 0, "bytes": 0})
    for name, meta in tensors.items():
        offsets = meta.get("data_offsets") or [0, 0]
        nbytes = int(offsets[1]) - int(offsets[0])
        total_bytes += nbytes
        dtypes[meta.get("dtype", "?")] += 1
        parts = name.split(".")
        key = ".".join(parts[:group_depth]) if len(parts) > group_depth else name
        groups[key]["tensors"] += 1
        groups[key]["bytes"] += nbytes

    ordered = sorted(groups.items(), key=lambda kv: kv[1]["bytes"], reverse=True)
    hints = [
        {"group": g, **info}
        for g, info in ordered
        if any(h in g.lower() for h in CODEC_HINTS)
    ]
    return {
        "n_tensors": len(tensors),
        "total_bytes": total_bytes,
        "dtypes": dict(dtypes),
        "groups": [{"group": g, **info} for g, info in ordered[:top]],
        "n_groups": len(ordered),
        "codec_hint_groups": hints[:top],
        "n_metadata": len(header.get("__metadata__", {})),
    }


def read_header_local(path: str) -> Tuple[Dict, int]:
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            raise ValueError("file shorter than the 8-byte header length")
        n = struct.unpack("<Q", prefix)[0]
        if n <= 0 or n > MAX_HEADER_BYTES:
            raise ValueError(f"implausible header length {n}")
        raw = f.read(n)
    return parse_header_bytes(raw), n


def read_header_remote(url: str, timeout: float = 20.0) -> Tuple[Dict, int]:
    def fetch(start: int, end: int) -> bytes:
        target = url
        for _ in range(6):
            req = urllib.request.Request(target, headers={"Range": range_header(start, end)})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if resp.status != 206:
                        # Server ignored Range: read only the first bytes and bail
                        # out, never stream the whole checkpoint into memory.
                        raise RuntimeError(
                            f"server did not honour Range (HTTP {resp.status}); "
                            "refusing to download weights"
                        )
                    return resp.read()
            except urllib.error.HTTPError as exc:
                # Some mirrors answer a Range request with 308/307; follow it
                # manually so the Range header survives the redirect.
                if exc.code in (301, 302, 303, 307, 308) and exc.headers.get("Location"):
                    target = urllib.parse.urljoin(target, exc.headers["Location"])
                    continue
                raise
        raise RuntimeError("too many redirects while fetching the header")

    prefix = fetch(0, 7)
    if len(prefix) != 8:
        raise RuntimeError(f"expected 8 header-length bytes, got {len(prefix)}")
    n = struct.unpack("<Q", prefix)[0]
    if n <= 0 or n > MAX_HEADER_BYTES:
        raise RuntimeError(f"implausible header length {n}; refusing to fetch")
    raw = fetch(8, 8 + n - 1)
    if len(raw) != n:
        raise RuntimeError(f"short header read: {len(raw)} of {n} bytes")
    return parse_header_bytes(raw), n


def print_report(summary: Dict, label: str) -> None:
    print(f"{label}: {summary['n_tensors']} tensors, {summary['total_bytes']/1e9:.3f} GB of tensor data")
    print(f"dtypes: {summary['dtypes']}")
    print("\nlargest tensor groups:")
    for g in summary["groups"]:
        print(f"  {g['group']:<40} {g['tensors']:>6} tensors  {g['bytes']/1e9:>8.3f} GB")
    if summary["codec_hint_groups"]:
        print("\ncodec-like groups:")
        for g in summary["codec_hint_groups"]:
            print(f"  {g['group']:<40} {g['tensors']:>6} tensors  {g['bytes']/1e9:>8.3f} GB")


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="remote safetensors URL (Range header only)")
    src.add_argument("--local", help="local safetensors file (header only)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--group-depth", type=int, default=2)
    args = ap.parse_args(argv)

    try:
        if args.local:
            header, n = read_header_local(args.local)
            label = args.local
        else:
            header, n = read_header_remote(args.url)
            label = args.url
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"probe failed: {exc}", file=sys.stderr)
        return 1

    summary = summarize_header(header, group_depth=args.group_depth)
    summary["header_bytes"] = n
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=1))
    else:
        print(f"header: {n} bytes")
        print_report(summary, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
