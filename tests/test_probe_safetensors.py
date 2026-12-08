"""Tests for the Range/header safetensors probe (never downloads weights)."""
import json
import struct

import pytest
import torch
from safetensors.torch import save_file

from scripts.probe_safetensors import (
    MAX_HEADER_BYTES,
    parse_header_bytes,
    range_header,
    read_header_local,
    summarize_header,
)


def test_range_header_is_inclusive():
    assert range_header(0, 7) == "bytes=0-7"
    assert range_header(10, 10) == "bytes=10-10"
    with pytest.raises(ValueError):
        range_header(10, 5)
    with pytest.raises(ValueError):
        range_header(-1, 5)


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_header_bytes(b"not json at all")
    with pytest.raises(ValueError):
        parse_header_bytes(b"[]")  # JSON but not an object


def test_group_summary_separates_codec_from_dit():
    header = {
        "model.model.w1": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]},
        "model.model.w2": {"dtype": "F16", "shape": [4], "data_offsets": [8, 16]},
        "pretransform.model.enc.w": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]},
        "__metadata__": {"format": "pt"},
    }
    summary = summarize_header(header, group_depth=2)
    groups = {g["group"]: g for g in summary["groups"]}
    assert groups["model.model"]["tensors"] == 2
    assert groups["model.model"]["bytes"] == 16
    assert groups["pretransform.model"]["bytes"] == 8
    assert [g["group"] for g in summary["codec_hint_groups"]] == ["pretransform.model"]
    assert summary["n_metadata"] == 1


def test_local_header_roundtrip(tmp_path):
    path = tmp_path / "tiny.safetensors"
    save_file({
        "pretransform.model.encoder.w": torch.zeros(2, 3),
        "model.model.dit.w": torch.zeros(4),
    }, str(path))
    header, n = read_header_local(str(path))
    summary = summarize_header(header, group_depth=2)
    assert summary["n_tensors"] == 2
    assert summary["total_bytes"] == 2 * 3 * 4 + 4 * 4
    groups = {g["group"] for g in summary["groups"]}
    assert groups == {"pretransform.model", "model.model"}
    assert n > 0


def test_absurd_header_length_is_rejected(tmp_path):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(struct.pack("<Q", MAX_HEADER_BYTES + 1) + b"{}")
    with pytest.raises(ValueError):
        read_header_local(str(path))
