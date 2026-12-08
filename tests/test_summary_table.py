"""Tests for the summary-table generator's pure helpers (no audio, no recompute)."""
import pytest

from scripts.summary_table import classify_defect, fmt, separation, summarize


def test_summarize_reports_n_min_median_max_and_flags_small_samples():
    out = summarize([3.0, 1.0, 2.0])
    assert out == {"n": 3, "min": 1.0, "median": 2.0, "max": 3.0,
                   "note": "小样本（n<5）"}
    assert summarize([1.0, 5.0])["note"] == "中位无意义（n≤2）"
    big = summarize([float(v) for v in range(10)])
    assert big["n"] == 10 and "note" not in big
    assert summarize([None, float("nan")])["n"] == 0


def test_fmt_marks_small_samples_instead_of_hiding_them():
    assert fmt({"n": 0}) == "n/a"
    cell = fmt(summarize([1.0, 2.0, 3.0]))
    assert cell.startswith("2.00 (1.00–3.00)") and "n=3" in cell and "小样本" in cell


def test_separation_detects_clean_and_overlapping_cases():
    a = [{"x": v} for v in [1.0, 2.0, 3.0, 4.0]]
    b = [{"x": v} for v in [10.0, 11.0, 12.0, 13.0]]
    out = separation(a, b, "x")
    assert out["direction_consistency"] == 1.0
    assert out["ranges_overlap"] is False
    assert out["delta"] == pytest.approx(-9.0)
    overlap = separation(a, [{"x": v} for v in [0.0, 2.5, 3.5, 20.0]], "x")
    assert overlap["ranges_overlap"] is True
    assert separation(a, [{"x": 1.0}], "x") is None  # too few pairs


def test_classify_defect_covers_the_three_modes():
    def rows(**kw):
        base = {"flags": [], "stereo_decorrelated": False, "side_energy_ratio_db": 0.0}
        base.update(kw)
        return [base] * 3

    metrics = {"side_energy_ratio_db": {"median": 0.0}, "side_corr": {"median": 0.9},
               "coh_ratio_4_8k": {"median": 0.99}}
    dual = classify_defect(rows(flags=["dual_mono"]), metrics)
    assert dual["mode"] == "无双声道"
    decorr = classify_defect(rows(stereo_decorrelated=True),
                             {"side_energy_ratio_db": {"median": 0.5},
                              "side_corr": {"median": 0.9},
                              "coh_ratio_4_8k": {"median": 0.54}})
    assert decorr["mode"] == "脱钩"
    narrowed = classify_defect(rows(), {"side_energy_ratio_db": {"median": -0.94},
                                        "side_corr": {"median": 0.89},
                                        "coh_ratio_4_8k": {"median": 1.17}})
    assert narrowed["mode"] == "收窄"
    clean = classify_defect(rows(), metrics)
    assert clean["mode"] == "未见明显缺陷"
