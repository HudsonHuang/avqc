"""Tests for latent-geometry statistics.

Each test builds a latent with a known geometry so the expected number is
analytical, not a snapshot of whatever the code produced first.
"""
import numpy as np
import pytest

from avqc.metrics.latent import (
    LATENT_STATS_SCHEMA,
    latent_geometry,
    pooled_geometry,
    zscore_channels,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_isotropic_gaussian_looks_round(rng):
    c, t = 32, 4000
    z = rng.standard_normal((c, t))
    g = latent_geometry(z)
    # iid Gaussian: every direction carries variance
    assert 30.0 < g["participation_ratio"] < 34.0
    assert g["effective_rank"] > 28.0
    assert g["condition_number"] < 5.0
    # chi_32 has cv ~= 0.125; a sphere would be exactly 0, so this must be
    # clearly non-zero -- otherwise the test could not tell the two apart
    assert 0.05 < g["l2_norm"]["cv"] < 0.3
    # iid Gaussian must look Gaussian against its own covariance: ratio ~ 1
    assert 0.8 < g["sphericity"]["ratio"] < 1.2


def test_rank_one_has_pr_one_and_huge_condition_number(rng):
    a = rng.standard_normal(32)
    b = rng.standard_normal(2000)
    z = np.outer(a, b)
    g = latent_geometry(z)
    assert g["participation_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert g["effective_rank"] == pytest.approx(1.0, abs=1e-2)
    assert g["condition_number"] > 1e6
    assert g["eigenvalue_share_top"]["top1"] == pytest.approx(1.0, abs=1e-6)


def test_equimodular_frames_have_zero_norm_cv(rng):
    c, t = 8, 500
    dirs = rng.standard_normal((c, t))
    z = dirs / np.linalg.norm(dirs, axis=0, keepdims=True)
    g = latent_geometry(z)
    assert g["l2_norm"]["cv"] < 1e-9
    assert g["l2_norm"]["mean"] == pytest.approx(1.0, abs=1e-12)
    # equimodular data is strictly more constant than any Gaussian with the
    # same covariance, so the sphericity ratio must collapse to zero
    assert g["sphericity"]["ratio"] < 1e-9
    assert g["sphericity"]["norm_cv_expected_gaussian"] > 0.1


def test_zscore_channels_makes_unit_std(rng):
    z = rng.standard_normal((16, 800)) * 3.0 + 1.5
    mean = z.mean(axis=1)
    std = z.std(axis=1)
    zn = zscore_channels(z, mean, std)
    g = latent_geometry(zn)
    assert np.allclose(g["per_channel_std"], 1.0, atol=1e-12)
    assert np.allclose(g["per_channel_mean"], 0.0, atol=1e-12)


def test_zscore_with_foreign_constants_is_not_a_noop(rng):
    """The checkpoint constants are applied as given, not refit to the data."""
    z = rng.standard_normal((16, 800))
    z = z / z.std(axis=1, keepdims=True)  # make the channel std exactly 1
    zn = zscore_channels(z, np.zeros(16), np.full(16, 2.0))
    assert np.allclose(latent_geometry(zn)["per_channel_std"], 0.5, atol=1e-12)


def test_zscore_rejects_bad_normalization():
    z = np.zeros((4, 10))
    with pytest.raises(ValueError):
        zscore_channels(z, [0.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        zscore_channels(z, [0.0] * 4, [1.0, 1.0, 0.0, 1.0])


def test_pooled_matches_manual_concatenation(rng):
    a = rng.standard_normal((8, 100))
    b = rng.standard_normal((8, 150))
    pooled = pooled_geometry([a, b])
    direct = latent_geometry(np.concatenate([a, b], axis=1))
    assert pooled["frames"] == direct["frames"] == 250
    assert pooled["participation_ratio"] == pytest.approx(direct["participation_ratio"], rel=1e-12)


def test_pooled_rejects_mixed_channel_counts(rng):
    with pytest.raises(ValueError):
        pooled_geometry([rng.standard_normal((8, 10)), rng.standard_normal((16, 10))])


def test_accepts_single_batch_dimension(rng):
    z = rng.standard_normal((1, 16, 200))
    assert latent_geometry(z)["channels"] == 16


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        latent_geometry(np.zeros(32))
    with pytest.raises(ValueError):
        latent_geometry(np.zeros((32, 1)))
    bad = np.zeros((4, 10))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        latent_geometry(bad)


def test_temporal_psd_bands_are_a_distribution(rng):
    z = rng.standard_normal((8, 256))
    g = latent_geometry(z, frame_rate_hz=40.0)
    shares = g["temporal_psd"]["band_shares"]
    assert len(shares) == 8
    assert sum(shares) == pytest.approx(1.0, abs=1e-9)
    assert g["temporal_psd"]["nyquist_hz"] == 20.0


def test_slow_envelope_concentrates_low_band(rng):
    t = 512
    slow = np.sin(2 * np.pi * 0.01 * np.arange(t))  # 0.01 cycles/frame
    z = slow[None, :] * rng.standard_normal((1, 1)) + 1e-3 * rng.standard_normal((8, t))
    g = latent_geometry(z, frame_rate_hz=40.0)
    shares = g["temporal_psd"]["band_shares"]
    assert shares[1] + shares[2] > 0.5  # bands 0.005-0.01 and 0.01-0.02


def test_schema_constant_is_exported():
    assert LATENT_STATS_SCHEMA >= 1


def test_ddof_shifts_scale_not_ratios(rng):
    z = rng.standard_normal((8, 500))
    g0 = latent_geometry(z, ddof=0)
    g1 = latent_geometry(z, ddof=1)
    assert g1["participation_ratio"] == pytest.approx(g0["participation_ratio"], rel=1e-12)
    assert g1["condition_number"] == pytest.approx(g0["condition_number"], rel=1e-12)
    assert g1["effective_rank"] == pytest.approx(g0["effective_rank"], rel=1e-12)
    assert g1["l2_norm"]["std"] / g0["l2_norm"]["std"] == pytest.approx(
        np.sqrt(500 / 499), rel=1e-12
    )


def test_ddof_larger_than_frames_rejected():
    with pytest.raises(ValueError):
        latent_geometry(np.zeros((4, 3)), ddof=3)
