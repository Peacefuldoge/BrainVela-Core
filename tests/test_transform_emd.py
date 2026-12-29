"""Synthetic checks of physical units, Hilbert operators and empirical modes."""

from __future__ import annotations

import json
from importlib import import_module

import numpy as np
import pytest

from eeg_agent.transform_emd import compute


def mixture(n=512, fs=256.0):
    t = np.arange(n) / fs
    return 7 * np.sin(2 * np.pi * 4 * t) + 3 * np.sin(2 * np.pi * 32 * t) + 0.25 * t


def check_output(result):
    arrays = result["arrays"]
    assert not {"signal", "time_s"}.intersection(arrays)
    for values in arrays.values():
        assert isinstance(values, np.ndarray) and values.ndim in (1, 2) and values.size
        assert values.dtype.kind in "fiu" and np.isfinite(values).all()
    json.dumps({k: v for k, v in result.items() if k != "arrays"}, allow_nan=False)
    assert all(np.isscalar(v) for v in result["summary"].values())
    for p in result["plots"]:
        assert {"kind", "title", "x", "y", "unit", "x_unit"} <= p.keys()
        x, y = arrays[p["x"]], arrays[p["y"]]
        assert x.ndim == 1 and (np.diff(x) > 0).all()
        if p["kind"] == "heatmap":
            assert y.ndim == 1 and (np.diff(y) > 0).all() and p["y_unit"] == "Hz"
            assert arrays[p["z"]].shape == (len(y), len(x))
        elif p["kind"] == "stack":
            assert y.shape == (len(p["labels"]), len(x))
        else:
            assert p["kind"] in ("line", "bar") and y.shape == x.shape
            if p["kind"] == "bar":
                assert len(p["labels"]) == len(x)
        if p["y"] == "instantaneous_frequency_hz":
            mask = arrays[p["valid"]]
            assert y.shape == mask.shape and np.isin(mask, [0, 1]).all()
            assert np.all(y[mask == 0] == 0)


def test_hilbert_am_tone_has_known_quadrature_frequency_and_marginal_area():
    fs = 256
    t = np.arange(1024) / fs
    amplitude = 3 + 0.2 * np.cos(2 * np.pi * t)
    phase = 2 * np.pi * 13.25 * t + 0.3
    result = compute("hilbert", amplitude * np.cos(phase), fs, {})
    check_output(result)
    a = result["arrays"]
    np.testing.assert_allclose(a["sample_time_s"], t)
    np.testing.assert_allclose(a["quadrature_uv"], amplitude * np.sin(phase), atol=1e-11)
    np.testing.assert_allclose(a["instantaneous_amplitude_uv"], amplitude, atol=1e-11)
    np.testing.assert_allclose(a["instantaneous_phase_rad"], phase, atol=1e-11)
    valid = a["frequency_valid"].astype(bool)
    np.testing.assert_array_equal(np.flatnonzero(~valid), [0, len(t) - 1])
    np.testing.assert_allclose(a["instantaneous_frequency_hz"][valid], 13.25, atol=1e-10)
    assert np.count_nonzero(a["marginal_uv_s"]) == 1
    assert a["frequency_hz"][a["marginal_uv_s"].argmax()] == 13
    assert a["marginal_uv_s"].sum() == pytest.approx(amplitude[1:-1].sum() / fs)


def test_hilbert_masks_dropouts_negative_frequency_and_silent_input():
    fs = 256
    t = np.arange(512) / fs
    phase = 2 * np.pi * 8 * t
    am = (1 + np.cos(2 * np.pi * 2 * t)) * np.cos(phase)
    dropout = compute("hilbert", am, fs, {"min_amplitude_ratio": 0.1})["arrays"]
    assert not dropout["frequency_valid"][63:66].any()
    assert dropout["frequency_valid"][128] == 1
    # z(t) = 2 + exp(i * phase) rotates backwards near phase = pi.
    shifted = compute("hilbert", 2 + np.cos(phase), fs, {})["arrays"]
    assert shifted["frequency_valid"][16] == 0
    assert shifted["instantaneous_frequency_hz"][16] == 0
    assert shifted["frequency_valid"][32] == 1
    silent = compute("hilbert", np.zeros_like(t), fs, {})
    assert not silent["arrays"]["frequency_valid"].any()
    assert not silent["arrays"]["marginal_uv_s"].any()
    assert silent["warnings"]
    json.dumps(silent["summary"], allow_nan=False)


@pytest.mark.parametrize("n", [113, 1202])
@pytest.mark.parametrize("level", [3.0, -3.0])
def test_dc_roundoff_does_not_create_negative_frequency_or_lose_marginal_area(n, level):
    fs = 192.0
    result = compute("hilbert", np.full(n, level), fs, {})
    a = result["arrays"]
    assert a["frequency_valid"].sum() == n - 2
    assert np.all(a["instantaneous_frequency_hz"] == 0)
    assert a["marginal_uv_s"][0] == pytest.approx((n - 2) * abs(level) / fs)
    assert not a["marginal_uv_s"][1:].any()
    assert result["summary"]["负频排除点数"] == 0


def test_near_nyquist_roundoff_keeps_alternating_samples_in_the_last_bin():
    n = 9998
    x = 3 * (-1.0) ** np.arange(n)
    a = compute("hilbert", x, 192.0, {})["arrays"]
    assert np.all(a["instantaneous_frequency_hz"][1:-1] == 96.0)
    assert a["frequency_valid"].sum() == n - 2
    assert a["marginal_uv_s"][-1] == pytest.approx((n - 2) * 3 / 192.0)
    assert not a["marginal_uv_s"][:-1].any()


def test_zero_floor_still_excludes_analytic_zeros_and_their_neighbors():
    fs = 192.0
    t = np.arange(768) / fs
    x = (1 + np.cos(2 * np.pi * 2 * t)) * 14 * np.cos(2 * np.pi * 15 * t + 0.25)
    a = compute("hilbert", x, fs, {"min_amplitude_ratio": 0.0})["arrays"]
    expected = np.ones(len(x), dtype=bool)
    expected[[0, -1]] = False
    for center in range(48, len(x), 96):
        expected[center - 1 : center + 2] = False
    np.testing.assert_array_equal(a["frequency_valid"], expected)
    np.testing.assert_allclose(a["instantaneous_frequency_hz"][expected], 15.0, atol=1e-8)


def test_tiny_but_resolvable_negative_frequency_is_still_excluded():
    t = np.arange(512) / 256.0
    a = compute("hilbert", 1 + 1e-10 * np.cos(2 * np.pi * 8 * t), 256.0, {})["arrays"]
    assert a["frequency_valid"][16] == 0
    assert a["frequency_valid"][32] == 1
    assert a["instantaneous_frequency_hz"][32] > 1e-10


@pytest.mark.parametrize("frequency", [107.0, 128.0])
def test_exact_bin_edges_remain_in_a_single_bin_for_long_tones(frequency):
    fs = 256.0
    t = np.arange(65536) / fs
    x = np.cos(2 * np.pi * frequency * t)
    arrays = compute("hilbert", x, fs, {"frequency_bins": 256})["arrays"]
    np.testing.assert_allclose(
        arrays["instantaneous_frequency_hz"][1:-1], frequency, rtol=0, atol=1e-7
    )
    expected_index = min(int(2 * frequency), 255)
    np.testing.assert_array_equal(np.flatnonzero(arrays["marginal_uv_s"]), [expected_index])


@pytest.mark.parametrize("rate", [True, 0, -1, np.nan, np.inf, 1_000_001, "250"])
def test_invalid_sampling_rate(rate):
    with pytest.raises(ValueError, match="sfreq"):
        compute("hilbert", mixture(), rate, {})


@pytest.mark.parametrize(
    "x",
    [
        np.full(64, np.inf),
        np.full(64, np.nan),
        mixture().astype(complex),
        mixture()[None, :],
        np.asarray(["0"] * 128),
        np.zeros(128, bool),
    ],
)
def test_invalid_or_nonfinite_segments(x):
    with pytest.raises(ValueError):
        compute("hilbert", x, 256.0, {})


@pytest.mark.parametrize("method", ["emd", "eemd", "ceemdan"])
def test_empirical_modes_match_pyemd_and_reconstruct_without_counting_trend_twice(method):
    from PyEMD import CEEMDAN, EEMD, EMD

    x = mixture()
    original = x.copy()
    params = {"max_imfs": 2, "max_siftings": 40}
    engine = EMD(MAX_ITERATION=41)
    if method == "emd":
        engine.emd(x, max_imf=2)
        expected, residual = engine.get_imfs_and_residue()
    else:
        params.update(trials=4, noise_ratio=0.075, seed=17)
        if method == "eemd":
            reference = EEMD(
                ext_EMD=engine,
                trials=4,
                parallel=False,
                separate_trends=True,
                noise_width=0.075 * np.std(x) / np.ptp(x),
            )
        else:
            reference = CEEMDAN(ext_EMD=engine, trials=4, parallel=False, epsilon=0.075)
        reference.noise_seed(17)
        # Both of these APIs append a final trend / residue in this configuration.
        expected = reference(x, max_imf=2)[:-1]
        residual = x - expected.sum(axis=0)
    result = compute(method, x, 256.0, params)
    check_output(result)
    a = result["arrays"]
    np.testing.assert_array_equal(x, original)
    np.testing.assert_allclose(a["imfs_uv"], expected, atol=1e-11)
    np.testing.assert_allclose(a["residue_uv"], residual, atol=1e-11)
    np.testing.assert_allclose(a["reconstruction_uv"], original, atol=1e-11)
    all_modes = np.vstack([a["imfs_uv"], a["residue_uv"]])
    np.testing.assert_allclose(all_modes.sum(axis=0), x, atol=1e-11)
    np.testing.assert_allclose(a["component_energy_uv2_s"], np.sum(all_modes**2, axis=1) / 256)
    assert result["effective"]["max_imfs"] == 2


@pytest.mark.parametrize("method", ["eemd", "ceemdan"])
def test_noise_assisted_decomposition_is_serial_seeded_and_local(monkeypatch, method):
    def forbidden(*args, **kwargs):
        pytest.fail("The numerical engine started a worker pool")

    monkeypatch.setattr(import_module(f"PyEMD.{method.upper()}"), "Pool", forbidden)
    params = {"trials": 3, "max_imfs": 3}
    state = np.random.get_state()
    first = compute(method, mixture(), 256.0, params)
    assert first["effective"]["seed"] == 42
    a = first["arrays"]["imfs_uv"]
    b = compute(method, mixture(), 256.0, {**params, "seed": 42})["arrays"]["imfs_uv"]
    c = compute(method, mixture(), 256.0, {**params, "seed": 0})["arrays"]["imfs_uv"]
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])


@pytest.mark.parametrize("method", ["eemd", "hht"])
@pytest.mark.parametrize("baseline", [0.0, 23.25])
def test_single_mode_survives_tiny_positive_eemd_noise_without_absorbing_dc(method, baseline):
    # An exact 24 Hz cosine at 192 Hz avoids phase drift at the extrema.
    c = np.sqrt(0.5)
    tone = 7 * np.tile([1.0, c, 0.0, -c, -1.0, -c, 0.0, c], 16)
    opts = {"trials": 3, "seed": 3748, "max_imfs": 1, "noise_ratio": 1e-10}
    if method == "hht":
        opts["decomposition"] = "eemd"
    result = compute(method, tone + baseline, 192.0, opts)
    check_output(result)
    assert opts.items() <= result["effective"].items()
    a = result["arrays"]
    assert a["imfs_uv"].shape == (1, 128)
    np.testing.assert_allclose(a["imfs_uv"][0], tone, atol=1e-8, rtol=0)
    np.testing.assert_allclose(a["residue_uv"], baseline, atol=1e-8, rtol=0)
    np.testing.assert_allclose(a["reconstruction_uv"], tone + baseline, atol=1e-13, rtol=0)
    assert not np.array_equal(a["imfs_uv"][0], tone)
    if method == "hht":
        assert a["frequency_valid"].sum() == 126
        np.testing.assert_allclose(a["instantaneous_frequency_hz"][0, 1:-1], 24.0, atol=1e-7)


@pytest.mark.parametrize("mode", ["emd", "eemd", "ceemdan"])
def test_hht_time_binning_conserves_integrated_marginal_without_residue(mode):
    fs = 2500.0
    x = mixture(5000, fs)
    opts = {"decomposition": mode}
    if mode != "emd":
        opts["trials"] = 3
    result = compute("hht", x, fs, opts)
    check_output(result)
    a = result["arrays"]
    assert result["effective"]["decomposition"] == mode
    assert a["imfs_uv"].shape == a["instantaneous_amplitude_uv"].shape
    assert a["imfs_uv"].shape == a["instantaneous_frequency_hz"].shape
    assert len(a["spectrum_time_s"]) <= 1024
    assert a["spectrum_bin_seconds"].sum() == pytest.approx(2)
    np.testing.assert_allclose(
        a["spectrum_uv"] @ a["spectrum_bin_seconds"], a["marginal_uv_s"], atol=1e-11
    )
    valid = a["frequency_valid"].astype(bool)
    expected_area = a["instantaneous_amplitude_uv"][valid].sum() / fs
    assert expected_area > 0
    assert a["marginal_uv_s"].sum() == pytest.approx(expected_area)
    assert a["spectrum_uv"].min() >= 0


def test_single_mode_hht_tracks_a_linear_chirp_away_from_endpoints():
    fs = 256.0
    t = np.arange(1024) / fs
    x = np.cos(2 * np.pi * (8 * t + 3 * t**2))
    out = compute("hht", x, fs, {"max_imfs": 1, "frequency_bins": 128})
    a = out["arrays"]
    peak = a["frequency_hz"][np.argmax(a["spectrum_uv"], axis=0)]
    interior = (t > 0.5) & (t < 3.5)
    np.testing.assert_allclose(a["spectrum_time_s"], t)
    assert np.quantile(np.abs(peak[interior] - (8 + 6 * t[interior])), 0.95) < 0.75


@pytest.mark.parametrize("method", ["emd", "eemd", "ceemdan", "hht"])
@pytest.mark.parametrize("signal", [np.zeros(128), np.arange(128.0)])
def test_no_noise_modes_for_constant_or_monotone_inputs(method, signal):
    with pytest.raises(ValueError, match="极值"):
        compute(method, signal, 256.0, {})


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_unrepresentable_input_variance_reports_a_useful_error(scale):
    with pytest.raises(ValueError, match="数值范围"):
        compute("eemd", scale * mixture(), 256.0, {})


@pytest.mark.parametrize(
    ("method", "options"),
    [
        ("hilbert", {"min_amplitude_ratio": -0.1}),
        ("hilbert", {"frequency_bins": 257}),
        ("hilbert", {"max_imfs": 2}),
        ("emd", {"max_imfs": 9}),
        ("emd", {"max_imfs": True}),
        ("emd", {"max_siftings": 4}),
        ("eemd", {"noise_ratio": 0}),
        ("eemd", {"trials": 1}),
        ("ceemdan", {"trials": 65}),
        ("ceemdan", {"seed": -1}),
        ("hht", {"decomposition": "fft"}),
        ("hht", {"seed": 12}),
        ("hht", {"decomposition": "eemd", "noise_ratio": np.nan}),
        ("unknown", {}),
    ],
)
def test_invalid_or_irrelevant_options(method, options):
    with pytest.raises(ValueError):
        compute(method, mixture(), 256.0, options)


@pytest.mark.parametrize(
    ("method", "n", "opts"),
    [
        ("hilbert", 31, {}),
        ("hilbert", 65537, {}),
        ("emd", 16385, {}),
        ("eemd", 8193, {"trials": 32}),
        ("hht", 4097, {"decomposition": "ceemdan", "trials": 64}),
    ],
)
def test_resource_bounds_precede_decomposition(method, n, opts):
    with pytest.raises(ValueError, match="采样点|预算"):
        compute(method, mixture(n), 256.0, opts)
