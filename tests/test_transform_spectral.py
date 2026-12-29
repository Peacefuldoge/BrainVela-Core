"""Numerical reference cases from generated signals only."""

import json

import numpy as np
import pytest
import pywt
from scipy import signal

from eeg_agent.transform_spectral import compute

METHODS = ["fft", "stft", "cwt", "morlet", "dwt", "wpd"]


def tone(freq=13, sfreq=256, n=1024, amplitude=7, phase=0.31):
    return amplitude * np.cos(2 * np.pi * freq * np.arange(n) / sfreq + phase)


@pytest.mark.parametrize("method", METHODS)
def test_finite_arrays_json_metadata_and_plot_references(method):
    samples = tone(freq=12, sfreq=2500, n=5000)
    before = samples.copy()
    result = compute(method, samples, 2500.0, {})
    np.testing.assert_array_equal(samples, before)
    assert set(result) == {"arrays", "plots", "summary", "warnings", "effective"}
    arrays = result["arrays"]
    assert arrays and not ({"signal", "time_s"} & arrays.keys())
    for key, x in arrays.items():
        assert key.isidentifier() and key.islower()
        assert isinstance(x, np.ndarray) and x.size and x.ndim in (1, 2)
        assert x.dtype.kind in "fiu" and np.isfinite(x).all(), key
    json.dumps({k: v for k, v in result.items() if k != "arrays"}, allow_nan=False)
    assert result["summary"] and result["plots"] and result["effective"]
    for plot in result["plots"]:
        assert {"kind", "title", "x", "x_unit", "y", "unit"} <= plot.keys()
        assert plot["x_unit"] in ("s", "Hz")
        x, y = arrays[plot["x"]], arrays[plot["y"]]
        assert x.ndim == 1 and np.all(np.diff(x) > 0)
        if plot["kind"] == "heatmap":
            assert plot["y_unit"] == "Hz" and np.all(np.diff(y) > 0)
            assert arrays[plot["z"]].shape == (len(y), len(x))
        elif plot["kind"] == "stack":
            assert y.shape == (len(plot["labels"]), len(x))
        else:
            assert plot["kind"] in ("line", "bar") and x.shape == y.shape
            if plot["kind"] == "bar":
                assert len(plot["labels"]) == len(x)
            if "valid" in plot:
                assert arrays[plot["valid"]].shape == y.shape


@pytest.mark.parametrize("window", ["boxcar", "hann", "hamming"])
def test_fft_coherent_gain_padded_parseval_and_inverse(window):
    x = tone() + 4
    result = compute("fft", x, 256, {"window_type": window, "n_fft": 2048})
    a = result["arrays"]
    assert result["plots"][0]["y"] == "amplitude_uv"
    ref = signal.get_window(window, x.size, fftbins=True)
    index = np.flatnonzero(a["freq_hz"] == 13).item()
    assert a["amplitude_uv"][index] == pytest.approx(7)
    assert a["phase_rad"][index] == pytest.approx(0.31)
    assert a["amplitude_uv"][0] == pytest.approx(4)
    assert a["phase_valid"][index] == 1
    np.testing.assert_allclose(a["reconstructed_uv"], x * ref, atol=1e-12)
    complex_dft = a["coefficient_real_uv"] + 1j * a["coefficient_imag_uv"]
    np.testing.assert_allclose(complex_dft, np.fft.rfft(x * ref, 2048), atol=1e-11)
    assert a["power_uv2"].sum() == pytest.approx(np.dot(x * ref, x * ref) / np.dot(ref, ref))
    assert a["energy_uv2_s"].sum() == pytest.approx(np.dot(x * ref, x * ref) / 256)
    assert a["psd_uv2_hz"].sum() * 0.125 == pytest.approx(a["power_uv2"].sum())
    assert result["effective"]["coherent_gain"] == pytest.approx(ref.mean())


def test_fft_nyquist_odd_last_bin_and_disjoint_eeg_bands():
    even = 2 + 3 * (-1.0) ** np.arange(128)
    a = compute("fft", even, 128, {})["arrays"]
    assert a["freq_hz"][-1] == 64
    np.testing.assert_allclose(a["amplitude_uv"][[0, -1]], [2, 3])
    np.testing.assert_allclose(a["power_uv2"][[0, -1]], [4, 9])
    assert not np.any(a["phase_valid"][1:-1])
    odd = tone(freq=63, sfreq=127, n=127, amplitude=3)
    b = compute("fft", odd, 127, {})["arrays"]
    assert b["freq_hz"][-1] == pytest.approx(63)
    assert b["amplitude_uv"][-1] == pytest.approx(3)
    assert b["power_uv2"][-1] == pytest.approx(4.5)
    np.testing.assert_allclose(b["reconstructed_uv"], odd, atol=1e-12)
    pair = tone(freq=8, amplitude=3) + tone(freq=13, amplitude=4)
    bands = compute("fft", pair, 256, {})["arrays"]
    np.testing.assert_allclose(bands["band_power_uv2"], [0, 0, 4.5, 8, 0], atol=1e-12)
    np.testing.assert_allclose(bands["band_energy_uv2_s"], [0, 0, 18, 32, 0], atol=1e-12)


def test_stft_matches_direct_windowed_dft_and_resolves_tone_switch():
    x = np.r_[tone(freq=12, n=512), tone(freq=31, n=512)]
    opts = {
        "window_seconds": 1,
        "overlap": 0.5,
        "window_type": "hann",
        "n_fft": 512,
        "fmax_hz": 128,
    }
    result = compute("stft", x, 256, opts)
    a = result["arrays"]
    np.testing.assert_allclose(a["frame_time_s"], np.arange(0.5, 4, 0.5))
    np.testing.assert_allclose(a["freq_hz"], np.arange(0, 128.5, 0.5))
    starts = np.arange(0, 769, 128)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(256) / 256)
    frames = np.stack([x[i : i + 256] * w for i in starts])
    direct = np.fft.rfft(frames, 512).T
    np.testing.assert_allclose(
        a["coefficient_real_uv"] + 1j * a["coefficient_imag_uv"], direct, atol=1e-11
    )
    np.testing.assert_allclose(
        a["psd_uv2_hz"].sum(axis=0) * 0.5, (frames**2).sum(axis=1) / np.dot(w, w)
    )
    peaks = a["freq_hz"][np.argmax(a["amplitude_uv"], axis=0)]
    np.testing.assert_allclose(peaks[[0, -1]], [12, 31])
    assert a["amplitude_uv"][24, 0] == pytest.approx(7)
    assert a["phase_rad"][24, 0] == pytest.approx(0.31)
    assert result["plots"][0]["unit"] == "µV²/Hz"


def test_stft_single_frame_and_partial_tail_are_explicit():
    result = compute("stft", tone(n=32), 256, {})
    assert result["warnings"] and result["plots"][0]["kind"] == "line"
    result = compute("stft", tone(n=1025), 256, {"fmax_hz": 23})
    assert result["effective"]["unused_samples"] == 1
    assert result["warnings"]
    assert result["arrays"]["freq_hz"][-1] <= 23


def test_cwt_matches_direct_pywavelets_convolution_and_physical_frequency():
    x = tone(freq=12, sfreq=128, n=512)
    opts = {"fmin_hz": 4, "fmax_hz": 20, "n_freqs": 17, "wavelet": "cmor1.5-1.0"}
    result = compute("cwt", x, 128, opts)
    a = result["arrays"]
    expected_hz = np.arange(4, 21)
    ref, hz = pywt.cwt(x, 128 / expected_hz, "cmor1.5-1.0", sampling_period=1 / 128, method="conv")
    np.testing.assert_allclose(a["freq_hz"], hz)
    np.testing.assert_allclose(a["scales"], 128 / expected_hz)
    np.testing.assert_allclose(
        a["coefficient_real_uv"] + 1j * a["coefficient_imag_uv"], ref, atol=1e-9
    )
    np.testing.assert_allclose(a["power_uv2"], np.abs(ref) ** 2, atol=1e-10)
    assert abs(hz[np.argmax(a["power_uv2"][:, 128:-128].mean(axis=1))] - 12) <= 1
    assert a["edge_margin_s"][0] > a["edge_margin_s"][-1] > 0


def test_morlet_uses_its_own_kernel_and_recovers_phase(monkeypatch):
    monkeypatch.setattr(pywt, "cwt", lambda *a, **kw: pytest.fail("CWT reused"))
    t = np.arange(1024) / 256
    x = 30 + 5 * np.cos(2 * np.pi * 16 * t + 0.49)
    opts = {"fmin_hz": 8, "fmax_hz": 24, "n_freqs": 17, "cycles": 6}
    result = compute("morlet", x, 256, opts)
    a = result["arrays"]
    assert a["freq_hz"][np.argmax(a["power_uv2"][:, 512])] == pytest.approx(16)
    assert a["phase_rad"][8, 512] == pytest.approx(0.49, abs=2e-6)
    sigma = 6 / (2 * np.pi * 16)
    radius = int(np.ceil(5 * sigma * 256))
    times = np.arange(-radius, radius + 1) / 256
    gaussian = np.exp(-0.5 * (times / sigma) ** 2)
    carrier = np.exp(2j * np.pi * 16 * times)
    psi = gaussian * (carrier - np.average(carrier, weights=gaussian))
    expected = np.vdot(psi, x[512 - radius : 513 + radius]) / np.linalg.norm(psi)
    observed = a["coefficient_real_uv"][8, 512] + 1j * a["coefficient_imag_uv"][8, 512]
    assert observed == pytest.approx(expected)
    np.testing.assert_allclose(a["sample_time_s"], t)
    assert result["warnings"] and result["plots"][0]["unit"] == "µV²"


def test_dwt_haar_has_exact_components_and_energy():
    x = np.tile([1.0, 3.0, 1.0, 3.0], 32)
    result = compute("dwt", x, 128, {"wavelet": "haar", "level": 2})
    a = result["arrays"]
    np.testing.assert_allclose(a["components_uv"][0], 2)
    np.testing.assert_allclose(a["components_uv"][1], 0, atol=1e-12)
    np.testing.assert_allclose(a["components_uv"][2], x - 2)
    np.testing.assert_allclose(a["energy_uv2_s"], [4, 0, 1], atol=1e-12)
    np.testing.assert_allclose(a["energy_share_pct"], [80, 0, 20], atol=1e-12)
    np.testing.assert_allclose(a["band_low_hz"], [0, 16, 32])
    np.testing.assert_array_equal(a["coefficient_offsets"], [0, 32, 64, 128])
    np.testing.assert_allclose(a["coefficients_uv"][:32], 4)


@pytest.mark.parametrize("mode", ["symmetric", "periodization"])
def test_wavelet_reconstructions_for_odd_input_length(mode):
    x = np.random.default_rng(431).normal(size=257)
    opts = {"level": 3, "mode": mode, "wavelet": "db4"}
    dwt = compute("dwt", x, 200, opts)
    np.testing.assert_allclose(dwt["arrays"]["components_uv"].sum(axis=0), x, atol=1e-11)
    np.testing.assert_allclose(dwt["arrays"]["reconstructed_uv"], x, atol=1e-11)
    parts = []
    for i in range(8):
        result = compute("wpd", x, 200, dict(opts, node_index=i))
        assert result["effective"]["node_index"] == i
        np.testing.assert_allclose(result["arrays"]["reconstructed_uv"], x, atol=1e-11)
        parts.append(result["arrays"]["selected_component_uv"])
    np.testing.assert_allclose(np.sum(parts, axis=0), x, atol=1e-11)
    assert result["warnings"]


def test_packet_frequency_order_labels_energy_and_dominant_band():
    x = tone(freq=42, sfreq=128, n=2048)
    result = compute("wpd", x, 128, {"level": 3})
    a = result["arrays"]
    assert result["effective"]["node_paths"] == [
        "aaa",
        "aad",
        "add",
        "ada",
        "dda",
        "ddd",
        "dad",
        "daa",
    ]
    assert result["effective"]["node_index"] == 5
    np.testing.assert_allclose(a["band_low_hz"], np.arange(0, 64, 8))
    np.testing.assert_allclose(a["band_high_hz"], np.arange(8, 65, 8))
    assert a["energy_uv2_s"].sum() == pytest.approx(np.dot(x, x) / 128)
    np.testing.assert_allclose(a["energy_uv2_s"], (a["coefficients_uv"] ** 2).sum(axis=1) / 128)


@pytest.mark.parametrize("method", METHODS)
def test_flat_inputs_have_finite_outputs(method):
    result = compute(method, np.zeros(256), 128, {})
    assert all(np.isfinite(a).all() for a in result["arrays"].values())
    if method in ("dwt", "wpd"):
        assert not result["arrays"]["energy_share_pct"].any()


@pytest.mark.parametrize(
    "method,options",
    [
        ("fft", {"n_fft": 16}),
        ("fft", {"n_fft": 131073}),
        ("fft", {"n_fft": True}),
        ("fft", {"window_type": "unknown"}),
        ("stft", {"overlap": 1.0}),
        ("stft", {"n_fft": 16}),
        ("stft", {"window_seconds": 0}),
        ("stft", {"fmax_hz": 129}),
        ("stft", {"n_fft": 131072, "window_seconds": 0.05}),
        ("cwt", {"n_freqs": 256}),
        ("cwt", {"fmin_hz": 40, "fmax_hz": 20}),
        ("cwt", {"fmax_hz": 128}),
        ("cwt", {"wavelet": "haar"}),
        ("morlet", {"cycles": 1}),
        ("morlet", {"cycles": float("inf")}),
        ("dwt", {"wavelet": "cmor1.5-1.0"}),
        ("dwt", {"level": 8}),
        ("wpd", {"level": 2, "node_index": 4}),
        ("wpd", {"mode": "bad"}),
        ("wpd", {"level": 9}),
        ("fft", {"other": 4}),
        ("unknown", {}),
    ],
)
def test_invalid_configuration_is_rejected(method, options):
    with pytest.raises(ValueError):
        compute(method, np.ones(512), 256, options)


@pytest.mark.parametrize(
    "x,sf",
    [
        (np.ones(31), 250),
        (np.ones(65537), 250),
        (np.ones((2, 64)), 250),
        (np.ones(64, dtype=complex), 250),
        (np.full(64, np.nan), 250),
        (np.ones(64), 0),
        (np.ones(64), float("inf")),
        (np.ones(64), True),
    ],
)
def test_invalid_signal_is_rejected(x, sf):
    with pytest.raises(ValueError):
        compute("fft", x, sf, {})


@pytest.mark.parametrize("method", ["cwt", "morlet"])
def test_refuse_oversized_time_frequency_arrays_or_kernels_before_computation(method):
    with pytest.raises(ValueError, match="上限|limit"):
        compute(method, np.ones(65536), 2500, {"n_freqs": 33})
    with pytest.raises(ValueError, match="上限|limit"):
        compute(method, np.ones(512), 500000, {"fmin_hz": 0.1})


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("stride", [1, 2])
def test_readonly_input(method, stride):
    source = tone(n=1024)[::stride]
    source.setflags(write=False)
    before = source.copy()
    compute(method, source, 128, {})
    np.testing.assert_array_equal(source, before)


def test_exact_band_boundary_is_not_misclassified_by_reciprocal_roundoff():
    # 1 / (273 * (1 / 91)) * 39 can be 12.999999999999996.
    x = tone(freq=13, n=273, sfreq=91)
    a = compute("fft", x, 91, {})["arrays"]
    assert a["freq_hz"][39] == 13.0
    assert a["band_power_uv2"][3] == pytest.approx(24.5)
    assert a["band_power_uv2"][2] < 1e-20


@pytest.mark.parametrize("method", ["fft", "stft", "cwt", "morlet"])
def test_zero_response_has_no_invented_peak(method):
    result = compute(method, np.zeros(512), 256, {})
    assert not result["arrays"]["phase_valid"].any()
    assert all(v == "无" for k, v in result["summary"].items() if "峰值频率" in k)


@pytest.mark.parametrize("method", METHODS)
def test_uncalibrated_counts_use_normalized_frequency_and_sample_indices(method):
    i = np.arange(1024)
    values = 13 * np.cos(2 * np.pi * i / 16 + 0.55)
    result = compute(method, values, 1.0, {}, sample_domain=True)
    a = result["arrays"]
    if method == "fft":
        assert "band_power_uv2" not in a and not any(p["kind"] == "bar" for p in result["plots"])
        assert not any("EEG" in w for w in result["warnings"])
        assert a["freq_hz"][-1] == 0.5
        assert a["amplitude_uv"][64] == pytest.approx(13)
        assert a["phase_rad"][64] == pytest.approx(0.55)
        np.testing.assert_allclose(a["reconstructed_uv"], values, atol=1e-11)
    elif method == "stft":
        assert result["effective"]["window_samples"] == 128
        assert a["frame_time_s"][0] == 64 and a["freq_hz"][-1] == 0.5
        assert a["freq_hz"][np.argmax(a["psd_uv2_hz"][:, 0])] == 1 / 16
    elif method in ("cwt", "morlet"):
        np.testing.assert_allclose(a["freq_hz"][[0, -1]], [0.01, 0.4])
        ridge = a["freq_hz"][np.argmax(a["mean_power_uv2"])]
        assert ridge == pytest.approx(1 / 16, abs=0.005)
    else:
        assert a["band_high_hz"][-1] == 0.5
        assert a["energy_uv2_s"].sum() == pytest.approx(np.dot(values, values))
    if method != "stft":
        np.testing.assert_array_equal(a["sample_time_s"], i)


def test_sample_domain_does_not_change_physical_parameter_limits():
    x = tone(n=512)
    for method in ("cwt", "morlet"):
        with pytest.raises(ValueError):
            compute(method, x, 128, {"fmin_hz": 0.01})
        with pytest.raises(ValueError):
            compute(method, x, 1, {"fmax_hz": 0.5}, sample_domain=True)
    with pytest.raises(ValueError):
        compute("stft", x, 128, {"window_seconds": 128})
    for bad in (7, 128.5, 65537):
        with pytest.raises(ValueError):
            compute("stft", x, 1, {"window_seconds": bad}, sample_domain=True)
    with pytest.raises(ValueError):
        compute("fft", x, 128, {}, sample_domain=True)
    with pytest.raises(ValueError):
        compute("fft", x, 1, {}, sample_domain=1)
    stft = compute("stft", x, 1, {"window_seconds": 128.0}, sample_domain=True)
    assert stft["effective"]["window_samples"] == 128
    opts = {"wavelet": "haar", "level": 8, "node_index": 0}
    packet = compute("wpd", x, 1, opts, sample_domain=True)
    assert "0.001953125" in packet["plots"][0]["labels"][0]
