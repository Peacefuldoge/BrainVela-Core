"""Exercise the workbench API on real, generated local files only."""

import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from eeg_agent.tools import EEGTools


@pytest.fixture
def tools(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    return EEGTools(root, tmp_path / "out")


@pytest.fixture
def save(tools):
    """Digest every fixture after writing it and verify it again after use."""
    digests = {}

    def write(name, **arrays):
        path = tools.data_root / name
        if path.suffix == ".npy":
            np.save(path, arrays["data"])
        elif "archive_bytes" in arrays:
            path.write_bytes(arrays["archive_bytes"])
        else:
            np.savez_compressed(path, **arrays)
        digests[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    yield write

    assert [
        p for p, before in digests.items() if hashlib.sha256(p.read_bytes()).hexdigest() != before
    ] == []


def recording(
    save,
    name="record.npz",
    *,
    hz=128,
    freq=10,
    unit="uV",
    names=("Fz", "Cz", "Pz"),
    count=7,
    metadata=None,
):
    t = np.arange(2 * hz) / hz
    wave = np.sin(2 * np.pi * freq * t)
    signals = {"Fz": wave, "Cz": -2 * wave, "Pz": np.cos(2 * np.pi * 6 * t)}
    x = np.stack([signals.get(ch, wave) for ch in names])
    x = x * np.arange(1, count + 1)[:, None, None]
    starts = 4 + np.arange(count) * 3.5
    return save(
        name,
        data=x / {"uV": 1, "mV": 1e3, "V": 1e6}[unit],
        channel_names=names,
        sfreq=hz,
        data_unit=unit,
        window_times_sec=np.column_stack([starts, starts + 2]),
        fc=np.zeros((count, len(names), len(names))),
        metadata_json=json.dumps(metadata or {"reference": "CAR"}),
    )


def test_preview_tracks_requested_window_and_preserves_channel_order(tools, save):
    from eeg_agent.preview import signal_preview
    from eeg_visualization import bandpower, calc_fc, psd_estimate, read_npz

    path = recording(save, unit="V")
    result = signal_preview(tools, path, window=2, channels=["Cz", "Fz"], max_windows=3, max_points=65)
    json.dumps(result, allow_nan=False)
    assert result["kind"] == "windowed"
    assert result["source"] == str(path)
    assert result["unit"] == "µV" and result["source_unit"] == "V"
    assert result["channels"] == ["Fz", "Cz", "Pz"]
    assert result["selected_channels"] == ["Cz", "Fz"]
    assert result["sfreq"] == 128
    assert result["window"] == 2 and result["n_windows"] == 7
    assert result["window_indices"] == [0, 2, 6]
    assert result["window_start_sec"] == 11 and result["window_end_sec"] == 13
    assert result["window_seconds"] == 2 and result["samples_per_window"] == 256
    times = result["time_sec"]
    assert len(times) == 65 and times[0] == 0 and times[-1] == 255 / 128
    np.testing.assert_allclose(result["traces"][0], -6 * np.sin(2 * np.pi * 10 * np.array(times)))
    np.testing.assert_allclose(result["ptp_uv"], [12, 6])
    np.testing.assert_allclose(result["rms_uv"], np.array([3, 6, 3]) / np.sqrt(2))
    assert [row["window"] for row in result["trend"]] == [0, 2, 6]
    assert result["trend"][-1]["bands"]["alpha"][0] == pytest.approx(24.5)
    assert result["trend"][1]["rms_uv"] == result["rms_uv"]
    assert result["positions_xy"] is None and result["position_reason"]

    # Independent analytic values and full-resolution Core outputs must agree.
    rec = read_npz(path, max_windows=1, preferred_window=2)
    f, density = psd_estimate(rec)
    assert result["psd"]["method"] == "welch"
    assert result["psd"]["unit"] == "µV²/Hz"
    np.testing.assert_allclose(result["psd"]["freq_hz"], f)
    np.testing.assert_allclose(result["psd"]["values"], density[0, [1, 0]])
    assert result["power_range_hz"] == [1, 45]
    assert result["power_uv2"] == pytest.approx([4.5, 18, 4.5])
    alpha = next(b for b in result["bands"] if b["name"] == "alpha")
    assert alpha["range_hz"] == [8, 13]
    assert alpha["power_uv2"][0] == pytest.approx(4.5)
    assert alpha["relative_pct"][0] == pytest.approx(100)
    np.testing.assert_allclose(alpha["power_uv2"], bandpower(rec)["Alpha (8–13)"][0])
    assert result["fc"]["channels"] == result["channels"]
    assert result["fc"]["method"] == "pearson"
    np.testing.assert_allclose(result["fc"]["matrix"], calc_fc(rec.data)[0])
    assert result["fc"]["matrix"][0][1] == pytest.approx(-1)


def test_metadata_and_bands_do_not_imply_fictitious_positions_times_or_energy(tools, save):
    from eeg_agent.preview import signal_preview

    xyz = [[1.0, 2.0, 1.0], [-3.0, 4.0, 2.0]]
    path = save("low.npz", data=np.zeros((1, 2, 128)), sfreq=32, channel_positions_xyz=xyz)
    view = signal_preview(tools, path)
    assert view["positions_xy"] == [[1.0, 2.0], [-3.0, 4.0]]
    assert view["position_source"] == "channel_positions_xyz"
    assert view["window_start_sec"] is None and view["window_end_sec"] is None
    assert view["unit_assumed"] and view["channels_assumed"] and view["warnings"]
    assert view["power_range_hz"] == [1, 16]
    assert {b["name"] for b in view["bands"]} == {"delta", "theta", "alpha"}
    assert view["fc"]["flat_channels"] == view["channels"]
    json.dumps(view, allow_nan=False)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("transpose", [True, False])
def test_continuous_npz_reads_only_current_segment(tools, save, order, transpose):
    from eeg_agent.preview import inspect_numeric, signal_preview

    raw = np.arange(3 * 2100, dtype=float).reshape(3, 2100)
    # Another preview segment contains bad samples. It must not influence this one.
    raw[0, 0] = np.nan
    data = np.array(raw.T if transpose else raw, order=order)
    path = save("long.npz", data=data, channel_names=["A", "B", "C"], sfreq=100, data_unit="mV")
    info = inspect_numeric(tools, path)
    assert info["kind"] == "continuous" and info["shape"] == list(data.shape)
    assert info["uncompressed_bytes"] > data.nbytes
    assert info["channels"] == ["A", "B", "C"]
    view = signal_preview(tools, path, window=1, channels=["C"], max_points=11)
    assert view["kind"] == "continuous" and view["window_indices"] == [1]
    assert view["n_windows"] == 3 and view["window_seconds"] == 10
    assert view["window_start_sec"] == 10 and view["window_end_sec"] == 20
    assert view["recording_seconds"] == 21
    assert view["traces"][0][0] == 5200000 and view["traces"][0][-1] == 6199000
    assert view["warnings"]
    assert signal_preview(tools, path, window=2)["samples_per_window"] == 100
    with pytest.raises(ValueError):
        signal_preview(tools, path, window=0)


def test_unlabelled_npy_requires_rate_and_previews_bounded_slice(tools, save):
    from eeg_agent.preview import inspect_numeric, signal_preview

    path = save("raw.npy", data=np.arange(5500).reshape(2, -1))
    with pytest.raises(ValueError, match="sfreq"):
        inspect_numeric(tools, path)
    view = signal_preview(tools, path, input_sfreq=250)
    assert view["unit_assumed"] and view["channels_assumed"]
    assert view["samples_per_window"] == 2500
    assert len(view["time_sec"]) <= 1000
    assert view["traces"][1][-1] == 5249


def test_continuous_metadata_overrides_match_load_raw(tools, save):
    from eeg_agent.preview import inspect_numeric

    path = save("transposed.npz", data=np.zeros((400, 2)), sfreq=100, channel_names=["X", "Y", "Z"])
    info = inspect_numeric(tools, path, input_sfreq=200, input_channels=["F3", "F4"])
    assert info["sfreq"] == 200 and info["channels"] == ["F3", "F4"]
    assert info["shape"] == [400, 2] and info["n_samples"] == 400
    json.dumps(info, allow_nan=False)


def test_unlabelled_unit_fallback_never_overrides_file_unit(tools, save):
    from eeg_agent.preview import inspect_numeric, signal_preview

    values = np.ones((100, 2)) * 1e-3
    path = save("transposed.npy", data=values)
    supplied = {"input_channels": ["A", "B"], "input_sfreq": 128, "mat_unit": "V"}
    assert inspect_numeric(tools, path, **supplied)["source_unit"] == "V"
    assert signal_preview(tools, path, **supplied)["rms_uv"] == pytest.approx([1000, 1000])
    tagged = save("transposed.npz", data=values, data_unit="mV")
    assert signal_preview(tools, tagged, **supplied)["rms_uv"] == pytest.approx([1, 1])


@pytest.mark.parametrize("suffix,width", [("edf", 2), ("bdf", 3)])
def test_continuous_mne_formats_use_current_segment_and_scale_volts(tools, save, suffix, width):
    from eeg_agent.preview import signal_preview

    # One EEG channel with a one-microvolt digital step, eleven one-second records.
    version = b"0       " if width == 2 else b"\xffBIOSEMI"
    general = " " * 160 + "01.01.2512.00.00" + "512     " + " " * 44 + "11      1       1   "
    low = -(1 << (width * 8 - 1))
    limits = f"{low:<8}{-low - 1:<8}"
    channel = "Fz".ljust(96) + "uV      " + limits * 2 + " " * 80 + "128     " + " " * 32
    samples = np.arange(11 * 128, dtype="<i4") - 1330
    payload = samples.view("u1").reshape(-1, 4)[:, :width].tobytes()
    path = save(f"one.{suffix}", archive_bytes=version + (general + channel).encode() + payload)
    result = signal_preview(tools, path, window=1)
    assert result["channels"] == ["Fz"]
    assert result["window_start_sec"] == 10 and result["window_end_sec"] == 11
    np.testing.assert_allclose(result["traces"][0], samples[-128:])
    assert result["unit"] == "µV" and result["source_unit"] == "V"


@pytest.mark.parametrize(
    "options",
    [
        {"window": -1},
        {"window": 7},
        {"window": True},
        {"window": 0.5},
        {"channels": ["missing"]},
        {"channels": ["Fz", "Fz"]},
        {"channels": "Fz"},
        {"channels": []},
        {"max_windows": 0},
        {"max_windows": 129},
        {"max_points": 1},
        {"max_points": 2049},
    ],
)
def test_rejects_invalid_preview_selection(tools, save, options):
    from eeg_agent.preview import signal_preview

    with pytest.raises(ValueError):
        signal_preview(tools, recording(save), **options)


@pytest.mark.parametrize(
    "fields",
    [
        {"data": np.ones((2, 3, 1))},
        {"data": np.ones((3,))},
        {"data": np.empty((0, 3, 64))},
        {"data": np.ones((2, 3, 4), dtype=object)},
        {"sfreq": 0},
        {"sfreq": np.inf},
        {"channel_names": ["X", "X"]},
        {"channel_names": ["X"]},
        {"data_unit": "nV"},
    ],
)
def test_rejects_invalid_numeric_input_before_preview(tools, save, fields):
    from eeg_agent.preview import inspect_numeric

    path = save("invalid.npz", **({"data": np.zeros((2, 2, 64)), "sfreq": 128} | fields))
    with pytest.raises(ValueError):
        inspect_numeric(tools, path)


def test_preflight_checks_roots_headers_and_uncompressed_size(tools, save):
    from eeg_agent.preview import inspect_numeric, signal_preview

    path = save("packed.npz", data=np.zeros((100, 4, 250), "f4"), sfreq=250)
    assert path.stat().st_size < 4096
    with pytest.raises(ValueError, match="(?i)limit|上限"):
        inspect_numeric(tools, path, max_uncompressed_bytes=4096)
    other = EEGTools(tools.output_root, tools.output_root)
    with pytest.raises(ValueError, match="outside"):
        signal_preview(other, path)
    # A tiny member claims more array bytes than the archive really contains.
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": "<f8", "fortran_order": False, "shape": (10000, 2, 250)}
    )
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("data.npy", header.getvalue())
    with pytest.raises(ValueError, match="data"):
        signal_preview(tools, save("truncated.npz", archive_bytes=stream.getvalue()))


def test_compare_matches_physical_channels_reorders_units_and_ignores_saved_fc(tools, save):
    from eeg_agent.preview import compare_recordings

    first = recording(save)
    second = recording(save, "b.npz", names=["Cz", "Fz", "X"], unit="mV")
    third = recording(save, "c.npz", names=["Fz", "Cz"], hz=250, freq=20, count=4)
    result = compare_recordings(tools, [first, second, third], max_windows=3)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "comparable"
    assert result["common_channels"] == ["Fz", "Cz"] and result["warnings"]
    a, b, c = result["recordings"]
    assert a["window_indices"] == [0, 3, 6] and c["n_windows"] == 4
    assert b["reference"] == "CAR" and c["sfreq"] == 250
    assert a["fc_mean_abs"] == pytest.approx(1)
    assert a["fc_check"]["status"] == "present"
    alpha = next(b for b in a["bands"] if b["name"] == "alpha")
    assert alpha["power_uv2"] == pytest.approx(27.5)
    assert alpha["relative_pct"] == pytest.approx(100)
    ab, ac, bc = result["pairs"]
    assert (ab["left"], ab["right"]) == (0, 1)
    assert ab["psd_js"] == pytest.approx(0, abs=1e-12)
    assert ab["fc_mae"] == pytest.approx(0, abs=1e-12)
    assert ac["psd_js"] == pytest.approx(1, abs=1e-12)
    assert bc["psd_js"] == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize(
    "other",
    [
        {"names": ("A", "B")},
        {"metadata": {"reference": "linked ears"}},
        {
            "metadata": {
                "reference": "CAR",
                "channel_info": {
                    "virtual_interpolated_channels": [{"channel": "Fz"}, {"channel": "Cz"}]
                },
            }
        },
    ],
)
def test_comparison_skips_unsupported_pairs_with_reasons(tools, save, other):
    from eeg_agent.preview import compare_recordings

    report = compare_recordings(tools, [recording(save), recording(save, "b.npz", **other)])
    assert report["status"] == "not_comparable" and report["reasons"]
    assert all(type(name) is str for name in report["recordings"][1]["excluded_channels"])
    pair = report["pairs"][0]
    assert pair["reasons"] and pair["status"] == "not_comparable"
    assert pair["psd_js"] is None and pair["fc_mae"] is None


def test_comparison_rejects_duplicate_and_continuous_sources(tools, save):
    from eeg_agent.preview import compare_recordings

    path = recording(save)
    raw = save("raw.npz", data=np.ones((3, 250)), sfreq=250)
    for sources in ([path, path], [path, raw], [path], [path] * 9):
        with pytest.raises(ValueError):
            compare_recordings(tools, sources)


def test_comparison_never_matches_generated_channels_or_flat_electrodes(tools, save):
    from eeg_agent.preview import compare_recordings

    data = np.zeros((2, 2, 128))
    unlabelled = [save(f"{i}.npz", data=data, sfreq=128) for i in range(2)]
    result = compare_recordings(tools, unlabelled)
    assert result["status"] == "not_comparable" and not result["common_channels"]
    flat = save(
        "flat.npz", data=data, channel_names=["Fz", "Cz"], sfreq=128, fc=np.full((2, 2), np.nan)
    )
    result = compare_recordings(tools, [recording(save), flat])
    assert result["status"] == "not_comparable"
    assert result["recordings"][1]["fc_check"]["status"] == "nonfinite"
    assert result["recordings"][1]["fc_mean_abs"] is None
    assert result["pairs"][0]["psd_js"] is None and result["pairs"][0]["fc_mae"] is None
    json.dumps(result, allow_nan=False)


def test_comparison_reports_channel_mappings_and_mixed_window_durations(tools, save):
    from eeg_agent.preview import compare_recordings

    short = save(
        "short.npz",
        data=np.random.default_rng(3).normal(size=(2, 3, 128)),
        channel_names=["Cz", "Pz", "Fz"],
        sfreq=128,
        data_unit="uV",
        metadata_json=json.dumps({"reference": "CAR", "channel_info": {"source_map": {"Fz": "E5"}}}),
    )
    report = compare_recordings(tools, [recording(save), short])
    assert report["common_channels"] == ["Cz", "Pz"]
    assert report["status"] == "comparable" and report["warnings"]
    assert report["recordings"][1]["source_map"] == {"Fz": "E5"}
    assert report["recordings"][1]["window_seconds"] == 1
    assert report["recordings"][1]["fc_check"]["status"] == "missing"
    assert 0 <= report["pairs"][0]["psd_js"] <= 1
    assert 0 <= report["pairs"][0]["fc_mae"] <= 2


def test_flat_decimal_channels_have_no_spurious_perfect_correlation(tools, save):
    from eeg_agent.preview import signal_preview

    data = np.full((1, 2, 128), 0.1)
    view = signal_preview(tools, save("flat.npz", data=data, sfreq=128))
    assert view["fc"]["matrix"] == [[0, 0], [0, 0]]


@pytest.mark.parametrize(
    "metadata",
    [
        {"data": np.full((1, 2, 128), 1e301)},
        {"metadata_json": "[]"},
        {"window_times_sec": [[0.0, np.nan]]},
        {"window_times_sec": [[0.0, 10.0]]},
        {"labels": "bad length"},
    ],
)
def test_bad_window_metadata_and_overflow_are_validation_errors(tools, save, metadata):
    from eeg_agent.preview import signal_preview

    path = save("bad.npz", **({"data": np.ones((1, 2, 128)), "sfreq": 128} | metadata))
    with pytest.raises(ValueError):
        signal_preview(tools, path)


def test_preview_enforces_caps_even_with_small_max_windows(tools, save):
    from eeg_agent.preview import signal_preview

    path = save("compressed.npz", data=np.zeros((100, 4, 250), "f4"), sfreq=250)
    tools.max_source_mb = 0.02
    with pytest.raises(ValueError, match="limit"):
        signal_preview(tools, path, max_windows=1)


def test_dense_record_keeps_selected_window_and_bounds_psd(tools, save):
    from eeg_agent.preview import signal_preview

    data = np.zeros((20, 32, 8192), "i1")
    data[13, :, 100] = 5
    result = signal_preview(tools, save("dense.npz", data=data, sfreq=4096), window=13, max_windows=128)
    assert 13 in result["window_indices"] and len(result["window_indices"]) < 20
    assert len(result["psd"]["freq_hz"]) <= 2048 < result["psd"]["full_bin_count"]
    assert result["ptp_uv"] == [5] * 8
    assert result["warnings"]


def test_comparison_checks_saved_fc_values_and_retains_valid_pairs(tools, save):
    from eeg_agent.preview import compare_recordings

    signals = np.random.default_rng(4).normal(size=(2, 2, 128))
    left = save(
        "invalid_fc.npz",
        data=signals,
        channel_names=["Fz", "Cz"],
        sfreq=128,
        fc=[[1.0, 4.0], [2.0, 0.0]],
    )
    middle = save("valid.npz", data=signals[:, ::-1, :], channel_names=["Cz", "Fz"], sfreq=128)
    last = save("flat.npz", data=np.zeros_like(signals), channel_names=["Fz", "Cz"], sfreq=128)
    report = compare_recordings(tools, [left, middle, last])
    check = report["recordings"][0]["fc_check"]
    assert check["status"] == "invalid" and check["out_of_range_values"] == 2
    assert check["max_symmetry_error"] == 2 and check["max_diagonal_abs"] == 1
    assert report["pairs"][0]["fc_mae"] == pytest.approx(0)
    assert report["pairs"][0]["psd_js"] == pytest.approx(0)
    assert report["pairs"][1]["status"] == "not_comparable"
    assert report["pairs"][2]["status"] == "not_comparable"


def test_no_shared_spectral_range_still_describes_nonflat_correlations(tools, save):
    from eeg_agent.preview import compare_recordings

    data = np.array([[[1, 2, 3, 4], [4, 3, 2, 1]]])
    slow = save("slow.npz", data=data, channel_names=["Fz", "Cz"], sfreq=2)
    report = compare_recordings(tools, [recording(save), slow])
    assert report["status"] == "not_comparable"
    assert report["power_range_hz"] is None
    assert report["recordings"][1]["fc_mean_abs"] == pytest.approx(1)
    assert report["recordings"][1]["flat_channels"] == []
    assert report["pairs"][0]["psd_js"] is None


@pytest.mark.parametrize("fortran", [False, True])
def test_preview_reads_data_and_fc_without_materializing_whole_members(
    tools, save, monkeypatch, fortran
):
    from eeg_agent.preview import signal_preview
    from eeg_visualization import calc_fc, read_npz

    rng = np.random.default_rng(18)
    values = rng.normal(size=(670, 6, 500)).astype(">f4")
    matrix = calc_fc(values)
    arrange = np.asfortranarray if fortran else np.ascontiguousarray
    source = save(
        "strided.npz",
        data=arrange(values),
        fc=arrange(matrix),
        sfreq=250,
        channel_names=["F3", "F4", "C3", "C4", "P3", "P4"],
        data_unit="uV",
    )
    reference = read_npz(source, max_windows=7, preferred_window=125)
    with np.load(source, allow_pickle=False) as archive:
        cls = type(archive)
    real = cls.__getitem__

    def no_full_array(obj, name):
        assert name not in {"data", "fc", "data.npy", "fc.npy"}, f"full member read: {name}"
        return real(obj, name)

    monkeypatch.setattr(cls, "__getitem__", no_full_array)
    data = signal_preview(tools, source, window=125, max_windows=7)
    np.testing.assert_allclose(data["traces"], values[125])
    np.testing.assert_allclose(data["fc"]["matrix"], matrix[125], atol=1e-6)
    assert data["window_indices"] == reference.indices.tolist()
    assert data["fc"]["stored_check"]["status"] == "present"
    assert data["fc"]["stored_check"]["n_matrices"] == 7


def test_large_recording_preview_has_bounded_peak(tools, save):
    import tracemalloc

    from eeg_agent.preview import signal_preview

    # ~134 MiB after decompression, under 150 KiB on disk. Never load a full data member.
    path = save(
        "large.npz", data=np.broadcast_to(np.zeros(500, dtype=np.float32), (2200, 32, 500)), sfreq=250
    )
    tracemalloc.start()
    try:
        result = signal_preview(tools, path, window=2001, max_windows=3)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result["window"] == 2001 and result["n_windows"] == 2200
    assert peak < 48 * 1024**2


def test_downsampled_spectrum_retains_each_peak_in_both_frequency_views(tools, save):
    from eeg_agent.preview import signal_preview

    t = np.arange(8192) / 4096

    def wave(hz):
        return np.sin(2 * np.pi * hz * t)

    data = np.asarray([[wave(10.5), wave(8.5) + 3 * wave(523.5)]])
    path = save("sharp.npz", data=data, sfreq=4096, data_unit="uV", channel_names=["A", "B"])
    psd = signal_preview(tools, path)["psd"]
    freq = np.asarray(psd["freq_hz"])
    assert len(freq) <= 2048 < psd["full_bin_count"]
    assert np.all(np.diff(freq) > 0)
    for values, low_peak, high_peak in zip(psd["values"], [10.5, 8.5], [10.5, 523.5]):
        assert freq[np.argmax(np.asarray(values)[freq <= 45])] == low_peak
        assert freq[np.argmax(values)] == high_peak
    assert max(psd["values"][0]) == pytest.approx(2 / 3, rel=1e-5)


def test_bounded_waveform_preserves_channel_extrema_and_uses_original_points_when_zoomed(tools, save):
    from eeg_agent.preview import signal_preview

    x = np.zeros((2, 2500))
    x[0, [118, 1861]] = [-278.0, 319.0]
    x[1, [555, 2166]] = [532.0, -184.0]
    path = save("impulses.npz", data=x, sfreq=250, data_unit="uV", channel_names=["A", "B"])
    full = signal_preview(tools, path)
    assert len(full["sample_indices"]) == 1000
    assert {0, 118, 555, 1861, 2166, 2499} <= set(full["sample_indices"])
    np.testing.assert_allclose(np.ptp(full["traces"], axis=1), full["ptp_uv"])
    assert np.min(np.diff(full["sample_indices"])) > 0
    for offset, begin, end in [(0, 0, 625), (0.5, 937, 1563), (1, 1875, 2499)]:
        zoom = signal_preview(tools, path, zoom=4, offset=offset)
        points = np.arange(begin, end + 1)
        np.testing.assert_array_equal(zoom["sample_indices"], points)
        np.testing.assert_allclose(zoom["time_sec"], points / 250)
        np.testing.assert_array_equal(zoom["traces"], x[:, points])
        for field in ("psd", "fc", "ptp_uv", "trend", "max_abs_uv", "rms_uv"):
            assert full[field] == zoom[field]
    for args in (
        {"zoom": 3},
        {"zoom": True},
        {"offset": True},
        {"offset": -1},
        {"offset": 1.1},
        {"offset": float("nan")},
    ):
        with pytest.raises(ValueError):
            signal_preview(tools, path, **args)


def test_zoom_preserves_interior_extremes_even_with_larger_offscreen_values(tools, save):
    from eeg_agent.preview import signal_preview

    samples = np.zeros((1, 7697))
    samples[0, [2118, 2683, 3457, 4043]] = [1000, 91, -72, -1000]
    path = save("offscreen.npz", data=samples, sfreq=1000, channel_names=["Fz"])
    view = signal_preview(tools, path, zoom=4, offset=0.367)
    assert view["sample_indices"][0] == 2118 and view["sample_indices"][-1] == 4043
    assert view["sample_indices"][1] == 2119 and view["sample_indices"][-2] == 4042
    assert min(view["traces"][0][1:-1]) == -72
    assert max(view["traces"][0][1:-1]) == 91
    assert view["ptp_uv"] == [2000] and view["max_abs_uv"] == [1000]


@pytest.mark.parametrize(
    "width,zoom,offset,first,last", [(100, 2, 0.58, 29, 79), (200, 8, 0.56, 98, 123)]
)
def test_viewport_edges_do_not_lose_samples_at_roundoff(tools, save, width, zoom, offset, first, last):
    from eeg_agent.preview import signal_preview

    source = save("border.npz", data=np.arange(width, dtype=float)[None, :], sfreq=200)
    v = signal_preview(tools, source, zoom=zoom, offset=offset, max_points=last - first + 1)
    assert v["sample_indices"] == list(range(first, last + 1))
    assert not v["trace_decimated"]


def test_short_last_interval_cannot_be_zoomed_past_original_sample_count(tools, save):
    from eeg_agent.preview import signal_preview

    source = save("tail.npz", data=np.arange(2002, dtype=float)[None, :], sfreq=200)
    with pytest.raises(ValueError, match="缩放"):
        signal_preview(tools, source, window=1, zoom=8, offset=1)
    assert signal_preview(tools, source, window=1)["sample_indices"] == [0, 1]


def test_trace_scale_statistics_use_all_samples_in_selected_order(tools, save):
    from eeg_agent.preview import signal_preview

    values = np.array([[8.0, 12, 16, 12], [77.0] * 4, [-16.0, -22, -22, -28]])
    samples = np.tile(values, 500)
    samples[0, 2] = 90000
    path = save("baseline.npz", data=samples, channel_names=["Fz", "Cz", "Pz"], sfreq=200)
    for options in ({"max_points": 9}, {"zoom": 8, "offset": 1}):
        view = signal_preview(tools, path, channels=["Pz", "Fz", "Cz"], **options)
        assert view["median_uv"] == [-22, 12, 77]
        assert view["p99_abs_dev_uv"] == [6, 4, 0]
        assert view["max_abs_uv"] == [28, 90000, 77]
        assert view["ptp_uv"] == [12, 89992, 0]
        np.testing.assert_array_equal(view["traces"], samples[[2, 0, 1]][:, view["sample_indices"]])


def test_bdf_retypes_auxiliary_sensors_before_preview(tools, save):
    from eeg_agent.preview import signal_preview

    names = ["Fz", "VPVA", "VNVB", "HPHL", "HNHR", "Erbs", "Mass", "OrbOcc", "Resp", "Cz"]
    n = len(names)
    general = (
        " " * 160 + "01.01.2512.00.00"
        + f"{256 * (1 + n):<8}" + " " * 44 + f"{1:<8}{1:<8}{n:<4}"
    )
    limits = "-8388608" * n + "8388607 " * n
    channels = (
        "".join(f"{name:<16}" for name in names)
        + " " * (80 * n) + "uV      " * n + limits * 2
        + " " * (80 * n) + "128     " * n + " " * (32 * n)
    )
    samples = np.arange(128 * n, dtype="<i4").reshape(n, 128)
    payload = samples.view("u1").reshape(-1, 4)[:, :3].tobytes()
    path = save("multi.bdf", archive_bytes=b"\xffBIOSEMI" + (general + channels).encode() + payload)
    view = signal_preview(tools, path)
    assert view["channels"] == ["Fz", "Cz"]
    np.testing.assert_allclose(view["traces"], samples[[0, -1]])
