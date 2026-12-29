import hashlib

import mne
import numpy as np
import pytest
from scipy.io import savemat

from eeg_agent.qc import assess_windows
from eeg_agent.resting import type_auxiliary
from eeg_universal import Settings, load_blocks, load_raw, make_windows


def _record(markers, name):
    raw = mne.io.RawArray(np.zeros((1, 10000)), mne.create_info(["Cz"], 100, "eeg"), verbose=False)
    raw.set_annotations(mne.Annotations([t for t, _ in markers], 0, [s for _, s in markers]))
    raw._eeg_source_name = name
    return raw


def test_hbn_terminal_half_sample_boundary_has_no_samples_to_split():
    raw = _record(
        [
            (2, "resting_start"),
            (12, "instructed_toOpenEyes"),
            (17, "instructed_toCloseEyes"),
            (99.995, "boundary"),
        ],
        "sub-demo_task-RestingState_eeg.set",
    )
    assert load_blocks(None, raw, "Unknown") == [
        (2, 12, "Eyes Closed", 30),
        (12, 17, "Eyes Open", 20),
        (17, 100, "Eyes Closed", 30),
    ]


def test_hbn_uses_only_rest_interval():
    raw = _record(
        [
            (0, "boundary"),
            (2, "resting_start"),
            (12, "instructed_toOpenEyes"),
            (17, "instructed_toCloseEyes"),
            (21, "break cnt"),
            (24, "start_other"),
        ],
        "sub-demo_task-RestingState_eeg.set",
    )
    assert load_blocks(None, raw, "Unknown") == [
        (2, 12, "Eyes Closed", 30),
        (12, 17, "Eyes Open", 20),
        (17, 21, "Eyes Closed", 30),
    ]


def test_lemon_does_not_bridge_gaps():
    raw = _record(
        [(2, "Stimulus/S 200"), (4, "Stimulus/S 200"), (12, "Stimulus/S 210")], "sub-123456.vhdr"
    )
    raw.annotations.duration[:] = 1 / raw.info["sfreq"]
    assert load_blocks(None, raw, "Unknown") == [
        (2, 6, "Eyes Open", 200),
        (12, 14, "Eyes Closed", 210),
    ]


_HBN = "sub-demo_task-RestingState_eeg.set"
_REST = [
    (2, 0, "resting_start"),
    (12, 0, "instructed_toOpenEyes"),
    (17, 0, "instructed_toCloseEyes"),
    (21, 0, "break cnt"),
]


def _annotated(rows, name="unknown.set", *, first_samp=0):
    raw = mne.io.RawArray(
        np.zeros((1, 10000)),
        mne.create_info(["Cz"], 100, "eeg"),
        first_samp=first_samp,
        verbose=False,
    )
    raw.set_annotations(mne.Annotations(*zip(*rows)))
    raw._eeg_source_name = name
    return raw


@pytest.mark.parametrize("break_first", [True, False])
def test_hbn_simultaneous_instruction_applies_at_start_and_stops_at_break(break_first):
    finish = [(15, 0, "instructed_toOpenEyes"), (15, 0, "break cnt")]
    rows = [
        (2, 0, "resting_start"),
        (2, 0, "instructed_toOpenEyes"),
        (9, 0, "instructed_toCloseEyes"),
        *(finish[::-1] if break_first else finish),
    ]
    raw = _annotated(rows, _HBN)
    assert load_blocks(None, raw, "Unknown") == [
        (2, 9, "Eyes Open", 20),
        (9, 15, "Eyes Closed", 30),
    ]


def test_hbn_artifact_outside_rest_cannot_replace_resting_state():
    raw = _annotated(_REST + [(30, 4, "BAD movement")], _HBN)
    assert load_blocks(None, raw, "Unknown") == [
        (2, 12, "Eyes Closed", 30),
        (12, 17, "Eyes Open", 20),
        (17, 21, "Eyes Closed", 30),
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [
            (2, 0, "resting_start"),
            (5, 0, "instructed_toOpenEyes"),
            (9, 0, "break cnt"),
            (15, 0, "instructed_toCloseEyes"),
            (20, 4, "calibration"),
        ],
        [
            (2, 0, "resting_start"),
            (5, 0, "instructed_toOpenEyes"),
            (5, 0, "instructed_toCloseEyes"),
            (9, 0, "break cnt"),
        ],
    ],
)
def test_hbn_incomplete_or_contradictory_states_require_review(rows):
    with pytest.raises(ValueError, match="HBN"):
        load_blocks(None, _annotated(rows, _HBN), "Unknown")


def test_hbn_overlapping_bad_spans_and_cuts_keep_original_codes_and_windows():
    raw = _annotated(
        _REST
        + [
            (5, 0, "boundary"),
            (5, 0, "EDGE boundary"),
            (8, 3, "BAD movement"),
            (10, 3, "bad_blink"),
            (16, 2, "BAD_ACQ_SKIP"),
            (19, 0, "BAD boundary"),
        ],
        _HBN,
    )
    blocks = load_blocks(None, raw, "Unknown")
    assert blocks == [
        (2, 5, "Eyes Closed", 30),
        (5, 8, "Eyes Closed", 30),
        (13, 16, "Eyes Open", 20),
        (18, 19, "Eyes Closed", 30),
        (19, 21, "Eyes Closed", 30),
    ]
    _, starts, ends, labels, ids = make_windows(raw, Settings(window_seconds=2), blocks)
    np.testing.assert_array_equal(starts, [2, 5, 13, 19])
    np.testing.assert_array_equal(ends, [4, 7, 15, 21])
    assert labels.tolist() == ["Eyes Closed", "Eyes Closed", "Eyes Open", "Eyes Closed"]
    assert ids.tolist() == [0, 1, 2, 4]


def test_lemon_positive_auxiliary_duration_does_not_override_marker_protocol():
    rows = [
        (2, 0.01, "Stimulus/S 200"),
        (4, 0.01, "Stimulus/S 200"),
        (3, 0, "EDGE boundary"),
        (8, 0.01, "Stimulus/S 210"),
        (8.5, 0.5, "BAD motion"),
        (30, 3, "calibration"),
    ]
    assert load_blocks(None, _annotated(rows, "sub-123.vhdr"), "Unknown") == [
        (2, 3, "Eyes Open", 200),
        (3, 6, "Eyes Open", 200),
        (8, 8.5, "Eyes Closed", 210),
        (9, 10, "Eyes Closed", 210),
    ]


def test_unknown_protocol_retains_only_real_intervals_relative_to_recording_start():
    rows = [(1, 0.01, "pulse"), (3, 9, "trial"), (6, 0, "boundary"), (8, 2, "BAD motion")]
    raw = _annotated(rows, first_samp=500)
    assert load_blocks(None, raw, "Unknown") == [
        (3, 6, "trial"),
        (6, 8, "trial"),
        (10, 12, "trial"),
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [(2, 0.01, "pulse"), (5, 4, "BAD movement")],
        [(3, 8, "trial"), (2, 12, "BAD artifact")],
        [(3, 0, "EDGE boundary"), (9, 0, "boundary")],
    ],
)
def test_unknown_protocol_never_invents_an_interval_from_artifacts(rows):
    with pytest.raises(ValueError, match="instantaneous markers|valid|artifact|排除"):
        load_blocks(None, _annotated(rows), "Unknown")


def test_explicit_tsv_overrides_protocol_and_still_honors_recording_breaks(tmp_path):
    path = tmp_path / "events.tsv"
    path.write_text("onset\tduration\ttrial_type\tevent_code\n3\t12\ttask\t5\n")
    before = hashlib.sha256(path.read_bytes()).digest()
    raw = _annotated(_REST + [(5, 0, "boundary"), (7, 2, "BAD movement")], _HBN)
    try:
        assert load_blocks(path, raw, "Unknown") == [
            (3, 5, "task", 5),
            (5, 7, "task", 5),
            (9, 15, "task", 5),
        ]
    finally:
        assert hashlib.sha256(path.read_bytes()).digest() == before


def test_tsv_artifacts_and_raw_discontinuities_are_both_respected(tmp_path):
    path = tmp_path / "segments.tsv"
    path.write_text("onset\tduration\ttrial_type\n0\t15\ttask\n3\t0\tboundary\n6\t3\tBAD blink\n")
    before = hashlib.sha256(path.read_bytes()).digest()
    raw = _annotated([(11, 0, "EDGE boundary")])
    try:
        assert load_blocks(path, raw, "Unknown") == [
            (0, 3, "task"),
            (3, 6, "task"),
            (9, 11, "task"),
            (11, 15, "task"),
        ]
    finally:
        assert hashlib.sha256(path.read_bytes()).digest() == before


def test_predct_event_latencies_are_one_based_and_need_protocol(tmp_path):
    events = []
    for code in range(1, 7):
        start = 1 + (code - 1) * 500
        events.extend({"type": str(code), "latency": start + j * 50} for j in range(8))
        events.extend({"type": str(code + 10), "latency": start + j * 200} for j in range(2))
    path = tmp_path / "synthetic_REST.mat"
    savemat(path, {"EEG": {"data": np.ones((2, 3000)), "srate": 100, "event": events}})
    before = hashlib.sha256(path.read_bytes()).digest()
    with load_raw(path) as raw:
        assert len(raw.annotations) == 60
        blocks = load_blocks(None, raw, "Unknown")
        assert len(blocks) == 6
        assert blocks[0] == (0, 4, "Eyes Closed", 1)
        assert blocks[-1] == (25, 29, "Eyes Open", 6)
        raw._eeg_source_name = "unknown.mat"
        with pytest.raises(ValueError, match="instantaneous markers"):
            load_blocks(None, raw, "Unknown")
    assert hashlib.sha256(path.read_bytes()).digest() == before


def test_tdbrain_excludes_auxiliary_signals():
    names = ["F3", "Cz", "VPVA", "VNVB", "HPHL", "HNHR", "Erbs", "Mass", "OrbOcc", "Resp"]
    raw = mne.io.RawArray(np.zeros((10, 100)), mne.create_info(names, 250, "eeg"), verbose=False)
    assert type_auxiliary(raw).get_channel_types() == ["eeg"] * 2 + ["eog"] * 4 + ["misc"] * 4


def test_qc_displays_offset_without_removing_flags():
    data = np.tile([9999, 10000, 10001, 10000], 100)[None, None, :]
    ch = assess_windows(data, 250)["channels"][0]
    assert ch["median_uv"] == 10000 and ch["centered_max_uv"] == 1
    assert "high_amplitude" in ch["issues"]
