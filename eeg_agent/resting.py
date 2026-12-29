"""Recognize auxiliary sensors and supported resting-state marker streams."""

import re

import numpy as np


def type_auxiliary(raw):
    """Retain auxiliary signals without letting them enter an EEG reference."""
    ocular = {"HEOG", "VEOG", "VPVA", "VNVB", "HPHL", "HNHR", "EOG", "EOG1", "EOG2"}
    tdbrain = {"VPVA", "VNVB", "HPHL", "HNHR", "ERBS", "MASS"} <= {
        name.upper() for name in raw.ch_names
    }
    mapping = {}
    for name, kind in zip(raw.ch_names, raw.get_channel_types(), strict=True):
        if kind != "eeg":
            continue
        key = name.upper()
        if key in ocular or key.startswith("EOG-"):
            mapping[name] = "eog"
        elif tdbrain and key in {"ERBS", "MASS", "ORBOCC", "RESP"}:
            mapping[name] = "misc"
    if mapping:
        raw.set_channel_types(mapping, verbose="ERROR")
    return raw


def attach_eeglab_events(raw, events):
    """Preserve EEGLAB's one-based sample latencies, including fractional ones."""
    import mne

    sf = raw.info["sfreq"]
    markers = []
    for event in np.asarray(events).reshape(-1):
        latency = getattr(event, "latency", None)
        kind = getattr(event, "type", None)
        duration = getattr(event, "duration", 0)
        if latency is None or kind is None:
            raise ValueError("EEG.event 缺少 latency 或 type，无法核对事件边界")
        start = (float(latency) - 1) / sf
        seconds = float(duration) / sf if np.size(duration) else 0.0
        if not np.isfinite([start, seconds]).all() or seconds < 0:
            raise ValueError("EEG.event 位置或时长无效")
        label = str(int(kind)) if isinstance(kind, float) and kind.is_integer() else str(kind)
        markers.append((start, seconds, label))
    if markers:
        raw.set_annotations(mne.Annotations(*zip(*markers)))
        if not len(raw.annotations):
            raise ValueError("EEG.event 全部位于信号之外，请核对输入")


def _hbn(markers, end):
    switches = {
        "instructed_toOpenEyes": ("Eyes Open", 20),
        "instructed_toCloseEyes": ("Eyes Closed", 30),
    }
    starts = [t for t, label in markers if label == "resting_start"]
    if not starts and not any(label in switches for _, label in markers):
        return []
    if len(starts) != 1:
        raise ValueError("HBN requires exactly one resting_start marker")
    start = starts[0]
    # Resolve the stop before processing switches. A switch and "break cnt"
    # may share a timestamp, and their order in the input must not matter.
    end = min(
        (t for t, label in markers if t >= start and label.lower() == "break cnt"),
        default=end,
    )
    transitions = [(t, label) for t, label in markers if start <= t <= end and label in switches]
    if end <= start or not set(switches).issubset(label for _, label in transitions):
        raise ValueError("HBN resting interval has incomplete eye-state instructions")
    state = switches["instructed_toCloseEyes"]
    blocks = []
    previous_switch = None
    for time, label in transitions:
        if time >= end:
            break
        if time == previous_switch and switches[label] != state:
            raise ValueError("HBN has conflicting eye-state instructions at the same time")
        if time > start:
            blocks.append((start, time, *state))
        start, state = time, switches[label]
        previous_switch = time
    if start < end:
        blocks.append((start, end, *state))
    return blocks


def _periodic(events, end, max_gap):
    """Merge repeating markers only within the same condition and time block."""
    blocks = []
    previous = None
    for time, width, label, code in events:
        stop = min(time + width, end)
        if previous is not None and blocks[-1][3] == code and time - previous <= max_gap:
            blocks[-1][1] = max(blocks[-1][1], stop)
        else:
            if blocks:
                blocks[-1][1] = min(blocks[-1][1], time)
            blocks.append([time, stop, label, code])
        previous = time
    return [tuple(b) for b in blocks]


def is_exclusion(label):
    """MNE bad spans, discontinuities, and explicit artifact labels."""
    return (
        label.strip()
        .casefold()
        .startswith(("bad", "edge", "boundary", "new segment", "artifact", "artefact"))
    )


def annotation_intervals(raw):
    """Separate task intervals from bad spans and point discontinuities."""
    intervals, exclusions = [], []
    single_sample = 1.0 / raw.info["sfreq"]
    for onset, duration, label in zip(
        raw.annotations.onset, raw.annotations.duration, raw.annotations.description, strict=True
    ):
        start = float(onset - raw.first_time)
        stop = start + float(duration)
        label = str(label).strip()
        if not np.isfinite([start, stop]).all() or stop < start:
            raise ValueError("Invalid annotation onset or duration")
        if is_exclusion(label):
            # EEGLAB may place a final cut half a sample beyond the last datum.
            # No sample follows it, so it cannot start another event interval.
            if duration == 0 and start > (raw.n_times - 1) * single_sample + 1e-9:
                continue
            exclusions.append((start, stop))
        elif duration > single_sample + 1e-9:
            intervals.append((start, stop, label))
    return intervals, exclusions


def exclude_artifacts(blocks, exclusions):
    """Subtract sorted bad spans and split at point cuts, preserving labels and codes."""
    if not exclusions:
        return blocks
    exclusions = sorted(exclusions)
    kept = []
    index = 0
    for start, stop, *state in blocks:
        while index < len(exclusions) and exclusions[index][1] <= start:
            index += 1
        while index < len(exclusions) and exclusions[index][0] < stop:
            left, right = exclusions[index]
            if left > start:
                kept.append((start, left, *state))
            start = max(start, right)
            if right > stop:
                break  # The same artifact may also cover the following state.
            index += 1
        if start < stop:
            kept.append((start, stop, *state))
    if not kept:
        raise ValueError("No valid event intervals remain after excluding artifacts")
    return kept


def resting_blocks(raw):
    """Only match supported filename and marker combinations. Never default to whole-file windows."""
    name = getattr(raw, "_eeg_source_name", "").lower()
    markers = [
        (float(t - raw.first_time), str(label).strip())
        for t, label in zip(raw.annotations.onset, raw.annotations.description, strict=True)
        if not is_exclusion(str(label))
    ]
    end = raw.n_times / raw.info["sfreq"]
    if name.endswith("_task-restingstate_eeg.set"):
        return _hbn(markers, end)
    if re.fullmatch(r"sub-\d+\.vhdr", name):
        states = {"S200": ("Eyes Open", 200), "S210": ("Eyes Closed", 210)}
        series = [(t, k.replace(" ", "").split("/")[-1]) for t, k in markers]
        if set(states).issubset(key for _, key in series):
            return _periodic([(t, 2.0, *states[k]) for t, k in series if k in states], end, 2.25)
    if "_task-rest_run-" in name and name.endswith("_eeg.set") or name.endswith("_rest.mat"):
        # PRED+CT: each condition has both 500 ms and 2000 ms markers.
        widths = {
            str(code + offset): (width, code)
            for code in range(1, 7)
            for offset, width in ((0, 0.5), (10, 2.0))
        }
        if not set(widths).issubset(k for _, k in markers):
            return []
        events = []
        for t, key in markers:
            if key in widths:
                width, code = widths[key]
                events.append((t, width, "Eyes Closed" if code % 2 else "Eyes Open", code))
        return _periodic(events, end, 3.0)
    return []
