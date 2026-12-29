"""Bounded, read-only workbench views. These are Python APIs, not agent tools."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.lib import format as npy

from .features import DEFAULT_BANDS, UNIT_TO_UV
from .mat import StructuredEEG
from .numeric import array_header as _header
from .numeric import generated_channel_names
from .tools import EEGTools

_MIB = 1024**2
_MAX_BYTES = 512 * _MIB
_MAX_CHANNELS = 256
_MAX_WINDOW_VALUES = 1024**2
_MAX_SELECTED_VALUES = 4 * _MAX_WINDOW_VALUES
_MNE_FORMATS = {".edf", ".bdf", ".set", ".vhdr", ".raw"}


@contextmanager
def _checked_calculation():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            yield
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("计算结果超出数值范围，请检查采样率、振幅与单位") from exc
        except (BadZipFile, EOFError) as exc:
            raise ValueError("NPZ 内容不完整，请检查文件") from exc


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} 必须是 {low}..{high} 的整数")
    return value


def _numeric_header(path, limit, input_sfreq):
    size = path.stat().st_size
    if size > limit:
        raise ValueError(f"文件超过读取上限 (limit {limit} bytes)，请分段保存")
    if path.suffix.lower() == ".mat":
        from .mat import matrix_header

        key, shape, dtype, rate = matrix_header(path, input_sfreq, limit)
        return math.prod(shape) * dtype.itemsize, shape, dtype, {"sfreq": rate, "mat_key": key}, set()
    if path.suffix.lower() == ".npy":
        with path.open("rb") as stream:
            shape, _, dtype = _header(stream, "data", size)
        if len(shape) != 2:
            raise ValueError("NPY 须为连续二维信号，窗口数据请使用 NPZ")
        return size, shape, dtype, {}, set()

    with ZipFile(path) as archive:
        members = archive.infolist()
        size = sum(m.file_size for m in members)
        if size > limit or len(members) > 256:
            raise ValueError(
                f"NPZ 展开体积或成员数超过上限 (limit {limit} bytes, 256 arrays)，请分段保存"
            )
        names = set(archive.namelist())
        if len(names) != len(members) or "data.npy" not in names:
            raise ValueError("NPZ 需要唯一的 data 数组，不能含有重名成员")
        fields = {}
        for member in members:
            # read_npz also accesses optional members. Check their headers too.
            name = member.filename
            if not name.endswith(".npy"):
                raise ValueError(f"NPZ 成员须为 NPY 数组，收到 {name!r}")
            if name not in ("data.npy", "fc.npy") and member.file_size > 4 * _MIB:
                raise ValueError(f"{name} 元数据超过上限 (limit 4 MiB)")
            with archive.open(member) as stream:
                dims, _, kind = _header(stream, name, member.file_size)
            if name == "data.npy":
                shape, dtype = dims, kind
            if name in (
                "sfreq.npy",
                "data_unit.npy",
                "channel_names.npy",
                "channels_assumed.npy",
                "metadata_json.npy",
            ):
                if name != "metadata_json.npy" and member.file_size > 256 * 1024:
                    raise ValueError(f"{name} 元数据超过上限 (limit 256 KiB)")
                with archive.open(member) as stream:
                    fields[name[:-4]] = npy.read_array(stream, allow_pickle=False)
        return size, shape, dtype, fields, names


def _rate(value):
    if isinstance(value, np.ndarray):
        if value.size != 1 or value.dtype.kind not in "fiu":
            raise ValueError("sfreq 须为单个数值")
        value = value.item()
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 1e-6 <= value <= 1e6:
        raise ValueError("缺失或无效的采样率 sfreq，请检查文件或为连续数据提供 input_sfreq (Hz)")
    return float(value)


def inspect_numeric(
    tools: EEGTools,
    source: str | Path,
    *,
    input_sfreq: float | None = None,
    input_channels: Sequence[str] | None = None,
    mat_unit: str = "uV",
    max_uncompressed_bytes: int = _MAX_BYTES,
) -> dict:
    """Inspect numeric headers without loading EEG, including load_raw's 2D overrides."""
    path = tools._resolve(source, suffix={".npz", ".npy", ".mat"})
    limit = min(
        _integer(max_uncompressed_bytes, "max_uncompressed_bytes", 1, 2**63 - 1),
        int(tools.max_source_mb * _MIB),
    )
    try:
        size, shape, dtype, fields, names = _numeric_header(path, limit, input_sfreq)
    except (BadZipFile, EOFError, NotImplementedError, OSError) as exc:
        raise ValueError("无法读取 NPY/NPZ/MAT 数组头，请检查文件是否完整") from exc
    if len(shape) not in (2, 3) or min(shape) <= 0 or dtype.kind not in "fiu":
        raise ValueError("data 需要非空的二维连续信号或三维窗口信号，且必须是实数")
    continuous = len(shape) == 2
    sfreq = _rate(input_sfreq if continuous and input_sfreq is not None else fields.get("sfreq"))
    channels = input_channels if continuous else None
    if channels is None and "channel_names" in fields:
        raw = fields["channel_names"]
        if raw.ndim != 1 or raw.size > _MAX_CHANNELS:
            raise ValueError("channel_names 必须是一维数组")
        channels = raw.astype(str).tolist()
    assumed = channels is None or (
        (not continuous or input_channels is None) and generated_channel_names(fields)
    )
    n_channels, n_samples = shape[-2:]
    if channels is not None:
        if not isinstance(channels, (list, tuple)):
            raise ValueError("input_channels 须为通道名列表")
        if continuous and len(channels) == n_samples and len(channels) != n_channels:
            n_channels, n_samples = n_samples, n_channels
        if (
            len(channels) != n_channels
            or any(not isinstance(c, str) or not c.strip() or len(c) > 128 for c in channels)
            or len(set(channels)) != n_channels
        ):
            raise ValueError("channel_names 与通道数不符、为空、过长或重复")
    if n_channels > _MAX_CHANNELS or n_samples < 2:
        raise ValueError(f"信号需至少 2 个采样点，通道数不得超过 {_MAX_CHANNELS} (limit)")
    if channels is None:
        prefix = "EEG" if continuous else "Ch"
        channels = [f"{prefix}{i + 1}" for i in range(n_channels)]
    unit = (
        str(fields["data_unit"].item())
        if "data_unit" in fields
        else str(mat_unit if continuous else "uV")
    )
    if continuous:
        unit = unit.strip()
    if unit.lower() not in UNIT_TO_UV:
        raise ValueError("data_unit 应为 V、mV 或 µV")
    return {
        "source": str(path),
        "kind": "continuous" if continuous else "windowed",
        "shape": list(shape),
        "n_samples": n_samples,
        "sfreq": sfreq,
        "channels": list(map(str, channels)),
        "channels_assumed": assumed,
        "source_unit": unit,
        "unit_assumed": "data_unit" not in fields,
        "uncompressed_bytes": size,
        **({"mat_key": fields["mat_key"]} if "mat_key" in fields else {}),
        "has_window_times": (
            "window_times_sec.npy" in names or {"window_start_sec.npy", "window_end_sec.npy"} <= names
        ),
        "has_fc": "fc.npy" in names,
    }


class _WindowArray:
    """Array-like first-axis selection from an already checked NPY member.

    Decode C-order windows and Fortran-order columns in bounded blocks. Skipped
    compressed bytes still cost CPU. Drain the member to retain ZIP CRC checks.
    """

    def __init__(self, archive, name):
        self.archive = archive
        self.member = archive.getinfo(name + ".npy")
        with archive.open(self.member) as reader:
            self.shape, self.fortran, self.dtype = _header(reader, name, self.member.file_size)
            self.offset = reader.tell()
        self.ndim = len(self.shape)
        if self.dtype.kind not in "fiu":
            raise ValueError(f"{name} 必须为实数数组")

    def __getitem__(self, indices):
        rows = np.asarray(indices, dtype=np.intp)
        n = self.shape[0]
        width = math.prod(self.shape[1:])
        if (
            rows.ndim != 1
            or rows.size * width > _MAX_SELECTED_VALUES
            or np.any(rows < 0)
            or np.any(rows >= n)
            or np.any(np.diff(rows) <= 0)
        ):
            raise ValueError("所选窗口无效或超过预览上限")
        selected = np.empty((len(rows), width), dtype=self.dtype)
        with self.archive.open(self.member) as stream:
            stream.read(self.offset)
            if self.fortran:
                block = max(1, _MIB // (n * self.dtype.itemsize))
                for i in range(0, width, block):
                    end = min(i + block, width)
                    raw = stream.read((end - i) * n * self.dtype.itemsize)
                    values = np.frombuffer(raw, dtype=self.dtype).reshape(end - i, n)
                    selected[:, i:end] = values[:, rows].T
            else:
                row_bytes = width * self.dtype.itemsize
                for target, row in enumerate(rows):
                    remaining = self.offset + int(row) * row_bytes - stream.tell()
                    while remaining:
                        chunk = stream.read(min(_MIB, remaining))
                        if not chunk:
                            raise ValueError("NPZ 数组提前结束")
                        remaining -= len(chunk)
                    selected[target] = np.frombuffer(
                        stream.read(row_bytes), dtype=self.dtype, count=width
                    )
            while stream.read(_MIB):
                pass
        return selected.reshape((len(rows), *self.shape[1:]), order="F" if self.fortran else "C")

    def __array__(self, dtype=None, copy=None):
        # Legacy one-matrix FC. read_npz checks (n_channels, n_channels) first.
        if self.ndim != 2 or math.prod(self.shape) > _MAX_CHANNELS**2:
            raise ValueError("不能整体载入此矩阵")
        with self.archive.open(self.member) as stream:
            return np.asarray(npy.read_array(stream, allow_pickle=False), dtype=dtype)


def _windowed(info, window, max_windows):
    from eeg_visualization import read_npz

    n, c, samples = info["shape"]
    _integer(window, "window", 0, n - 1)
    if c * samples > _MAX_WINDOW_VALUES or n > 1_000_000:
        raise ValueError("窗口过大或过多，超出预览上限 (limit)，请先拆分文件")
    values_per_window = c * max(samples, c) if info["has_fc"] else c * samples
    limit = min(max_windows, _MAX_SELECTED_VALUES // values_per_window)
    if limit < min(max_windows, n):
        info["warnings"].append(f"为限制内存，本次抽取 {limit} 个窗口。")
    try:
        record = read_npz(
            info["source"], max_windows=limit, preferred_window=window, window_reader=_WindowArray
        )
    except (AttributeError, TypeError, IndexError, RecursionError) as exc:
        raise ValueError("窗口化 NPZ 的标签或元数据格式无效") from exc
    if not isinstance(record.metadata, dict):
        raise ValueError("metadata_json 须为 JSON 对象")  # noqa: TRY004 - malformed NPZ content
    if info["has_window_times"]:
        times = record.times
        if (
            times.shape != (len(record.indices), 2)
            or not np.isfinite(times).all()
            or np.any(times[:, 1] <= times[:, 0])
            or np.any(np.abs((times[:, 1] - times[:, 0]) * record.sfreq - samples) > 1)
        ):
            raise ValueError("窗口时间无效，请检查 window_times_sec 或窗口起止时间")
    return record


def _numeric_slice(info, start, stop):
    """Slice NPY/NPZ streams. SciPy loads the selected MAT variable in full."""
    path = Path(info["source"])
    channels = len(info["channels"])
    if path.suffix.lower() == ".mat":
        from .mat import read_matrix

        matrix = read_matrix(path, info["mat_key"], info["shape"])
        if matrix.shape[0] != channels:
            matrix = matrix.T
        return matrix[:, start:stop].copy(), None
    positions = None
    with ExitStack() as stack:
        if path.suffix.lower() == ".npz":
            archive = stack.enter_context(ZipFile(path))
            if "channel_positions_xyz.npy" in archive.namelist():
                with archive.open("channel_positions_xyz.npy") as pos:
                    positions = npy.read_array(pos, allow_pickle=False)
            member = archive.getinfo("data.npy")
            size = member.file_size
            stream = stack.enter_context(archive.open(member))
        else:
            size = path.stat().st_size
            stream = stack.enter_context(path.open("rb"))
        shape, fortran, dtype = _header(stream, "data", size)
        if list(shape) != info["shape"] or dtype.kind not in "fiu":
            raise ValueError("data 在预检后发生变化，请重新打开")
        offset = stream.tell()

        def read(offset_samples, count):
            stream.seek(offset + offset_samples * dtype.itemsize)
            return np.frombuffer(stream.read(count * dtype.itemsize), dtype=dtype, count=count)

        length = stop - start
        # With samples first in storage, each sample contains all channels.
        if fortran != (shape[0] != channels):
            values = read(start * channels, length * channels).reshape(length, channels).T
        else:
            values = np.stack([read(i * info["n_samples"] + start, length) for i in range(channels)])
    return values, positions


def _continuous(info, window, raw=None):
    from eeg_visualization import EEGRecord

    sfreq, names, n = info["sfreq"], info["channels"], info["n_samples"]
    # Choose one width for the entire recording, including the case where
    # a lone trailing sample will be appended to the final complete segment.
    seconds = 10
    if raw is not None:
        for seconds in range(10, 0, -1):
            width = max(2, round(sfreq * seconds))
            longest = min(n, width) + int(n > width and n % width == 1)
            if longest * len(names) <= _MAX_WINDOW_VALUES:
                break
        else:
            raise ValueError("连续数据每秒超出预览上限 (limit)，请先降采样或拆分通道")
    segment = max(2, round(sfreq * seconds))
    # Include a single trailing sample in the preceding segment.
    count = (n + segment - 2) // segment
    _integer(window, "window", 0, count - 1)
    start = window * segment
    stop = n if window == count - 1 else start + segment
    if (stop - start) * len(names) > _MAX_WINDOW_VALUES:
        raise ValueError("连续数据片段超出预览上限 (limit)，请先降采样或拆分通道")
    if raw is None:
        values, positions = _numeric_slice(info, start, stop)
    else:
        values = raw.get_data(picks=names, start=start, stop=stop)
        positions = None
    unit = info["source_unit"]
    # MNE get_data() returns volts, even for a MAT file supplied in mV or µV.
    factor = UNIT_TO_UV["v" if raw is not None else unit.lower()]
    data = np.asarray(values, dtype=np.float64) * factor
    if not np.isfinite(data).all():
        raise ValueError("当前片段包含非有限值，请先检查原始数据")
    info["recording_seconds"] = n / sfreq
    info["warnings"].append(
        f"连续信号按约 {seconds} 秒分段，仅预览当前 {(stop - start) / sfreq:g} 秒。未执行预处理。"
    )
    return EEGRecord(
        path=Path(info["source"]),
        data=data[None],
        sfreq=sfreq,
        channels=names,
        dataset="",
        subject="",
        times=np.array([[start, stop]]) / sfreq,
        labels=[],
        fc=None,
        metadata={},
        n_total_windows=count,
        indices=np.array([window]),
        source_unit=unit,
        positions_xyz=positions,
    )


def _raw_info(path, raw, limit, *, mat_unit=None):
    """Select physical EEG channels after validating multi-file sources in _resolve."""
    import mne

    ext = path.suffix.lower()
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if not 1 <= len(picks) <= _MAX_CHANNELS or raw.n_times < 2:
        raise ValueError(f"预览需要 1..{_MAX_CHANNELS} 个 EEG 通道和至少 2 个采样点")
    warnings = []
    # Top-level EEGLAB arrays can appear lazy but MNE caches the entire
    # embedded signal on the first get_data(). A separate FDT stays seekable.
    embedded = ext == ".set" and any(
        name is not None and Path(name).resolve() == path for name in raw.filenames
    )
    if ext in {".set", ".vhdr"} and not embedded and not raw.preload:
        # MNE derives BrainVision's sample count by flooring file size, while
        # EEGLAB trusts the header. Neither excludes a truncated final frame.
        if ext == ".set":
            width = 4  # external EEGLAB FDT uses float32
        elif raw._raw_extras[0].get("offsets") is not None:
            width = None  # ASCII, indexed by line offsets
        else:
            width = {"short": 2, "int": 4, "single": 4}.get(raw.orig_format)
        expected_samples = len(raw.ch_names) * raw.n_times
        if width and Path(raw.filenames[0]).stat().st_size != expected_samples * width:
            raise ValueError("伴随数据文件的字节数与完整采样帧不符，请检查文件是否被截断")
    if embedded or raw.preload:
        if len(raw.ch_names) * raw.n_times * 8 > limit:
            raise ValueError(f"完整信号超过预览上限 (limit {limit} bytes)，请先拆分记录")
        if mat_unit is not None:
            warnings.append(f"MAT 结构体需完整读取，按输入设置采用 {mat_unit}。")
        elif embedded:
            warnings.append("SET 内嵌信号可能完整载入内存，大记录建议另存为 SET 和 FDT。")
        else:
            warnings.append("读取器已将完整记录载入内存。")
    unit_assumed = mat_unit is not None or bool(getattr(raw, "_eeg_unit_assumed", False))
    if ext == ".raw" and unit_assumed:
        warnings.append("EGI 位深或量程缺失，MNE 按每个输入单位 1 µV 换算，请核对采集参数。")
    assumed = bool(getattr(raw, "_eeg_channels_assumed", False))
    if assumed:
        warnings.append("原始通道名缺失或为自动编号，不能据此匹配电极。")
    if len(picks) != len(raw.ch_names):
        warnings.append(f"仅预览 EEG 通道，已排除 {len(raw.ch_names) - len(picks)} 个其他通道。")
    info = {
        "source": str(path),
        "kind": "continuous",
        "sfreq": _rate(raw.info["sfreq"]),
        "n_samples": int(raw.n_times),
        "channels": [raw.ch_names[i] for i in picks],
        "source_unit": mat_unit or "V",
        "unit_assumed": unit_assumed,
        "channels_assumed": assumed,
        "has_window_times": True,
        "has_fc": False,
        "warnings": warnings,
    }
    return info


def _raw_preview(path, raw, window, limit, *, mat_unit=None):
    info = _raw_info(path, raw, limit, mat_unit=mat_unit)
    return _continuous(info, window, raw), info


def _read(
    tools,
    source,
    window,
    max_windows,
    *,
    input_sfreq=None,
    input_channels=None,
    mat_unit="uV",
    windowed_only=False,
):
    # EEGTools validates source_paths (including the upload bundle and each
    # companion's size) before the MNE reader can follow a header reference.
    suffixes = {".npz"} if windowed_only else {".npz", ".npy", ".mat", *_MNE_FORMATS}
    path = tools._resolve(source, suffix=suffixes)
    ext = path.suffix.lower()
    limit = min(_MAX_BYTES, int(tools.max_source_mb * _MIB))
    if ext in _MNE_FORMATS:
        from eeg_universal import load_raw

        if ext == ".set" and path.stat().st_size > limit:
            raise ValueError(f"SET 文件超过预览上限 (limit {limit} bytes)，请拆分或外置 FDT")
        with load_raw(path, preload=False) as raw:
            return _raw_preview(path, raw, window, limit)

    try:
        info = inspect_numeric(
            tools, path, input_sfreq=input_sfreq, input_channels=input_channels, mat_unit=mat_unit
        )
    except StructuredEEG:
        if ext != ".mat":
            raise
        from eeg_universal import load_raw

        unit = str(mat_unit).strip()
        if unit.lower() not in UNIT_TO_UV:
            raise ValueError("mat_unit 应为 V、mV 或 µV")
        with load_raw(
            path,
            input_sfreq=_rate(input_sfreq) if input_sfreq is not None else None,
            input_channels=input_channels,
            mat_unit=unit.replace("µ", "u").replace("μ", "u"),
        ) as raw:
            return _raw_preview(path, raw, window, limit, mat_unit=unit)
    info["warnings"] = []
    if info["unit_assumed"]:
        info["warnings"].append(f"文件未声明单位，采用 {info['source_unit']}。")
    if info["channels_assumed"]:
        info["warnings"].append("原始通道名缺失或为自动编号，不能据此匹配电极。")
    if info["kind"] == "windowed":
        return _windowed(info, window, max_windows), info
    if windowed_only:
        raise ValueError("跨记录比较需要三维窗口化 NPZ，请先预处理连续信号")
    info["has_window_times"] = True
    return _continuous(info, window), info


def _display_bins(freq, density, limit=2048):
    """Preserve real maxima for each channel in both selectable frequency ranges."""
    if len(freq) <= limit:
        return np.arange(len(freq))
    low_count = max(1, int(np.searchsorted(freq, 45.0, side="right")))
    required = np.unique(
        np.r_[
            0,
            low_count - 1,
            len(freq) - 1,
            np.argmax(density, axis=1),
            np.argmax(density[:, :low_count], axis=1),
        ]
    )
    # Welch uses up to two seconds, so the entire low range usually costs 91 bins.
    if low_count + len(required) < limit:
        required = np.union1d(required, np.arange(low_count))
    extra = np.linspace(0, len(freq) - 1, limit - len(required) + 2, dtype=int)[1:-1]
    return np.union1d(required, extra)


def _powers(freq, density, maximum=45.0):
    """Use the same Welch bins and inclusive trapezoids as eeg_visualization.bandpower."""
    from scipy.integrate import trapezoid

    if not np.isfinite(density).all():
        raise ValueError("频谱包含非有限值，请检查振幅和单位")

    def integrate(lo, hi):
        mask = (freq >= lo) & (freq <= hi)
        if mask.sum() >= 2 and min(maximum, freq[-1]) >= hi:
            return trapezoid(density[..., mask], freq[mask], axis=-1)
        return None

    power_range = [1.0, min(maximum, float(freq[-1]))]
    power = integrate(*power_range)
    bands = {}
    if power is not None:
        for name, interval in DEFAULT_BANDS.items():
            absolute = integrate(*interval)
            if absolute is not None:
                relative = np.divide(absolute, power, out=np.zeros_like(absolute), where=power > 0)
                bands[name] = absolute, relative * 100
    return power_range if power is not None else None, power, bands


def _band_rows(bands, reduce):
    return [
        {
            "name": name,
            "range_hz": list(DEFAULT_BANDS[name]),
            "power_uv2": reduce(absolute),
            "relative_pct": reduce(relative),
        }
        for name, (absolute, relative) in bands.items()
    ]


def _positions(record):
    xyz = record.positions_xyz
    if xyz is not None:
        xyz = np.asarray(xyz, dtype=float)
        if (
            xyz.shape == (record.n_channels, 3)
            and np.isfinite(xyz).all()
            and np.any(xyz != 0, axis=1).all()
            and len(np.unique(xyz[:, :2], axis=0)) == record.n_channels
        ):
            return {
                "positions_xy": xyz[:, :2].tolist(),
                "position_source": "channel_positions_xyz",
                "position_reason": None,
            }
    return {
        "positions_xy": None,
        "position_source": None,
        "position_reason": "文件未提供完整、有效且可区分的电极坐标，无法绘制地形图。",
    }


def _fc_check(record, info):
    """Check the sampled stored matrices separately from the new Pearson estimate."""
    fc = record.fc
    if fc is None:
        return {"status": "invalid_shape" if info["has_fc"] else "missing"}
    if not np.isfinite(fc).all():
        return {"status": "nonfinite"}
    symmetry = float(np.max(np.abs(fc - fc.swapaxes(-1, -2))))
    diagonal = float(np.max(np.abs(np.diagonal(fc, axis1=-2, axis2=-1))))
    outside = int(np.count_nonzero(np.abs(fc) > 1.0001))
    return {
        "status": "invalid" if outside or symmetry > 1e-4 or diagonal > 1e-4 else "present",
        "max_symmetry_error": symmetry,
        "max_diagonal_abs": diagonal,
        "out_of_range_values": outside,
        "n_matrices": len(fc),
    }


def _selection(names, channels):
    if channels is None:
        return names[:8]
    if (
        not isinstance(channels, (list, tuple))
        or not 1 <= len(channels) <= 32
        or any(not isinstance(c, str) or c not in names for c in channels)
        or len(set(channels)) != len(channels)
    ):
        raise ValueError("channels 应包含 1..32 个文件中已有且互不重复的通道名")
    return list(map(str, channels))


def _describe(record, info):
    return {
        "source": str(record.path),
        "kind": info["kind"],
        "sfreq": record.sfreq,
        "n_windows": record.n_total_windows,
        "samples_per_window": record.data.shape[-1],
        "window_seconds": record.duration,
        "window_indices": record.indices.tolist(),
        "channels": list(map(str, record.channels)),
        "channels_assumed": info["channels_assumed"],
        "source_unit": record.source_unit,
        "unit_assumed": info["unit_assumed"],
        "unit": "µV",
        "warnings": info["warnings"],
    }


def _trace_indices(data, rows, limit, zoom, offset):
    """Use a shared, strictly ordered time base for the visible part of the window.

    Include the original samples bracketing the viewport for line clipping.
    Keep both extremes of every selected channel when the point budget permits.
    """
    size = data.shape[1]
    if size < 2 * zoom:
        raise ValueError("该片段采样点不足，请降低时间缩放倍数。")

    def snap(value):
        # A slider such as .58 can land one ULP below an exact sample.
        nearest = round(value)
        return nearest if abs(value - nearest) <= 4 * math.ulp(value) else value

    width = size / zoom
    start = snap(offset * (size - width))
    end = snap(start + width)
    first = math.floor(start)
    last = min(size - 1, math.ceil(end))
    count = last - first + 1
    if count <= limit:
        return np.arange(first, last + 1), False
    points = np.linspace(first, last, limit, dtype=int)
    anchors = {first, last}
    # Keep off-screen clipping points separate from extrema inside the viewport.
    left = math.ceil(start)
    rightmost = min(size - 1, math.floor(end))
    for row in rows:
        trace = data[row, left : rightmost + 1]
        anchors.update((left + int(trace.argmin()), left + int(trace.argmax())))
    if len(anchors | {left, rightmost}) <= limit:
        anchors.update((left, rightmost))
    if len(anchors) <= limit:
        # Replace the nearest redundant samples so that isolated spikes are
        # retained without breaking time alignment between channels.
        fixed = np.asarray(sorted(anchors))
        optional = points[~np.isin(points, fixed)]
        right = np.searchsorted(fixed, optional)
        distance = np.minimum(fixed[right] - optional, optional - fixed[right - 1])
        keep = optional[np.argsort(-distance, kind="stable")[: limit - len(fixed)]]
        points = np.sort(np.concatenate((fixed, keep)))
    return points, True


@_checked_calculation()
def signal_preview(
    tools: EEGTools,
    source: str | Path,
    *,
    window: int = 0,
    channels: Sequence[str] | None = None,
    max_windows: int = 32,
    max_points: int = 1000,
    zoom: int = 1,
    offset: float = 0,
    input_sfreq: float | None = None,
    input_channels: Sequence[str] | None = None,
    mat_unit: str = "uV",
) -> dict:
    """Return one window's traces, PSD, Pearson matrix and power plus a sampled trend."""
    from eeg_visualization import calc_fc, psd_estimate

    _integer(max_windows, "max_windows", 1, 128)
    _integer(max_points, "max_points", 2, 2048)
    if type(zoom) is not int or zoom not in (1, 2, 4, 8):
        raise ValueError("zoom 必须是 1、2、4 或 8")
    if type(offset) not in (float, int) or not 0 <= offset <= 1:
        raise ValueError("offset 必须在 0 至 1 之间")
    record, info = _read(
        tools,
        source,
        window,
        max_windows,
        input_sfreq=input_sfreq,
        input_channels=input_channels,
        mat_unit=mat_unit,
    )
    result = _describe(record, info)
    names = result["channels"]
    selected = _selection(names, channels)
    rows = [names.index(ch) for ch in selected]
    current = record.indices.tolist().index(window)
    data = record.data[current]
    matrix = calc_fc(data[None])[0]
    constant = np.ptp(data, axis=-1) == 0
    flat = [ch for ch, is_flat in zip(names, constant) if is_flat]
    if flat:
        # A rounded mean can leave identical nonzero residuals for a constant signal.
        matrix[constant, :] = matrix[:, constant] = 0.0
        info["warnings"].append("存在平坦通道，其 Pearson 相关无定义，矩阵按 Core 约定填 0。")
    times = record.times[current].tolist() if info["has_window_times"] else [None, None]
    time_source = (
        "continuous"
        if info["kind"] == "continuous"
        else ("recording" if info["has_window_times"] else "unknown")
    )
    points, decimated = _trace_indices(data, rows, max_points, zoom, offset)
    # Keep both the baseline and the gain stable when panning or decimating.
    selected_data = data[rows]
    median = np.median(selected_data, axis=1)
    deviation = np.percentile(np.abs(selected_data - median[:, None]), 99, axis=1)
    if decimated:
        info["warnings"].append("波形按采样点抽取显示，峰峰值、频谱与连接仍使用完整片段。")
    trend = []
    for index, epoch in zip(record.indices, record.data):
        freq, density = psd_estimate(replace(record, data=epoch[None]))
        limits, power, bands = _powers(freq, density)
        rms = np.sqrt(np.mean(epoch**2, axis=-1)).tolist()
        total = power[0].tolist() if power is not None else [None] * len(names)
        trend.append(
            {
                "window": int(index),
                "rms_uv": rms,
                "power_uv2": total,
                "bands": {name: values[0][0].tolist() for name, values in bands.items()},
            }
        )
        if index == window:
            bins = _display_bins(freq, density[0][rows])
            result.update(
                rms_uv=rms,
                power_range_hz=limits,
                power_uv2=total,
                bands=_band_rows(bands, lambda x: x[0].tolist()),
                psd={
                    "method": "welch",
                    "unit": "µV²/Hz",
                    "freq_hz": freq[bins].tolist(),
                    "values": density[0][np.ix_(rows, bins)].tolist(),
                    "full_bin_count": len(freq),
                },
            )
            if len(bands) < len(DEFAULT_BANDS):
                info["warnings"].append("已省略超出可用频率范围或不足两个频点的频带。")
    return {
        **result,
        **_positions(record),
        "window": window,
        "selected_channels": selected,
        "time_source": time_source,
        "window_start_sec": times[0],
        "window_end_sec": times[1],
        "recording_seconds": info.get("recording_seconds"),
        "sample_indices": points.tolist(),
        "trace_decimated": decimated,
        "median_uv": median.tolist(),
        "p99_abs_dev_uv": deviation.tolist(),
        "max_abs_uv": [float(max(abs(data[i].min()), abs(data[i].max()))) for i in rows],
        "time_sec": (points / record.sfreq).tolist(),
        "traces": data[np.ix_(rows, points)].tolist(),
        "ptp_uv": np.ptp(selected_data, axis=1).tolist(),
        "trend": trend,
        "fc": {
            "method": "pearson",
            "channels": names,
            "flat_channels": flat,
            "matrix": matrix.tolist(),
            "stored_check": _fc_check(record, info),
        },
    }


@dataclass
class _Measurements:
    row: dict
    freq: np.ndarray
    density: np.ndarray
    matrix: np.ndarray


def _channel_metadata(record):
    meta = record.metadata
    channel = meta.get("channel_info", {})
    bad = meta.get("bad_channel_info", {})
    reference = meta.get("reference")
    if (
        not isinstance(channel, dict)
        or not isinstance(bad, dict)
        or (reference is not None and (not isinstance(reference, str) or len(reference) > 128))
    ):
        raise ValueError("通道或参考元数据无效")
    mapping = channel.get("source_map", {})
    if not isinstance(mapping, dict):
        raise ValueError("source_map 必须是通道映射表")  # noqa: TRY004 - malformed NPZ content
    mapped = {str(k): mapping[k] for k in record.channels if k in mapping}
    sources = [mapped.get(k, k) for k in record.channels]
    if any(not isinstance(s, str) or not s or len(s) > 128 for s in sources) or len(
        set(sources)
    ) != len(sources):
        raise ValueError("source_map 应为一对一的有效通道映射")
    try:
        excluded = {r["channel"] for r in channel.get("virtual_interpolated_channels", [])}
        excluded.update(r["channel"] for r in bad.get("local_repairs", []))
        for key in ("protected_reference_channels", "repaired_channels", "unresolved_channels"):
            excluded.update(bad.get(key, []))
    except (TypeError, KeyError) as exc:
        raise ValueError("插值或修复通道元数据无效") from exc
    return reference or None, mapped, sorted(excluded.intersection(map(str, record.channels)))


def _measure(tools, path, max_windows):
    """Reduce one recording at a time so a comparison never holds all EEG arrays."""
    from eeg_visualization import calc_fc, psd_estimate

    rec, info = _read(tools, path, 0, max_windows, windowed_only=True)
    reference, mapped, excluded = _channel_metadata(rec)
    row = _describe(rec, info)
    flat = np.any(np.ptp(rec.data, axis=-1) == 0, axis=0)
    row.update(
        reference=reference,
        source_map=mapped,
        excluded_channels=excluded,
        flat_channels=[name for name, bad in zip(row["channels"], flat) if bad],
        fc_check=_fc_check(rec, info),
    )
    density = 0
    matrix = 0
    for epoch in rec.data:
        freq, psd = psd_estimate(replace(rec, data=epoch[None]))
        density += psd[0]
        matrix += calc_fc(epoch[None])[0]
    return _Measurements(row, freq, density / len(rec.indices), matrix / len(rec.indices))


def _common_channels(rows, warnings):
    seen = set(rows[0]["channels"])
    for row in rows:
        seen.intersection_update(row["channels"])
        seen.difference_update(row["excluded_channels"])
        if row["channels_assumed"]:
            return []
    common = []
    for name in rows[0]["channels"]:
        if name in seen:
            if len({row["source_map"].get(name, name) for row in rows}) != 1:
                warnings.append(f"同名通道 {name} 的来源映射不同，已排除。")
            else:
                common.append(name)
    return common


def _summary(measurement, common, grid):
    row = measurement.row
    row.update(bands=[], fc_mean_abs=None)
    if len(common) < 2:
        return None, None
    order = [row["channels"].index(name) for name in common]
    edges = None
    if not set(row["flat_channels"]).intersection(common):
        edges = measurement.matrix[np.ix_(order, order)][np.triu_indices(len(order), k=1)]
        row["fc_mean_abs"] = float(np.abs(edges).mean())
    if not len(grid):
        return None, edges
    freq = measurement.freq
    density = measurement.density[order]
    _, power, bands = _powers(freq, density, float(grid[-1]))
    row["bands"] = _band_rows(bands, lambda x: float(np.mean(x)))
    spectrum = None
    if power is not None and power.sum() > 0:
        values = np.interp(grid, freq, density.mean(axis=0))
        if values.sum() > 0:
            spectrum = values / values.sum()
    return spectrum, edges


def _pair(i, j, rows, summaries, common):
    from scipy.special import rel_entr

    reasons = []
    ref1, ref2 = rows[i]["reference"], rows[j]["reference"]
    first, left_fc = summaries[i]
    second, right_fc = summaries[j]
    if len(common) < 2:
        reasons.append("可匹配的实测通道不足两个，请核对通道名、映射及插值记录。")
    else:
        if first is None or second is None:
            reasons.append("共同频率范围内有效频点不足或信号总功率为零。")
        if left_fc is None or right_fc is None:
            reasons.append("共同通道含平坦信号，无法比较 Pearson 相关。")
    if ref1 and ref2 and ref1 != ref2:
        reasons.append("参考方式不同，请统一参考后重新比较。")
    js = mae = None
    if not reasons:
        # Jensen-Shannon divergence in bits (the square of the JS distance).
        midpoint = (first + second) / 2
        divergence = (rel_entr(first, midpoint) + rel_entr(second, midpoint)).sum()
        js = float(np.clip(divergence / (2 * np.log(2)), 0.0, 1.0))
        mae = float(np.abs(left_fc - right_fc).mean())
    return {
        "left": i,
        "right": j,
        "status": "not_comparable" if reasons else "comparable",
        "reasons": reasons,
        "psd_js": js,
        "fc_mae": mae,
    }


@_checked_calculation()
def compare_recordings(
    tools: EEGTools, sources: Sequence[str | Path], *, max_windows: int = 32
) -> dict:
    """Compare measured, exactly matched channels in 2–8 distinct windowed NPZs."""
    _integer(max_windows, "max_windows", 1, 128)
    if not isinstance(sources, (list, tuple)) or not 2 <= len(sources) <= 8:
        raise ValueError("请选择 2..8 个窗口化 NPZ 文件")
    paths = [tools._resolve(p, suffix={".npz"}) for p in sources]
    if len(set(paths)) != len(paths):
        raise ValueError("请勿重复选择同一记录")
    measurements = [_measure(tools, path, max_windows) for path in paths]
    rows = [m.row for m in measurements]
    warnings = [warning for row in rows for warning in row["warnings"]]
    for key, label in [
        ("sfreq", "采样率"),
        ("window_seconds", "窗长"),
        ("n_windows", "总窗数"),
        ("source_unit", "原始单位，已换算为 µV"),
        ("channels", "通道或排列顺序"),
    ]:
        if any(row[key] != rows[0][key] for row in rows[1:]):
            warnings.append(f"各记录存在差异（{label}）。")
    if any(not row["reference"] for row in rows):
        warnings.append("部分记录未标明参考方式，请核对后解释结果。")
    if any(row["excluded_channels"] for row in rows):
        warnings.append("已排除插值、修复、未解决或保护的参考通道。")
    common = _common_channels(rows, warnings)
    upper = min(45.0, min(float(m.freq[-1]) for m in measurements))
    grid = np.linspace(1.0, upper, 256) if upper > 1 else np.array([])
    summaries = [_summary(m, common, grid) for m in measurements]
    pairs = [_pair(i, j, rows, summaries, common) for i, j in combinations(range(len(rows)), 2)]
    reasons = list(dict.fromkeys(reason for pair in pairs for reason in pair["reasons"]))
    return {
        "status": "not_comparable" if reasons else "comparable",
        "reasons": reasons,
        "warnings": list(dict.fromkeys(warnings)),
        "common_channels": common,
        "recordings": rows,
        "pairs": pairs,
        "power_range_hz": [1.0, upper] if len(grid) else None,
        "psd_js_unit": "bit",
        "fc_method": "pearson",
        "frequency_grid_size": len(grid),
    }
