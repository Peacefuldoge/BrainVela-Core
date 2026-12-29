"""Single-channel transforms of full-resolution raw or windowed EEG.

The persisted tool response is small. Numerical data stay in local, checksummed
artifacts and are never substituted for an EEG recording or sent to the model.
"""

from __future__ import annotations

import json
import re
import uuid
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from . import counts
from .features import UNIT_TO_UV
from .reproducibility import fingerprint_paths, sha256_file, source_paths
from .schema import InspectArgs, TransformArgs
from .transform_catalog import METHODS, OPTION_NAMES, SAMPLE_KEYS, options_for

VERSION = "1.0"
_DECOMPOSITIONS = {"emd", "eemd", "ceemdan", "hht"}
_NUMERIC = {".npy", ".npz", ".mat"}
_COLUMNS = ["列1", "列2", "列3"]
_UNCALIBRATED = "未标定的十进制计数。横轴为采样点或周期/采样点，无法推断物理频率、时间或电压。"


@contextmanager
def _record(tools, path, args):
    from . import preview
    from .mat import StructuredEEG

    suffix = path.suffix.lower()
    settings = {k: getattr(args, k) for k in ("input_sfreq", "input_channels", "mat_unit")}
    if args.input_unit:
        settings["mat_unit"] = args.input_unit
    if suffix in _NUMERIC:
        try:
            info = preview.inspect_numeric(tools, path, **settings)
        except StructuredEEG:
            if suffix != ".mat":
                raise
        else:
            if args.input_unit:
                if info["unit_assumed"]:
                    info["source_unit"] = args.input_unit
                elif UNIT_TO_UV[info["source_unit"].lower()] != UNIT_TO_UV[args.input_unit.lower()]:
                    raise ValueError("Explicit input_unit conflicts with NPZ data_unit")
            info["warnings"] = []
            if info["unit_assumed"]:
                info["warnings"].append(f"文件未声明电压单位，采用 {info['source_unit']}。请核对。")
            if info["channels_assumed"]:
                info["warnings"].append("通道为自动编号，不能据此定位电极。")
            yield info, None
            return
    from eeg_universal import load_raw

    limit = min(preview._MAX_BYTES, int(tools.max_source_mb * 1024**2))
    if suffix in {".set", ".mat"} and path.stat().st_size > limit:
        raise ValueError("内嵌信号超过读取上限，请先拆分或外置采样数据")
    with load_raw(path, preload=False, **settings) as raw:
        unit = settings["mat_unit"] if suffix == ".mat" else None
        yield preview._raw_info(path, raw, limit, mat_unit=unit), raw


def transform_info(tools, source, **settings):
    """Channel selection and analysis bounds, including formats without a waveform preview."""
    from .tools import SUPPORTED_RAW

    args = InspectArgs(source=str(source), **settings)
    if counts.supported(source):
        _, values = counts.read(tools._resolve(source, suffix={".txt"}))
        return {
            "kind": "counts",
            "channels": list(_COLUMNS),
            "sfreq": None,
            "n_windows": 1,
            "n_samples": len(values),
            "warnings": [_UNCALIBRATED],
        }
    path = tools._resolve(source, suffix=SUPPORTED_RAW)
    with _record(tools, path, args) as (info, _):
        result = {key: info[key] for key in ("channels", "sfreq", "n_samples", "kind", "warnings", "source_unit")}
        result["n_windows"] = info["shape"][0] if info["kind"] == "windowed" else 1
        return result


def _range(args, info):
    sf = info["sfreq"]
    total = info["n_samples"]
    if args.start_sec >= total / sf:
        raise ValueError("起点超过所选记录或窗口的时长")
    # Anchor the start and length independently to the nearest sample.
    start = round(args.start_sec * sf)
    if args.duration_sec > (total - start) / sf + 1e-12:
        info["warnings"].append("所选时长超出可用片段，已截到末尾。")
    count = min(total - start, round(min(args.duration_sec, total / sf) * sf))
    _check_length(args.method, count)
    return start, start + count


def _check_length(method, count):
    limit = 16384 if method in _DECOMPOSITIONS else 65536
    if not 32 <= count <= limit:
        raise ValueError(
            f"{method.upper()} 需要 32 至 {limit} 个采样点，当前 {count}，请调整分析时长"
        )


def _segment(tools, path, args):
    from . import preview

    if counts.supported(path):
        _, values = counts.read(path)
        channel = args.channel or _COLUMNS[0]
        if channel not in _COLUMNS:
            raise ValueError("请选择列1、列2或列3")
        start = args.start_sample
        stop = min(start + args.sample_count, len(values))
        if start >= len(values):
            raise ValueError("所选起点超过计数文件长度")
        _check_length(args.method, stop - start)
        warnings = [_UNCALIBRATED]
        if stop - start != args.sample_count:
            warnings.append("所选范围已截到文件末尾。")
        return (
            values[start:stop, _COLUMNS.index(channel)].copy(),
            {
                "channel": channel,
                "kind": "counts",
                "window": 0,
                "start_sample": start,
                "stop_sample": stop,
                "start_sec": None,
                "duration_sec": None,
                "sfreq": None,
                "n_samples": stop - start,
                "source_unit": "counts",
                "unit_assumed": False,
                "channels_assumed": True,
            },
            warnings,
        )
    with _record(tools, path, args) as (info, raw):
        channels = info["channels"]
        channel = args.channel if args.channel is not None else channels[0]
        if channel not in channels:
            raise ValueError("所选 EEG 通道不存在，请检查大小写和输入通道设置")
        index = channels.index(channel)
        sf = info["sfreq"]
        start, stop = _range(args, info)
        if info["kind"] == "windowed":
            # Decode only the requested window, check CRC, and avoid importing the plotting stack.
            n, c, length = info["shape"]
            if n > 1_000_000 or c * length > preview._MAX_WINDOW_VALUES:
                raise ValueError("窗口过大或过多，请先拆分文件")
            if args.window >= n:
                raise ValueError("窗口超出记录范围")
            with ZipFile(path) as archive:
                data = preview._WindowArray(archive, "data")
                if list(data.shape) != info["shape"]:
                    raise ValueError("数据与头部不符，请重新打开记录")
                selected = data[[args.window]][0, index, start:stop]
                values = selected.astype(np.float64) * UNIT_TO_UV[info["source_unit"].lower()]
        elif args.window != 0:
            raise ValueError("连续记录请使用起点秒数，window 必须为 0")
        elif raw is None:
            matrix, _ = preview._numeric_slice(info, start, stop)
            values = matrix[index].astype(np.float64) * UNIT_TO_UV[info["source_unit"].lower()]
        else:
            values = raw.get_data(picks=[channel], start=start, stop=stop)[0] * 1e6
            from .resting import is_exclusion

            for tag in raw.annotations:
                left = tag["onset"] - raw.first_time
                if (
                    left < stop / sf
                    and left + tag["duration"] >= start / sf
                    and is_exclusion(tag["description"])
                ):
                    info["warnings"].append(
                        "分析片段与坏段或断点标记相交，保留原始采样，请核对时段。"
                    )
                    break
        if len(values) != stop - start:
            raise ValueError("读取采样点数与所选区间不符，请检查配套文件")
        metadata = {
            "channel": channel,
            "kind": info["kind"],
            "window": args.window,
            "start_sample": start,
            "stop_sample": stop,
            "start_sec": start / sf,
            "n_samples": stop - start,
            "duration_sec": (stop - start) / sf,
            "sfreq": sf,
            "source_unit": info["source_unit"],
            "unit_assumed": info["unit_assumed"],
            "channels_assumed": info["channels_assumed"],
        }
        return np.array(values, dtype=np.float64, copy=True), metadata, info["warnings"]


def _validate_arrays(arrays, plots):
    if not plots or sum(a.nbytes for a in arrays.values()) > 128 * 1024**2:
        raise ValueError("变换没有可用图表或超过 128 MiB，请缩短时段或减少频率点数")
    for key, arr in arrays.items():
        if (
            not re.fullmatch("[a-z][a-z0-9_]*", key)
            or arr.ndim not in (1, 2)
            or not arr.size
            or arr.dtype.kind not in "biuf"
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"变换数组 {key} 无效，请检查输入与参数")
    for chart in plots:
        x, y = arrays[chart["x"]], arrays[chart["y"]]
        kind = chart["kind"]
        if x.ndim != 1 or not np.all(np.diff(x.astype(float)) > 0):
            raise ValueError("变换横轴必须严格递增")
        if kind == "heatmap":
            ok = (
                y.ndim == 1
                and arrays[chart["z"]].shape == (len(y), len(x))
                and np.all(np.diff(y) > 0)
            )
        elif kind == "stack":
            ok = y.shape == (len(chart["labels"]), len(x))
        else:
            ok = kind in ("line", "bar") and y.shape == x.shape
        if not ok or ("valid" in chart and arrays[chart["valid"]].shape != y.shape):
            raise ValueError(f"{chart['title']} 图表维度不匹配")


def _sample_units(value):
    """Convert descriptor units for the unit sample interval. No physical calibration."""
    if isinstance(value, dict):
        return {_sample_units(k): _sample_units(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sample_units(v) for v in value]
    if not isinstance(value, str):
        return value
    if value == "s":
        return "samples"
    value = re.sub(r"_s(ec(onds)?)?\b", "_samples", value)
    return (
        value.replace("_uv", "_counts")
        .replace("_hz", "_cps")
        .replace("µV²/Hz", "counts²/(cycles/sample)")
        .replace("µV", "counts")
        .replace("Hz", "cycles/sample")
        .replace("·s", "·samples")
        .replace("(s)", "(samples)")
        .replace("平方和除以采样率", "计数平方和")
    )


def _compute(signal, sfreq, args):
    from scipy.signal import detrend

    if not np.isfinite(sfreq) or sfreq <= 0 or sfreq > 1e6:
        raise ValueError("采样率必须在 0 到 1 MHz 之间")
    data = np.asarray(signal)
    if data.ndim != 1 or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError("需要一维有限实数信号，请检查缺失值或非有限值")
    _check_length(args.method, data.size)
    original = data.astype(np.float64, copy=True)
    x = original.copy() if args.detrend == "none" else detrend(original, type=args.detrend)
    # A least-squares fit to a pure ramp leaves floating-point noise. Suppress
    # only an entire round-off-sized residual, never small samples in a trace.
    if args.detrend != "none" and np.max(np.abs(x)) <= 32 * np.finfo(float).eps * np.max(
        np.abs(original)
    ):
        x.fill(0)
    if args.method in _DECOMPOSITIONS | {"hilbert"}:
        from .transform_emd import compute
    else:
        from .transform_spectral import compute
    sample_domain = counts.supported(args.source)
    options = options_for(args.method, vars(args), sample_domain=sample_domain)
    if sample_domain and args.method not in _DECOMPOSITIONS | {"hilbert"}:
        options = {SAMPLE_KEYS.get(k, k): v for k, v in options.items()}
        result = compute(args.method, x, sfreq, options, sample_domain=True)
    else:
        result = compute(args.method, x, sfreq, options)
    arrays = result["arrays"]
    if args.detrend == "none" and abs(x.mean()) > 3 * x.std():
        result["warnings"].append("直流偏移较大，可能掩盖振荡。可选择“减去均值”后再对照。")
    arrays["time_s"] = np.arange(x.size, dtype=np.float64) / sfreq
    arrays["signal"] = x
    if args.detrend != "none":
        arrays["original_uv"] = original
    result["plots"].insert(
        0,
        {
            "kind": "line",
            "title": "分析片段" if args.detrend == "none" else "去趋势后的分析片段",
            "x": "time_s",
            "x_unit": "s",
            "y": "signal",
            "unit": "µV",
        },
    )
    _validate_arrays(arrays, result["plots"])
    return _sample_units(result) if sample_domain else result


def transform_signal(signal_uv, sfreq, method="fft", *, detrend="none", **options):
    """Compute a transform of an already selected 1-D µV array without file I/O."""
    unknown = sorted(set(options) - OPTION_NAMES)
    if unknown:
        raise ValueError("请先选取一维片段，数组接口不接受参数 " + ", ".join(unknown))
    if isinstance(sfreq, (bool, np.bool_)) or not isinstance(
        sfreq, (int, float, np.integer, np.floating)
    ):
        raise ValueError("采样率应为正数")  # noqa: TRY004 - consistent tool validation error
    args = TransformArgs(source="memory", method=method, detrend=detrend, **options)
    return _compute(signal_uv, float(sfreq), args)


def _fingerprint(tools, path):
    files = [path]
    if path.suffix.lower() in {".set", ".vhdr", ".fif"}:
        files = source_paths(
            path, data_root=tools.data_root, upload_root=tools.output_root / "uploads"
        )
    return fingerprint_paths(files)


def _primary_csv(path, chart, arrays):
    """Wide primary-plot table, keeping the full time or frequency resolution."""
    x, y = arrays[chart["x"]], arrays[chart["y"]]
    names = [chart["x"]]
    if chart["kind"] == "heatmap":
        values = arrays[chart["z"]]
        names.extend(f"{chart['z']}_{f:.12g}_{chart['y_unit']}" for f in y)
    else:
        values = np.atleast_2d(y)
        names.extend(
            chart["y"] if len(values) == 1 else f"{chart['y']}_{i}" for i in range(len(values))
        )
        if chart.get("valid"):
            valid = np.atleast_2d(arrays[chart["valid"]])
            values = np.where(valid, values, np.nan)
    np.savetxt(
        path,
        np.column_stack((x, values.T)),
        delimiter=",",
        fmt="%.17g",
        header=",".join(names),
        comments="",
        encoding="utf-8",
    )


def run_transform(tools, args):
    """Validate sources, compute once, publish only a complete output directory."""
    from .tools import SUPPORTED_RAW

    path = tools._resolve(
        args.source, suffix={".txt"} if counts.supported(args.source) else SUPPORTED_RAW
    )
    if counts.supported(path) != counts.supported(args.source):
        raise ValueError("文件名与解析后的输入格式不符")
    proof = _fingerprint(tools, path)
    values, metadata, warnings = _segment(tools, path, args)
    result = _compute(values, metadata["sfreq"] if metadata["kind"] != "counts" else 1.0, args)
    if proof != _fingerprint(tools, path):
        raise ValueError("源数据或配套文件在分析期间发生变化，已取消保存")
    arrays = result.pop("arrays")
    charts = result.pop("plots")
    result["warnings"] = warnings + result["warnings"]
    result.update(
        metadata,
        method=args.method,
        title=METHODS[args.method]["title"],
        detrend=args.detrend,
        transform_version=VERSION,
    )
    folder = tools.output_root / "transforms"
    if folder.resolve() != folder:
        raise ValueError("变换结果目录不能重定向")
    folder.mkdir(exist_ok=True)
    dest = folder / uuid.uuid4().hex
    names = {
        "transform_npz": "coefficients.npz",
        "output_csv": "primary.csv",
        "summary_json": "transform.json",
    }
    with TemporaryDirectory(dir=folder) as temporary:
        work = Path(temporary)
        np.savez_compressed(work / names["transform_npz"], **arrays)
        _primary_csv(work / names["output_csv"], charts[1], arrays)
        hashes = {
            key: sha256_file(work / filename)
            for key, filename in names.items()
            if key != "summary_json"
        }
        manifest = {
            **result,
            "input_files": [
                {
                    "suffix": Path(f["path"]).suffix,
                    "sha256": f["sha256"],
                    "size_bytes": f["size_bytes"],
                }
                for f in proof
            ],
            "parameters": args.model_dump(mode="json", exclude={"source"}, exclude_none=True),
            "arrays": {key: list(value.shape) for key, value in arrays.items()},
            "plots": charts,
            "csv_plot": 1,
            "artifact_sha256": hashes,
            "versions": {
                pkg: version(pkg) for pkg in ("numpy", "scipy", "PyWavelets", "EMD-signal")
            },
        }
        (work / names["summary_json"]).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        hashes["summary_json"] = sha256_file(work / names["summary_json"])
        work.rename(dest)
    return {
        **result,
        **{k: str(dest / name) for k, name in names.items()},
        "artifact_sha256": hashes,
        "transform_ref": f"{dest.name}:{hashes['summary_json']}",
    }
