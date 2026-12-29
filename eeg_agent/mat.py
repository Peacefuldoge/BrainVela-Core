"""Distinguish flat MATLAB recordings from a nested EEGLAB structure."""

import math
import re

import numpy as np
from scipy.io import loadmat, whosmat


class StructuredEEG(ValueError):
    """Nested EEG needs the EEGLAB reader, not a numeric array preview."""


_RATES = ("sfreq", "srate", "samplingRate")
_TYPES = {
    "double": "float64",
    "single": "float32",
    **{
        f"{prefix}int{bits}": f"{prefix}int{bits}"
        for prefix in ("", "u")
        for bits in (8, 16, 32, 64)
    },
}


def sampling_rate(fields, override=None):
    if override is not None:
        return override
    rates = []
    for key in _RATES:
        if key not in fields:
            continue
        value = np.asarray(fields[key])
        if value.size != 1 or value.dtype.kind not in "fiu":
            raise ValueError(f"MAT {key} 须为单个数值，请指定 input_sfreq (Hz)")
        rates.append(float(value.item()))
    if not rates or not math.isfinite(rates[0]) or rates[0] <= 0 or len(set(rates)) != 1:
        raise ValueError("MAT 采样率缺失、无效或不一致，请指定 input_sfreq (Hz)")
    return rates[0]


def modma_key(shapes):
    """Recognize the original 128/129-channel export, never pick by size alone."""
    candidates = [
        key for key, shape in shapes.items()
        if re.fullmatch(r"a\d+_?rest_\d+(?:_\d+)?mat", key, re.IGNORECASE)
        and len(shape) == 2 and shape[0] in (128, 129)
        and shapes.get("Impedances_0") in ((shape[0],), (shape[0], 1))
    ]
    if "samplingRate" not in shapes or len(candidates) != 1:
        raise ValueError("MAT 需要 EEG 或 data 二维矩阵、EEG.data 结构体或唯一可辨识的 MODMA 静息记录")
    return candidates[0]


def matrix_header(path, override=None, limit=None):
    """Read dimensions and scalar rate variables without loading the signal."""
    try:
        variables = whosmat(path)
    except NotImplementedError as exc:
        raise ValueError("请先将 MATLAB v7.3 文件另存为 v7 MAT 或 NPZ") from exc
    except (IndexError, TypeError, OSError, EOFError) as exc:
        raise ValueError("无法读取 MAT 文件头，请检查文件是否完整") from exc
    items = {name: (shape, kind) for name, shape, kind in variables}
    if len(items) != len(variables):
        raise ValueError("MAT 文件包含重名变量")
    key = "EEG" if "EEG" in items else "data"
    if key not in items:
        key = modma_key({name: shape for name, (shape, _) in items.items()})
    shape, kind = items[key]
    if key == "EEG" and kind == "struct":
        raise StructuredEEG("EEG.data 结构体无法只读矩阵头，请使用 signal_preview 或 inspect_eeg")
    if len(shape) != 2 or min(shape) < 1 or kind not in _TYPES:
        raise ValueError(f"MAT {key} 必须为非空二维连续数值矩阵，收到 {shape} ({kind})")
    dtype = np.dtype(_TYPES[kind])
    size = math.prod(shape) * dtype.itemsize
    if limit is not None and size > limit:
        raise ValueError(f"MAT 矩阵展开体积超过上限 (limit {limit} bytes)")
    fields = {}
    if override is None:
        keys = [k for k in _RATES if k in items]
        for k in keys:
            dims, cls = items[k]
            if math.prod(dims) != 1 or cls not in _TYPES:
                raise ValueError(f"MAT {k} 须为单个数值，请指定 input_sfreq (Hz)")
        if keys:
            fields = loadmat(path, variable_names=keys)
    return key, shape, dtype, sampling_rate(fields, override)


def read_matrix(path, key, shape):
    data = loadmat(path, variable_names=[key])[key]
    if data.shape != tuple(shape) or data.dtype.kind not in "fiu":
        raise ValueError(f"MAT {key} 需要形状一致的实数矩阵，请检查文件")
    return data
