"""Compare local transform outputs by their content-bound references."""

from __future__ import annotations

import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .reproducibility import sha256_file
from .transform_catalog import OPTION_NAMES


def _load(root, reference):
    match = re.fullmatch(r"([a-f0-9]{32}):([a-f0-9]{64})", reference)
    if match is None:
        raise ValueError("请选择已有变换的 transform_ref")
    folder = Path(root).resolve() / "transforms" / match[1]
    path = folder / "transform.json"
    npz = folder / "coefficients.npz"
    if (
        path.resolve() != path
        or npz.resolve() != npz
        or path.stat().st_size > 4 * 1024**2
        or sha256_file(path) != match[2]
    ):
        raise ValueError("变换清单已更改或位置无效")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if sha256_file(npz) != meta["artifact_sha256"]["transform_npz"]:
        raise ValueError("变换系数文件已改变")
    with ZipFile(npz) as archive:
        if archive.getinfo("signal.npy").file_size > 1024**2:
            raise ValueError("信号超出对照上限")
    with np.load(npz, allow_pickle=False) as data:
        signal = data["signal"]
    if signal.shape != (meta["n_samples"],) or not np.isfinite(signal).all():
        raise ValueError("变换信号无效")
    return meta, signal


def compare_transforms(root, left, right):
    """Use B minus A for matching scalar summaries. Never align unrelated waveforms."""
    a, xa = _load(root, left)
    b, xb = _load(root, right)
    counts = a["kind"] == "counts"
    if counts != (b["kind"] == "counts"):
        raise ValueError("未标定计数不能与电压变换直接对照")
    conditions = ["method", "sfreq", "n_samples", "detrend", "transform_version"]
    different = [k for k in conditions if a[k] != b[k]]
    if a["method"] == b["method"]:
        different.extend(
            k for k in sorted(OPTION_NAMES) if a["parameters"].get(k) != b["parameters"].get(k)
        )
    warnings = []
    if different:
        warnings.append("分析条件不同，仅列出各自的读数。差异项：" + "、".join(different))
    if counts or a["unit_assumed"] or b["unit_assumed"]:
        warnings.append("幅值标定尚需核对，不能将差异归因于生理变化。")
    if a["input_files"] != b["input_files"] or a["channel"] != b["channel"]:
        warnings.append("输入文件或通道不同，请核对电极、参考与采集条件。")
    if (a["kind"], a["window"], a["start_sample"]) != (b["kind"], b["window"], b["start_sample"]):
        warnings.append("所选窗口或起点不同，未进行事件对齐。")
    unit = "counts" if counts else "µV"

    def metrics(meta, values):
        return {
            f"分析片段 RMS ({unit})": float(np.sqrt(np.mean(values**2))),
            f"分析片段峰峰值 ({unit})": float(np.ptp(values)),
            **meta["summary"],
        }

    ma, mb = metrics(a, xa), metrics(b, xb)
    entries = []
    for label in dict.fromkeys([*ma, *mb]):
        x, y = ma.get(label), mb.get(label)
        delta = None
        if not different and type(x) in (float, int) and type(y) in (float, int):
            delta = y - x
        entries.append({"label": label, "left": x, "right": y, "delta": delta})

    def describe(m):
        return {
            k: m[k]
            for k in (
                "kind",
                "channel",
                "window",
                "start_sample",
                "n_samples",
                "method",
                "sfreq",
                "detrend",
            )
        }

    return {
        "left": describe(a),
        "right": describe(b),
        "comparable": not different,
        "different": different,
        "warnings": warnings,
        "metrics": entries,
    }
