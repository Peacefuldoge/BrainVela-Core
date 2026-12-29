"""Inspect MODMA three-column exports without inventing a voltage calibration."""

import hashlib
import io
from pathlib import Path

import numpy as np

MAX_BYTES = 32 * 1024**2


def supported(name):
    return Path(name).name.lower().endswith("_still.txt")


def read(path, expected=None):
    path = Path(path)
    if not supported(path) or path.stat().st_size > MAX_BYTES:
        raise ValueError("仅支持不超过 32 MiB 的三列 *_still.txt")
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if expected is not None and expected != digest:
        raise ValueError("计数文件已更改，请重新打开")
    if content.strip(b"0123456789 \t\r\n"):
        raise ValueError("三通道文本只支持空白分隔的非负十进制整数")
    try:
        values = np.loadtxt(io.BytesIO(content), dtype=np.float64, comments=None, ndmin=2)
    except ValueError as exc:
        raise ValueError("请检查文本列数与计数格式") from exc
    if values.shape[1] != 3 or len(values) < 2 or values.max() >= 2**24:
        raise ValueError("文本须含三列 24 位计数与至少两个采样点")
    return digest, values
