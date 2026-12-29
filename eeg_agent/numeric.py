"""Channel provenance shared by numeric inspection, QC and preprocessing."""

from __future__ import annotations

import json
import math

from numpy.lib import format as npy


def array_header(stream, name, size):
    """Check payload length with Python integers before NumPy allocates anything."""
    version = npy.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = npy.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = npy.read_array_header_2_0(stream)
    else:
        raise ValueError(f"{name} 不支持 NPY 格式 {version}")
    if dtype.hasobject or dtype.fields or dtype.itemsize == 0 or any(d < 0 for d in shape):
        raise ValueError(f"{name} 含对象或无效的数组类型")
    if stream.tell() + math.prod(shape) * dtype.itemsize != size:
        raise ValueError(f"{name} 数组形状与实际大小不一致")
    return shape, fortran, dtype


def generated_channel_names(fields) -> bool:
    """An explicit indication of generated labels wins over a list of names."""
    if "channels_assumed" in fields and bool(fields["channels_assumed"].item()):
        return True
    if "metadata_json" not in fields:
        return False
    try:
        meta = json.loads(fields["metadata_json"].item())
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("无法从 metadata_json 确认通道名来源，请检查文件。") from exc
    if not isinstance(meta, dict):
        raise ValueError("metadata_json 须为 JSON 对象")  # noqa: TRY004 - malformed NPZ content
    return bool(meta.get("channels_assumed", False))
