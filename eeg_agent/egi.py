"""Preflight continuous EGI Simple Binary recordings before MNE reads events."""

from pathlib import Path
from struct import Struct

# Big-endian fixed header, then one four-byte name per event channel.
_HEADER = Struct(">i6hi5hih")
_SAMPLE_BYTES = {2: 2, 4: 4, 6: 8}
_MAX_EVENT_BYTES = 512 * 1024**2


def check_egi(path: str | Path) -> dict:
    """Check frame layout and bound MNE's full float64 event allocation."""
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(_HEADER.size)
    if len(header) != _HEADER.size:
        raise ValueError("EGI .raw 文件头不完整，应为 36 字节")
    version, *_, sfreq, channels, gain, bits, value_range, samples, events = _HEADER.unpack(header)
    if version not in _SAMPLE_BYTES:
        raise ValueError("EGI .raw 仅支持连续 Simple Binary 格式（版本 2、4、6）")
    if sfreq < 1 or channels < 1 or samples < 1 or events < 0:
        raise ValueError("EGI 采样率、通道数、采样点数或事件通道数无效")
    if not 0 <= bits <= 64 or value_range < 0:
        raise ValueError("EGI 位深或量程无效，请核对采集参数")
    # Even with preload=False, MNE scans the frames and keeps all event rows.
    if events * samples * 8 > _MAX_EVENT_BYTES:
        raise ValueError("EGI 事件矩阵超过读取上限 (limit 512 MiB)，请先分段保存")
    expected = _HEADER.size + 4 * events + samples * (channels + events) * _SAMPLE_BYTES[version]
    if path.stat().st_size != expected:
        raise ValueError("EGI 文件字节数与头部声明的样本、通道及事件数不符")
    return {
        "version": version,
        "sfreq": sfreq,
        "n_channels": channels,
        "n_samples": samples,
        "n_events": events,
        "gain": gain,
        "bits": bits,
        "value_range": value_range,
        "unit_assumed": not (bits and value_range),
    }
