"""Read a single MPI-LEMON raw BrainVision bundle into a caller-owned directory."""

import re
import shutil
import tarfile
from pathlib import Path


def raw_archive(name: str) -> bool:
    return re.fullmatch(r"sub-[0-9]+\.tar\.gz", name) is not None


def unpack_lemon(source, work: Path, *, name=None) -> Path:
    name = name or Path(source).name
    if not raw_archive(name):
        raise ValueError("请选择原始 LEMON sub-编号.tar.gz 记录")
    subject = name.removesuffix(".tar.gz")
    files = {
        f"{subject}/RSEEG/{subject}.{ext}": work / f"{subject}.{ext}"
        for ext in ("eeg", "vhdr", "vmrk")
    }
    # Do not honor archive paths, links, permissions, or filenames in headers.
    try:
        with tarfile.open(source, mode="r|gz") as archive:
            for member in archive:
                if member.isdir() and member.name in (subject, f"{subject}/RSEEG"):
                    continue
                if member.name not in files or not member.isfile() or member.sparse:
                    raise ValueError(
                        "仅支持 LEMON RSEEG 原始三件套，请检查是否选择了预处理或定位包"
                    )
                target = files.pop(member.name)
                size_limit = 2 * 1024**3 if target.suffix == ".eeg" else 4 * 1024**2
                if not 0 < member.size <= size_limit:
                    raise ValueError("LEMON 数据为空或超过大小限制")
                with archive.extractfile(member) as incoming, target.open("xb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing, length=1024**2)
                if target.stat().st_size != member.size:
                    raise ValueError("LEMON 数据不完整")
    except (tarfile.TarError, EOFError) as exc:
        raise ValueError("无法读取 LEMON 原始归档") from exc
    if files:
        raise ValueError("缺少 LEMON BrainVision 配套文件")
    for ext in ("vhdr", "vmrk"):
        header = work / f"{subject}.{ext}"
        content = header.read_bytes()
        required = {"DataFile": "eeg"}
        if ext == "vhdr":
            required["MarkerFile"] = "vmrk"
        for key, suffix in required.items():
            content, count = re.subn(
                rb"(?im)^[ \t]*" + key.encode() + rb"[ \t]*=[^\r\n]*",
                f"{key}={subject}.{suffix}".encode(),
                content,
            )
            if count != 1:
                raise ValueError(f"LEMON {ext} 中 {key} 必须唯一")
        header.write_bytes(content)
    return work / f"{subject}.vhdr"
