"""Import only complete, local BrainVision records from MPI LEMON archives."""

import io
import tarfile

import pytest

from eeg_agent.lemon import unpack_lemon


def bundle(tmp_path, invalid=None):
    path = tmp_path / "sub-001.tar.gz"
    members = [
        ("sub-001/RSEEG/sub-001.eeg", b"signal"),
        ("sub-001/RSEEG/sub-001.vhdr", b"DataFile=orig.eeg\r\nMarkerFile=orig.vmrk\r\n"),
        ("sub-001/RSEEG/sub-001.vmrk", b"DataFile=orig.eeg\n"),
    ]
    if invalid == "missing":
        members.pop()
    if invalid == "pointer":
        members[-1] = (members[-1][0], b"DataFile=test\nDataFile=other")
    if invalid == "duplicate":
        members.append(members[0])
    if invalid == "unexpected":
        members.append(("../stray", b"extra"))
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members:
            info = tarfile.TarInfo(name)
            if invalid == "link":
                info.type = tarfile.SYMTYPE
                info.linkname = "../stray"
                archive.addfile(info)
            else:
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
    return path


def test_normalized_bundle_preserves_original(tmp_path):
    path = bundle(tmp_path)
    original = path.read_bytes()
    head = unpack_lemon(path, tmp_path)
    assert head.read_bytes() == b"DataFile=sub-001.eeg\r\nMarkerFile=sub-001.vmrk\r\n"
    assert head.with_suffix(".vmrk").read_bytes() == b"DataFile=sub-001.eeg\n"
    assert head.with_suffix(".eeg").read_bytes() == b"signal"
    assert original == path.read_bytes()


@pytest.mark.parametrize("invalid", ["missing", "pointer", "duplicate", "unexpected", "link"])
def test_rejects_invalid_bundle(tmp_path, invalid):
    folder = tmp_path / "work"
    folder.mkdir()
    with pytest.raises(ValueError):
        unpack_lemon(bundle(tmp_path, invalid), folder)
    assert not (tmp_path / "stray").exists()
