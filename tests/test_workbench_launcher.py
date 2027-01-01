"""Check bootstrapping without network access or mutation of the developer environment."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from eeg_agent import workbench_launcher as wb


def test_component_release_refs_match_core():
    assert set(wb.REFS) == set(wb.PINS) == set(wb.REPOS)
    for name, ref in wb.REFS.items():
        assert ref == f"v{wb.__version__}"
        assert len(wb.PINS[name]) == 40


def repo(root, name):
    path = root / wb.REPOS[name]
    entry = path / wb.ENTRIES[name]
    entry.parent.mkdir(parents=True)
    entry.write_text("# local changes", encoding="utf8")
    (path / "pyproject.toml").write_text(
        f'[project]\nname="{wb.REPOS[name].lower()}"\n', encoding="utf8"
    )
    return path


@pytest.fixture
def calls(monkeypatch, tmp_path):
    log = []
    monkeypatch.setattr(wb, "_checkout", lambda: tmp_path / "BrainVela-Core")

    def run(cmd, **kw):
        log.append((cmd, kw))
        if cmd[0] == "git" and cmd[1] == "-C":
            stage = Path(cmd[2])
            name = {"BrainVela-Studio": "UI", "BrainVela-Knowledge": "RAG"}[stage.name]
            if cmd[3] == "remote":
                assert cmd[-1] == f"https://github.com/Peacefuldoge/{stage.name}.git"
            if cmd[3] == "fetch":
                assert cmd[-1] == f"refs/tags/{wb.REFS[name]}:refs/tags/{wb.REFS[name]}"
                repo(stage.parent, name)
            if cmd[3] == "rev-parse":
                assert cmd[-1] == f"refs/tags/{wb.REFS[name]}^{{commit}}"
                return subprocess.CompletedProcess(cmd, 0, stdout=wb.PINS[name] + "\n")
        if cmd[1:3] == ["-m", "venv"]:
            folder = Path(cmd[-1])
            folder.mkdir(parents=True)
            (folder / "pyvenv.cfg").touch()
            python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            python.parent.mkdir()
            python.touch()
        return subprocess.CompletedProcess(cmd, 0, stderr="")

    monkeypatch.setattr(wb.subprocess, "run", run)
    return log


@pytest.mark.parametrize("existing", [None, "UI", "RAG"])
def test_clone_only_missing_and_use_pinned_commits(tmp_path, calls, existing):
    root = tmp_path / "with spaces"
    if existing:
        repo(root, existing)
    args = ["--components-dir", str(root)]
    assert wb.main([*args, "--setup-only"]) == 0
    commands = [cmd for cmd, _ in calls]
    missing = [name for name in wb.PINS if name != existing]
    assert [Path(cmd[-1]).name for cmd in commands if cmd[1] == "init"] == [
        wb.REPOS[n] for n in missing
    ]
    assert [cmd[-1] for cmd in commands if "checkout" in cmd] == [wb.PINS[n] for n in missing]
    assert len([cmd for cmd in commands if cmd[3:5] == ["diff", "--quiet"]]) == len(missing)
    (pip,) = [cmd for cmd in commands if "pip" in cmd]
    assert pip[0] != sys.executable and "[web]" in pip[-2] and "[agent]" in pip[-3]
    assert not any("brainvela_studio.web_launcher" in cmd for cmd in commands)
    calls.clear()
    assert wb.main([*args, "--offline", "--headless", "--port", "8192"]) == 0
    assert len(calls) == 2
    cmd, kw = calls[-1]
    assert cmd[0] == pip[0] and "--headless" in cmd and "--local-rag" in cmd and "8192" in cmd
    assert kw["cwd"] == root / "BrainVela-Studio"
    assert str(root / "BrainVela-Knowledge" / "src") in kw["env"]["PYTHONPATH"]
    for name in wb.PINS:
        assert (root / wb.REPOS[name] / wb.ENTRIES[name]).read_text() == "# local changes"


def test_offline_and_invalid_existing_folder_do_not_write(tmp_path, calls):
    args = ["--components-dir", str(tmp_path)]
    assert wb.main([*args, "--offline"]) == 1
    assert not calls and not list(tmp_path.iterdir())
    broken = tmp_path / "BrainVela-Studio"
    broken.mkdir()
    user_file = broken / "notes"
    user_file.write_text("keep")
    assert wb.main(args) == 1
    assert not calls and user_file.read_text() == "keep"


def test_ui_only_with_no_rag_and_existing_wheels(tmp_path, calls):
    repo(tmp_path, "UI")
    assert wb.main(["--components-dir", str(tmp_path), "--no-rag"]) == 0
    assert len(calls) == 2 and "--local-rag" not in calls[-1][0]
    assert "BrainVela-Knowledge" not in calls[-1][1]["env"]["PYTHONPATH"]
    calls.clear()
    assert wb.main(["--offline", "--setup-only"]) == 0
    assert len(calls) == 1 and "-c" in calls[0][0]


def test_migrated_checkout_in_legacy_folder(tmp_path, calls):
    for name in wb.REPOS:
        repo(tmp_path, name).rename(tmp_path / f"EEG-Agent-{name}")
    assert wb.main(["--components-dir", str(tmp_path), "--offline"]) == 0
    assert len(calls) == 2
    command, opts = calls[-1]
    assert "brainvela_studio.web_launcher" in command
    assert opts["cwd"] == tmp_path / "EEG-Agent-UI"
    assert str(tmp_path / "EEG-Agent-RAG" / "src") in opts["env"]["PYTHONPATH"]


def test_legacy_checkout_is_preserved_and_not_installed(tmp_path, calls):
    old = tmp_path / "EEG-Agent-UI"
    old.mkdir()
    original = old / "pyproject.toml"
    original.write_text('[project]\nname="eeg-agent-ui"', encoding="utf8")
    assert wb.main(["--components-dir", str(tmp_path), "--setup-only"]) == 0
    assert original.read_text() == '[project]\nname="eeg-agent-ui"'
    assert (tmp_path / "BrainVela-Studio").is_dir()
    assert not any(str(old) in str(cmd) for cmd, _ in calls)


def test_retargeted_tag_rejected_before_checkout(tmp_path, calls, monkeypatch):
    delegate = wb.subprocess.run

    def wrong_commit(cmd, **kw):
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="0" * 40)
        assert "checkout" not in cmd and "pip" not in cmd
        return delegate(cmd, **kw)

    monkeypatch.setattr(wb.subprocess, "run", wrong_commit)
    assert wb.main(["--components-dir", str(tmp_path)]) == 1
    assert not list(tmp_path.iterdir())


def test_incomplete_checkout_never_published(tmp_path, calls, monkeypatch):
    delegate = wb.subprocess.run

    def fail(cmd, **kw):
        if cmd[3:5] == ["diff", "--quiet"]:
            raise subprocess.CalledProcessError(1, cmd)
        return delegate(cmd, **kw)

    monkeypatch.setattr(wb.subprocess, "run", fail)
    assert wb.main(["--components-dir", str(tmp_path)]) == 1
    assert not list(tmp_path.iterdir())


def test_failed_install_retried_without_reclone(tmp_path, calls, monkeypatch):
    delegate = wb.subprocess.run

    def fail(cmd, **kw):
        if "pip" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return delegate(cmd, **kw)

    args = ["--components-dir", str(tmp_path), "--setup-only"]
    monkeypatch.setattr(wb.subprocess, "run", fail)
    assert wb.main(args) == 1
    calls.clear()
    monkeypatch.setattr(wb.subprocess, "run", delegate)
    assert wb.main([*args, "--offline"]) == 1
    assert not calls
    assert wb.main(args) == 0
    assert "pip" in calls[0][0] and not any(cmd[0] == "git" for cmd, _ in calls)
    assert not list(tmp_path.glob("*/.install-pending"))
