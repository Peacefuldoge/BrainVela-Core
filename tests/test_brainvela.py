"""Public names, old imports and lightweight installation entry points."""

import importlib
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


def test_public_modules_and_resources_are_shared():
    import brainvela
    import brainvela_core
    import eeg_agent

    for name in ("schema", "tools", "session", "transforms", "workbench_launcher"):
        module = importlib.import_module(f"brainvela.{name}")
        assert module is importlib.import_module(f"brainvela_core.{name}")
        assert module is importlib.import_module(f"eeg_agent.{name}")
        assert module.__spec__.name == f"eeg_agent.{name}"
    assert brainvela.EEGSession is brainvela_core.EEGSession is eeg_agent.EEGSession
    assert brainvela.output_metadata_schema_path().is_file()
    assert brainvela_core.channel_config_path("standard_26").is_file()

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text("utf8"))["project"]
    assert project["name"] == "brainvela-core"
    assert project["version"] == brainvela.__version__ == eeg_agent.__version__ == "0.5.0"
    for cli in ("brainvela", "brainvela-workbench", "eeg-agent-workbench"):
        module, function = project["scripts"][cli].split(":")
        assert getattr(importlib.import_module(module), function) is brainvela.workbench_launcher.main


@pytest.mark.parametrize("package", ["brainvela", "brainvela_core", "eeg_agent"])
def test_module_help_requires_no_optional_packages(package):
    result = subprocess.run(
        [sys.executable, "-S", "-m", package, "--help"], cwd=Path(__file__).parents[1],
        check=True, capture_output=True, timeout=15,
    )
    assert b"--setup-only" in result.stdout


def test_legacy_settings_and_explicit_overrides(monkeypatch, tmp_path):
    from brainvela import EEGSession
    from brainvela.config import setting

    monkeypatch.setenv("EEG_LLM_MODEL", "old")
    monkeypatch.delenv("BRAINVELA_LLM_MODEL", raising=False)
    assert setting("EEG_LLM_MODEL") == "old"
    monkeypatch.setenv("BRAINVELA_LLM_MODEL", "new")
    monkeypatch.setenv("EEG_LLM_API_KEY", "old-key")
    monkeypatch.setenv("BRAINVELA_LLM_API_KEY", "")
    assert setting("EEG_LLM_API_KEY") == ""
    monkeypatch.setenv("BRAINVELA_RAG_BASE_URL", "")
    monkeypatch.setenv("EEG_RAG_BASE_URL", "http://127.0.0.1:8010")
    kwargs = dict(data_root=tmp_path, output_root=tmp_path / "out", checkpoint=False)
    session = EEGSession(**kwargs)
    assert not session.rag_enabled
    assert session.model_name == "new"
    assert EEGSession(**kwargs, model="explicit").model_name == "explicit"


def test_brainvela_channel_and_provenance(monkeypatch):
    from brainvela import __version__
    from brainvela.reproducibility import environment_info
    from channel_layout import target_request

    monkeypatch.delenv("BRAINVELA_TARGET_CHANNELS", raising=False)
    monkeypatch.delenv("EEG_TARGET_CHANNELS", raising=False)
    monkeypatch.setenv("EEG_TARGET_COUNT", "26")
    monkeypatch.setenv("BRAINVELA_TARGET_COUNT", "64")
    assert target_request() == "64"
    assert environment_info()["packages"]["brainvela-core"] == __version__


def test_public_exports_with_agent_dependencies():
    pytest.importorskip("langgraph")
    import brainvela
    import brainvela_core
    import eeg_agent

    for name in eeg_agent.__all__:
        assert getattr(brainvela, name) is getattr(brainvela_core, name) is getattr(eeg_agent, name)
