"""Opt-in launcher for the matching UI and local knowledge base."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from . import __version__

REPOS = {"UI": "BrainVela-Studio", "RAG": "BrainVela-Knowledge"}
REFS = {"UI": "v0.5.0", "RAG": "v0.5.0"}
PINS = {
    "UI": "45c4595264fc127e00986e1b7d5d1ca96e769caa",
    "RAG": "c580f17986b60878c4c0e73e6e9f117fb4e0c148",
}
ENTRIES = {"UI": "brainvela_studio/web_launcher.py", "RAG": "src/brainvela_knowledge/workbench.py"}


def _checkout():
    root = Path(__file__).resolve().parents[1]
    return (
        root
        if (root / "pyproject.toml").is_file() and (root / "eeg_universal.py").is_file()
        else None
    )


def _validate(path, name):
    metadata = path / "pyproject.toml"
    if metadata.is_file() and (path / ENTRIES[name]).is_file():
        project = tomllib.loads(metadata.read_text(encoding="utf-8")).get("project", {})
        if project.get("name") == REPOS[name].lower():
            return
    raise ValueError(
        f"{path} 已存在，但缺少有效的 {name} 项目文件。已保留目录，请检查或另选 --components-dir。"
    )


def _ensure_repo(parent, name):
    repo = REPOS[name]
    path = parent / repo
    if path.exists() or path.is_symlink():
        _validate(path, name)
        return path
    parent.mkdir(parents=True, exist_ok=True)
    print(f"正在克隆 {repo} 到 {path}", flush=True)
    # Publish only a complete, verified checkout. Never reset a user's working tree.
    with tempfile.TemporaryDirectory(prefix=".brainvela-clone-", dir=parent) as tmp:
        stage = Path(tmp) / repo
        url = f"https://github.com/Peacefuldoge/{repo}.git"
        subprocess.run(
            [
                "git",
                "clone",
                "--config",
                "core.longpaths=true",
                "--no-checkout",
                "--single-branch",
                "--branch",
                REFS[name],
                url,
                str(stage),
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(stage), "checkout", "--detach", PINS[name]], check=True)
        # Git for Windows may return success even when a long file was skipped.
        subprocess.run(["git", "-C", str(stage), "diff", "--quiet", PINS[name], "--"], check=True)
        _validate(stage, name)
        if path.exists() or path.is_symlink():
            raise ValueError(f"{path} 已被其他进程创建，请重新启动。")
        stage.rename(path)
    return path


def _environment(core, repos):
    sources = [core, repos.get("UI")]
    if "RAG" in repos:
        sources.append(repos["RAG"] / "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in sources if p)
    env.setdefault("CHAINLIT_NO_TELEMETRY", "true")
    env.setdefault("CHAINLIT_APP_ROOT", str(repos.get("UI", Path.cwd())))
    return env


def _probe(python, env, rag):
    checks = [
        "import brainvela_studio.web_launcher",
        "from brainvela_studio.compat import check_web_core",
        "check_web_core()",
        "import chainlit.cli, matplotlib, pywt, PyEMD, langgraph, langchain_openai",
        "import langgraph.checkpoint.sqlite",
    ]
    if rag:
        checks.extend(
            [
                "import uvicorn, fastapi, pydantic_settings",
                "from brainvela_knowledge.workbench import local_workbench_service, _guides",
                "from brainvela_knowledge.core.container import build_services",
                "from brainvela_knowledge.api.app import create_app",
                "if not _guides(): raise RuntimeError('Missing workbench guides')",
            ]
        )
    result = subprocess.run(
        [str(python), "-P", "-c", "\n".join(checks)],
        env=env,
        capture_output=True,
        check=False,
        text=True,
        errors="replace",
    )
    return (result.stderr.strip() or "工作台依赖检测失败") if result.returncode else ""


def _install(python, folder, core, repos):
    if not (folder / "pyvenv.cfg").is_file():
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"拒绝覆盖非虚拟环境目录 {folder}")
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", str(folder)], check=True
        )
    pending = folder / ".install-pending"
    pending.touch()
    packages = [
        f"{core}[agent]" if core else f"brainvela-core[agent]=={__version__}",
        f"{repos['UI']}[web]",
    ]
    if "RAG" in repos:
        packages.append(str(repos["RAG"]))
    print(f"正在安装工作台依赖到 {folder}", flush=True)
    subprocess.run(
        [str(python), "-m", "pip", "install", "--disable-pip-version-check", *packages], check=True
    )
    pending.unlink()


def launch(args):
    core = _checkout()
    default = core.parent if core else Path.home() / ".brainvela" / __version__
    parent = (args.components_dir or default).expanduser().resolve()
    rag = not args.no_rag
    if rag and sys.version_info >= (3, 14):
        raise ValueError("本地 RAG 需要 Python 3.11–3.13，可用 --no-rag 跳过。")
    home = core if core and args.components_dir is None else parent
    folder = home / f".venv-workbench-{sys.version_info.major}.{sys.version_info.minor}"
    vpython = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = vpython if vpython.is_file() else Path(sys.executable)
    issue = "上次安装尚未完成" if (folder / ".install-pending").exists() else ""
    names = ["UI", "RAG"] if rag else ["UI"]
    repos = {}
    for name in names:
        path = parent / REPOS[name]
        if not (path.exists() or path.is_symlink()):
            # A git pull does not change the local folder name. Reuse migrated
            # checkouts, leaving unrelated or still-0.4.x projects untouched.
            old = parent / f"EEG-Agent-{name}"
            if not (old / ENTRIES[name]).is_file():
                continue
            path = old
        _validate(path, name)
        repos[name] = path
    env = _environment(core, repos)
    missing = [name for name in names if name not in repos]
    # Explicit component roots request local repositories even if wheels exist.
    if missing and args.components_dir is not None:
        issue = "缺少本地源码"
    if not issue:
        issue = _probe(python, env, rag)
    if issue:
        if args.offline:
            raise ValueError(f"离线模式不会克隆或安装。请检查 {parent} 下的组件和依赖。\n{issue}")
        for name in missing:
            repos[name] = _ensure_repo(parent, name)
        env = _environment(core, repos)
        _install(vpython, folder, core, repos)
        python = vpython
        issue = _probe(python, env, rag)
        if issue:
            raise ValueError(f"安装后未通过检查，请检查本地源码版本和依赖。\n{issue}")
    print(f"工作台已就绪，Python 位于 {python}", flush=True)
    if args.setup_only:
        return 0
    command = [
        str(python),
        "-P",
        "-m",
        "brainvela_studio.web_launcher",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if rag:
        command.append("--local-rag")
    if args.headless:
        command.append("--headless")
    return subprocess.run(command, env=env, cwd=repos.get("UI", Path.cwd()), check=False).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description="启动 BrainVela Studio 工作台，首次自动克隆并安装缺失的组件。")
    parser.add_argument(
        "--components-dir", type=Path, help="BrainVela-Studio 和 BrainVela-Knowledge 仓库的父目录，默认与 Core 并列"
    )
    parser.add_argument("--offline", action="store_true", help="禁止自动克隆与安装")
    parser.add_argument("--setup-only", action="store_true", help="准备并验证组件后退出")
    parser.add_argument("--no-rag", action="store_true", help="跳过本地 RAG")
    parser.add_argument("--headless", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8002, type=int)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("端口须在 1–65535 之间")
    try:
        return launch(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"工作台启动失败。{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
