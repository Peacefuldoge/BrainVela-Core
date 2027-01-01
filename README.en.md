<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong>　|　<strong>Core</strong> · <a href="https://github.com/Peacefuldoge/BrainVela-Studio">Studio</a> · <a href="https://github.com/Peacefuldoge/BrainVela-Knowledge">Knowledge</a></p>

<p align="center">
  <a href="docs/brand/brainvela-core.svg"><img src="docs/brand/brainvela-core.svg" width="100%" alt="BrainVela Core · Read the signal. Trace the evidence."></a>
</p>
<p align="center">
  <a href="https://github.com/Peacefuldoge/BrainVela-Core/releases/tag/v0.6.0"><img src="https://img.shields.io/badge/Core-v0.6.0-126c74?style=flat-square" alt="Core v0.6.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-35659a?style=flat-square" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MPL--2.0-516078?style=flat-square" alt="MPL 2.0"></a>
</p>

<h1 align="center">BrainVela Core · EEG analysis in Python</h1>

Inspect a recording, compare channel pairs and export a report with the processing settings. Run the scientific tools directly or open Studio for interactive analysis. Both work without a language model. For research use only.

<p align="center">
  <a href="https://github.com/Peacefuldoge/BrainVela-Core/releases/download/v0.6.0/brainvela_core-0.6.0-py3-none-any.whl"><strong>Download wheel</strong></a> · <a href="https://github.com/Peacefuldoge/BrainVela-Core/releases/tag/v0.6.0">Release notes</a> · <a href="#start">Launch Studio</a> · <a href="#python">Python example</a> · <a href="#documentation">Guides</a> · <a href="#models">Models</a>
</p>

<p align="center">
  <a href="docs/matrix.png"><img src="docs/matrix.png" width="760" alt="A two-second window of synthetic EEG in Studio. Select a channel pair to inspect its Pearson correlation."></a><br>
  <em>A two-second window of synthetic EEG in Studio. Select a channel pair to inspect its Pearson correlation.</em>
</p>

<a name="start"></a>

## Launch the workbench from Core

Clone the default branch to get BrainVela Core.

```bash
git clone https://github.com/Peacefuldoge/BrainVela-Core.git
cd BrainVela-Core
python -m brainvela
```

Run `python -m brainvela` in the Core checkout, or use `brainvela` or `brainvela-workbench` after installing this revision. The default local UI at [127.0.0.1:8002](http://127.0.0.1:8002) includes local RAG. Use Python 3.11–3.13 with Git, pip and venv.

The launcher reuses sibling UI and RAG checkouts or working installed packages. When needed it clones missing repositories from Peacefuldoge on GitHub at pinned commits for BrainVela-Studio and BrainVela-Knowledge from the Studio `v0.6.0` and Knowledge `v0.6.0` release tags and installs the workbench in a dedicated virtual environment with access to existing site packages. Existing checkouts stay on their current revisions. Importing Core does not invoke this setup.

The distribution is `brainvela-core`. Existing `eeg_agent` imports, `python -m eeg_agent` and `eeg-agent-workbench` remain available. Prefer `BRAINVELA_*` variables over the compatible `EEG_*` names. See [migration and manual setup](docs/MIGRATION.md).

Use `--setup-only` to prepare dependencies, `--offline` to forbid cloning and installation, `--no-rag` to skip local RAG, or `--components-dir PATH` to request source checkouts in a specific directory. See [startup details](README.md#从-core-一键启动工作台).

## Choose a workflow

- **Inspect one recording.** [Install Core](#installation) and [try the Python example](#python) with the bundled synthetic recordings.
- **Process a folder.** [Preview the inputs](docs/batch-and-datasets.zh-CN.md) before confirming. In v0.6.0, `outcome` reports status counts, review issues, elapsed time and verified results retained on retry.
- **Plan an analysis with a model.** [Configure a local endpoint or DeepSeek](#models). The optional LangGraph runtime supports approval and checkpoint recovery.

<a name="models"></a>

## Local models and optional DeepSeek API

Open **Assistant** to discover models from the configured loopback OpenAI-compatible endpoint (default `http://127.0.0.1:8000/v1/models`). Refresh after starting a server. Selecting a model updates only the current conversation, including previously saved chats.

For [DeepSeek](https://api-docs.deepseek.com/), set `BRAINVELA_DEEPSEEK_API_KEY` or `DEEPSEEK_API_KEY` in the server environment and restart. Select `deepseek-flash` or `deepseek-v4-pro` in Studio. For Python use `EEGSession(data_root=..., output_root=..., base_url="https://api.deepseek.com", model="deepseek-flash")`. Cloud chat and agents run with thinking disabled for tool compatibility. Requests may incur charges and include conversation history, paths, tool results and retrieved excerpts. Use authorized data only.

## Documentation

| Document | Description |
| --- | --- |
| [README.md](README.md) | Chinese overview, architecture, API, and usage guide |
| [Signal transforms](docs/transforms.zh-CN.md) | FFT, STFT, CWT, Morlet, DWT, WPD, EMD, EEMD, CEEMDAN, Hilbert and Hilbert–Huang on raw segments or windows. Includes Agent calls and comparison examples in Chinese. |
| [Signal previews and recording comparisons](docs/preview.zh-CN.md) | Select windows, verify units and channel origins, and compare spectra and Pearson connectivity (Chinese) |
| [Batch and dataset guide](docs/batch-and-datasets.zh-CN.md) | Preview inputs, retry files, review archived results, and configure dataset roots and label indices (Chinese) |
| [docs/README_V040.md](docs/README_V040.md) | v0.4.0 extensions: QC tools, batch preprocessing, 6 connectivity metrics, caching, parallel steps |
| [docs/README_QC_METADATA.md](docs/README_QC_METADATA.md) | v0.4.1 paired pre/post QC reports and standardized `output_metadata.json` |
| [docs/README_FEATURES.md](docs/README_FEATURES.md) | 34 handcrafted per-window/channel EEG features (`extract_features`) |
| [docs/README_RUNTIME.md](docs/README_RUNTIME.md) | Streamed events, HITL approvals, parameter editing, and checkpoint recovery |
| [docs/visualization.zh-CN.md](docs/visualization.zh-CN.md) | 17-plot visualization guide (`eeg_visualization.py`) |
| [docs/compare_signal_quality.md](docs/compare_signal_quality.md) | Cross-version dataset signal quality comparison script |
| [docs/CHANGELOG_FEATURES.md](docs/CHANGELOG_FEATURES.md) | Feature extraction changelog |
| [docs/MIGRATION.md](docs/MIGRATION.md) | Split from monolithic v0.2 into Core + UI |

## Repository Structure

```text
BrainVela-Core/
├── brainvela/                   # Public API and workbench entry point
├── brainvela_core/              # Distribution-name import alias
├── eeg_agent/                   # Shared implementation and legacy imports
│   ├── __init__.py              # Public lazy-loaded API
│   ├── tools.py                 # 12 allowlisted EEG tools + dynamic register_tool()
│   ├── schema.py                # Strict Pydantic argument/plan schemas (incl. RagRetrieveArgs)
│   ├── rag.py                   # Zero-dependency stdlib RAGClient & lookup_eeg_evidence tool
│   ├── session.py               # Persistent EEGSession, streaming, HITL, RAG wiring
│   ├── adapter.py               # Optional LangGraph builder
│   ├── strategies.py            # plan-execute, react, rewoo StateGraphs
│   ├── model.py                 # OpenAI-compatible LLM adapter (e.g. Qwen3/vLLM)
│   ├── execution.py             # Safe reference binding & step execution
│   ├── workflow_support.py      # Dependency scheduling & read-only parallelism
│   ├── features.py              # 34 handcrafted EEG features
│   ├── connectivity.py          # pearson, coh, imcoh, plv, pli, wpli
│   ├── qc.py                    # Non-destructive EEG QC
│   ├── science.py               # Scientific guardrails & parameter reviews
│   ├── quality_reports.py       # Paired pre/post QC & standardized output metadata
│   ├── batch.py                 # Resumable file-level batch preprocessing
│   ├── persistence.py           # SQLite session & run store
│   ├── reproducibility.py       # Content-addressed SHA-256 cache & provenance
│   └── resources/               # Packaged channel layouts & output metadata schema
├── eeg_universal.py             # Universal preprocessing engine & CLI (py-module)
├── eeg_visualization.py         # 17-plot visualization & report engine (py-module)
├── channel_layout.py            # Channel layout helper (py-module)
├── configs/                     # Source electrode layout JSONs (standard_26/64, hydrocel)
├── data/
│   └── *.csv                    # Label metadata
├── docs/                        # Versioned specs, guides, and changelogs
├── examples/                    # Synthetic demo NPZ & runnable examples
├── notebooks/                   # Analysis & visualization gallery notebooks
├── scripts/
│   ├── compare_strategies.py    # Benchmark all three LangGraph strategies
│   ├── healthcheck.py           # Local runtime healthcheck
│   ├── smoke_tool_call.py       # Quick LLM tool-calling smoke script
│   ├── compat/                  # FC_graph.py / FC_Matrix.py compatibility entrypoints
│   └── datasets/                # Batch & dataset-specific scripts (preprocess_datasets, compare_signal_quality, *_FINAL)
├── legacy/                      # Historical notebooks & scripts archive
└── tests/                       # Scientific, visualization, and agent unit tests
```

## Installation

```bash
pip install -e .                 # Core scientific tools only (no UI, no LLM, no extra RAG deps)
pip install -e ".[viz]"          # Add Matplotlib plotting
pip install -e ".[agent]"        # Add LangGraph, SQLite checkpoints, OpenAI client, Matplotlib
pip install -e ".[connectivity]" # Optional MNE-Connectivity backend
pip install -e ".[dev]"          # Test & notebook tooling
```

<a name="python"></a>

## Quick Start: Scientific Tools (No UI or LLM)

```python
from pathlib import Path
from brainvela import EEGTools

root = Path("examples/demo_npz").resolve()
source = str(min(root.glob("synthetic_*.npz")))
tools = EEGTools(data_root=root, output_root="agent_runs")
print(tools.invoke("inspect_eeg", {"source": source}))
print(tools.invoke("assess_eeg_quality", {"source": source}))
print(tools.invoke("extract_features", {"source": source, "max_windows": 12}))
```

Built-in tools: `inspect_eeg`, `assess_eeg_quality`, `propose_preprocessing`, `validate_eeg`, `preprocess_eeg`, `batch_preprocess`, `compare_eeg_quality`, `inspect_output_metadata`, `analyze_spectrum`, `analyze_connectivity` (`pearson`, `coh`, `imcoh`, `plv`, `pli`, `wpli`), `extract_features`, and `visualize_eeg`.

## Optional `BrainVela-Knowledge` Integration

`eeg_agent/rag.py` uses Python's standard library (`urllib.request`) with zero extra dependencies. Configure environment variables or pass `rag_base_url` / `rag_api_key` to `EEGSession`:

```bash
export BRAINVELA_RAG_BASE_URL=http://127.0.0.1:8010
export BRAINVELA_RAG_API_KEY=<matches RAG_API_KEY if enabled>
```

```python
from brainvela import EEGSession

session = EEGSession(
    data_root="examples/demo_npz",
    output_root="agent_runs",
    rag_base_url="http://127.0.0.1:8010",
)
print(session.rag_enabled)  # True
res = session.query_rag("50 Hz notch filter resting-state EEG", top_k=5)
print(res["citations"])
```

When enabled, `lookup_eeg_evidence` (`parallel_safe=True`) is automatically registered in `session.tools` so agents can retrieve protocol/literature excerpts and cite `[S1]`, `[S2]` in explanations.

## Optional LangGraph Agent & Runtime

```python
from langchain_openai import ChatOpenAI
from brainvela import EEGTools, build_agent

model = ChatOpenAI(
    model="qwen3-8b",
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY",
    temperature=0,
)
tools = EEGTools("examples/demo_npz", "agent_runs")
graph = build_agent(strategy="rewoo", model=model, tools=tools)
```

For managed execution with token streaming, durable SQLite chat/run history, checkpoint recovery, and HITL approvals with editable parameters (requiring explicit re-approval), use `EEGSession`. See [docs/README_RUNTIME.md](docs/README_RUNTIME.md).

## Dataset Scripts & Quality Comparison

Dataset-specific and batch scripts live under `scripts/datasets/`:

- `scripts/datasets/preprocess_datasets.py` — Batch preprocessing for supported recording layouts.
- `scripts/datasets/compare_signal_quality.py` — Paired cross-version signal quality comparison (see [docs/compare_signal_quality.md](docs/compare_signal_quality.md)).
- `scripts/datasets/*_FINAL.py` — Reference adapters for channel layouts, labels and events.
- `scripts/compat/{FC_graph,FC_Matrix}.py` — Backward-compatible connectivity plotting entrypoints.

## Tests

```bash
python -m pytest -q tests
```

Synthetic example inputs live under `examples/demo_npz/`. They are generated data, not clinical samples.

## Benchmark Strategies

```bash
python scripts/compare_strategies.py \
  --data-root /mnt/d/EEG --input /mnt/d/EEG/sub01.edf \
  --task "Inspect, compute spectral power and explain results" \
  --output-root ./benchmarks/local_runs
```

Built-in 26/64 and HydroCel electrode layout JSONs are packaged inside `eeg_agent/resources/`:

```python
from brainvela import channel_config_path
print(channel_config_path("standard_26"))
```


## License

Project code uses [MPL 2.0](LICENSE). See [NOTICE](NOTICE) for the original MIT terms and [Brand assets](docs/brand/README.md) for artwork.
