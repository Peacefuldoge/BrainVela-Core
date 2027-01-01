<p align="center"><strong>简体中文</strong> · <a href="README.en.md">English</a>　|　<strong>Core</strong> · <a href="https://github.com/Peacefuldoge/BrainVela-Studio">Studio</a> · <a href="https://github.com/Peacefuldoge/BrainVela-Knowledge">Knowledge</a></p>

<p align="center">
  <a href="docs/brand/brainvela-core.svg"><img src="docs/brand/brainvela-core.svg" width="100%" alt="BrainVela Core · Read the signal. Trace the evidence."></a>
</p>
<p align="center">
  <a href="https://github.com/Peacefuldoge/BrainVela-Core/releases/tag/v0.6.0"><img src="https://img.shields.io/badge/Core-v0.6.0-126c74?style=flat-square" alt="Core v0.6.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-35659a?style=flat-square" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MPL--2.0-516078?style=flat-square" alt="MPL 2.0"></a>
</p>

<h1 align="center">BrainVela Core · 脑电分析与可复核报告</h1>

从一段脑电信号出发，检查通道质量、计算频谱和功能连接，再把参数、图表和处理记录一起保存。可以直接调用 Python 工具，也可以启动 Studio 交互分析。两种方式都能在没有大模型的情况下运行。

<p align="center">
  <a href="https://github.com/Peacefuldoge/BrainVela-Core/releases/download/v0.6.0/brainvela_core-0.6.0-py3-none-any.whl"><strong>下载 Python 安装包</strong></a> · <a href="https://github.com/Peacefuldoge/BrainVela-Core/releases/tag/v0.6.0">版本说明</a> · <a href="#start">快速启动</a> · <a href="#python">Python 示例</a> · <a href="docs/batch-and-datasets.zh-CN.md">批处理</a> · <a href="#文档导航">文档导航</a>
</p>

<p align="center">
  <a href="docs/matrix.png"><img src="docs/matrix.png" width="760" alt="Studio 展示 Core 的计算结果。选中 F3 与 F4，查看合成信号在当前两秒窗口内的 Pearson 相关系数。"></a><br>
  <em>Studio 展示 Core 的计算结果。选中 F3 与 F4，查看合成信号在当前两秒窗口内的 Pearson 相关系数。</em>
</p>

<a name="start"></a>

## 从 Core 一键启动工作台

Core、Studio 和 Knowledge 统一使用 v0.6.0。启动器会按发布标签获取缺少的组件。首次使用建议准备 Python 3.11–3.13、Git、pip 和 venv。

```powershell
git clone https://github.com/Peacefuldoge/BrainVela-Core.git
cd BrainVela-Core
python -m brainvela
```

启动器会打开 [本机工作台](http://127.0.0.1:8002)，默认开启本地知识库。安装 `brainvela-core` 后也可用 `brainvela` 或 `brainvela-workbench`。按 Ctrl+C 结束。原有的 `import eeg_agent` 和预处理脚本不会触发克隆、安装或启动服务。

打开一条合成示例，选择 **连接矩阵**，再点选一个单元格，查看对应通道。切换到 **联动双通道波形** 可以对照原始片段。相关系数描述信号间的统计关联，不能据此推断因果关系。结果仅用于科研。

## 按任务选择入口

| 目标 | 从哪里开始 | 可核对的结果 |
| --- | --- | --- |
| 检查一条记录 | [Python 工具](#python) | 采样率、单位、通道质量和频谱 |
| 比较两段信号 | [记录比较](docs/preview.zh-CN.md) | 共同通道、频带功率与连接差异 |
| 处理整个目录 | [批次预检与重试](docs/batch-and-datasets.zh-CN.md) | v0.6.0 的 `outcome` 汇总全批状态、复核原因、耗时与重试沿用数 |
| 生成离线报告 | [合成示例](#report) | 图表、CSV、JSON 和 HTML 索引 |
| 用模型组织任务 | [模型设置](#models) · [Agent](#接入大模型-agent) | 参数审批、执行记录与检查点 |

### 启动选项与兼容性

新版支持 `import brainvela` 和 `import brainvela_core`。兼容旧命令 `python -m eeg_agent`、`eeg-agent-workbench` 和原有 `EEG_*` 配置。同一选项优先读取 `BRAINVELA_*`。旧版 0.4.x 工作树保留原样，已切到新版但仍用旧目录名的组件可以复用。

1. 优先使用与 Core 并列的 `BrainVela-Studio` 和 `BrainVela-Knowledge`。从安装包启动时，默认查找 `~/.brainvela/0.6.0/`。本地组件和已安装的 Python 包能够通过检查时直接使用。
2. 缺少组件时从 GitHub 的 `Peacefuldoge` 仓库克隆，Studio 使用 `v0.6.0`、Knowledge 使用 `v0.6.0` 正式标签，启动器会核对提交哈希。新副本以 detached HEAD 方式检出。不会更新、重置或覆盖已有仓库。已有目录不完整时会停止并提示。
3. 需要安装时在 Core 源码目录内创建 `.venv-workbench-主版本.次版本`。指定组件目录或使用已安装的 Core 时，该环境位于组件目录内。环境可读取当前 Python 的已有依赖。pip 将安装 Core 的 agent 依赖、UI 的 web 依赖及启用的 RAG。首次运行可能需要访问 GitHub 和 Python 包源，不会下载大模型权重。

| 命令 | 用途 |
| --- | --- |
| `python -m brainvela --setup-only` | 仅准备并检测运行环境 |
| `python -m brainvela --offline` | 禁止启动器克隆和安装，仍可使用本地知识库 |
| `python -m brainvela --no-rag` | 只启动 UI，跳过本地 RAG |
| `python -m brainvela --components-dir "D:\EEG Apps"` | 指定两个源码仓库的父目录，缺失时克隆到此目录 |
| `python -m brainvela --headless --port 8012` | 指定端口并关闭自动打开浏览器 |

启动前可设置绝对路径 `BRAINVELA_DATA_ROOT` 和 `BRAINVELA_OUTPUT_ROOT`。从源码启动时工作目录为 UI 仓库。离线选项仅限制组件准备过程，外部模型与远程检索服务仍由各自设置控制。

## 安装

在仓库根目录、已选定的 Python 环境中执行以下命令。Windows、Linux 和 WSL 均使用当前环境对应的 Python；若使用 Conda，请先激活目标环境。

```bash
# 基础科学工具
python -m pip install -e .

# 按需选择：绘图；Agent 与绘图；MNE 连接分析后端；开发依赖
python -m pip install -e ".[viz]"
python -m pip install -e ".[agent]"
python -m pip install -e ".[connectivity]"
python -m pip install -e ".[dev]"
```

基础依赖包括 NumPy、SciPy、pandas、MNE、scikit-learn 和 Pydantic。`[agent]` 安装 LangGraph、LangChain 模型客户端、SQLite 检查点支持及 Matplotlib，不安装模型服务或模型权重。`[langgraph]` 可用于只添加 Agent 相关依赖。

<a name="report"></a>

## 快速体验：生成可视化报告

仓库附带四个合成 EEG NPZ 示例，不包含临床受试者数据。安装 `[viz]` 后，在仓库根目录执行：

```bash
python eeg_visualization.py --input-dir examples/demo_npz --output-dir reports/demo --plots all --max-windows 12 --compare --dpi 150
```

完成后在浏览器打开 `reports/demo/index.html`。输出还包含每个文件的图片、JSON 摘要、数据集汇总 CSV、连接矩阵检查及跨文件比较。完整参数见[可视化指南](docs/visualization.zh-CN.md)。

## 文档导航

| 文档 | 内容 |
| --- | --- |
| 本文 | 安装、架构、预处理、工具 API、RAG 与 Agent 接入 |
| [工作台数值预览与记录比较](docs/preview.zh-CN.md) | 按窗读取信号、核对单位与电极来源、比较频带功率、PSD 散度和 Pearson 连接 |
| [目录批处理与数据集配置](docs/batch-and-datasets.zh-CN.md) | 预检并确认输入、重试和查阅历史批次、配置数据根目录与标签索引 |
| [中文可视化指南](docs/visualization.zh-CN.md) | `eeg_visualization.py`、17 种图、参数、报告与结果解读 |
| [信号变换与结果对比](docs/transforms.zh-CN.md) | 直接读取原始片段或选定窗口，执行 11 种变换，导出系数、核对参数、用 Agent 计算差值 |
| [手工特征说明](docs/README_FEATURES.md) | 特征定义、单位和频段设置，英文 |
| [运行时接口](docs/README_RUNTIME.md) | 流式事件、审批和恢复，英文 |
| [0.4.0 扩展](docs/README_V040.md) | 批处理、连接分析、缓存和执行策略，英文 |
| [质控与元数据](docs/README_QC_METADATA.md) | 处理前后配对比较及输出元数据，英文 |
| [信号质量对比](docs/compare_signal_quality.md) | 数据集级跨版本信号质量对比脚本说明 |
| [特征变更日志](docs/CHANGELOG_FEATURES.md) | 手工特征提取变更记录 |
| [迁移说明](docs/MIGRATION.md) | 从 EEG-Agent 迁移到 BrainVela 并手动安装配套仓库 |

[v043 与 v0.4.2 的差异、兼容性和验证方法](docs/integration-v043.zh-CN.md)

## 项目架构

```mermaid
flowchart TD
    Host[外部 UI / Python 应用] --> Session[EEGSession 会话接口]
    Session --> Graph[LangGraph 策略编排]
    Graph <--> Model[用户提供的模型客户端 / 服务]
    Graph --> Tools[EEGTools 工具注册与参数校验]
    Host --> Tools
    Tools --> Universal[eeg_universal 通用预处理]
    Tools --> Analysis[信号变换 / 对比 / 频谱 / 连接 / 特征 / 质控 / 可视化]
    Universal --> NPZ[窗口化 NPZ 数据]
    Legacy[四个数据集专用脚本] --> NPZ
    NPZ --> Analysis
    Analysis --> Reports[CSV / 图片 / HTML / JSON]
    Session --> Store[会话数据库与图检查点]
```

大模型负责规划工具调用并整理解释；EEG 的滤波、特征和统计值由科学计算代码生成。`EEGTools` 使用注册表和严格参数模型调用预定义函数，不执行模型生成的任意代码。

```text
BrainVela-Core/
├── brainvela/                   # 公开接口与启动入口
├── brainvela_core/              # 与发行包同名的导入别名
├── eeg_agent/                   # 共享实现及旧版导入路径
│   ├── __init__.py              # 公共 API，按需加载可选组件
│   ├── tools.py                 # 科学工具注册、路径检查、调用分发
│   ├── schema.py                # Pydantic 参数与计划结构（含 RagRetrieveArgs）
│   ├── rag.py                   # 零额外依赖 RAGClient 与 lookup_eeg_evidence 工具
│   ├── session.py               # 会话、流式事件、审批、恢复与 RAG 接入
│   ├── adapter.py               # 构建可选 LangGraph Agent
│   ├── strategies.py            # Plan-and-Execute、ReAct、ReWOO
│   ├── model.py                 # 模型客户端适配
│   ├── execution.py             # 计划解析与步骤执行
│   ├── workflow_support.py      # 依赖调度与允许并行的步骤
│   ├── transforms.py            # 原始片段读取、单位核对和变换产物
│   ├── transform_catalog.py      # 工作台和工具共用的变换参数
│   ├── transform_spectral.py     # 傅里叶与小波分析
│   ├── transform_emd.py          # 模态分解与 Hilbert 谱
│   ├── transform_compare.py      # 对照条件检查和数值差异
│   ├── features.py              # 手工特征提取
│   ├── connectivity.py          # 六种功能连接估计
│   ├── qc.py                    # EEG 质量检查
│   ├── science.py               # 科学参数约束与提示
│   ├── quality_reports.py       # 配对质控与标准化元数据
│   ├── batch.py                 # 可恢复的文件级批处理
│   ├── persistence.py           # SQLite 会话与运行记录
│   ├── reproducibility.py       # 内容缓存、哈希与来源记录
│   └── resources/               # 通道布局与元数据 schema
├── eeg_universal.py             # 通用预处理算法和命令行（根模块）
├── eeg_visualization.py         # NPZ 可视化和比较报告（根模块）
├── channel_layout.py            # 通道布局辅助（根模块）
├── configs/                     # 源码使用的通道配置
├── data/
│   └── *.csv                    # 标签元数据
├── docs/                        # 版本说明、指南与迁移文档
├── examples/                    # 合成数据与调用示例
├── notebooks/                   # 一致性分析与可视化图库 Notebook
├── scripts/
│   ├── compare_strategies.py    # 策略基准比较
│   ├── healthcheck.py           # 环境健康检查
│   ├── smoke_tool_call.py       # 工具调用冒烟脚本
│   ├── compat/                  # FC_graph.py / FC_Matrix.py 兼容入口
│   └── datasets/                # 批处理与专用适配脚本
├── legacy/                      # 历史脚本与研究 notebook 归档
└── tests/                       # 通用处理、可视化和 Agent 测试
```

## 两条预处理路径

### 通用预处理

`eeg_universal.py` 支持 EDF、BDF、SET、VHDR、FIF、CNT，以及符合约定的 NPY、NPZ 和 MAT。EEGLAB、BrainVision 等格式应保留其伴随文件。

在 Windows 上省略 `--output-dir` 时，结果存到 `D:\ZZZ\Dataset\preprocess_<训练通道数>_<YYYYMMDD>\<数据集>\run_*`。日期使用吉隆坡时间。可以用 `--training-channels 26` 选择 26 通道训练配置，或通过 `--target-channels` / `--target-count` 指定训练数据的输出通道。自动命名时，未指定训练通道数则默认使用 64。显式传入 `--output-dir` 可以指定输出目录。

每次运行的目录包含 `preprocessing_config.json`（实际参数、训练和输出通道数、输入和库版本）、`manifest.json`（每条记录的状态）和与每个 NPZ 同名的 `*.metadata.json`（事件区间、坏道、ICA 和窗口质控）。

主要流程为：通道选择与映射、非有限值处理、陷波与带通、重采样、坏导修复、平均参考、可选 ICA、事件块内切窗、窗口质控、Pearson 连接计算和元数据输出。默认使用实际观测到的通道；补齐缺失通道需要显式开启 `interpolate_missing`。

```bash
# 单文件，明确指定 2 秒窗口、250 Hz，并生成默认图表
python eeg_universal.py --input-file data/sub01.edf --training-channels 26 --window-seconds 2 --sfreq 250 --visualize

# 递归处理 EDF
python eeg_universal.py --input-dir data --glob "**/*.edf" --output-dir preprocessed --window-seconds 2

# 提供明确的事件区间；窗口不会跨事件块边界
python eeg_universal.py --input-file data/sub01.edf --events-tsv data/sub01_events.tsv --output-dir preprocessed --window-seconds 2
```

事件 TSV 至少需要 `onset` 和 `duration` 列，可使用 `trial_type`、`event_label` 或 `value` 作为标签。事件区间必须有效且不重叠。只有瞬时标记、没有持续时间的 annotations 不能直接作为连续状态块；应提供事件区间，或使用数据集专用处理逻辑。只有确定需要把整段视为一个区间时，才使用 `--ignore-annotations`。

数值输入需要连续二维数组 `(channels, time)`，不能把已切窗的三维 NPZ 再作为连续数据预处理。NPY 需要提供采样率；数字数组默认按 µV 读取，命令行可用 `--mat-unit V/mV/uV` 指定单位，该选项也作用于 NPY/NPZ。使用 `preprocess_eeg` 前请核对输入单位。

通用预处理工具默认窗长为 2 秒。建议显式设置 `window_seconds`，并在输出元数据中核对实际窗长。

### 专用处理脚本

`scripts/datasets/` 下的 `preprocess_datasets.py` 用于批量预处理，`compare_signal_quality.py` 用于跨版本配对比较。各个 `*_FINAL.py` 脚本处理特定的通道布局、文件结构和事件编码。使用前请检查输入目录、事件映射、标签表与覆盖设置。通用工具 `preprocess_eeg` 不会自动加载这些规则。

<a name="python"></a>

## 不使用大模型的 Python API

下面示例可直接用于仓库附带的已切窗合成数据：

```python
from pathlib import Path
from brainvela import EEGTools

data_root = Path("examples/demo_npz").resolve()
tools = EEGTools(data_root=data_root, output_root="agent_runs")
source = str(min(data_root.glob("synthetic_*.npz")))

print(tools.invoke("inspect_eeg", {"source": source}))
print(tools.invoke("assess_eeg_quality", {"source": source}))
print(tools.invoke("analyze_spectrum", {"source": source}))

features = tools.invoke("extract_features", {"source": source, "max_windows": 12})
print(features["output_csv"], features["features_npz"])

report = tools.invoke("visualize_eeg", {
    "source": source,
    "plots": "traces,psd,fc_heatmap,channel_qc",
    "max_windows": 12,
})
print(report["report_html"])
```

所有输入必须位于配置的 `data_root` 或允许使用的 `output_root` 内。原始连续数据可这样处理，示例中的 `data/sub01.edf` 需替换为实际文件：

```python
from pathlib import Path
from brainvela import EEGTools

root = Path("data").resolve()
tools = EEGTools(root, "agent_runs")
result = tools.invoke("preprocess_eeg", {
    "source": str(root / "sub01.edf"),
    "target_sfreq": 250,
    "window_seconds": 2,
})
print(result["output_npz"])
print(result["quality_comparison_html"])
print(result["output_metadata_json"])
```

### 内置工具

| 工具名 | 用途 |
| --- | --- |
| `inspect_eeg` | 检查格式、通道、采样率、时长或窗口结构 |
| `assess_eeg_quality` | 检查平坦信号、大幅值、工频噪声和非有限值 |
| `propose_preprocessing` | 根据质控结果提出预处理参数建议 |
| `validate_eeg` | 检查文件哈希、数据结构和完整性 |
| `preprocess_eeg` | 预处理连续 EEG 并输出窗口化 NPZ |
| `batch_preprocess` | 文件级缓存、进度记录和可恢复批处理 |
| `analyze_spectrum` | Welch PSD 与频段功率摘要 |
| `analyze_connectivity` | `pearson/coh/imcoh/plv/pli/wpli` 连接分析 |
| `extract_features` | 默认 34 个每窗、每通道特征，导出 CSV/NPZ |
| `visualize_eeg` | 生成图片、JSON 摘要和 HTML 索引 |
| `compare_eeg_quality` | 读取处理前后配对质控结果 |
| `inspect_output_metadata` | 读取并验证标准输出元数据 |
| `lookup_eeg_evidence` | 可选：检索 `BrainVela-Knowledge` 文献与规范证据（需配置 `BRAINVELA_RAG_BASE_URL`） |

`analyze_connectivity` 默认使用 SciPy 后端，MNE 后端需安装 `[connectivity]`。绘图模块的 FC 图展示 Pearson 连接，不是六种连接分析结果的通用绘图器。

## 数据与报告输出

预处理 NPZ 的核心字段：

| 字段 | 形状或含义 |
| --- | --- |
| `data` | `(N, C, T)`，窗口、通道、采样点；输出单位 µV |
| `fc` | `(N, C, C)`，逐窗口 Pearson 连接，预处理输出对角线为 0 |
| `sfreq`、`data_unit` | 采样率和幅值单位 |
| `channel_names` | 与数据第二维一致的有序通道名 |
| `labels` | 每个窗口的状态标签 |
| `window_times_sec` | `(N, 2)`，窗口在原始记录中的起止时间 |
| `event_block_ids` 及区间字段 | 每窗所属事件块和边界 |
| `metadata_json` | 处理参数、坏导、ICA、窗口质控等信息 |

通用流水线还保存通道坐标；数据集、被试和 run 等字段取决于使用的入口。可视化兼容较早 NPZ 中缺失的部分辅助字段，具体回退行为见可视化指南。

通过 `EEGTools.preprocess_eeg` 或 `batch_preprocess` 生成的单记录结果通常包括：

```text
agent_runs/processed/<任务标识>/
├── <记录名>_preprocessed.npz
├── <记录名>_preprocessed.provenance.json
├── quality_comparison.json
├── quality_comparison.csv
├── quality_comparison.html
└── output_metadata.json
```

处理前后质控在相同保留窗口的时间区间、同名且实际存在的电极上比较；默认至多选择 64 个保留窗口。被剔除窗口数量另行报告，幅值降低本身不能证明生理信号质量提升。直接运行通用命令行或专用脚本，不会自动产生上述工具层的全部 sidecar。

<a name="models"></a>

## 本地模型与 DeepSeek API

打开 **助手**，工作台会从当前本机 OpenAI 兼容服务的 `/models` 接口读取已加载模型。默认地址为 `http://127.0.0.1:8000/v1`。启动模型后点 **刷新模型**。若旧对话标为不可用，请在 **本地模型** 中选择服务实际返回的名称。切换按对话保存，保留记录与历史，不会下载或启动模型。

要使用 [DeepSeek API](https://api-docs.deepseek.com/)，在启动服务的环境中设置 `BRAINVELA_DEEPSEEK_API_KEY` 或 `DEEPSEEK_API_KEY`，重启后从 **DeepSeek API** 选择 `deepseek-flash` 或 `deepseek-v4-pro`。对话和 Agent 均可使用。切回本地时选择本地模型即可。为兼容多轮工具调用，云端请求关闭思考模式。

云端调用可能计费，消息、历史、记录路径、工具结果及知识库摘录可能发送到 DeepSeek。请使用获授权的数据和独立对话，不要将密钥写入仓库。未配置专用密钥时仍可使用本地模型与信号分析。

## 接入大模型 Agent

安装 `[agent]`，并准备可访问的 OpenAI 兼容模型服务，或传入自己的聊天模型。下面使用已有的本地服务示例，不会启动服务或下载权重：

```python
from pathlib import Path
from brainvela import EEGSession

root = Path("examples/demo_npz").resolve()
session = EEGSession(
    data_root=root,
    output_root="agent_runs",
    model="qwen3-8b",
    base_url="http://127.0.0.1:8000/v1",
    strategy="react",
    checkpoint=True,
)
session.set_file(min(root.glob("synthetic_*.npz")))
for event in session.stream_agent("检查脑电质量，计算频谱，并用中文说明结果"):
    print(event)
```

| 策略值 | 执行方式 |
| --- | --- |
| `plan-execute` | 先规划、逐步执行，必要时重新规划 |
| `react` | 根据当前工具结果继续推理和调用 |
| `rewoo` | 规划带证据依赖的步骤，执行后综合回答 |

在默认启用检查点的会话中，`preprocess_eeg` 和 `batch_preprocess` 需要人工审批。接收到 `approval_required` 后，宿主应用展示参数，并通过 `session.resume_run(thread_id, approved=True/False)` 恢复；传入 `parameters={...}` 可修改待执行参数，修改后需要再次审批。会话、运行记录与 LangGraph 检查点分别持久化；升级图代码后不保证旧检查点可跨版本恢复。

若已有 LangGraph 应用，可使用 `build_agent(strategy=..., model=..., tools=...)` 直接构建图。模型接收的任务、摘要和工具结果是否离开本机，取决于所配置的模型客户端和服务地址。

## 验证与常见问题

安装开发依赖后，可运行项目测试：

```bash
python -m pytest -q tests
```

| 现象 | 检查方向 |
| --- | --- |
| 缺少 Matplotlib | 安装 `.[viz]` 或 `.[agent]` |
| 输入路径被拒绝 | 确认文件位于配置的数据或输出目录内 |
| 数字数组采样率缺失 | 提供 `input_sfreq` 或命令行 `--input-sfreq` |
| 所有窗口被剔除 | 核对单位、幅值、通道、原始波形和处理参数 |
| 事件只有零时长标记 | 提供有效区间，或使用专用事件处理逻辑 |
| 批处理部分记录失败 | 查看运行 manifest；可视化查看 `failed_files.json` |
| Agent 连接失败 | 核对独立模型服务、模型名、地址与鉴权设置 |

推荐阅读顺序：`eeg_universal.py` → `eeg_agent/tools.py` → `eeg_visualization.py` → `eeg_agent/session.py` → `eeg_agent/strategies.py` → `eeg_agent/rag.py`。若研究特定数据集，先阅读 `scripts/datasets/` 下相应的 `*_FINAL.py`。


## 许可与署名

项目代码采用 [MPL 2.0](LICENSE)。原 MIT 版权及许可声明见 [NOTICE](NOTICE)。[品牌资源与使用说明](https://github.com/Peacefuldoge/BrainVela-Core/blob/agent_dev/docs/brand/README.md)。
