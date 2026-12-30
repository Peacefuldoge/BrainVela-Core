# Core v043 与工作台 v0.4.2 整合

本文保留历史版本说明。新版安装见 [BrainVela Core](../README.zh-CN.md)。

整合分支 `integration/v043-workbench` 合并 Core `v0.4.2`（`79879b1`）和 `origin/v043`（`6962a6f`）。共同祖先是 `2dcc20e`，两边各自新增 10 和 4 个提交。两个版本独立演进，单独切到 v043 会缺少已发布的工作台入口及部分分析功能。

| 范围 | 已发布的 v0.4.2 | v043 带来的变化 | 整合后的行为 |
| --- | --- | --- | --- |
| 工作台 | 一键启动、连续记录、MAT 解析、11 种变换、结果对比和导出 | 主要改动位于执行层 | 保留工作台和分析 API |
| 计划执行 | 按步骤调度 | 依赖图调度、并行只读工具、计划版本 | 审批步骤单独运行，保留输入指纹校验和运行锁 |
| 重规划 | 证据按步骤编号记录 | 隔离历史计划 | 仅通过 `$P1:E1.output_npz` 等显式引用复用旧产物。计划中 `$latest_npz` 必须能绑定到唯一上游预处理步骤 |
| ReAct | 支持流式输出和审批恢复 | 检查工具和产物证据 | 分析任务至少一次工具成功。显式聊天模式可仅回复文字。失败、部分完成和拒绝分别保留 |
| 批处理 | 快照、校验、断点重试、历史归档 | 每个文件单独质控 | 异常文件进入复核，不交给预处理。临时存储故障按失败重试。已完成项复用前检查产物 |
| 单位 | 兼容旧的 `mat_unit` | `input_unit` 与 NPZ 声明冲突时拒绝 | 保留旧参数作为缺省值，显式覆盖与元数据冲突时中止 |
| RAG | `lookup_eeg_evidence` 和 `citations` | `search_eeg_literature`、`sources`、独立问答客户端 | 两种检索工具共用已配置的服务，工作台可展示并去重引用。独立问答需要另配生成模型 |

## 本地运行

```powershell
git clone -b v0.4.3 https://github.com/Peacefuldoge/BrainVela-Core.git
cd BrainVela-Core
python -m eeg_agent
```

历史标签首次自动克隆 UI `v0.4.3`（`933af16`）和 RAG `v0.4.2`（`6be8a97`）。启动器保留已有源码并可复用已安装的包。若要单独准备配套源码，可指定新的空目录，例如 `python -m eeg_agent --components-dir ../components`。已有环境可用 `python -m eeg_agent --offline --setup-only` 检查。

既有任务建议先用原版本完成再切换。新版的步骤调度和重规划证据结构不同，跨版本恢复运行中的检查点未验证。批量审批不会自动放行有警告的文件。质控抽样最多取前 20 秒或 16 个窗口，不能代表整份记录。

## 验证

- Core 和 RAG 分别在各自仓库运行 `python -m pytest tests -q`。
- UI 常规测试使用同一命令。安装 Playwright 后设置 `EEG_BROWSER_TESTS=1` 和 `EEG_TEST_LOCAL_RAG=1`，可用 `EEG_BROWSER_EXE` 指向 Chrome，再运行 `python -m pytest tests/test_workbench_browser.py tests/test_transforms_browser.py -q`。
- 测试时确保 Python 导入整合分支的 Core、UI 和 v0.4.2 的 RAG。联调可用合成信号和固定的模型工具调用，分别检查 ReAct、Plan-and-Execute、ReWOO 的 FFT 产物与论文引用。外部模型生成效果和 Milvus 部署需单独验证。
