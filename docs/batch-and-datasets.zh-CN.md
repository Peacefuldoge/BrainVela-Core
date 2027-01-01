# 目录批处理与数据集配置

工作台和 Agent 可按同一组参数处理目录中的连续记录。下文的通用批处理按文件串行执行，使用预处理版本 `2.0.2`，默认窗长 2 秒。若研究需要复用 PRED_CT、HBN、MODMA、TDBRAIN 或 LEMON 各自的通道映射和任务分段，请从 Core 源码目录运行本文末尾的数据集脚本。

## 先预检，再按确认时的输入执行

将 `./data`、`./data/study` 和 `./results` 换成实际路径。输入目录需已存在。预检返回的 `plan` 包含展开默认值后的参数和快照校验值 `snapshot`。把文件、跳过原因、警告和参数展示给操作者，等确认后再执行第二段代码。

```python
from pathlib import Path
from brainvela import EEGTools
from brainvela.batch import preview_batch, preprocess_dataset

tools = EEGTools(data_root="./data", output_root="./results")
request = dict(source_dir="./data/study", preprocessing={"use_ica": False},
               recursive=True, max_files=1000, continue_on_error=True)
plan = preview_batch(tools, **request)
print(plan["n_files_discovered"], plan["preprocessing"], plan["warnings"])
for item in plan["files"]:
    print(item["source"], item["format"], item["size_bytes"], item["source_sha256"])
for item in plan["skipped"]:
    print(item["source"], item["reason"])
```

```python
import json

approved = {k: plan[k] for k in ("preprocessing", "recursive", "max_files",
                                  "continue_on_error", "snapshot")}
approved["source_dir"] = plan["dataset_root"]
result = preprocess_dataset(tools, **approved, progress=print)
manifest = json.loads(Path(result["archived_manifest_json"]).read_text(encoding="utf-8"))
for path, row in manifest["files"].items():
    print(path, row["status"], row.get("error") or row.get("output_npz"))
```

- 目录必须在 `data_root` 内。扫描会跳过 `output_root`。记录和格式自带的伴随文件都须留在所选目录树内，链接解析后越界会中止预检。参数 `events_tsv` 可以指向数据根目录内、输出根目录外的其他位置，整批共用同一张事件表。
- BrainVision 的 `.vhdr` 要与其声明的数据和标记文件一起保留。EEGLAB 的 `.set` 若引用外部数据，需保留实际引用的 `.fdt`。Core 会检查 FIF 内部的前后分片引用。首片、中间片和仅引用前一片的末片都会被跳过。请先将完整记录导出为独立的单文件 FIF，再重新预检。
- 连续 NPY 需要 `input_sfreq`。二维 NPZ 可自带 `sfreq`。若各记录的采样率、振幅单位或通道顺序不同，先按兼容的输入设置分组，详见[单位和通道来源](preview.zh-CN.md#先核对单位和通道来源)。
- 三维窗口、预检识别出的无效记录和超过文件大小限制的记录列入 `skipped`，不会占用 `max_files` 名额。不支持的扩展名不会进入候选列表。超过连续记录数量上限时请缩小目录范围。未找到连续记录时可以查看预检结果，不能执行空批次。
- 预检会读取合格输入和伴随文件以计算 SHA-256。NPY 和 NPZ 结构检查只读取头和必要元数据。通用批处理使用 `tools.max_source_mb` 作为单文件及 NPZ 展开总量上限，默认 4096 MiB。交互式数值预览另有 512 MiB 上限。MAT 结构检查或正式预处理可能加载完整信号，建议先选小目录检查内存用量。

快照覆盖数据根、输出根、所选目录、目录选项、已展开的参数、处理版本、合格输入及伴随文件的路径与内容指纹。被跳过的记录只记录路径和原因。执行前重新预检，每个文件处理前后再校验指纹。若快照已变，请重新预检并确认。应用应在服务端保留已批准的参数和 `snapshot`，避免从浏览器或模型重新接受校验值。

`snapshot`、`retry_failed` 和 `progress` 属于 Python 函数 `preprocess_dataset` 的参数。通过工具注册表执行新批次时，使用 `tools.invoke("batch_preprocess", request, input_proof=plan["snapshot"])` 传入已确认的快照，工具参数字典仍只包含目录及处理选项。直接调用且未传校验值时，执行以当次预检结果为准。

## 读取进度与恢复

进度事件的 `index` 是文件在完整清单中的序号，从 1 开始。事件阶段 `phase` 为 `started`、`completed` 或 `failed`。计数 `completed`、`failed`、`pending` 三者合计为 `total`，跳过项另计。设置 `continue_on_error=False` 时，首次失败后尚未执行的文件保留为 `pending`。有失败或待处理项时，本次正常返回的状态为 `partial_failure`。

v0.6.0 的 `result["outcome"]` 统计整个清单。可用 `from brainvela.batch import batch_outcome` 后调用 `batch_outcome(manifest)` 重新统计历史归档。

- `counts` 分别统计已完成、失败、待执行、需复核和跳过。跳过项单列。无法读取且已列入复核的压缩包不重复计入跳过。
- `review_issues` 按需复核的记录统计低方差、高振幅、工频干扰和非有限值。每条记录的每类问题最多计一次，多个类别可重叠。
- `retained` 是本次重试直接沿用的已校验完成项数，和本次预处理的缓存命中分开计算。`elapsed_ms` 从执行阶段开始计时，包含重试校验，不含目录预检和最终归档。旧清单缺少这些数据时返回 `None`。
- 只有 `outcome` 使用固定字段与汇总数字。完整结果、报错、日志和清单仍可能包含文件路径或身份信息。

工具返回的 `first_files` 只含前 10 项。需要查看完整结果时，按用途选择下表中的文件。

| 返回字段 | 用途 |
| --- | --- |
| `manifest_json` | 当前快照的可恢复清单，位于 `batches/batch_<job_id>.json`。启动时和每个文件处理后原子更新，包含全部文件、指纹、错误、产物路径和跳过原因 |
| `batch_metadata_json` | 当前批次汇总，位于同目录的 `batch_<job_id>_metadata.json`。记录处理版本、参数、计数及逐文件的元数据和质控报告路径 |
| `archived_manifest_json`、`archived_batch_metadata_json` | 每次正常返回时写入 `batches/history/<独立编号>/` 的清单及汇总，包括部分失败的运行。重试后仍能查到当时的状态与计数 |

归档保留清单和汇总，记录本身及[配对质控报告](README_QC_METADATA.md)仍由原路径引用。迁移或备份时应同时保留相应处理目录。中途异常退出可能尚无归档，此时以可恢复清单为准。

若发生可恢复的计算错误或中断，使用同一份 `approved` 重试。进度回调会提供 `manifest_json`，还可通过已保存的 `plan` 找回该路径。

```python
recovered = preprocess_dataset(tools, **approved, retry_failed=True, progress=print)
```

重试只处理失败和未执行的记录。Core 会先核对快照、文件列表、输入指纹及已完成条目的产物路径与内容。若产物丢失或已改动，使用同一份 `approved` 完整重跑，Core 会按 `use_cache` 和内容校验结果决定是否复用缓存。若输入已改变，重新预检后启动新批次。新快照对应新的清单，保留旧清单。旧版清单缺少快照和完整校验信息，可供查阅，首次运行新版时需重新预检。

## 并发与锁文件

批次清单、单文件缓存和 Agent 运行使用本机跨进程操作系统锁。同一快照的批次已有执行者时，第二次执行立即报告占用。相同缓存键默认最多等待 60 秒。请等原任务结束再重试。若进程意外退出，系统会释放锁，重新运行前仍需核对清单中的待处理项。

正常的空 `.lock` 文件会保留，文件存在本身无法说明任务仍在运行。请保留这些文件，删除后可能让两个进程分别锁住不同文件。旧版留下的非空 PID 锁会阻止执行，程序不会按文件年龄自动清理。先核对所属进程和任务，确认没有执行者后再由维护者处理旧锁。

## 多数据集脚本

`--data-root` 指向包含 `raw_data/` 的父目录。命令行参数优先于环境变量 `BRAINVELA_DATA_ROOT` 和 `BRAINVELA_TDBRAIN_INDEX`。省略 `--datasets` 时默认选择全部数据集。只要选中 `TDBRAIN` 或 `TDBRAIN_V3_2`，就需要显式提供索引或设置对应环境变量。只处理其他数据集时不会读取该索引。

```powershell
python scripts/datasets/preprocess_datasets.py --datasets HBN --data-root ./study --dry-run
python scripts/datasets/preprocess_datasets.py --datasets TDBRAIN --data-root ./study --tdbrain-index ./private/tdbrain.csv --dry-run
```

也可在当前 PowerShell 进程中配置目录后，核对两版 TDBRAIN 的文件数量。

```powershell
$env:BRAINVELA_DATA_ROOT = "./study"
$env:BRAINVELA_TDBRAIN_INDEX = "./private/tdbrain.csv"
python scripts/datasets/preprocess_datasets.py --datasets TDBRAIN TDBRAIN_V3_2 --dry-run
```

`--dry-run` 发现文件并打印计数，不写处理结果，也不会逐份验证信号可读性。核对后可用 `--smoke` 先处理每个数据集的一条可用记录。脚本支持 `--layout 26`、`--layout native`、`--window-seconds`、`--ica-mode`、`--jobs` 和 `--output-base`。正式运行的 `preprocessing_config.json` 记录数据根目录、使用的索引路径与 SHA-256、通道映射和参数，`manifest.json` 记录逐条结果。脚本有独立的输出目录和清单格式，通用批次的快照重试接口只读取通用批次清单。

### TDBRAIN 索引格式

[示例 CSV](../scripts/datasets/tdbrain_index.example.csv) 只含虚构记录，不会被自动读取。实际索引用 UTF-8 编码，可带 BOM。真实索引和生成的清单可能含受试者标识、标签及本地路径，建议放在受控目录中。

| 必填列 | 要求 |
| --- | --- |
| `TDBRAIN_ID` | 非空受试者标识 |
| `formal_status` | `MDD`、`HEALTHY` 或 `HC` |
| `task` | `restEC` 或 `restEO` |
| `bdf_relative_path` | 相对于版本目录的 BDF 文件路径，例如 `sub-demo01/ses-1/eeg/sub-demo01_ses-1_task-restEC_eeg.bdf` |

两个版本目录分别为 `raw_data/TDBRAIN_Dataset_V3_1/` 和 `raw_data/TDBRAIN_Dataset_V3_2/`。附加列如 `sessID` 可以保留。可用性以本地文件为准，缺失项会被标记为跳过。若所选版本没有可用记录，脚本报告错误。为避免同名产物覆盖，索引内的 BDF 文件名需要唯一。绝对路径、父目录跳转和指向版本目录外的路径均会被拒绝。
