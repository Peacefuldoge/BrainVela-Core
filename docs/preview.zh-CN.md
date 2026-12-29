# 工作台数值预览与记录比较

`eeg_agent.preview` 提供三个只读 Python 接口。调用者使用自己的 `EEGTools` 实例，沿用其数据根、输出根和文件体积限制。接口不会注册为 Agent 工具，也不会保存上传文件、图片或计算结果。执行波形与比较示例需要 Core 的 `viz` 或 `agent` 可选依赖。

在 Core 仓库根目录执行以下示例，输入来自仓库自带的合成数据。若 Windows 终端无法显示中文提示，可用 `python -X utf8` 运行。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from eeg_agent.preview import compare_recordings, inspect_numeric, signal_preview
from eeg_agent.tools import EEGTools

root = Path("examples/demo_npz").resolve()
paths = [root / "synthetic_TDBRAIN.npz", root / "synthetic_PRED_CT.npz"]
with TemporaryDirectory() as output:
    tools = EEGTools(root, output)
    print(inspect_numeric(tools, paths[0])["shape"])
    view = signal_preview(tools, paths[0], window=2, channels=["Fz", "Fp1"])
    print(view["window_start_sec"], view["ptp_uv"], view["unit"])
    report = compare_recordings(tools, paths, max_windows=8)
    print(report["common_channels"], report["warnings"], report["pairs"])
```

## 选择记录与窗口

- `inspect_numeric(tools, source, *, input_sfreq=None, input_channels=None, mat_unit="uV", max_uncompressed_bytes=536870912)` 读取 NPY、NPZ 或数值 MAT 的数组头和必要元数据。返回 `kind`、原始 `shape`、按通道方向解释后的 `n_samples`、`sfreq`、`channels`、`source_unit` 和展开字节数。预检不检查全部信号样本。
- MAT 支持二维实数矩阵 `EEG` 或 `data`，也可识别变量名、通道数、阻抗矩阵与采样率均符合原始导出格式的单条 MODMA 静息记录。采样率使用 `samplingRate`、`sfreq` 或 `srate`，缺失或冲突时请明确提供 `input_sfreq`。默认通道在前，按 `mat_unit` 解释输入单位。MATLAB v7.3 文件请另存为 v7 MAT 或 NPZ。
- MAT 中的单个 EEGLAB 结构体可直接调用 `signal_preview`。程序通过 `load_raw` 读取连续二维实数矩阵 `EEG.data`、采样率 `EEG.srate` 和可用的 `EEG.chanlocs.labels`。`input_sfreq` 和 `input_channels` 可以覆盖原值。此格式需要载入完整变量，无法用 `inspect_numeric` 只读取数组头。
- `signal_preview(tools, source, *, window=0, channels=None, max_windows=32, max_points=1000, zoom=1, offset=0, input_sfreq=None, input_channels=None, mat_unit="uV")` 中的 `window` 从 0 开始。默认显示前 8 个通道，可按名称指定 1–32 个通道及顺序。`max_points` 允许 2–2048，`max_windows` 允许 1–128。
- `zoom` 取 1、2、4 或 8，缩放后的区域应至少包含两个采样点。`offset` 取 0–1，对应可平移区间内从最左到最右的位置。Core 直接取可见范围的原始采样点，边缘包含用于绘制跨界线段的相邻点。平移与缩放不改变完整片段的统计量、频谱、连接和趋势。绘制波形时请按实际时间定位，不能假定采样间距始终均匀。
- 三维窗口 NPZ 的维度顺序为窗口、通道、采样点。使用 Core 的 `read_npz` 均匀抽窗并确保包含所选窗口，`window_indices` 列出实际索引。缺少有效 `sfreq` 时需先补齐文件。单位来自 `data_unit`，缺失时沿用 Core 的 µV 假设。
- 二维 NPY 或 NPZ 使用 `input_sfreq`、`input_channels` 优先覆盖文件中的值。默认通道在前。若名称数只与第二维相等，视第二维为通道。文件声明的单位优先，缺失时使用 `mat_unit`。支持 V、mV 和 µV。NPY 需显式提供采样率。
- 连续记录通常以约 10 秒为一段，只计算当前片段。末段可较短，孤立的最后一个采样点并入前段。`n_windows` 表示可预览的片段数，`recording_seconds` 表示原始总时长。经 MNE 读取的信号按 EEG 通道数和采样率选取能放入单窗上限的最长整秒，范围为 1–10 秒，并为孤立末点预留空间。例如，62 个 EEG 通道、2500 Hz 的记录通常按 6 秒分段。请使用返回的 `window_start_sec` 和 `window_end_sec` 定位。

### 打开带文件头或伴随文件的记录

| 格式 | 选择方法与读取行为 |
| --- | --- |
| EDF、BDF | 选择单个记录文件，按片段读取 EEG 通道 |
| EEGLAB SET | 选择连续记录的 `.set`，保留其引用的 `.fdt`。外接 FDT 可按段读取。若样本内嵌在 SET 中，MNE 可能在打开文件或首次取样时加载整条信号 |
| BrainVision | 选择 `.vhdr`，保留文件头声明的 `.eeg` 和 `.vmrk`。二进制信号按片段读取，ASCII 信号可能需要先建立整份文件的行索引 |
| EGI Simple Binary | 选择连续 `.raw`（版本 2、4、6）。读取器先扫描全部采样帧以提取事件，再选取 EEG 片段。事件按注释读取，刺激通道不参与波形和统计。默认名称 `E1`、`E2` 等来自通道顺序 |

选择主文件时，Core 会核对伴随文件是否存在、是否处于允许的根目录及是否超出文件大小上限。上传时应把同一条记录的文件放在同一批次，文件头不能指向其他上传目录。二进制伴随文件长度与完整采样帧不符时请检查复制是否完整。其他受支持的连续格式可先预处理并选择生成的窗口 NPZ。分片 FIF 需要先导出为独立的单文件记录。

预览只使用 MNE 识别为 EEG 的通道。BDF、SET、VHDR 和结构体 MAT 会进一步识别已知眼电与辅助传感器。省略其他类型通道时，`warnings` 给出数量。通道类型仍需结合采集记录核实。

## 先核对单位和通道来源

数值文件未声明振幅单位时，`unit_assumed=true`。`source_unit` 显示实际采用的输入单位，预览统一换算为 µV。若连续 NPY 或结构体 MAT 以伏特保存，传入 `mat_unit="V"`。把伏特误当成微伏会使振幅缩小一百万倍。

EDF、BDF、SET、VHDR 和 EGI 的 `source_unit="V"` 表示 MNE 返回的伏特。EGI 文件头的位深或量程为零时，`unit_assumed=true`，MNE 按每个输入单位 1 µV 换算。请先核对采集参数，再比较绝对幅度和功率。结构体 MAT 的 `source_unit` 仍记录 `mat_unit`，预览按 MNE 已换算的伏特计算，避免重复换算。

缺少通道名时，连续数据使用 `EEG1`、`EEG2` 等序号，三维窗口数据使用 `Ch1`、`Ch2` 等序号。NPZ 即使保存了名称，只要顶层 `channels_assumed` 或 `metadata_json` 中的同名标记为真，也按自动编号处理。对连续数据，明确提供经过核对的 `input_channels` 可替换这组名称和来源标记。三维数据使用文件内的来源信息。

预处理版本 `2.0.3` 会将来源标记写入窗口 NPZ 和内嵌元数据。通过 `preprocess_eeg` 生成的标准元数据中还可检查 `data.channels_assumed`。较早的文件若只有名称而无来源标记，程序无法仅凭名称确定电极是否经过核实。请查阅采集记录，必要时从连续数据重新处理。

## 数值、单位与范围

| 返回字段 | 解释 |
| --- | --- |
| `time_sec`、`sample_indices` | 窗内相对秒数与采样点索引，所有选中通道共享同一时间轴。显示点数不足时保留首尾，预算允许时同时保留每个选中通道的最高和最低点。局部次峰可能不显示 |
| `trace_decimated`、`max_abs_uv` | 当前波形是否仍有抽点，以及每个选中通道在完整片段内的最大绝对振幅，供缩放时稳定显示刻度 |
| `median_uv`、`p99_abs_dev_uv` | 按 `selected_channels` 排列的整窗中位数和相对该中位数的绝对偏差第 99 百分位，单位 µV。用于显示基线和量程，不改变原始采样值。两者不受平移、缩放或抽点影响 |
| `window_start_sec`、`window_end_sec` | 对应原记录的左闭右开时间区间。三维文件缺失起止时间时两者均为 `null`，`time_source="unknown"`，不可从窗口编号推断连续时间 |
| `traces`、`ptp_uv`、`psd.values` | 按 `selected_channels` 顺序返回当前窗口的波形、峰峰值和 Welch 功率谱密度。前两者单位为 µV，后者为 µV²/Hz。频率轴见 `psd.freq_hz`，原始频点数见 `psd.full_bin_count` |
| `rms_uv`、`power_uv2`、`bands` | 按全部 `channels` 排列。分别为 RMS、总功率和各频带的绝对功率、相对百分比。相对功率分母为 `power_range_hz` 内积分，通常为 1–45 Hz，上界受最高可用频率限制 |
| `positions_xy` | 只投影文件所存 `channel_positions_xyz` 的前两维。坐标缺失、无效或重合时返回 `null` 和 `position_reason` |
| `fc` | 按全部通道重新计算当前窗口的宽带 Pearson 矩阵。对角线依 Core 的绘图约定置零。平坦通道相关无定义，用零占位并列入 `flat_channels`。预存矩阵另见 `stored_check` |
| `trend` | 每个抽中窗口的编号、全通道 RMS、总功率及各频带绝对功率。窗口不拼接 |

频谱通过 Core 的 `psd_estimate` 计算。Welch 分段取当前窗长和约 2 秒中的较短者。显示点数最多 2048。超出时，保留每个选中通道的全频主峰和 0–45 Hz 范围内的主峰，同时保留频率轴端点及该低频范围的最后一个可用频点。余量允许时保留整个低频范围，其余频点按索引抽取。各通道共享同一频率轴，间距可能不等，应使用 `psd.freq_hz` 读取横坐标。高频次峰可能未显示。

频带功率使用抽取显示点之前的完整频谱。与 `eeg_visualization.bandpower` 相同，按区间内的实际频点做梯形积分，两端落在频点上时均计入。

| 频带标识 | 频率范围 |
| --- | --- |
| `delta` | 1–4 Hz |
| `theta` | 4–8 Hz |
| `alpha` | 8–13 Hz |
| `beta` | 13–30 Hz |
| `gamma` | 30–45 Hz |

超出可用频率或少于两个频点的频带会省略。若总功率无法积分，`power_range_hz` 和各通道的总功率均为 `null`。零总功率通道依 Core 约定将相对值置零。短窗口的低频估计应结合实际频率分辨率解释。

## 跨记录比较

`compare_recordings(tools, sources, *, max_windows=32)` 接受 2–8 个不同的三维 NPZ。所有文件共用同一组通道，顺序跟随首份记录。精确匹配通道名并核对来源映射，排除插值通道、已修复或未解决的坏通道和受保护的参考通道。任一记录带有 `channels_assumed=true` 时，共同通道列表为空。不同采样率、窗长、总窗数、单位和通道顺序会列入提醒，参考方式缺失时也会提示核实。

- `recordings` 逐一给出窗口抽样、参考、来源映射和排除通道。先对抽中窗口的 PSD 求均值，再按共同频率范围逐通道积分。各频带的 `power_uv2` 与 `relative_pct` 是共同通道间的算术平均值。
- `pairs` 的 `left` 和 `right` 是输入列表中从 0 开始的索引。`psd_js` 先平均共同通道的谱密度，在线性等距的 256 个共同频点上插值并归一化，再计算以 2 为对数底的 Jensen–Shannon 散度，单位 bit，范围 0–1。
- `fc_mean_abs` 先逐窗计算 Pearson 相关，再平均矩阵，最后对不含对角线的上三角求绝对值均值。`fc_mae` 表示两份平均矩阵对应边的绝对差均值。`fc_check` 单独记录预存矩阵的形状、有限性、对称性、零对角线和范围检查。预存矩阵不参与重新计算。
- 已知参考不同、共同实测通道不足两个、有效频点或功率不足、共同通道含平坦信号时，对应配对的 `status` 为 `not_comparable`，两项差异均为 `null`，具体原因见 `reasons`。只要有一对不可比较，总状态就会提示。其他配对的可用结果仍保留。

以上属于描述性检查。窗口的抽样与保留可能有偏差。若需比较同一记录预处理前后的匹配时段与质量，请使用 `compare_eeg_quality`。

## 资源与错误处理

NPY 和 NPZ 预览的默认文件大小上限为 512 MiB（536,870,912 字节）。NPZ 全部成员的展开总量也受此限制，若 `EEGTools` 的限制更小则取较小值。NPZ 最多 256 个成员，每项辅助元数据最多 4 MiB，其中采样率、通道名、单位和独立的 `channels_assumed` 标记各不超过 256 KiB。拒绝对象数组、重复成员、异常头部和尺寸与内容不符的文件。当前支持 NPY 1.0、2.0 头。

MAT 和 SET 主文件同样受 512 MiB 预览上限约束。MAT 每次切换片段都需读取完整信号变量。平面矩阵按文件中的数据类型检查矩阵大小。结构体 MAT 和内嵌 SET 按全部通道、采样点和每值 8 字节核对完整信号体积。读取器可能在取得信号维度前已经分配内存，上限不能保证进程的峰值内存。大记录可先分段保存，或为 SET 使用外接 FDT。外接 FDT、BrainVision 文件和其他原始记录受 `EEGTools.max_source_mb` 的单文件限制。EGI 的事件矩阵另有 512 MiB 上限，读取前按事件通道数 × 采样点数 × 8 字节核对。

支持最多 256 个通道和 100 万个三维窗口，单窗最多 1,048,576 个信号数值。抽中信号或 FC 各最多 4,194,304 个数值，实际抽窗减少时会提示。二维 NPZ 只保留当前片段，定位时可能仍需解压前面的字节。对三维记录，交互预览和跨记录比较分块读取 `data` 与按窗保存的 `fc`，只保留抽中的窗口。为校验 ZIP 的 CRC，流式读取仍会读完相关成员，切窗耗时受文件大小和压缩方式影响。离线分析和图表生成仍可能整体加载数据。降低 `max_windows` 无法绕过体积检查。遇到超限时请按完整时间段拆分文件副本，保留单位、通道来源和时间信息。

在 Core 根目录执行 `python scripts/benchmark_preview.py` 可复测 1000 窗、32 通道、每窗 1000 点的合成数据。脚本检查抽样结果一致性与源文件校验值，输出加载、首图及切窗耗时。峰值使用 tracemalloc 统计 Python 跟踪到的内存分配，未包含浏览器、解释器基线及全部原生库开销。

接口会拒绝越界窗口、无效单位、缺失采样率和选中片段的非有限值。检查返回的 `warnings`、`reasons` 以及数值是否为 `null`，避免把未知量当作测得的零值。
