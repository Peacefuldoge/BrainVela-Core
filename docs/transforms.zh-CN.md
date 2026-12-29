# 信号变换、参数与结果对比

Core 0.4.2 的 `transform_eeg` 直接从连续记录或分窗 NPZ 读取单通道片段。预览的抽样、缩放、增益和居中不会改变计算输入。每次调用都保留完整系数，默认保留原值。若直流偏移遮住振荡，可设置 `detrend="constant"` 去均值，或用 `"linear"` 去线性趋势。操作只作用于本次分析片段。

- [傅里叶与小波的定义和数值例子](transform-spectral.zh-CN.md)介绍幅值校正、功率积分、边缘效应和重构。
- [模态分解与 Hilbert 谱](transform-emd.zh-CN.md)介绍集合噪声、残差、有效频率掩码和边际谱。

## 先做一次可复算的对照

示例生成两段同振幅、不同频率的连续信号。两次分析使用相同的通道和参数。对照顺序为先 A 后 B，主峰由 10 Hz 升至 18 Hz。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from eeg_agent import EEGTools, get_transform_catalog, transform_info, transform_signal

t = np.arange(512) / 256
x = np.concatenate([8 * np.sin(2*np.pi*f*t) for f in (10, 18)])
assert len(get_transform_catalog()) == 11
direct = transform_signal(x[:512], 256, "fft")
np.testing.assert_allclose(direct["arrays"]["amplitude_uv"].max(), 8)

with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    path = root / "example.npz"
    np.savez(path, data=x[None, :], channel_names=["Cz"], data_unit="uV", sfreq=256)
    tools = EEGTools(root, root / "out")
    print(transform_info(tools, path))
    common = dict(source=str(path), method="fft", channel="Cz", duration_sec=2)
    a = tools.invoke("transform_eeg", dict(common, start_sec=0))
    b = tools.invoke("transform_eeg", dict(common, start_sec=2))
    diff = tools.invoke("compare_transforms", dict(left=a["transform_ref"], right=b["transform_ref"]))
    peak = next(row for row in diff["metrics"] if row["label"] == "峰值频率 (Hz)")
    assert diff["comparable"] and peak["delta"] == 8
    with np.load(b["transform_npz"], allow_pickle=False) as z:
        np.testing.assert_allclose(z["signal"], x[512:])
        print(z.files)
```

上例退出后会清理临时目录。保留产物时，请指定实际的数据根目录和输出目录，传入绝对路径。`transform_signal` 接受选好的一维 µV 数组、采样率和算法参数，返回 `arrays`、`plots`、`effective`、`summary`、`warnings`，不写文件。

## 选择原始片段

| 输入 | 参数与约束 |
| --- | --- |
| EDF、BDF、SET、VHDR、FIF、CNT、EGI RAW、受支持的结构化 MAT | `channel` 为精确 EEG 通道名，省略时选第一个 EEG 通道。默认 `start_sec=0`、`duration_sec=2`。SET 与 VHDR 须能解析配套文件。先由工作台展开支持的 LEMON 包，再对其头文件调用工具。 |
| 二维 NPY、NPZ、矩阵 MAT | 缺采样率时设 `input_sfreq`，按真实列序设 `input_channels`。源文件未声明电压单位时，核对 `mat_unit`，可传 `V`、`mV`、`uV`，默认 µV。核对 `unit_assumed` 和 `channels_assumed`。 |
| 三维 NPZ | `window` 从 0 开始，按窗口、通道、采样点排列。起点和时长相对于该窗，不自动拼接。 |
| MODMA 三列 `*_still.txt` | 可指定 `列1`、`列2`、`列3`。默认 `start_sample=0`、`sample_count=1000`、`detrend="constant"`。用 `window_samples`、`fmin_cps`、`fmax_cps`。振幅为 counts，频率为 cycles/sample，时间轴为采样点。标定前不传采样率、秒数或电压单位。 |

对电压记录，起点和长度分别取最近的采样点数，刚好在半点时取偶数。结果按左闭右开区间 `[start_sample, stop_sample)` 保存。越过文件或窗口末尾会截短并提示。时间图从所选片段的 0 开始，连续记录中的时间等于图中时间加上实际 `start_sec`。计算保留坏段和断点处的采样，遇到相关标记会给出提示。

## 方法与常用参数

| method | 调整项 | 读图要点 |
| --- | --- | --- |
| `fft` | `n_fft`、`window_type` | 单边振幅、相位、功率谱密度、重构。`n_fft=0` 使用片段长度，补零加密频点。 |
| `stft` | `window_seconds`、`overlap`、`n_fft`、`window_type`、`fmax_hz` | 默认 Hann 窗长 0.5 秒，重叠 75%。只使用完整窗，时间位置是窗中心。 |
| `cwt` | `wavelet`、`fmin_hz`、`fmax_hz`、`n_freqs` | 复 Morlet 小波的尺度响应。查看复系数模平方、时间均值及边缘影响。 |
| `morlet` | `cycles`、频率网格 | 默认 6 周期。周期数增大会展宽时间响应。 |
| `dwt` | `wavelet`、`level`、`mode` | 近似和各层细节的系数能量与重构。 |
| `wpd` | 同 DWT，另有 `node_index` | 末层节点按频率排列，0 起算，−1 自动选择最高能量节点。 |
| `emd` | `max_imfs`、`max_siftings` | 极值不足会停止。各 IMF 与残差相加可重构输入。 |
| `eemd`、`ceemdan` | 另有 `trials`、`seed`、`noise_ratio` | 默认 8 次、种子 42、噪声系数 0.05。两种算法的加噪定义不同。 |
| `hilbert` | `min_amplitude_ratio`、`frequency_bins` | 包络、相位、瞬时频率和边际谱。解释频率时读取 `frequency_valid`。 |
| `hht` | `decomposition`、对应分解参数、Hilbert 参数 | 可先做 EMD、EEMD 或 CEEMDAN。谱图按频率箱汇总包络，边际谱为时间积分。 |

`get_transform_catalog(sample_domain=True)` 返回计数域参数。前端与 Agent 校验共用同一目录，未启用的算法参数会被拒绝。每次接受 32 至 65536 点，EMD 系列和 HHT 最多 16384 点。集合次数与片段点数的乘积不超过 262144。STFT 的完整单边频率行数乘帧数、CWT 或 Morlet 的频率数乘采样点数均不超过 2097152。小波卷积核、内存和结果文件另有上限，必要时缩短片段。所有数组合计上限 128 MiB。

## Agent 与文件

Agent 可把两次 `transform_eeg` 的 `source` 都设为 `$input`，第三步调用 `compare_transforms`，参数使用 `left="$E1.transform_ref"`、`right="$E2.transform_ref"`。若要求先预处理，才选 `$latest_npz`。变换输出不会替换当前 EEG 记录，也不会更新 `$latest_npz`。工作台直接运行分析无需模型。

- `coefficients.npz` 包含片段 `signal`、各坐标轴、数值及掩码。执行去趋势时另存输入的 `original_uv` 或 `original_counts`。无效相位和频率须按相应掩码排除。系数文件并非分窗 EEG 输入。
- `primary.csv` 对应清单中 `csv_plot` 指向的主图。首列为横轴，时频图其余列为各频率，分量图其余列为各分量。切换显示页不改变该文件。
- `transform.json` 记录参数、实际设置、采样范围、数组形状、输入与伴随文件摘要、版本和图表定义。调用结果的 `artifact_sha256` 还记录清单自身的摘要。使用 `transform_ref` 比较时会重验清单和系数。
- 方法、有效片段长度、采样率、去趋势、算法参数和变换版本匹配时，对照表为相同数值指标计算 B 减 A。跨文件、跨通道或起点不同时，仍需核对采集条件和时序。不会自动配准事件。未标定计数不能与电压直接对照。

分析片段可能保留可识别信息。共享系数、截图或报告前请先核对授权、通道名和记录标识。
