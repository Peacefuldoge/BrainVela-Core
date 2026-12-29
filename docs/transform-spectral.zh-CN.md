# 单通道傅里叶与小波分析

先选好输入单位、采样率、通道和时间范围，再决定是否去趋势。周期稳定、关心频率和振幅时可先选 FFT。关注发生时间时可选 STFT、CWT 或 Morlet。想单独重构某个尺度或末层频带时，可选 DWT 或 WPD。

## 从一段已知信号开始

`transform_signal` 直接接收单通道一维实数数组，振幅单位 µV，采样率单位 Hz。结果仅保存在内存。示例片段长 4 秒，共 1024 点。

```python
import numpy as np
from eeg_agent.transforms import transform_signal

fs = 256
t = np.arange(1024) / fs
x = 7 * np.cos(2 * np.pi * 13 * t + 0.31)
result = transform_signal(x, fs, "fft", n_fft=2048)
a = result["arrays"]
peak = int(np.argmax(a["amplitude_uv"]))
assert peak == 104 and a["phase_valid"][peak]
np.testing.assert_allclose(
    [a["freq_hz"][peak], a["amplitude_uv"][peak], a["phase_rad"][peak],
     a["power_uv2"].sum(), a["energy_uv2_s"].sum()],
    [13, 7, 0.31, 24.5, 98],
)
np.testing.assert_allclose(a["reconstructed_uv"], x, atol=1e-12)

parts = transform_signal(x, fs, "dwt", level=3)["arrays"]
np.testing.assert_allclose(parts["components_uv"].sum(axis=0), x, atol=1e-12)
```

`signal` 是实际参与分析的片段。`detrend` 默认 `none`，选择 `constant` 或 `linear` 后会另存 `original_uv`。`time_s` 从片段起点 0 秒计时。`arrays` 保存完整数值，`plots` 描述对应坐标与单位，`effective` 给出实际参数，`summary` 和 `warnings` 概括结果与限制。工作台导出的 `coefficients.npz` 含完整数组，`primary.csv` 仅含该方法的第一幅结果图，`transform.json` 记录参数、形状、图表、版本与校验值。

## FFT 与 STFT

两者共用周期窗 `boxcar`、`hann`、`hamming`。`n_fft=0` 取实际窗长，也可指定从窗长到 131072 的整数。补零使频点更密，实际分辨能力仍受片段时长与窗函数限制。

设采样率为 F，分析窗为 w，FFT 长度为 M，X 为加窗样本的未归一化 DFT。输出只保留非负频率，频点间隔为 F/M。单边权重 q 对直流及偶数 M 的奈奎斯特频点取 1，其余取 2。奇数 M 的最后一个频点也取 2。

| 数组 | 定义和读法 |
| --- | --- |
| `coefficient_real_uv`、`coefficient_imag_uv` | X 的实部、虚部。相位相对于该窗的第一个样本 |
| `phase_rad`、`phase_valid` | 辐角与有效掩码。仅当模超过全体系数最大模的 64 倍双精度机器精度时，掩码才为 1 |
| `amplitude_uv` | q × abs(X) / sum(w)，用相干增益校正。离散频点对齐且与其他谱峰分离时，可读出正弦峰值振幅 |
| `psd_uv2_hz` | q × abs(X)² / (F × sum(w²))，单位 µV²/Hz |
| FFT `power_uv2` | 每个频点的功率为 PSD × F/M。总和为 sum((xw)²) / sum(w²)，单位 µV² |
| FFT `energy_uv2_s` | 每个频点的功率 × sum(w²)/F。总和为实际加窗片段的平方和除以 F，单位 µV²·s |

**FFT** 默认矩形窗。逆变换去掉补零，重构目标为 `signal * window_values`。使用 Hann 或 Hamming 时，边缘衰减仍会保留。`band_power_uv2` 与 `band_energy_uv2_s` 各自累加频点功率与能量，频带依次为 δ [1,4)、θ [4,8)、α [8,13)、β [13,30)、γ [30,45] Hz。13 Hz 恰属于 β。超过奈奎斯特频率或没有离散频点的频带会省略，请结合 `band_center_hz` 和标签读取。与 Welch 多窗平均比较时，需考虑窗函数、分段、去趋势与积分规则的差别。

**STFT** 默认 Hann 窗、`window_seconds=0.5`（0.01 至 30 秒）、`overlap=0.75`（0 至 0.95）。窗长 L 取最近整数点，限制在 8 至片段总点数之间。步长为 `max(1, L - round(L * overlap))`。只取完整窗，不足一窗的尾段点数见 `unused_samples`。`frame_start_s` 为窗起点，`frame_time_s` 为起点加 L/(2F)。二维系数数组按频率行、时间列排列。`fmax_hz=0` 自动选 45 Hz 与 F/2 中的较小值，并至少保留首个非零频点。显式上限须在 F/M 和 F/2 之间。仅一帧时，工作台改用该帧的频谱折线图。

## 两种连续小波时频图

`cwt` 与 `morlet` 都在 `fmin_hz` 和 `fmax_hz` 之间线性取 `n_freqs` 个频点，默认 48 个，可取 4 至 128 个。下限默认 2 Hz，可设 0.1 至 10000 Hz。上限默认值 0 自动取 45 Hz 与 0.4F 中较小者。实际频率须满足 0 < 下限 < 上限 < F/2。

- **CWT** 采用 PyWavelets 的 `cmor1.5-1.0`，也可选 `cmor1.0-1.0` 或 `cmor2.0-1.0`。根据 F 与目标频率换算 `scales`，通过 FFT 卷积计算并保留实际频率。大尺度时提高积分精度。
- **Morlet** 独立构造复高斯调制小波。`cycles` 默认为 6，可取 2 至 20。频率 f 的时间标准差为 σ = cycles/(2πf)，两侧各保留向上取整的 5σF 个采样点。移除离散加权直流项，将小波归一到单位二范数后，与信号做共轭相关。

`power_uv2` 是复系数模平方，`mean_power_uv2` 是各行的时间均值。两种算法的归一化与尺度影响不同，不能把模平方当作 µV²/Hz 积分成 FFT 频带功率。实部、虚部和相位掩码的字段名与 FFT 一致。

片段之外按零延拓。`edge_margin_s` 给出每行的单侧 1/e 振幅半径，CWT 为 √B × scale/F（B 为带宽参数），Morlet 为 √2 × σ。小波尾部仍会延伸到此范围之外。两侧范围重叠时，请延长片段或提高最低频率。接近奈奎斯特频率的短尺度可能受到混叠影响。

## DWT 与 WPD

`wavelet` 默认 `db4`，也可选 `haar`、`db2`、`sym4`、`coif1`。`mode` 默认为 `periodization`，另可选 `symmetric`。`level=0` 自动取最高可用层数与 4 中的较小值。显式层数从 1 到 `min(8, pywt.dwt_max_level(片段长度, 小波基))`。

| 方法 | 系数顺序与重构 |
| --- | --- |
| DWT | `coefficients_uv` 按 A_L、D_L、…、D_1 拼接，`coefficient_offsets` 的相邻两个值给出各组的左闭右开切片。`components_uv` 每行是一个分量单独重构后的全长波形 |
| WPD | `coefficients_uv` 每行是一个末层节点，按频率递增排序，路径见 `effective.node_paths`。`node_index=-1` 自动选择系数能量最大的节点，也可从 0 至 2^L−1 指定。`selected_component_uv` 保存所选节点单独重构的波形 |

两种方法的 `reconstructed_uv` 都以全部系数合成并裁剪至原片段长度。第 j 层细节分量的标称频带是 F/2^(j+1) 到 F/2^j，末层近似分量覆盖 0 到 F/2^(L+1)。小波包末层各节点的标称带宽为 F/2^(L+1)。实际滤波器存在过渡带。

每行或每组的 `energy_uv2_s` 为该组系数平方和除以 F。`energy_share_pct` 取该组在所有系数总能量中的百分比，总能量为零时全部记为零。正交小波、周期延拓且长度能被 2^L 整除时，可用原片段能量核对系数能量。对称延拓或无法整分时，额外边界系数可能改变能量总和。

## 未标定计数与资源限制

工作台支持不超过 32 MiB 的三列 `*_still.txt`，每列为非负 24 位十进制计数。此时默认 `detrend=constant`，会去掉所选片段的均值。需要保留直流分量时，请显式选择 `none`。时间步长为一个采样点，振幅为计数，频率为周期/点。FFT 不分 EEG 频带。STFT 改用 `window_samples`，默认 128，范围 8 至 65536。小波下限 `fmin_cps` 默认 0.01，最小 0.001。`fmax_cps=0` 对 STFT 和连续小波分别取 0.5 和 0.4，连续小波上限须严格小于 0.5。输出名称中的 `_counts`、`_cps`、`_samples` 分别指计数、周期/点、采样点。没有标定信息时，不能据此换算电压、真实秒数或物理频率。

上述六种方法均需 32 至 65536 个有限实数采样点。STFT 在裁去高频前检查完整网格，连续小波检查频率点数乘以采样点数，均最多 2,097,152 个单元。小波核单个最多 262,144 点，合计最多 8,388,608 点。工作台限制结果数组总计 128 MiB。超限时可缩短片段、减少频率点、减少 STFT 重叠或补零。小波核超限时可提高最低频率或减小 Morlet 周期数。
