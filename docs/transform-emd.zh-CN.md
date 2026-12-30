# 本征模态分解与 Hilbert 谱

一次分析一个通道的一段等间隔信号。输入单位是 µV，采样率单位是 Hz，片段内时间从 0 秒起算。
先确认采集单位和分段边界，避免把两个试次直接拼接。工作台选择去趋势时，重建结果对应去趋势后的输入。

| 需要检查的内容 | 方法 | 主要输出 |
| --- | --- | --- |
| 信号中有哪些不同时间尺度的振荡 | `emd` | 本征模态函数（IMF）、残差和能量 |
| 多次加噪分解的同阶模态平均值 | `eemd` | 集合平均模态和包含集合误差的残差 |
| 逐阶加入自适应噪声后的分解 | `ceemdan` | 逐阶模态和最终残差 |
| 单个窄带信号的包络、相位和频率 | `hilbert` | 正交分量、瞬时量、频率有效标记和边际谱 |
| 模态的瞬时频率如何随时间变化 | `hht` | 所选分解的结果、各 IMF 的瞬时量、时间频率谱和边际谱 |

## 用合成信号复算

下面的例子不读写 EEG 文件。它检查各 IMF 加上残差能否重建输入，也核对时频图积分与边际谱。

```python
import numpy as np
from brainvela.transforms import transform_signal

fs = 2500.0
t = np.arange(5000) / fs
x = 7 * np.sin(2 * np.pi * 4 * t) + 3 * np.sin(2 * np.pi * 32 * t) + 0.25 * t
result = transform_signal(x, fs, "hht", decomposition="eemd", trials=8, seed=42)
a = result["arrays"]
np.testing.assert_allclose(a["imfs_uv"].sum(axis=0) + a["residue_uv"], x, atol=1e-10)
np.testing.assert_allclose(a["spectrum_uv"] @ a["spectrum_bin_seconds"],
                           a["marginal_uv_s"], atol=1e-10)
valid = a["frequency_valid"].astype(bool)
frequencies = a["instantaneous_frequency_hz"][valid]
```

## 参数与计算量

| 参数 | 默认值 | 范围及含义 |
| --- | --- | --- |
| `max_imfs` | 5 | 最多提取 1 至 8 个 IMF，残差单独保存 |
| `max_siftings` | 50 | 每个 IMF 最多筛分 5 至 200 次 |
| `trials` | 8 | 集合方法重复 2 至 64 次 |
| `seed` | 42 | 集合方法的整数种子，范围 0 至 2147483647 |
| `noise_ratio` | 0.05 | 大于 0 且不超过 1，见下方两种加噪定义 |
| `min_amplitude_ratio` | 0.001 | 0 至 0.5，分别乘以各分量的最大包络值 |
| `frequency_bins` | 64 | 在 0 至采样率一半之间等宽分成 8 至 256 箱 |
| `decomposition` | `emd` | 仅 HHT 使用，可选 `emd`、`eemd` 或 `ceemdan` |

Hilbert 支持 32 至 65536 点。分解和 HHT 支持 32 至 16384 点。
EEMD 与 CEEMDAN 还要求采样点数乘以集合次数不超过 262144。超限时缩短分析时段或减少集合次数。
选定基础分解后，HHT 只接受该分解对应的参数。单独的 Hilbert 仅接受低幅比例和分箱数。

分解采用 EMD-signal 的 PyEMD，集合试验按固定种子串行执行。EEMD 每次加入的高斯噪声标准差为
`noise_ratio × 输入标准差`，内部按峰峰值换算 PyEMD 的 `noise_width`。
当某次 EEMD 试验只提取出一个 IMF 时，即使剩余信号接近零，也保留该 IMF，并将实际剩余信号用于趋势平均。
这样可避免极小噪声下的纯音被整体归入趋势。只含趋势的试验不贡献 IMF，噪声系数保持用户指定值。
CEEMDAN 把该系数作为 `epsilon`，按剩余信号的标准差调整各阶噪声。噪声分解只需保留前 `max_imfs` 阶。
若要复算，请记录实际参数、去趋势选择和库版本。比较不同种子和集合次数可以评估结果对加噪的敏感性。

## 重建与能量

`imfs_uv` 的每一行对应一个 IMF。`residue_uv` 对应 EMD 的剩余信号、EEMD 的集合平均趋势加有限次集合误差，
或 CEEMDAN 的最终余项。`reconstruction_uv` 为所有 IMF 和残差之和。若原信号不足三个极值点，分解会停止。
到达模态数上限时，残差可能仍含振荡。重建误差很小只能说明数值合成一致，不能证明各模态相互独立。

`component_energy_uv2_s` 按 IMF 顺序保存每行的平方和除以采样率，最后一个值对应残差，单位 µV²·s。
分量间可能存在交叉项，能量之和无需等于原信号能量。筛分依赖边界延拓，片段两端可能失真。
遇到模态混叠或边缘突变，可以扩展原片段并重新分析，比较共同覆盖的内部时间段。

## 瞬时频率与边际谱

SciPy 的 Hilbert 变换通过频域构造解析信号。实部为输入或各 IMF，虚部为 `quadrature_uv`。
`instantaneous_amplitude_uv` 为模长，`instantaneous_phase_rad` 为展开相位。
本模块在相邻采样点间求主值相位差，用左右两个差值计算中心差分频率，单位 Hz。
恰为半周的增量取正 π，归到奈奎斯特频率。频域计算采用周期延拓，首尾不连续也会影响附近的估计。
为避免舍入误差产生假负频，距离 0 Hz 或奈奎斯特频率不超过 `64 × ε × 采样率` 的估计值归到对应边界。
其中 ε 是 float64 的机器精度，约为 2.22 × 10⁻¹⁶。

**读取瞬时频率时同时读取 `frequency_valid`。** 标记为 1 才使用 `instantaneous_frequency_hz`。
首尾点、当前点或其相邻点处于低幅区、负频以及超出奈奎斯特范围时，标记为 0，对应频率数组用 0 占位。
低幅阈值为各分量峰值包络乘以 `max(min_amplitude_ratio, 64 × ε)`。即使比例设为 0，
也会剔除数值上接近零的包络点及其相邻点。低幅相位应谨慎解释。
单独做 Hilbert 时这些数组是一维，HHT 时每行对应一个 IMF，残差不参与频谱计算。

每个有效样本把其瞬时包络加入相应的频率箱，频率箱中心由 `frequency_hz` 给出。
频率箱左闭右开，末箱包含奈奎斯特频率。边界附近的浮点舍入误差按精确边界处理。
`marginal_uv_s` 是各箱的包络和除以采样率，单位 µV·s。它反映该箱内的累计振幅，不能直接当作功率谱密度。

HHT 的 `spectrum_uv` 以频率为行、时间为列，最多 1024 列。每列按该时间段内的采样点数求均值，
无效点对振幅和贡献为零。`spectrum_time_s` 是该列首末采样时刻的中点，`spectrum_bin_seconds` 是实际列时长，
末列可短于其他列。各列乘以对应时长再求和，即可复算边际谱。
