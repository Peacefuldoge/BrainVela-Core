"""One catalog of method-specific parameters for Agent validation and the Web form."""

from __future__ import annotations

from copy import deepcopy


def _param(name, label, default, hint, *, low=None, high=None, choices=None):
    field = {
        "name": name,
        "label": label,
        "default": default,
        "hint": hint,
        "type": "select" if choices else ("int" if type(default) is int else "number"),
    }
    if choices:
        field["choices"] = choices
    else:
        field.update(min=low, max=high)
    return field


def _method(method, title, group, description, *fields):
    return {
        "method": method,
        "title": title,
        "group": group,
        "description": description,
        "fields": list(fields),
    }


def _window(name):
    return _param(
        "window_type",
        "窗函数",
        name,
        "矩形窗保留原始幅度，平滑窗可减轻频谱泄漏。",
        choices=["boxcar", "hann", "hamming"],
    )


_NFFT = _param(
    "n_fft", "FFT 点数", 0, "0 跟随分析窗的点数。增大仅补零，不提高真实分辨率。", low=0, high=131072
)
_FMAX = _param(
    "fmax_hz",
    "最高频率 (Hz)",
    0.0,
    "0 自动选择，默认最高 45 Hz。受采样率限制。",
    low=0,
    high=500000,
)
_GRID = [
    _param(
        "fmin_hz", "最低频率 (Hz)", 2.0, "低频需要更长的信号，请留意边缘效应。", low=0.1, high=10000
    ),
    _FMAX,
    _param("n_freqs", "频率点数", 48, "最低和最高频率之间等距取样。", low=4, high=128),
]
_DISCRETE = [
    _param(
        "wavelet",
        "小波基",
        "db4",
        "基函数的滤波器长度会限制可用层数。",
        choices=["haar", "db2", "db4", "sym4", "coif1"],
    ),
    _param("level", "分解层数", 0, "0 自动选择，最多自动分解 4 层。", low=0, high=8),
    _param(
        "mode",
        "边界延拓",
        "periodization",
        "周期延拓或对称延拓，片段边缘可能产生伪影。",
        choices=["periodization", "symmetric"],
    ),
]
_SIFT = [
    _param("max_imfs", "最多 IMF 数", 5, "实际分量数取决于局部极值，余项单独保留。", low=1, high=8),
    _param("max_siftings", "筛分次数上限", 50, "每个分量的迭代上限。", low=5, high=200),
]
_NOISE = [
    _param(
        "trials",
        "集合次数",
        8,
        "次数越多耗时越长，次数与采样点数的乘积不能超过 262144。",
        low=2,
        high=64,
    ),
    _param(
        "noise_ratio",
        "噪声系数",
        0.05,
        "大于 0。EEMD 相对信号标准差，CEEMDAN 为自适应噪声系数。",
        low=0,
        high=1,
    ),
    _param("seed", "随机种子", 42, "固定种子便于重复运行。", low=0, high=2147483647),
]
_HILBERT = [
    _param(
        "min_amplitude_ratio",
        "低幅剔除比例",
        0.001,
        "相对于各分量峰值。低幅点的瞬时频率不可靠。",
        low=0,
        high=0.5,
    ),
    _param("frequency_bins", "频率分箱", 64, "从 0 到奈奎斯特频率等宽分箱。", low=8, high=256),
]
_METHODS = [
    _method(
        "fft",
        "快速傅里叶变换",
        "傅里叶",
        "查看单边幅度、相位和逆变换重构。",
        _window("boxcar"),
        _NFFT,
    ),
    _method(
        "stft",
        "短时傅里叶变换",
        "傅里叶",
        "用滑动窗观察频谱随时间的变化。",
        _param(
            "window_seconds",
            "窗长 (s)",
            0.5,
            "较长的窗改善频率分辨率，降低时间分辨率。",
            low=0.01,
            high=30,
        ),
        _param(
            "overlap", "重叠比例", 0.75, "相邻分析窗的重叠比例，0.75 表示 75%。", low=0, high=0.95
        ),
        _window("hann"),
        _NFFT,
        _FMAX,
    ),
    _method(
        "cwt",
        "连续小波变换",
        "小波",
        "按频率匹配连续小波尺度，检查局部振荡。",
        _param(
            "wavelet",
            "复 Morlet 小波",
            "cmor1.5-1.0",
            "调整带宽参数，中心频率固定为 1。",
            choices=["cmor1.0-1.0", "cmor1.5-1.0", "cmor2.0-1.0"],
        ),
        *_GRID,
    ),
    _method(
        "morlet",
        "Morlet 小波时频",
        "小波",
        "指定振荡周期数，观察不同频率下的局部能量。",
        _param(
            "cycles", "周期数", 6.0, "更多周期有利于分辨相近频率，时间定位变粗。", low=2, high=20
        ),
        *_GRID,
    ),
    _method("dwt", "离散小波变换", "小波", "分离近似和细节分量，检查各层重构。", *_DISCRETE),
    _method(
        "wpd",
        "小波包分解",
        "小波",
        "比较末层节点能量并重构选定节点。",
        *_DISCRETE,
        _param(
            "node_index",
            "节点序号",
            -1,
            "−1 自动选择能量最大节点。按频率从低到高，从 0 编号。",
            low=-1,
            high=255,
        ),
    ),
    _method("emd", "经验模态分解", "模态", "自适应提取本征模态函数和余项。", *_SIFT),
    _method(
        "eemd", "集合经验模态分解", "模态", "对加噪后的分解结果进行集合平均。", *_SIFT, *_NOISE
    ),
    _method(
        "ceemdan",
        "自适应噪声完全集合分解",
        "模态",
        "逐阶加入自适应噪声并提取模态。",
        *_SIFT,
        *_NOISE,
    ),
    _method(
        "hilbert",
        "希尔伯特变换",
        "希尔伯特",
        "观察解析信号的包络、相位和瞬时频率，适合窄带信号。",
        *_HILBERT,
    ),
    _method(
        "hht",
        "希尔伯特–黄变换",
        "希尔伯特",
        "对每个 IMF 进行希尔伯特变换，汇总时频分布和边际谱。",
        _param(
            "decomposition",
            "分解方法",
            "emd",
            "集合方法耗时较长。",
            choices=["emd", "eemd", "ceemdan"],
        ),
        *_SIFT,
        *[{**f, "when": {"decomposition": ["eemd", "ceemdan"]}} for f in _NOISE],
        *_HILBERT,
    ),
]
METHODS = {entry["method"]: entry for entry in _METHODS}
_COUNT_FIELDS = {
    "window_seconds": _param(
        "window_samples", "窗长 (采样点)", 128, "以采样点为单位。", low=8, high=65536
    ),
    "fmin_hz": _param(
        "fmin_cps", "最低归一化频率", 0.01, "每个采样点的周期数。", low=0.001, high=0.5
    ),
    "fmax_hz": _param(
        "fmax_cps",
        "最高归一化频率",
        0.0,
        "0 自动选择。最高 0.5 周期/点，小波须低于 0.5。",
        low=0,
        high=0.5,
    ),
}
SAMPLE_KEYS = {field["name"]: name for name, field in _COUNT_FIELDS.items()}
_COUNT_METHODS = [
    dict(entry, fields=[_COUNT_FIELDS.get(field["name"], field) for field in entry["fields"]])
    for entry in _METHODS
]
_COUNT_INDEX = {entry["method"]: entry for entry in _COUNT_METHODS}
OPTION_NAMES = {field["name"] for entry in _METHODS for field in entry["fields"]} | set(SAMPLE_KEYS)


def transform_catalog(*, sample_domain=False):
    return deepcopy(_COUNT_METHODS if sample_domain else _METHODS)


def options_for(method, values, *, sample_domain=False):
    """Resolve method defaults, rejecting stale controls from a different method."""
    active = {}
    spec = (_COUNT_INDEX if sample_domain else METHODS)[method]
    for field in spec["fields"]:
        name = field["name"]
        if any(active[k] not in allowed for k, allowed in field.get("when", {}).items()):
            continue
        value = values.get(name)
        if value is None:
            value = field["default"]
        if field["type"] == "select":
            valid = value in field["choices"]
        else:
            valid = field["min"] <= value <= field["max"]
        if not valid or (name == "noise_ratio" and value <= 0):
            raise ValueError(f"{method} 的 {name} 参数超出可用范围")
        active[name] = value
    for key in OPTION_NAMES.difference(active):
        if values.get(key) is not None:
            raise ValueError(f"{method} 在当前配置下不支持参数 {key}")
    return active
