"""One-channel Fourier and wavelet transforms with explicit physical units."""

from __future__ import annotations

from math import ceil, log2
from numbers import Integral, Real

import numpy as np
from scipy import fft, signal

from .features import DEFAULT_BANDS

_MAX_CELLS = 2**21
_MAX_KERNEL = 2**18
_MAX_KERNEL_SUM = 2**23
_WINDOWS = ("boxcar", "hann", "hamming")
_CONTINUOUS = ("cmor1.0-1.0", "cmor1.5-1.0", "cmor2.0-1.0")
_DISCRETE = ("haar", "db2", "db4", "sym4", "coif1")
_KEYS = {
    "fft": {"window_type", "n_fft"},
    "stft": {"window_type", "n_fft", "window_seconds", "overlap", "fmax_hz"},
    "cwt": {"fmin_hz", "fmax_hz", "n_freqs", "wavelet"},
    "morlet": {"fmin_hz", "fmax_hz", "n_freqs", "cycles"},
    "dwt": {"wavelet", "level", "mode"},
    "wpd": {"wavelet", "level", "mode", "node_index"},
}


def _number(name, value, low, high, *, integer=False):
    kind = Integral if integer else Real
    if not isinstance(value, kind) or isinstance(value, bool) or not low <= value <= high:
        suffix = "整数" if integer else "数值"
        raise ValueError(f"{name} 需要 {low} 到 {high} 之间的{suffix}")
    return int(value) if integer else float(value)


def _choice(name, value, choices):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} 支持 {', '.join(choices)}")
    return value


def _line(title, x, x_unit, y, unit, **extra):
    return dict(kind="line", title=title, x=x, x_unit=x_unit, y=y, unit=unit, **extra)


def _heatmap(title, x, z, unit):
    return {
        "kind": "heatmap",
        "title": title,
        "x": x,
        "x_unit": "s",
        "y": "freq_hz",
        "y_unit": "Hz",
        "z": z,
        "unit": unit,
    }


def _bars(title, y, unit, labels):
    return {
        "kind": "bar",
        "title": title,
        "x": "band_center_hz",
        "x_unit": "Hz",
        "y": y,
        "unit": unit,
        "labels": labels,
    }


def _result(arrays, plots, summary, warnings, effective):
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("变换结果出现非有限数值，请核对输入振幅、单位和分析参数")
    return {
        "arrays": arrays,
        "plots": plots,
        "summary": summary,
        "warnings": warnings,
        "effective": effective,
    }


def _check_grid(rows, columns):
    if rows * columns > _MAX_CELLS:
        raise ValueError(
            f"完整时频矩阵超过 {_MAX_CELLS:,} 个单元的上限，请缩短片段、减少频点或降低重叠率"
        )


def _complex_fields(coeff):
    # A relative floor prevents numerical roundoff from looking like a phase.
    amplitude = np.abs(coeff)
    threshold = amplitude.max() * (64 * np.finfo(float).eps)
    return {
        "coefficient_real_uv": coeff.real,
        "coefficient_imag_uv": coeff.imag,
        "phase_rad": np.angle(coeff),
        "phase_valid": (amplitude > threshold).astype(np.uint8),
    }


def _fourier_settings(opts, length, sf, default):
    window = _choice("window_type", opts.get("window_type", default), _WINDOWS)
    nfft = _number("n_fft", opts.get("n_fft", 0), 0, 131072, integer=True) or length
    if nfft < length:
        raise ValueError(f"n_fft 应为 0 或至少 {length}，不能截短当前分析窗")
    taper = signal.get_window(window, length, fftbins=True)
    settings = {
        "window_type": window,
        "window_samples": length,
        "n_fft": nfft,
        "bin_width_hz": sf / nfft,
        "coherent_gain": float(taper.mean()),
        "enbw_hz": float(sf * np.dot(taper, taper) / taper.sum() ** 2),
    }
    return taper, settings


def _spectrum(coeff, taper, nfft, sf):
    # Double paired frequencies only. DC and an even transform's Nyquist
    # coefficient each represent a single real bin.
    weight = np.full(len(coeff), 2.0)
    weight[0] = 1
    if nfft % 2 == 0 and len(weight) == nfft // 2 + 1:
        weight[-1] = 1
    if coeff.ndim == 2:
        weight = weight[:, None]
    magnitude = np.abs(coeff)
    return {
        **_complex_fields(coeff),
        "amplitude_uv": magnitude * weight / taper.sum(),
        "psd_uv2_hz": (magnitude**2 * weight) / (sf * np.dot(taper, taper)),
    }


def _fft_bands(arrays, sf, warnings):
    labels, centers, powers = [], [], []
    freqs = arrays["freq_hz"]
    for name, (lo, hi) in DEFAULT_BANDS.items():
        if hi > sf / 2:
            continue
        # Each DFT bin belongs to one band only. Include the final 45 Hz bin.
        mask = (freqs >= lo) & ((freqs < hi) if hi < 45 else (freqs <= hi))
        if mask.any():
            labels.append(f"{name} · {lo:g}–{hi:g} Hz")
            centers.append((lo + hi) / 2)
            powers.append(arrays["power_uv2"][mask].sum())
    if len(labels) < len(DEFAULT_BANDS):
        warnings.append("已省略超出奈奎斯特频率或没有频点的 EEG 频带。")
    if labels:
        arrays["band_center_hz"] = np.asarray(centers)
        arrays["band_power_uv2"] = np.asarray(powers)
    return labels


def _fft(x, sf, opts, sample_domain):
    taper, effective = _fourier_settings(opts, len(x), sf, "boxcar")
    nfft = effective["n_fft"]
    target = x * taper
    coeff = fft.rfft(target, n=nfft)
    reconstructed = fft.irfft(coeff, n=nfft)[: len(x)]
    # Multiply before dividing so an exact band edge (e.g. bin 39 at
    # 91 Hz over 273 samples) stays on the correct side of a half-open band.
    freq = np.arange(len(coeff)) * sf / nfft
    arrays = _spectrum(coeff, taper, nfft, sf)
    arrays.update(
        freq_hz=freq,
        power_uv2=arrays["psd_uv2_hz"] * (sf / nfft),
        sample_time_s=np.arange(len(x)) / sf,
        window_values=taper,
        reconstructed_uv=reconstructed,
    )
    # Parseval for the windowed samples, before window-power correction.
    energy_factor = np.dot(taper, taper) / sf
    arrays["energy_uv2_s"] = arrays["power_uv2"] * energy_factor
    warnings = []
    tapered = effective["window_type"] != "boxcar"
    effective["reconstruction_target"] = "windowed" if tapered else "input"
    if tapered:
        warnings.append("振幅按窗函数相干增益校正。逆变换恢复加窗后的信号，窗边缘衰减仍保留。")
    if nfft > len(x):
        warnings.append("补零只加密频率网格，实际频率分辨能力仍受片段时长与窗函数限制。")
    labels = [] if sample_domain else _fft_bands(arrays, sf, warnings)
    plots = [
        _line("单边振幅谱", "freq_hz", "Hz", "amplitude_uv", "µV"),
        _line("傅里叶相位", "freq_hz", "Hz", "phase_rad", "rad", valid="phase_valid"),
        _line("单边功率谱密度", "freq_hz", "Hz", "psd_uv2_hz", "µV²/Hz"),
    ]
    if labels:
        arrays["band_energy_uv2_s"] = arrays["band_power_uv2"] * energy_factor
        plots.append(_bars("频带功率", "band_power_uv2", "µV²", labels))
    plots.append(
        _line(
            "加窗信号重构" if tapered else "信号重构",
            "sample_time_s",
            "s",
            "reconstructed_uv",
            "µV",
        )
    )
    peak = int(np.argmax(arrays["amplitude_uv"]))
    summary = {
        "峰值频率 (Hz)": float(freq[peak]) if arrays["amplitude_uv"][peak] else "无",
        "单边峰值振幅 (µV)": float(arrays["amplitude_uv"][peak]),
        "频点间距 (Hz)": sf / nfft,
        "总功率 (µV²)": float(arrays["power_uv2"].sum()),
        "重构最大误差 (µV)": float(np.max(np.abs(reconstructed - target))),
    }
    return _result(arrays, plots, summary, warnings, effective)


def _stft(x, sf, opts, sample_domain):
    if sample_domain:
        seconds = _number("window_seconds", opts.get("window_seconds", 128), 8, 65536)
        if not seconds.is_integer():
            raise ValueError("按采样点分析时窗长必须是整数点")
    else:
        seconds = _number("window_seconds", opts.get("window_seconds", 0.5), 0.01, 30)
    overlap = _number("overlap", opts.get("overlap", 0.75), 0, 0.95)
    fmax = _number("fmax_hz", opts.get("fmax_hz", 0), 0, sf / 2)
    requested = round(seconds * sf)
    length = min(len(x), max(8, requested))
    warnings = []
    if length != requested:
        warnings.append(f"所选时长已调整为 {length} 个采样点，分析窗须容纳至少 8 点且不超过片段。")
    taper, effective = _fourier_settings(opts, length, sf, "hann")
    nfft = effective["n_fft"]
    hop = max(1, length - round(length * overlap))
    frames = 1 + (len(x) - length) // hop
    _check_grid(nfft // 2 + 1, frames)
    if not fmax:
        fmax = max(min(45.0, sf / 2), sf / nfft)
    if fmax < sf / nfft:
        raise ValueError("fmax_hz 小于首个非零频点，请增大分析窗、n_fft 或频率上限")
    _, times, spectra = signal.stft(
        x,
        fs=sf,
        window=taper,
        nperseg=length,
        noverlap=length - hop,
        nfft=nfft,
        detrend=False,
        return_onesided=True,
        boundary=None,
        padded=False,
        scaling="spectrum",
    )
    # Undo SciPy's coherent-gain normalization to retain the actual window DFT.
    freq = np.arange(len(spectra)) * sf / nfft
    rows = int(np.searchsorted(freq, fmax, side="right"))
    coeff = spectra[:rows] * taper.sum()
    arrays = _spectrum(coeff, taper, nfft, sf)
    arrays.update(
        freq_hz=freq[:rows], frame_time_s=times, frame_start_s=np.arange(frames) * hop / sf
    )
    unused = (len(x) - length) % hop
    effective.update(
        window_seconds=length / sf,
        overlap=1 - hop / length,
        hop_samples=hop,
        unused_samples=unused,
        frame_count=frames,
        fmax_hz=fmax,
    )
    if unused:
        warnings.append(f"只计算完整分析窗，末尾 {unused} 个采样点未纳入。")
    if nfft > length:
        warnings.append("分析窗补零只加密频点，不增加原片段的独立信息。")
    if frames == 1:
        warnings.append("当前片段仅够一个分析窗，显示该窗频谱。")
        arrays["frame_psd_uv2_hz"] = arrays["psd_uv2_hz"][:, 0]
        arrays["frame_amplitude_uv"] = arrays["amplitude_uv"][:, 0]
        plots = [
            _line("单窗功率谱密度", "freq_hz", "Hz", "frame_psd_uv2_hz", "µV²/Hz"),
            _line("单窗振幅谱", "freq_hz", "Hz", "frame_amplitude_uv", "µV"),
        ]
    else:
        plots = [
            _heatmap("短时傅里叶功率谱密度", "frame_time_s", "psd_uv2_hz", "µV²/Hz"),
            _heatmap("短时傅里叶振幅", "frame_time_s", "amplitude_uv", "µV"),
        ]
    average = arrays["psd_uv2_hz"].mean(axis=1)
    peak = int(np.argmax(average))
    summary = {
        "分析窗数量": frames,
        "窗长 (s)": length / sf,
        "步长 (s)": hop / sf,
        "频点间距 (Hz)": sf / nfft,
        "平均谱峰值频率 (Hz)": float(freq[peak]) if average[peak] else "无",
    }
    return _result(arrays, plots, summary, warnings, effective)


def _pywt():
    try:
        import pywt
    except ImportError as exc:
        raise ValueError("此变换需要 PyWavelets，请安装 Core 的小波分析依赖") from exc
    return pywt


def _kernel_budget(widths):
    if np.max(widths) > _MAX_KERNEL or np.sum(widths) > _MAX_KERNEL_SUM:
        raise ValueError("小波核超过计算上限，请提高最低频率、减少周期数或先降采样")


def _cwt(x, sf, freq, opts):
    pywt = _pywt()
    name = _choice("wavelet", opts.get("wavelet", "cmor1.5-1.0"), _CONTINUOUS)
    wave = pywt.ContinuousWavelet(name)
    scales = pywt.frequency2scale(wave, freq / sf, precision=12)
    # The sampled wavelet spans the library's nominal support (normally ±8 scales).
    widths = np.ceil(scales * (wave.upper_bound - wave.lower_bound)) + 1
    _kernel_budget(widths)
    # Increase integration precision at large scales to avoid a staircase kernel.
    precision = max(12, ceil(log2(float(widths.max()))))
    coeff, actual = pywt.cwt(
        x,
        scales,
        wave,
        sampling_period=1 / sf,
        method="fft",
        precision=precision,
    )
    margin = np.sqrt(wave.bandwidth_frequency) * scales / sf
    return (
        coeff,
        actual,
        {"scales": scales, "edge_margin_s": margin},
        {
            "wavelet": name,
            "precision": precision,
            "normalization": "pywt_cwt",
        },
    )


def _morlet(x, sf, freq, opts):
    cycles = _number("cycles", opts.get("cycles", 6), 2, 20)
    sigma = cycles / (2 * np.pi * freq)
    radius = np.ceil(5 * sigma * sf).astype(np.int64)
    _kernel_budget(2 * radius + 1)
    coeff = np.empty((len(freq), len(x)), dtype=np.complex128)
    for i, (f, width, half) in enumerate(zip(freq, sigma, radius, strict=True)):
        time = np.arange(-half, half + 1) / sf
        envelope = np.exp(-0.5 * (time / width) ** 2)
        carrier = np.exp(2j * np.pi * f * time)
        # Discrete zero mean and unit L2 norm, including finite truncation.
        wave = envelope * (carrier - np.dot(envelope, carrier) / envelope.sum())
        wave /= np.linalg.norm(wave)
        coeff[i] = signal.fftconvolve(x, wave[::-1].conj(), mode="same")
    return (
        coeff,
        freq,
        {"sigma_s": sigma, "edge_margin_s": np.sqrt(2.0) * sigma},
        {
            "cycles": cycles,
            "support_sigma": 5,
            "normalization": "zero_mean_unit_l2",
        },
    )


def _time_frequency(method, x, sf, opts, sample_domain):
    low = _number(
        "fmin_hz",
        opts.get("fmin_hz", 0.01 if sample_domain else 2),
        0.001 if sample_domain else 0.1,
        0.5 if sample_domain else 10000,
    )
    high = _number("fmax_hz", opts.get("fmax_hz", 0), 0, sf / 2) or min(45.0, 0.4 * sf)
    if not low < high < sf / 2:
        raise ValueError("小波频率须满足 fmin_hz < fmax_hz < 采样率的一半")
    count = _number("n_freqs", opts.get("n_freqs", 48), 4, 128, integer=True)
    _check_grid(count, len(x))
    freq = np.linspace(low, high, count)
    if not np.all(np.diff(freq) > 0):
        raise ValueError("所选频率范围过窄，无法区分相邻频点")
    analyze = _cwt if method == "cwt" else _morlet
    coeff, freq, extra, effective = analyze(x, sf, freq, opts)
    effective.update(fmin_hz=low, fmax_hz=high, n_freqs=count, frequency_spacing="linear")
    power = np.abs(coeff) ** 2
    mean = np.mean(power, axis=1)
    arrays = {
        **_complex_fields(coeff),
        **extra,
        "freq_hz": freq,
        "sample_time_s": np.arange(len(x)) / sf,
        "power_uv2": power,
        "mean_power_uv2": mean,
    }
    # 1/e amplitude radius of the mother wavelet envelope on each side.
    margin = extra["edge_margin_s"]
    affected = int(np.count_nonzero(2 * margin >= (len(x) - 1) / sf))
    warnings = [
        "片段外按零延拓。两端受小波边界效应影响，edge_margin_s 为各频率的单侧 1/e 振幅半径。",
        "图中为复系数模平方，受小波归一化与尺度影响，不能直接积分为傅里叶频带功率。",
    ]
    if affected:
        warnings.append(f"{affected} 个低频行的两侧边界范围重叠，请延长片段或提高最低频率。")
    if high >= 0.4 * sf:
        warnings.append("最高分析频率接近奈奎斯特频率，短尺度结果可能受到混叠影响。")
    label = "连续小波" if method == "cwt" else "Morlet 小波"
    plots = [
        _heatmap(f"{label}系数模平方", "sample_time_s", "power_uv2", "µV²"),
        _line("时间平均系数模平方", "freq_hz", "Hz", "mean_power_uv2", "µV²"),
    ]
    summary = {
        "分析频率数": count,
        "平均响应峰值频率 (Hz)": float(freq[np.argmax(mean)]) if mean.any() else "无",
        "最大单侧边界半径 (s)": float(margin.max()),
        "两端影响重叠的频率数": affected,
    }
    return _result(arrays, plots, summary, warnings, effective)


def _dwt(pywt, x, wave, mode, level, sf):
    coeff = pywt.wavedec(x, wave, mode=mode, level=level)
    reconstructed = pywt.waverec(coeff, wave, mode=mode)[: len(x)]
    parts = []
    for index in range(level + 1):
        selected = [c if j == index else np.zeros_like(c) for j, c in enumerate(coeff)]
        parts.append(pywt.waverec(selected, wave, mode=mode)[: len(x)])
    labels = [f"近似 A{level}", *[f"细节 D{i}" for i in range(level, 0, -1)]]
    edges = np.r_[0.0, sf / 2.0 ** np.arange(level + 1, 0, -1)]
    arrays = {
        "coefficients_uv": np.concatenate(coeff),
        "coefficient_offsets": np.cumsum([0, *map(len, coeff)]),
        "components_uv": np.stack(parts),
        "reconstructed_uv": reconstructed,
    }
    energy = np.asarray([np.dot(c, c) for c in coeff]) / sf
    return arrays, labels, edges, energy, {}


def _wpd(pywt, x, wave, mode, level, sf, opts):
    size = 2**level
    choice = _number("node_index", opts.get("node_index", -1), -1, size - 1, integer=True)
    packet = pywt.WaveletPacket(data=x, wavelet=wave, mode=mode, maxlevel=level)
    nodes = packet.get_level(level, order="freq")
    paths = [node.path for node in nodes]
    # Copy the entire final level before isolating one node for synthesis.
    coeff = np.stack([node.data for node in nodes])
    energy = np.sum(coeff**2, axis=1) / sf
    if choice == -1:
        choice = int(np.argmax(energy))
    reconstructed = packet.reconstruct(update=False)[: len(x)]
    for i, node in enumerate(nodes):
        if i != choice:
            node.data = np.zeros_like(node.data)
    component = packet.reconstruct(update=False)[: len(x)]
    arrays = {
        "coefficients_uv": coeff,
        "reconstructed_uv": reconstructed,
        "selected_component_uv": component,
    }
    edges = np.linspace(0, sf / 2, size + 1)
    labels = [f"节点 {i} ({path})" for i, path in enumerate(paths)]
    return arrays, labels, edges, energy, {"node_index": choice, "node_paths": paths}


def _discrete(method, x, sf, opts):
    pywt = _pywt()
    wave = _choice("wavelet", opts.get("wavelet", "db4"), _DISCRETE)
    mode = _choice("mode", opts.get("mode", "periodization"), ("periodization", "symmetric"))
    maximum = min(8, pywt.dwt_max_level(len(x), wave))
    level = _number("level", opts.get("level", 0), 0, maximum, integer=True) or min(4, maximum)
    if level < 1:
        raise ValueError("片段对于所选小波过短，请延长片段或选择更短的小波滤波器")
    if method == "dwt":
        result = _dwt(pywt, x, wave, mode, level, sf)
    else:
        result = _wpd(pywt, x, wave, mode, level, sf, opts)
    arrays, labels, edges, energy, effective = result
    effective.update(wavelet=wave, mode=mode, level=level, max_level=maximum)
    total = float(energy.sum())
    arrays.update(
        sample_time_s=np.arange(len(x)) / sf,
        band_low_hz=edges[:-1],
        band_high_hz=edges[1:],
        band_center_hz=(edges[:-1] + edges[1:]) / 2,
        energy_uv2_s=energy,
        energy_share_pct=(energy / total * 100 if total > 0 else np.zeros_like(energy)),
    )
    names = [
        f"{name} · {lo:.12g}–{hi:.12g} Hz"
        for name, lo, hi in zip(labels, edges[:-1], edges[1:], strict=True)
    ]
    warnings = ["频带边界是二分滤波器组的标称范围，实际滤波器存在过渡带和边界效应。"]
    if mode != "periodization" or len(x) % (2**level):
        warnings.append("边界延拓会引入额外系数，系数能量之和可能与原信号能量不同。")
    if not total:
        warnings.append("所有系数能量为零，能量占比以零表示。")
    summary = {
        "分解层数": level,
        "能量最高的分量": names[int(energy.argmax())] if total else "无",
        "系数总能量 (µV²·s)": total,
        "重构最大误差 (µV)": float(np.max(np.abs(arrays["reconstructed_uv"] - x))),
    }
    plots = [_bars("小波系数能量", "energy_uv2_s", "µV²·s", names)]
    if method == "dwt":
        plots.append(
            {
                "kind": "stack",
                "title": "各尺度分量重构",
                "x": "sample_time_s",
                "x_unit": "s",
                "y": "components_uv",
                "unit": "µV",
                "labels": names,
            }
        )
    else:
        label = names[effective["node_index"]]
        summary["重构节点"] = label
        plots.append(_line(f"{label} 重构", "sample_time_s", "s", "selected_component_uv", "µV"))
    plots.append(_line("全部分量重构", "sample_time_s", "s", "reconstructed_uv", "µV"))
    return _result(arrays, plots, summary, warnings, effective)


def compute(
    method: str, x: np.ndarray, sfreq: float, options: dict, *, sample_domain: bool = False
) -> dict:
    """Analyze one channel. The caller selects and optionally detrends the segment.

    With sample_domain=True, use unit sample spacing. The workbench replaces
    the internal physical field labels with sample/count labels before export.
    """
    if not isinstance(method, str) or method not in _KEYS:
        raise ValueError("不支持的频域或小波变换方法")
    if not isinstance(options, dict) or options.keys() - _KEYS[method]:
        raise ValueError(f"{method} 参数包含未知字段")
    sf = _number("sfreq", sfreq, 1e-6, 1e6)
    if type(sample_domain) is not bool or (sample_domain and sf != 1.0):
        raise ValueError("sample_domain 必须为布尔值，按采样点分析时 sfreq 固定为 1")
    x = np.asarray(x)
    if x.ndim != 1 or not 32 <= x.size <= 65536 or x.dtype.kind not in "fiu":
        raise ValueError("请输入 32 到 65536 个采样点的单通道实数信号")
    # PyWavelets' discrete kernels require a writable, contiguous buffer.
    x = np.require(x, dtype=np.float64, requirements=["C", "W"])
    if not np.isfinite(x).all():
        raise ValueError("输入振幅必须为有限值")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if method == "fft":
                return _fft(x, sf, options, sample_domain)
            if method == "stft":
                return _stft(x, sf, options, sample_domain)
            if method in ("cwt", "morlet"):
                return _time_frequency(method, x, sf, options, sample_domain)
            return _discrete(method, x, sf, options)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("变换超出数值范围，请核对输入振幅、单位和分析参数") from exc
