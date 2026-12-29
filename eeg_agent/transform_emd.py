"""Empirical modes and Hilbert spectra for a uniformly sampled EEG segment in µV."""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.fft import set_workers
from scipy.signal import hilbert

from .transform_catalog import METHODS, options_for

_MODES = ("emd", "eemd", "ceemdan")
_MAX_TRIAL_SAMPLES = 262144
_MAX_TIME_COLUMNS = 1024
_ROUNDOFF = 64 * np.finfo(np.float64).eps


def _options(method, options):
    """Use the common catalog even for direct calls without the Pydantic wrapper."""
    if not isinstance(method, str) or method not in (*_MODES, "hht", "hilbert"):
        raise ValueError("未知分解方法")
    if not isinstance(options, dict):
        raise ValueError("选项必须是字典")  # noqa: TRY004 - consistent tool validation error
    fields = {field["name"]: field["type"] for field in METHODS[method]["fields"]}
    if options.keys() - fields.keys():
        raise ValueError(f"含不适用于 {method} 的选项")
    types = {"select": str, "int": (int, np.integer), "number": Real}
    for name, value in options.items():
        if isinstance(value, bool) or not isinstance(value, types[fields[name]]):
            raise ValueError(f"{name} 参数类型无效")  # noqa: TRY004 - consistent tool validation error
    active = options_for(method, options)
    cast = {"select": str, "int": int, "number": float}
    return {key: cast[fields[key]](value) for key, value in active.items()}


def _decompose(data, mode, opts):
    # Avoid turning a monotone trend into apparent modes just by adding noise.
    directions = np.sign(np.diff(data))
    turns = np.count_nonzero(np.diff(directions[directions != 0]))
    if turns < 3:
        raise ValueError("原始片段的极值点不足 3 个，请选择含振荡的更长片段")
    sigma = np.std(data)
    if sigma == 0:
        raise ValueError("输入方差低于可表示的数值范围，请核对电压单位和幅值")
    from PyEMD import CEEMDAN, EEMD, EMD

    limit = opts["max_imfs"]

    class BoundedEMD(EMD):
        def emd(self, S, T=None, max_imf=-1):
            # CEEMDAN also decomposes independent noise records using max_imf=-1.
            # It only uses their first "limit" rows, so stop there as well.
            return super().emd(S, T, max_imf=limit if max_imf < 0 else max_imf)

        def get_imfs_and_trend(self):
            # EEMD separates the trend on each trial. PyEMD normally reclassifies
            # the last IMF when the residue is nearly zero. For a single tone
            # that would discard its only oscillation. Keep trend-only trials empty.
            imfs, residue = self.get_imfs_and_residue()
            if len(imfs) <= 1:
                return imfs, residue
            return super().get_imfs_and_trend()

    # PyEMD tests n >= MAX_ITERATION before sifting, with n starting at one.
    engine = BoundedEMD(MAX_ITERATION=opts["max_siftings"] + 1)
    if mode == "emd":
        engine.emd(data, max_imf=limit)
        modes, residue = engine.get_imfs_and_residue()
    else:
        kwargs = {"ext_EMD": engine, "parallel": False, "trials": opts["trials"]}
        if mode == "eemd":
            # PyEMD's noise_width multiplies peak-to-peak amplitude, not sigma.
            width = opts["noise_ratio"] * sigma / np.ptp(data)
            ensemble = EEMD(**kwargs, separate_trends=True, noise_width=width)
        else:
            ensemble = CEEMDAN(**kwargs, epsilon=opts["noise_ratio"])
        ensemble.noise_seed(opts["seed"])
        rows = ensemble(data, max_imf=limit, progress=False)
        # CEEMDAN appends the final residue. EEMD appends the mean trend,
        # then has a separate finite-ensemble discrepancy against the input.
        modes, residue = rows[:-1], rows[-1]
        if mode == "eemd":
            residue = residue + ensemble.get_imfs_and_residue()[1]
    if len(modes) == 0:
        raise ValueError("当前片段没有可用的本征模态，请检查极值点与片段长度")
    return modes, residue


def _line(title, x, y, unit, x_unit="s"):
    return {"kind": "line", "title": title, "x": x, "x_unit": x_unit, "y": y, "unit": unit}


def _components(result, data, fs, mode):
    modes, residue = _decompose(data, mode, result["effective"])
    reconstruction = modes.sum(axis=0) + residue
    energies = np.r_[np.sum(modes**2, axis=1), np.sum(residue**2)] / fs
    labels = [f"模态 {i + 1}" for i in range(len(modes))]
    result["arrays"].update(
        imfs_uv=modes,
        residue_uv=residue,
        reconstruction_uv=reconstruction,
        component_index=np.arange(1, len(energies) + 1),
        component_energy_uv2_s=energies,
    )
    result["plots"].extend(
        [
            {
                "kind": "stack",
                "title": f"{mode.upper()} 本征模态",
                "x": "sample_time_s",
                "x_unit": "s",
                "y": "imfs_uv",
                "labels": labels,
                "unit": "µV",
            },
            _line("分解残差", "sample_time_s", "residue_uv", "µV"),
            {
                "kind": "bar",
                "title": "各模态和残差的能量",
                "x": "component_index",
                "x_unit": "",
                "y": "component_energy_uv2_s",
                "labels": [*labels, "残差"],
                "unit": "µV²·s",
            },
        ]
    )
    result["summary"].update(
        {
            "模态数": len(modes),
            "最大重建误差（µV）": float(np.max(np.abs(data - reconstruction))),
            "原信号能量（µV²·s）": float(np.sum(data**2) / fs),
            "残差能量（µV²·s）": float(energies[-1]),
        }
    )
    result["warnings"].extend(
        [
            "分解依赖片段边界，端点可能失真，模态间可能混叠。达到模态上限时，残差仍可含振荡。",
            "各分量能量按平方和除以采样率计算。模态不保证正交，分量能量相加可能不同于原信号能量。",
        ]
    )
    if mode == "eemd":
        result["warnings"].append("EEMD 残差合并平均趋势与有限次集合平均相对输入的差值。")
    return modes, labels


def _hilbert_modes(modes, fs, ratio):
    """Frequency uses a centered phase difference and requires three usable samples."""
    with set_workers(1):
        analytic = hilbert(modes, axis=-1)
    amplitude = np.abs(analytic)
    # Differentiate local phase increments before accumulating them for display.
    # For the exact Nyquist ambiguity, +π and −π give the same samples. Use +π.
    phase = np.angle(analytic)
    step = (np.diff(phase, axis=1) + np.pi) % (2 * np.pi) - np.pi
    step[np.abs(np.abs(step) - np.pi) <= 2 * np.pi * _ROUNDOFF] = np.pi
    phase[:, 1:] = phase[:, :1] + np.cumsum(step, axis=1)
    rate = np.zeros_like(phase)
    rate[:, 1:-1] = (step[:, 1:] + step[:, :-1]) / (2 * np.pi) * (fs / 2)
    # Round-off in FFT-derived phase must not turn DC into a negative
    # frequency or produce an apparently usable sample at zero amplitude.
    rate[np.abs(rate) <= _ROUNDOFF * fs] = 0.0
    rate[np.abs(rate - fs / 2) <= _ROUNDOFF * fs] = fs / 2
    floor = amplitude.max(axis=-1, keepdims=True) * max(ratio, _ROUNDOFF)
    strong = amplitude > floor
    valid = np.zeros_like(strong)
    valid[:, 1:-1] = strong[:, :-2] & strong[:, 1:-1] & strong[:, 2:]
    low = int(np.count_nonzero(~valid[:, 1:-1]))
    negative = int(np.count_nonzero(valid & (rate < 0)))
    valid &= (rate >= 0) & (rate <= fs / 2)
    return (
        {
            "quadrature_uv": analytic.imag,
            "instantaneous_amplitude_uv": amplitude,
            "instantaneous_phase_rad": phase,
            "instantaneous_frequency_hz": np.where(valid, rate, 0.0),
            "frequency_valid": valid.astype(np.uint8),
        },
        low,
        negative,
    )


def _spectrum(analytic, fs, bins, *, heatmap):
    """Amplitude per frequency bin. Integrating over time gives the marginal in µV s."""
    valid = analytic["frequency_valid"].astype(bool)
    freq = analytic["instantaneous_frequency_hz"][valid]
    amp = analytic["instantaneous_amplitude_uv"][valid]
    indices = freq * (2 * bins / fs)
    # An exact bin-edge tone can straddle adjacent bins due to phase round-off.
    nearest = np.rint(indices)
    tolerance = 16 * np.finfo(float).eps * valid.shape[1] * bins
    indices = np.where(np.abs(indices - nearest) <= tolerance, nearest, indices)
    rows = np.minimum(indices.astype(np.intp), bins - 1)
    output = {
        "frequency_hz": (np.arange(bins) + 0.5) * (fs / (2 * bins)),
        "marginal_uv_s": np.bincount(rows, weights=amp, minlength=bins) / fs,
    }
    if heatmap:
        n = valid.shape[1]
        step = (n + _MAX_TIME_COLUMNS - 1) // _MAX_TIME_COLUMNS
        starts = np.arange(0, n, step)
        widths = np.minimum(n - starts, step)
        cols = np.nonzero(valid)[1] // step
        summed = np.zeros((bins, len(starts)))
        np.add.at(summed, (rows, cols), amp)
        output.update(
            spectrum_uv=summed / widths,
            spectrum_bin_seconds=widths / fs,
            spectrum_time_s=(starts + (widths - 1) / 2) / fs,
        )
    return output


def _hilbert_result(result, modes, fs, labels):
    opts = result["effective"]
    heatmap = bool(labels)
    analytic, low, negative = _hilbert_modes(modes, fs, opts["min_amplitude_ratio"])
    arrays, plots = result["arrays"], result["plots"]
    arrays.update(_spectrum(analytic, fs, opts["frequency_bins"], heatmap=heatmap))
    if heatmap:
        arrays.update(analytic)
        plots.insert(
            0,
            {
                "kind": "heatmap",
                "title": "Hilbert 时间频率谱",
                "x": "spectrum_time_s",
                "x_unit": "s",
                "y": "frequency_hz",
                "y_unit": "Hz",
                "z": "spectrum_uv",
                "unit": "µV",
            },
        )
    else:
        arrays.update({name: values[0] for name, values in analytic.items()})
        plots.extend(
            [
                _line("Hilbert 正交分量", "sample_time_s", "quadrature_uv", "µV"),
                _line("展开相位", "sample_time_s", "instantaneous_phase_rad", "rad"),
            ]
        )
    amplitude = _line("瞬时包络", "sample_time_s", "instantaneous_amplitude_uv", "µV")
    frequency = _line("瞬时频率", "sample_time_s", "instantaneous_frequency_hz", "Hz")
    frequency["valid"] = "frequency_valid"
    if labels:
        for plot in (amplitude, frequency):
            plot.update(kind="stack", labels=labels)
    plots.extend(
        [
            amplitude,
            frequency,
            _line("Hilbert 边际谱", "frequency_hz", "marginal_uv_s", "µV·s", "Hz"),
        ]
    )
    result["summary"].update(
        {
            "有效瞬时频率占比（%）": float(100 * arrays["frequency_valid"].mean()),
            "低幅排除点数": low,
            "负频排除点数": negative,
        }
    )
    result["warnings"].extend(
        [
            "Hilbert 变换假设片段周期延拓，端点附近可能失真。单一窄带分量的瞬时频率更易解释。",
            "端点、低幅邻域、负频和超出奈奎斯特频率的点不计入谱。无效频率以 0 占位，见 frequency_valid。",
            "边际谱按时间积分有效瞬时包络，每个频率箱以 µV·s 计，不能直接与功率谱密度比较。",
        ]
    )
    if not arrays["frequency_valid"].any():
        result["warnings"].append("没有有效的瞬时频率，无法解释谱峰。")


def compute(method: str, x: np.ndarray, sfreq: float, options: dict) -> dict:
    """Compute display descriptors and full-resolution numeric arrays for one segment."""
    opts = _options(method, options)
    if isinstance(sfreq, bool) or not isinstance(sfreq, Real) or not 0 < sfreq <= 1e6:
        raise ValueError("sfreq 必须大于 0 且不超过 1 MHz")
    fs = float(sfreq)
    data = np.asarray(x)
    maximum = 65536 if method == "hilbert" else 16384
    if data.ndim != 1 or not 32 <= data.size <= maximum or data.dtype.kind not in "iuf":
        raise ValueError(f"需要 32..{maximum} 个单通道实数采样点")
    if data.size * opts.get("trials", 1) > _MAX_TRIAL_SAMPLES:
        raise ValueError(f"集合计算超出预算，采样点数与试验次数的乘积不得超过 {_MAX_TRIAL_SAMPLES}")
    data = np.asarray(data, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("信号包含非有限样本")
    result = {"arrays": {}, "plots": [], "summary": {}, "warnings": [], "effective": opts}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result["arrays"]["sample_time_s"] = np.arange(data.size) / fs
            if method == "hilbert":
                modes, labels = data[None], []
            else:
                modes, labels = _components(result, data, fs, opts.get("decomposition", method))
            if method in ("hilbert", "hht"):
                _hilbert_result(result, modes, fs, labels)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("计算超出数值范围，请检查采样率与输入幅值") from exc
    if not all(np.isfinite(a).all() for a in result["arrays"].values()):
        raise ValueError("出现非有限结果，请检查采样率与输入幅值")
    return result
