from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from .signal_utils import bandpass


def analyze_ppg(signal, sampling_rate: float) -> tuple[np.ndarray, dict, np.ndarray]:
    raw = np.asarray(signal, dtype=float)
    filtered = bandpass(raw, sampling_rate, 0.5, 8.0)
    scale = np.std(filtered)
    peaks, _ = find_peaks(filtered, distance=max(1, int(sampling_rate * 0.33)), prominence=max(scale * 0.25, 1e-9))
    intervals = np.diff(peaks) / sampling_rate
    rate = 60 / np.median(intervals) if len(intervals) else np.nan
    amplitude = np.median(filtered[peaks]) - np.median(filtered) if len(peaks) else np.nan
    noise_ratio = np.std(raw - filtered) / (np.std(raw) + 1e-9)
    features = {
        "Estimated pulse rate (bpm)": round(float(rate), 1) if np.isfinite(rate) else None,
        "Detected pulses": int(len(peaks)),
        "Mean pulse interval (s)": round(float(np.mean(intervals)), 3) if len(intervals) else None,
        "Pulse interval variability (ms)": round(float(np.std(intervals) * 1000), 1) if len(intervals) else None,
        "Relative pulse amplitude": round(float(amplitude), 3) if np.isfinite(amplitude) else None,
        "Signal quality estimate (%)": round(float(max(0, min(100, 100 - noise_ratio * 100))), 1),
        "Research interpretation": "Basic pulse analysis only; not a cardiovascular diagnosis.",
    }
    return filtered, features, peaks
