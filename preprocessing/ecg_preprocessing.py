from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from .signal_utils import bandpass


def analyze_ecg(signal, sampling_rate: float) -> tuple[np.ndarray, dict, np.ndarray]:
    raw = np.asarray(signal, dtype=float)
    filtered = bandpass(raw, sampling_rate, 0.5, 40.0)
    scale = np.std(filtered)
    distance = max(1, int(sampling_rate * 0.28))
    peaks, _ = find_peaks(filtered, distance=distance, prominence=max(scale * 0.35, 1e-9))
    rr = np.diff(peaks) / sampling_rate
    heart_rate = 60 / np.median(rr) if len(rr) else np.nan
    quality = max(0.0, min(100.0, 100 - (np.std(raw - filtered) / (np.std(raw) + 1e-9)) * 100))
    features = {
        "Estimated heart rate (bpm)": round(float(heart_rate), 1) if np.isfinite(heart_rate) else None,
        "Detected R peaks": int(len(peaks)),
        "Mean RR interval (s)": round(float(np.mean(rr)), 3) if len(rr) else None,
        "SDNN / RR variability (ms)": round(float(np.std(rr) * 1000), 1) if len(rr) else None,
        "Signal quality estimate (%)": round(float(quality), 1),
        "Research interpretation": "Basic peak-based screening only; no rhythm diagnosis is made.",
    }
    return filtered, features, peaks
