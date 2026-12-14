from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


def read_signal_csv(uploaded_file, preferred_column: str) -> tuple[pd.DataFrame, str]:
    """Read a CSV and return a numeric signal column with friendly errors."""
    frame = pd.read_csv(uploaded_file)
    if frame.empty:
        raise ValueError("The CSV file has no rows.")
    column = preferred_column if preferred_column in frame.columns else "value"
    if column not in frame.columns:
        raise ValueError(f"Expected a '{preferred_column}' or 'value' column. Found: {', '.join(frame.columns)}")
    frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=[column]).copy()
    if len(frame) < 20:
        raise ValueError("At least 20 valid signal samples are required.")
    return frame, column


def estimate_sampling_rate(frame: pd.DataFrame, default: float) -> float:
    if "timestamp" not in frame.columns or len(frame) < 3:
        return default
    values = pd.to_numeric(frame["timestamp"], errors="coerce").dropna().to_numpy()
    if len(values) < 3:
        return default
    intervals = np.diff(values)
    intervals = intervals[intervals > 0]
    if len(intervals) == 0:
        return default
    rate = 1 / np.median(intervals)
    return float(rate) if 5 <= rate <= 2_000 else default


def bandpass(signal: np.ndarray, sampling_rate: float, low: float, high: float) -> np.ndarray:
    nyquist = sampling_rate / 2
    if len(signal) < 30 or low >= nyquist:
        return signal - np.nanmedian(signal)
    high = min(high, nyquist * 0.95)
    b, a = butter(3, [low / nyquist, high / nyquist], btype="band")
    return filtfilt(b, a, signal)
