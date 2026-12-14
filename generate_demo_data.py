from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "data" / "demo"


def main() -> None:
    DEMO.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    seconds, ecg_rate, ppg_rate = 15, 250, 100
    t_ecg = np.arange(seconds * ecg_rate) / ecg_rate
    beats = np.arange(.7, seconds, .82)
    ecg = rng.normal(0, .025, len(t_ecg))
    for beat in beats:
        ecg += 1.2 * np.exp(-((t_ecg - beat) / .025) ** 2) - .18 * np.exp(-((t_ecg - (beat + .04)) / .03) ** 2)
    pd.DataFrame({"timestamp": t_ecg, "ecg": ecg}).to_csv(DEMO / "sample_ecg_synthetic.csv", index=False)
    t_ppg = np.arange(seconds * ppg_rate) / ppg_rate
    phase = (t_ppg % .82) / .82
    ppg = .15 + (phase ** 2) * np.exp(-5 * phase) * 14 + rng.normal(0, .01, len(t_ppg))
    pd.DataFrame({"timestamp": t_ppg, "ppg": ppg}).to_csv(DEMO / "sample_ppg_synthetic.csv", index=False)
    pd.DataFrame(columns=["timestamp", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]).to_csv(DEMO / "imu_template.csv", index=False)
    pd.DataFrame(columns=["timestamp", "eda"]).to_csv(DEMO / "eda_template.csv", index=False)
    pd.DataFrame(columns=["timestamp", "sodium", "potassium", "lactate", "glucose", "ph"]).to_csv(DEMO / "sweat_template.csv", index=False)
    pd.DataFrame(columns=["timestamp", "ecg"]).to_csv(DEMO / "ecg_template.csv", index=False)
    pd.DataFrame(columns=["timestamp", "ppg"]).to_csv(DEMO / "ppg_template.csv", index=False)
    print(f"Created clearly labelled synthetic demo inputs in {DEMO}")


if __name__ == "__main__":
    main()
