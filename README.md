# CardioSkin AI (research prototype)

CardioSkin AI is a non-diagnostic Streamlit prototype for reviewing uploaded ECG/PPG recordings alongside clinical cardiovascular risk screening. It is for demonstration and research only; it does not diagnose disease or replace a clinician.

## MVP included

- Clinical cardiovascular classification trained from UCI Heart Disease data (or clearly labelled synthetic demo data).
- ECG and PPG CSV upload, filtering, signal-quality checks, waveform plots and basic features.
- Optional IMU, EDA and sweat data availability tracking.
- Combined page that keeps separate model outputs separate (no unvalidated fusion claim).
- Downloadable CSV report and demo input templates.

## Windows / VS Code setup

```powershell
cd "C:\path\to\CardioSkinAI"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_demo_data.py
python train_model.py
streamlit run app.py
```

If PowerShell blocks activation once, run `Set-ExecutionPolicy -Scope Process Bypass`, then activate again. In VS Code, select the `.venv` interpreter with **Python: Select Interpreter**.

`python train_model.py` downloads the UCI Heart Disease dataset using `ucimlrepo`, trains a Random Forest pipeline and saves it under `saved_models/`. If the download is unavailable, use `python train_model.py --demo-data`; this produces a model explicitly marked synthetic and is only for interface demonstrations.

## CSV formats

ECG and PPG require a `timestamp` column plus either `ecg` / `ppg` respectively, or `value`. Timestamps may be seconds or ISO timestamps. Sampling rate can be supplied in the app when timestamps are irregular.

Optional IMU uses `timestamp,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z`; EDA uses `timestamp,eda`; sweat uses `timestamp,sodium,potassium,lactate,glucose,ph`.

## Limitations

Separate public datasets must not be treated as measurements from the same person. The combined page is an availability and results summary, not a trained multimodal prediction. ECG/PPG features and signal-quality values are basic research estimates. No result should be used for emergency or medical decisions.
