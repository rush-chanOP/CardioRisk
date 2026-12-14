from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models.clinical_model import input_frame
from preprocessing.ecg_preprocessing import analyze_ecg
from preprocessing.ppg_preprocessing import analyze_ppg
from preprocessing.signal_utils import estimate_sampling_rate, read_signal_csv

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "saved_models" / "clinical_risk_model.joblib"
METRICS_PATH = ROOT / "saved_models" / "clinical_model_metrics.json"

st.set_page_config(page_title="CardioSkin AI", page_icon="♥", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def load_demo_case() -> None:
    """Populate a consistent presentation case without claiming it is patient data."""
    values = {
        "profile_patient_id": "DEMO-001", "profile_age": 55, "profile_sex": "Male", "profile_height_cm": 170.0,
        "profile_weight_kg": 74.0, "profile_hypertension": True, "profile_diabetes": False,
        "profile_prior_cvd": False, "profile_family_history": True, "profile_smoking": "Former",
        "profile_medications": "Demo entry only", "clinical_age": 55, "clinical_sex": 1, "clinical_cp": 2,
        "clinical_trestbps": 130, "clinical_chol": 230, "clinical_fbs": 0, "clinical_restecg": 1,
        "clinical_thalach": 150, "clinical_exang": 0, "clinical_oldpeak": 1.0, "clinical_slope": 1,
        "clinical_ca": 0, "clinical_thal": 2,
    }
    st.session_state.update(values)
    st.session_state["demo_case_loaded"] = True


def warning_banner() -> None:
    st.warning("Research prototype only. It does not diagnose disease or replace clinical care.", icon="⚠️")


def signal_plot(frame: pd.DataFrame, column: str, filtered: np.ndarray, peaks: np.ndarray, title: str):
    x = frame["timestamp"] if "timestamp" in frame else np.arange(len(frame))
    x_values = np.asarray(x)
    figure = go.Figure()
    figure.add_scatter(x=x, y=frame[column], name="Raw signal", line={"color": "#94a3b8", "width": 1})
    figure.add_scatter(x=x, y=filtered, name="Filtered signal", line={"color": "#0f766e", "width": 2})
    if len(peaks):
        figure.add_scatter(x=x_values[peaks], y=filtered[peaks], name="Detected peaks", mode="markers", marker={"color": "#dc2626", "size": 7, "symbol": "circle"})
    figure.update_layout(title=title, xaxis_title="Time (s) or sample", yaxis_title="Signal value", height=440, hovermode="x unified", dragmode="zoom", margin=dict(l=20, r=20, t=50, b=20), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False, "scrollZoom": True})


def store_signal_result(name: str, features: dict) -> None:
    st.session_state[f"{name}_features"] = features
    st.session_state[f"{name}_available"] = True


def home_page() -> None:
    st.title("CardioSkin AI")
    st.caption("Cardiovascular monitoring research prototype")
    warning_banner()
    st.button("Load demonstration case", on_click=load_demo_case, type="primary")
    if st.session_state.get("demo_case_loaded"):
        st.success("Demonstration values are ready. Upload the sample ECG and PPG files from data/demo to complete the walkthrough.")
    cols = st.columns(3)
    cols[0].metric("Clinical model", "Ready" if MODEL_PATH.exists() else "Not trained")
    cols[1].metric("ECG input", "Available" if st.session_state.get("ecg_available") else "Not uploaded")
    cols[2].metric("PPG input", "Available" if st.session_state.get("ppg_available") else "Not uploaded")
    st.subheader("Scope")
    st.write("The app reviews uploaded ECG and PPG signals, runs a separately trained clinical screening model, and records the data types available for each session.")
    st.info("For a walkthrough, load the demonstration case, save the profile, run clinical screening, then upload the sample ECG and PPG files.")


def patient_profile_page() -> None:
    st.title("Patient Profile")
    warning_banner()
    st.caption("This profile is kept only for the current browser session. Use a non-identifying ID for demonstrations.")
    with st.form("profile_form"):
        left, right = st.columns(2)
        with left:
            patient_id = st.text_input("Patient ID", value="DEMO-001", key="profile_patient_id")
            age = st.number_input("Age (years)", 0, 120, 55, key="profile_age")
            sex_text = st.selectbox("Sex", ["Not recorded", "Female", "Male", "Other / self-described"], key="profile_sex")
            height_cm = st.number_input("Height (cm)", 0.0, 250.0, 170.0, key="profile_height_cm")
            weight_kg = st.number_input("Weight (kg)", 0.0, 300.0, 70.0, key="profile_weight_kg")
        with right:
            hypertension = st.checkbox("Hypertension history", key="profile_hypertension")
            diabetes = st.checkbox("Diabetes history", key="profile_diabetes")
            prior_cvd = st.checkbox("Previous cardiovascular condition", key="profile_prior_cvd")
            family_history = st.checkbox("Family history of cardiovascular disease", key="profile_family_history")
            smoking = st.selectbox("Smoking history", ["Not recorded", "Never", "Former", "Current"], key="profile_smoking")
            medications = st.text_input("Medication information", placeholder="Optional free-text summary", key="profile_medications")
        saved = st.form_submit_button("Save session profile")
    if saved:
        st.session_state["patient_profile"] = {"patient_id": patient_id, "age": age, "sex": sex_text, "height_cm": height_cm, "weight_kg": weight_kg, "hypertension_history": hypertension, "diabetes_history": diabetes, "previous_cardiovascular_condition": prior_cvd, "family_history_cvd": family_history, "smoking_history": smoking, "medications": medications}
        st.success("Profile saved for this browser session.")


def clinical_page() -> None:
    st.title("Clinical Risk Assessment")
    warning_banner()
    st.caption("The model uses variables from the UCI Heart Disease dataset. Its output is a research classification, not a diagnosis.")
    with st.form("clinical_form"):
        left, right = st.columns(2)
        with left:
            age = st.number_input("Age (years)", 18, 110, 55, key="clinical_age")
            sex = st.selectbox("Sex coding (UCI)", [0, 1], help="Dataset coding only. Keep this mapping consistent with the training data.", key="clinical_sex")
            cp = st.selectbox("Chest-pain type (UCI code)", [0, 1, 2, 3], key="clinical_cp")
            trestbps = st.number_input("Resting blood pressure (mm Hg)", 50, 260, 130, key="clinical_trestbps")
            chol = st.number_input("Cholesterol (mg/dL)", 50, 700, 230, key="clinical_chol")
            fbs = st.selectbox("Fasting blood sugar >120 mg/dL (UCI code)", [0, 1], key="clinical_fbs")
            restecg = st.selectbox("Resting ECG result (UCI code)", [0, 1, 2], key="clinical_restecg")
        with right:
            thalach = st.number_input("Maximum heart rate achieved", 40, 260, 150, key="clinical_thalach")
            exang = st.selectbox("Exercise-induced angina (UCI code)", [0, 1], key="clinical_exang")
            oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 10.0, 1.0, step=.1, key="clinical_oldpeak")
            slope = st.selectbox("ST slope (UCI code)", [0, 1, 2], key="clinical_slope")
            ca = st.selectbox("Major vessels (UCI code)", [0, 1, 2, 3], key="clinical_ca")
            thal = st.selectbox("Thal category (UCI code)", [0, 1, 2, 3], key="clinical_thal")
        submitted = st.form_submit_button("Run research screening")
    if submitted:
        values = locals()
        model = load_model()
        st.session_state["clinical_values"] = {key: values[key] for key in input_frame(values).columns}
        if model is None:
            st.error("No trained model found. Run `python train_model.py` in the project folder, then refresh this page.")
            return
        probability = float(model.predict_proba(input_frame(values))[0, 1])
        result = {"Positive-class probability": round(probability, 3), "Screening output": "Higher model score" if probability >= .5 else "Lower model score", "Limitation": "This is a dataset-trained research classification and not a diagnosis."}
        st.session_state["clinical_result"] = result
        st.success("Clinical screening completed.")
        a, b = st.columns(2)
        a.metric("Positive-class probability", f"{probability:.1%}")
        b.metric("Screening output", result["Screening output"])
        st.json(result)
        if METRICS_PATH.exists():
            metadata = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if metadata.get("synthetic_data"):
                st.error("This installed model was trained on synthetic demonstration data. Do not interpret its outputs as clinical evidence.")


def signal_page(kind: str, default_rate: int, analyzer) -> None:
    st.title(f"{kind.upper()} Analysis")
    warning_banner()
    uploaded = st.file_uploader(f"Upload {kind.upper()} CSV", type="csv", key=f"{kind}_upload")
    rate = st.number_input("Fallback sampling rate (Hz)", min_value=5, max_value=2000, value=default_rate, key=f"{kind}_rate")
    if uploaded:
        try:
            frame, column = read_signal_csv(uploaded, kind)
            sampling_rate = estimate_sampling_rate(frame, float(rate))
            filtered, features, peaks = analyzer(frame[column].to_numpy(), sampling_rate)
            features["Sampling rate used (Hz)"] = round(sampling_rate, 2)
            signal_plot(frame, column, filtered, peaks, f"{kind.upper()} waveform")
            st.dataframe(pd.DataFrame(features.items(), columns=["Feature", "Value"]), hide_index=True, width="stretch")
            st.caption(f"Detected peaks: {len(peaks)}. Use the mouse wheel to zoom and drag to inspect a section of the recording.")
            store_signal_result(kind, features)
        except Exception as error:
            st.error(f"Could not analyze this file: {error}")
    else:
        st.info(f"Use `timestamp` and `{kind}` columns, or a `value` column. Sample files are in data/demo.")


def upload_page() -> None:
    st.title("Optional Modality Upload")
    warning_banner()
    st.caption("These files are recorded as available for this MVP; they are not fed into a clinical prediction model.")
    specifications = {"IMU": ["timestamp", "accel_x", "accel_y", "accel_z"], "EDA": ["timestamp", "eda"], "Sweat biomarkers": ["timestamp", "sodium", "potassium", "lactate", "glucose", "ph"]}
    for name, columns in specifications.items():
        file = st.file_uploader(f"{name} CSV", type="csv", key=f"optional_{name}")
        if file:
            try:
                frame = pd.read_csv(file)
                missing = [column for column in columns if column not in frame.columns]
                if missing:
                    st.error(f"{name}: missing columns {', '.join(missing)}")
                else:
                    st.session_state[f"optional_{name}"] = True
                    st.success(f"{name}: {len(frame)} rows accepted for availability tracking.")
            except Exception as error:
                st.error(f"{name}: {error}")


def combined_page() -> None:
    st.title("Combined Assessment")
    warning_banner()
    available = {"Clinical inputs": "clinical_result" in st.session_state, "ECG": bool(st.session_state.get("ecg_available")), "PPG": bool(st.session_state.get("ppg_available")), "IMU": bool(st.session_state.get("optional_IMU")), "EDA": bool(st.session_state.get("optional_EDA")), "Sweat": bool(st.session_state.get("optional_Sweat biomarkers"))}
    st.dataframe(pd.DataFrame({"Modality": available.keys(), "Status": ["Available" if value else "Missing" for value in available.values()]}), hide_index=True, width="stretch")
    if st.session_state.get("clinical_result"):
        st.subheader("Clinical model output")
        st.json(st.session_state["clinical_result"])
    for kind in ("ecg", "ppg"):
        if st.session_state.get(f"{kind}_features"):
            st.subheader(f"{kind.upper()} analysis")
            st.json(st.session_state[f"{kind}_features"])
    st.info("No trained, matched-patient fusion model is included. This page intentionally summarizes separate results rather than producing an unsupported combined clinical score.")


def performance_page() -> None:
    st.title("Model performance")
    warning_banner()
    if not METRICS_PATH.exists():
        st.info("Train the clinical model to view its evaluation results.")
        return
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    report = metrics["classification_report"]
    st.caption(f"Source: {metrics['data_source']}. Test set: {metrics['test_records']} of {metrics['total_records']} records.")
    if metrics.get("synthetic_data"):
        st.error("These results came from synthetic demonstration data and must not be presented as clinical model performance.")
    cards = st.columns(4)
    cards[0].metric("Accuracy", f"{report['accuracy']:.1%}")
    cards[1].metric("Positive-class precision", f"{report['1']['precision']:.1%}")
    cards[2].metric("Positive-class recall", f"{report['1']['recall']:.1%}")
    cards[3].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    left, right = st.columns(2)
    matrix = np.asarray(metrics["confusion_matrix"])
    with left:
        heatmap = go.Figure(data=go.Heatmap(z=matrix, x=["Predicted lower", "Predicted higher"], y=["Actual lower", "Actual higher"], colorscale="Blues", text=matrix, texttemplate="%{text}", showscale=False))
        heatmap.update_layout(title="Confusion matrix", height=360, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(heatmap, width="stretch", config={"displaylogo": False})
    with right:
        table = pd.DataFrame({"Metric": ["Precision", "Recall", "F1-score", "Support"], "Lower class": [report["0"]["precision"], report["0"]["recall"], report["0"]["f1-score"], int(report["0"]["support"])], "Higher class": [report["1"]["precision"], report["1"]["recall"], report["1"]["f1-score"], int(report["1"]["support"])]})
        st.subheader("Class metrics")
        st.dataframe(table, hide_index=True, width="stretch")
        st.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")

    roc = metrics.get("roc_curve")
    pr = metrics.get("precision_recall_curve")
    if roc and pr:
        left, right = st.columns(2)
        with left:
            roc_chart = go.Figure()
            roc_chart.add_scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name="Model", line={"color": "#0f766e", "width": 3})
            roc_chart.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Reference", line={"color": "#94a3b8", "dash": "dash"})
            roc_chart.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate", height=360, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(roc_chart, width="stretch", config={"displaylogo": False})
        with right:
            pr_chart = go.Figure()
            pr_chart.add_scatter(x=pr["recall"], y=pr["precision"], mode="lines", name="Model", line={"color": "#0f766e", "width": 3})
            pr_chart.update_layout(title="Precision-recall curve", xaxis_title="Recall", yaxis_title="Precision", height=360, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(pr_chart, width="stretch", config={"displaylogo": False})
    else:
        st.info("Run `python train_model.py` once to save ROC and precision-recall curve data for this page.")
    st.caption(metrics["validation_note"])


def reports_page() -> None:
    st.title("Reports")
    warning_banner()
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"), "disclaimer": "Research prototype only. Not for diagnosis, treatment, or emergencies.", "patient_profile": st.session_state.get("patient_profile", {}), "clinical_inputs": st.session_state.get("clinical_values", {}), "clinical_result": st.session_state.get("clinical_result", {}), "ecg_features": st.session_state.get("ecg_features", {}), "ppg_features": st.session_state.get("ppg_features", {})}
    rows = []
    for section, values in report.items():
        if isinstance(values, dict):
            rows.extend({"section": section, "field": key, "value": value} for key, value in values.items())
        else:
            rows.append({"section": "report", "field": section, "value": values})
    csv = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
    st.download_button("Download research report (CSV)", data=csv, file_name="cardioskin_research_report.csv", mime="text/csv")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


PAGES = {"Home": home_page, "Patient profile": patient_profile_page, "Clinical risk": clinical_page, "ECG": lambda: signal_page("ecg", 250, analyze_ecg), "PPG": lambda: signal_page("ppg", 100, analyze_ppg), "Optional uploads": upload_page, "Combined assessment": combined_page, "Model performance": performance_page, "Reports": reports_page}
st.sidebar.title("CardioSkin AI")
PAGES[st.sidebar.radio("Navigate", list(PAGES))]()
