import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Medical Insurance Cost Prediction | Kelompok 4",
    page_icon="🏥",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_artifact_path(filename: str) -> str:
    root_candidate = os.path.join(BASE_DIR, filename)
    models_candidate = os.path.join(BASE_DIR, "models", filename)
    if os.path.exists(root_candidate):
        return root_candidate
    if os.path.exists(models_candidate):
        return models_candidate
    return root_candidate


PIPELINE_PATH = resolve_artifact_path("medical_insurance_pipeline.joblib")
METADATA_PATH = resolve_artifact_path("medical_insurance_metadata.joblib")


@st.cache_resource
def load_artifacts(pipeline_path: str, metadata_path: str):
    pipeline = joblib.load(pipeline_path)
    metadata = joblib.load(metadata_path)
    return pipeline, metadata


if not (os.path.exists(PIPELINE_PATH) and os.path.exists(METADATA_PATH)):
    st.error(
        "File artifact tidak ditemukan. Pastikan `medical_insurance_pipeline.joblib` "
        "dan `medical_insurance_metadata.joblib` sudah ada di repository."
    )
    st.stop()

pipeline, metadata = load_artifacts(PIPELINE_PATH, METADATA_PATH)
feature_columns = metadata.get("feature_columns", [])
feature_defaults = metadata.get("feature_defaults", {})
metrics = metadata.get("metrics", {})

# Judul & Sidebar
st.title("🏥 Medical Insurance Cost Prediction")
st.caption("Kelompok 4 (Cat Query) • Data Science Bootcamp Batch 66 — Digital Skola")

with st.sidebar:
    st.header("Informasi Model")
    st.write("**Algoritma:** Final Tuned GradientBoostingRegressor")
    st.write("**Target:** `annual_medical_cost` (transformasi `log1p` saat training)")
    st.write("**Pendekatan:** Bebas *data leakage* (tanpa fitur premi & klaim pasca-kejadian)")

    if metrics:
        st.divider()
        st.subheader("Performa Test Set (20.000 data)")
        st.write(f"- **RMSE:** {metrics.get('rmse', '-')}")
        st.write(f"- **MAE:** {metrics.get('mae', '-')}")
        st.write(f"- **R²:** {metrics.get('r2', '-')}")
        st.write(f"- **MAPE:** {metrics.get('mape', '-')}%")

st.markdown(
    "Aplikasi ini memperkirakan **biaya medis tahunan (`annual_medical_cost`)** berdasarkan profil demografi, "
    "gaya hidup, dan indikator risiko kesehatan peserta. Sesuaikan input di bawah ini lalu klik **Prediksi Biaya Medis**."
)

# Fitur prioritas yang ditampilkan langsung di form utama
priority_cols = [
    "age",
    "bmi",
    "smoker",
    "risk_score",
    "chronic_count",
    "visits_last_year",
    "days_hospitalized_last_3yrs",
    "plan_type",
    "network_tier",
    "urban_rural",
]
available_priority = [c for c in priority_cols if c in feature_columns]
remaining_cols = [c for c in feature_columns if c not in available_priority]

user_inputs = {}

with st.form("insurance_prediction_form"):
    st.subheader("Profil & Faktor Risiko Utama")
    col_left, col_right = st.columns(2)

    for idx, col in enumerate(available_priority):
        info = feature_defaults.get(col, {})
        target_container = col_left if idx % 2 == 0 else col_right

        with target_container:
            if info.get("type") == "categorical":
                options = info.get("options", [])
                default_val = info.get("default", options[0] if options else "")
                default_idx = options.index(default_val) if default_val in options else 0
                if options:
                    user_inputs[col] = st.selectbox(f"{col}", options=options, index=default_idx)
                else:
                    user_inputs[col] = st.text_input(f"{col}", value=str(default_val))
            else:
                min_val = float(info.get("min", 0.0))
                max_val = float(info.get("max", 100.0))
                med_val = float(info.get("median", min_val))
                dtype_str = str(info.get("dtype", "float64"))

                if min_val == max_val:
                    max_val = min_val + 1.0

                if "int" in dtype_str:
                    step_int = (
                        max(1, int((max_val - min_val) / 100))
                        if (max_val - min_val) >= 100
                        else 1
                    )
                    val_int = int(np.clip(round(med_val), int(min_val), int(max_val)))
                    user_inputs[col] = st.number_input(
                        f"{col}",
                        min_value=int(min_val),
                        max_value=int(max_val),
                        value=val_int,
                        step=step_int,
                    )
                else:
                    step_flt = (
                        float((max_val - min_val) / 100.0)
                        if (max_val - min_val) > 0
                        else 0.1
                    )
                    val_flt = float(np.clip(med_val, min_val, max_val))
                    user_inputs[col] = st.number_input(
                        f"{col}",
                        min_value=min_val,
                        max_value=max_val,
                        value=val_flt,
                        step=step_flt,
                    )

    if remaining_cols:
        with st.expander(
            f"Fitur Tambahan Lainnya ({len(remaining_cols)} fitur — terisi nilai default dataset & dapat disesuaikan)"
        ):
            exp_left, exp_right = st.columns(2)
            for idx, col in enumerate(remaining_cols):
                info = feature_defaults.get(col, {})
                target_container = exp_left if idx % 2 == 0 else exp_right

                with target_container:
                    if info.get("type") == "categorical":
                        options = info.get("options", [])
                        default_val = info.get("default", options[0] if options else "")
                        default_idx = options.index(default_val) if default_val in options else 0
                        if options:
                            user_inputs[col] = st.selectbox(
                                f"{col}", options=options, index=default_idx, key=f"extra_{col}"
                            )
                        else:
                            user_inputs[col] = st.text_input(
                                f"{col}", value=str(default_val), key=f"extra_{col}"
                            )
                    else:
                        min_val = float(info.get("min", 0.0))
                        max_val = float(info.get("max", 100.0))
                        med_val = float(info.get("median", min_val))
                        dtype_str = str(info.get("dtype", "float64"))

                        if min_val == max_val:
                            max_val = min_val + 1.0

                        if "int" in dtype_str:
                            step_int = (
                                max(1, int((max_val - min_val) / 100))
                                if (max_val - min_val) >= 100
                                else 1
                            )
                            val_int = int(np.clip(round(med_val), int(min_val), int(max_val)))
                            user_inputs[col] = st.number_input(
                                f"{col}",
                                min_value=int(min_val),
                                max_value=int(max_val),
                                value=val_int,
                                step=step_int,
                                key=f"extra_{col}",
                            )
                        else:
                            step_flt = (
                                float((max_val - min_val) / 100.0)
                                if (max_val - min_val) > 0
                                else 0.1
                            )
                            val_flt = float(np.clip(med_val, min_val, max_val))
                            user_inputs[col] = st.number_input(
                                f"{col}",
                                min_value=min_val,
                                max_value=max_val,
                                value=val_flt,
                                step=step_flt,
                                key=f"extra_{col}",
                            )

    submitted = st.form_submit_button("🔍 Prediksi Biaya Medis", type="primary")

if submitted:
    row_dict = {}
    for col in feature_columns:
        info = feature_defaults.get(col, {})
        if col in user_inputs:
            row_dict[col] = user_inputs[col]
        elif info.get("type") == "categorical":
            row_dict[col] = info.get("default", "")
        else:
            row_dict[col] = info.get("median", 0.0)

    input_df = pd.DataFrame([row_dict], columns=feature_columns)

    for col in feature_columns:
        info = feature_defaults.get(col, {})
        if info.get("type") == "categorical":
            input_df[col] = input_df[col].astype(str)
        else:
            input_df[col] = pd.to_numeric(input_df[col], errors="coerce").fillna(
                float(info.get("median", 0.0))
            )

    pred_log = pipeline.predict(input_df)
    pred_raw = float(np.clip(np.expm1(pred_log[0]), a_min=0.0, a_max=None))

    st.divider()
    st.subheader("Hasil Estimasi")
    m1, m2 = st.columns(2)
    m1.metric("Estimasi Biaya Medis Tahunan", f"{pred_raw:,.2f}")
    m2.metric("Estimasi Rata-Rata Bulanan (÷ 12)", f"{pred_raw / 12.0:,.2f}")

    st.info(
        "Catatan: Hasil prediksi merupakan estimasi berbasis profil risiko peserta pada dataset uji dan bersifat "
        "simulasi analitis (bukan penetapan polis atau diagnosis medis)."
    )
