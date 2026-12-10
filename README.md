# Medical Insurance Cost Prediction — Kelompok 4 (Cat Query)

Aplikasi prediksi biaya medis tahunan (`annual_medical_cost`) berbasis machine learning menggunakan **Final Tuned GradientBoostingRegressor** dengan transformasi target `log1p`, disusun sebagai proyek akhir **Data Science Bootcamp Batch 66 — Digital Skola**.

## Live Demo
- **Streamlit App:** https://masekonih-medical-insurance.streamlit.app

## Metodologi & Anti-Leakage
- Mengeluarkan kolom ID serta variabel premi/klaim pasca-kejadian (`annual_premium`, `monthly_premium`, `total_claims_paid`, `avg_claim_amount`, `claims_count`) agar tidak terjadi *data leakage*.
- Transformasi `log1p` pada `annual_medical_cost` untuk menangani distribusi *right-skewed* (*skewness* dari `4.03` menjadi `0.02`).
- Evaluasi dilakukan pada *test set* (**20.000 baris**) pada skala asli menggunakan `np.expm1` dan `np.clip(..., a_min=0.0)`.

## Performa pada Test Set (20.000 Data)
- **RMSE:** `2966.81`
- **MAE:** `1658.26`
- **R²:** `0.1055`
- **MAPE:** `72.32%`

## Struktur File Utama
- `app.py` — antarmuka interaktif Streamlit untuk simulasi prediksi biaya medis tahunan & bulanan.
- `requirements.txt` — daftar dependensi paket Python (`streamlit`, `scikit-learn==1.6.1`, `numpy==2.4.6`, `pandas==2.2.3`, `joblib`).
- `runtime.txt` — konfigurasi versi Python (`python-3.12`).
- `medical_insurance_pipeline.joblib` — *end-to-end pipeline* (`preprocessor` + `final_model`).
- `medical_insurance_metadata.joblib` — metadata kolom, nilai *default*/opsi fitur, dan metrik evaluasi.
