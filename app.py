"""Aplikasi Web Streamlit untuk Klasifikasi Tingkat Kematangan Pisang Berbasis PCD.

Pipeline:
Resize (100x100) -> Bilateral Filter -> Segmentasi K-Means (CIE L*a*b*) ->
Ekstraksi 7 Fitur (3 Mean RGB ROI + 4 Tekstur GLCM) -> StandardScaler -> XGBoost + SHAP.
"""

from __future__ import annotations

import json
import os
import time

import altair as alt
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.pcd_pipeline import FEATURE_COLUMNS, extract_pcd_features, pil_to_bgr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(BASE_DIR, "final_model_pisang_pcd.pkl")
METRICS_PATH = os.path.join(OUTPUT_DIR, "metrics_summary.json")

st.set_page_config(
    page_title="Banana Quality AI (PCD)",
    page_icon="🍌",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 48px;
        font-weight: bold;
    }
    .result-card {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 16px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics_summary():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


model_bundle = load_model_bundle()
metrics_summary = load_metrics_summary()

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("## 🍌 Banana Quality AI")
    st.info("Sistem Klasifikasi Kematangan Pisang Berbasis Pengolahan Citra Digital (PCD), XGBoost, dan SHAP.")
    st.divider()
    st.markdown("### 👥 Tim Penyusun")
    st.caption("**Steffanuel Pranatalie Krispriyanto**\n(23081010059)")
    st.caption("**Aloysius Nicholas Widjaja**\n(23081010087)")
    st.caption("**Tegar Satria Kirana**\n(23081010189)")
    st.divider()
    st.markdown("### ℹ️ Panduan Label")
    st.markdown(
        """
        - 🟢 **Unripe:** Mentah (dominan klorofil hijau)
        - 🟡 **Ripe:** Matang (kuning cerah merata)
        - 🟠 **Overripe:** Lewat Matang (mulai muncul bercak cokelat)
        - 🔴 **Rotten:** Busuk (bercak nekrotik luas/gelap)
        """
    )

# =============================================================================
# MAIN TABS
# =============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🏠 Home",
        "🍌 Prediksi & Pipeline PCD",
        "📊 Performa Model",
        "🔍 Explainability (SHAP)",
    ]
)

# --- TAB 1: HOME ---
with tab1:
    st.header("Selamat Datang di Banana Quality AI System (Versi PCD)")
    st.markdown(
        """
        Aplikasi ini merupakan purwarupa sistem klasifikasi otomatis empat tingkat kematangan buah pisang
        menggunakan **rangkaian Pengolahan Citra Digital (PCD)** dan algoritma **XGBoost (eXtreme Gradient Boosting)**
        yang dilengkapi transparansi keputusan berbasis **SHAP**.
        """
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("🔬 Arsitektur Pipeline PCD")
        st.markdown(
            """
            1. **Pra-pemrosesan:** Penyeragaman dimensi `100 × 100` piksel dan penapisan derau *edge-preserving* menggunakan **Bilateral Filter**.
            2. **Segmentasi Citra:** Isolasi area objek pisang (*Region of Interest*) dari latar belakang melalui **K-Means Clustering (`k=2`)** pada kanal kromatisitas `a*` dan `b*` ruang warna **CIE L\*a\*b\***.
            3. **Ekstraksi 7 Fitur Visual:**
               - **3 Fitur Warna (RGB ROI):** `Mean_R`, `Mean_G`, `Mean_B`.
               - **4 Fitur Tekstur (GLCM Grayscale ROI):** `Contrast`, `Correlation`, `Energy`, `Homogeneity`.
            4. **Klasifikasi & XAI:** Normalisasi `StandardScaler`, inferensi **XGBoost Tuned**, dan interpretasi **SHAP**.
            """
        )
    with col_b:
        st.subheader("📂 Informasi Dataset & Kelas")
        st.markdown(
            """
            - **Sumber Dataset:** Kaggle *Banana Classification / Quality Dataset*.
            - **Penyeimbangan Data:** 500 citra per kelas (total 2.000 citra, rasio latih/uji 80:20 terstratifikasi).
            - **Kelas Target:** `Unripe`, `Ripe`, `Overripe`, dan `Rotten`.
            """
        )
        if metrics_summary:
            pcd_m = metrics_summary["pcd_xgb"]
            st.success(
                f"Model PCD aktif — Akurasi Test: **{pcd_m['accuracy']*100:.2f}%** | "
                f"5-Fold CV: **{pcd_m['cv_mean']*100:.2f}% ± {pcd_m['cv_std']*100:.2f}%** | "
                f"ROC-AUC: **{pcd_m['roc_auc_ovr']:.4f}**"
            )

    st.info("Buka tab **'🍌 Prediksi & Pipeline PCD'** untuk menguji citra pisang dan melihat hasil tiap tahapan pengolahan citra.")

# --- TAB 2: PREDIKSI & PIPELINE PCD ---
with tab2:
    col_left, col_right = st.columns([1, 1.2], gap="large")

    with col_left:
        st.subheader("1. Unggah Citra Pisang")
        uploaded_file = st.file_uploader("Pilih gambar pisang (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            pil_img = Image.open(uploaded_file)
            st.image(pil_img.convert("RGB"), caption="Citra Masukan", use_container_width=True)

    with col_right:
        st.subheader("2. Hasil Deteksi & Visualisasi Pipeline")
        if uploaded_file is not None and model_bundle is not None:
            if st.button("Jalankan Deteksi PCD 🚀", type="primary"):
                with st.spinner("Menjalankan Bilateral Filter, Segmentasi K-Means L*a*b*, dan Ekstraksi GLCM..."):
                    time.sleep(0.3)
                    bgr_img = pil_to_bgr(pil_img)
                    feats, inter = extract_pcd_features(bgr_img)

                    X_df = pd.DataFrame([feats], columns=FEATURE_COLUMNS)
                    X_scaled = model_bundle["scaler"].transform(X_df)
                    pred_idx = model_bundle["model"].predict(X_scaled)
                    probs = model_bundle["model"].predict_proba(X_scaled)[0]
                    pred_label = str(model_bundle["encoder"].inverse_transform(pred_idx)[0])
                    conf = float(np.max(probs) * 100.0)

                    style_map = {
                        "unripe": ("#d4edda", "🟢", "MENTAH (UNRIPE)"),
                        "ripe": ("#fff3cd", "🟡", "MATANG (RIPE)"),
                        "overripe": ("#ffeeba", "🟠", "LEWAT MATANG (OVERRIPE)"),
                        "rotten": ("#f8d7da", "🔴", "BUSUK (ROTTEN)"),
                    }
                    bg_color, emoji, status_text = style_map.get(
                        pred_label.lower(), ("#e2e3e5", "🍌", pred_label.upper())
                    )

                    st.markdown(
                        f"""
                        <div class="result-card" style="background-color: {bg_color};">
                            <div style="font-size: 46px;">{emoji}</div>
                            <h2 style="margin: 4px 0; color: #222;">{status_text}</h2>
                            <p style="margin: 0; color: #444;">Keyakinan Model: <strong>{conf:.2f}%</strong> | Proporsi ROI: <strong>{inter['roi_ratio']*100:.1f}%</strong></p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(min(int(round(conf)), 100))

                    st.markdown("#### Tahapan Pengolahan Citra Digital")
                    p1, p2, p3, p4 = st.columns(4)
                    with p1:
                        st.image(
                            cv2.cvtColor(inter["resized_bgr"], cv2.COLOR_BGR2RGB),
                            caption="1. Resize 100×100",
                            use_container_width=True,
                        )
                    with p2:
                        st.image(
                            cv2.cvtColor(inter["filtered_bgr"], cv2.COLOR_BGR2RGB),
                            caption="2. Bilateral Filter",
                            use_container_width=True,
                        )
                    with p3:
                        st.image(
                            cv2.cvtColor(inter["roi_bgr"], cv2.COLOR_BGR2RGB),
                            caption="3. ROI K-Means L*a*b*",
                            use_container_width=True,
                        )
                    with p4:
                        st.image(
                            inter["gray_roi"],
                            caption="4. Grayscale ROI (GLCM)",
                            use_container_width=True,
                        )

                    st.markdown("#### Nilai 7 Fitur Visual Hasil Ekstraksi")
                    feat_table = pd.DataFrame(
                        {
                            "Fitur": FEATURE_COLUMNS,
                            "Kategori": ["Warna RGB", "Warna RGB", "Warna RGB", "Tekstur GLCM", "Tekstur GLCM", "Tekstur GLCM", "Tekstur GLCM"],
                            "Nilai": [round(feats[c], 4) for c in FEATURE_COLUMNS],
                        }
                    )
                    st.dataframe(feat_table, use_container_width=True, hide_index=True)

                    st.caption("Distribusi Rata-rata Kanal Warna RGB (Piksel ROI)")
                    rgb_df = pd.DataFrame(
                        {
                            "Kanal": ["Red", "Green", "Blue"],
                            "Intensitas": [
                                round(float(feats["Mean_R"]), 2),
                                round(float(feats["Mean_G"]), 2),
                                round(float(feats["Mean_B"]), 2),
                            ],
                        }
                    )
                    rgb_bars = (
                        alt.Chart(rgb_df)
                        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                        .encode(
                            x=alt.X("Kanal:N", sort=["Red", "Green", "Blue"], title="Kanal Warna"),
                            y=alt.Y("Intensitas:Q", scale=alt.Scale(domain=[0, 255]), title="Rata-rata Intensitas (0–255)"),
                            color=alt.Color(
                                "Kanal:N",
                                scale=alt.Scale(
                                    domain=["Red", "Green", "Blue"],
                                    range=["#EF4444", "#22C55E", "#3B82F6"],
                                ),
                                legend=None,
                            ),
                            tooltip=["Kanal", "Intensitas"],
                        )
                    )
                    rgb_labels = rgb_bars.mark_text(dy=-8, fontWeight="bold").encode(
                        text=alt.Text("Intensitas:Q", format=".1f"),
                    )
                    st.altair_chart((rgb_bars + rgb_labels).properties(height=280), use_container_width=True)

                    report_txt = (
                        "LAPORAN PREDIKSI KUALITAS PISANG (PIPELINE PCD)\n"
                        "================================================\n"
                        f"Nama File      : {uploaded_file.name}\n"
                        f"Prediksi Kelas : {status_text}\n"
                        f"Confidence     : {conf:.2f}%\n"
                        f"Proporsi ROI   : {inter['roi_ratio']*100:.2f}%\n\n"
                        "Fitur Warna (Mean RGB ROI):\n"
                        f"  Mean_R = {feats['Mean_R']:.4f}\n"
                        f"  Mean_G = {feats['Mean_G']:.4f}\n"
                        f"  Mean_B = {feats['Mean_B']:.4f}\n\n"
                        "Fitur Tekstur (GLCM Grayscale ROI):\n"
                        f"  Contrast    = {feats['GLCM_Contrast']:.4f}\n"
                        f"  Correlation = {feats['GLCM_Correlation']:.4f}\n"
                        f"  Energy      = {feats['GLCM_Energy']:.4f}\n"
                        f"  Homogeneity = {feats['GLCM_Homogeneity']:.4f}\n"
                    )
                    st.download_button(
                        label="📥 Unduh Laporan Analisis (TXT)",
                        data=report_txt,
                        file_name=f"laporan_pcd_{os.path.splitext(uploaded_file.name)[0]}.txt",
                        mime="text/plain",
                    )
        elif model_bundle is None:
            st.warning("Model `final_model_pisang_pcd.pkl` belum tersedia. Jalankan `python -m src.run_experiment` terlebih dahulu.")
        else:
            st.info("Unggah gambar pisang di panel sebelah kiri untuk memulai deteksi.")

# --- TAB 3: PERFORMA MODEL ---
with tab3:
    st.header("Evaluasi Kinerja Model Klasifikasi (Pipeline PCD)")
    if metrics_summary:
        pcd_m = metrics_summary["pcd_xgb"]
        base_m = metrics_summary["baseline_dt"]
        leg_m = metrics_summary["legacy_xgb"]
        delta_base = (pcd_m["accuracy"] - base_m["accuracy"]) * 100.0
        delta_leg = (pcd_m["accuracy"] - leg_m["accuracy"]) * 100.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Akurasi Test (PCD)", f"{pcd_m['accuracy']*100:.2f}%", f"{delta_base:+.2f}% vs Baseline")
        c2.metric("5-Fold Stratified CV", f"{pcd_m['cv_mean']*100:.2f}%", f"± {pcd_m['cv_std']*100:.2f}%")
        c3.metric("Macro F1-Score", f"{pcd_m['macro_f1']:.4f}", f"{delta_leg:+.2f}% vs Tanpa GLCM")
        c4.metric("ROC-AUC (OvR)", f"{pcd_m['roc_auc_ovr']:.4f}", "Multikelas")

        st.divider()
        col_cm, col_rep = st.columns([1.05, 1])
        with col_cm:
            st.subheader("Confusion Matrix")
            cm_path = os.path.join(OUTPUT_DIR, "fig_4_4_confusion_matrix.png")
            if os.path.exists(cm_path):
                st.image(cm_path, use_container_width=True)
        with col_rep:
            st.subheader("Laporan Klasifikasi per Kelas")
            rep_df = pd.DataFrame(pcd_m["classification_report"])
            st.dataframe(rep_df, use_container_width=True, hide_index=True)

            st.subheader("Perbandingan Model")
            comp_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
            if os.path.exists(comp_path):
                st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)
    else:
        st.warning("Ringkasan metrik `outputs/metrics_summary.json` belum ditemukan.")

# --- TAB 4: EXPLAINABILITY (SHAP) ---
with tab4:
    st.header("Interpretasi Fitur Visual Menggunakan SHAP (Explainable AI)")
    st.markdown(
        "Analisis **SHAP (SHapley Additive exPlanations)** mengukur kontribusi marginal fitur warna RGB "
        "dan tekstur GLCM terhadap penetapan setiap kelas kematangan buah pisang."
    )

    sum_path = os.path.join(OUTPUT_DIR, "fig_4_5_shap_summary.png")
    dep_color_path = os.path.join(OUTPUT_DIR, "fig_4_6_shap_dependence_color.png")
    dep_tex_path = os.path.join(OUTPUT_DIR, "fig_4_7_shap_dependence_texture.png")

    if os.path.exists(sum_path):
        st.image(sum_path, caption="SHAP Summary Plot Kontribusi Tujuh Fitur Visual", use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        if os.path.exists(dep_color_path):
            st.image(dep_color_path, caption="Dependence Plot Fitur Warna Dominan (Unripe)", use_container_width=True)
    with c_right:
        if os.path.exists(dep_tex_path):
            st.image(dep_tex_path, caption="Dependence Plot Fitur Tekstur GLCM Dominan (Rotten)", use_container_width=True)

    if metrics_summary and "shap_summary" in metrics_summary:
        shap_meta = metrics_summary["shap_summary"]
        st.info(
            f"Ringkasan SHAP: Fitur warna paling berpengaruh pada kelas *Unripe* adalah "
            f"**{shap_meta['dominant_color_unripe']}**, sedangkan fitur tekstur GLCM paling berpengaruh "
            f"pada kelas *Rotten* adalah **{shap_meta['dominant_texture_rotten']}**."
        )
