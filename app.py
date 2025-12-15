import streamlit as st
import joblib
import numpy as np
import cv2
from PIL import Image
import pandas as pd
import time
import os

# ==========================================
# 1. KONFIGURASI HALAMAN & CSS
# ==========================================
st.set_page_config(
    page_title="Banana Quality AI",
    page_icon="🍌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan modern
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 50px;
        font-weight: bold;
    }
    .result-card {
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. FUNGSI UTILITAS
# ==========================================
def extract_features(image_array):
    img = cv2.resize(image_array, (100, 100))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    (B, G, R) = cv2.split(img)
    features = pd.DataFrame([[np.mean(R), np.mean(G), np.mean(B), np.std(R), np.std(G), np.std(B)]], 
                            columns=['Mean_R', 'Mean_G', 'Mean_B', 'Std_R', 'Std_G', 'Std_B'])
    return features

@st.cache_resource
def load_model():
    try:
        return joblib.load('final_model_pisang.pkl')
    except Exception as e:
        return None

data_model = load_model()

# ==========================================
# 3. SIDEBAR (Identitas Kelompok)
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2909/2909808.png", width=100)
    st.title("Banana AI")
    st.info("Sistem Deteksi Kualitas Pisang Berbasis XGBoost")
    
    st.divider()
    st.markdown("### 👥 Tim Penyusun")
    st.caption("**Steffanuel Pranatalie K.**\n(23081010059)")
    st.caption("**Aloysius Nicholas Widjaja**\n(23081010087)")
    st.caption("**Tegar Satria Kirana**\n(23081010189)")
    
    st.divider()
    st.markdown("### ℹ️ Panduan Label")
    st.markdown("""
    - 🟢 **Unripe:** Mentah
    - 🟡 **Ripe:** Matang
    - 🟠 **Overripe:** Lewat Matang
    - 🔴 **Rotten:** Busuk
    """)

# ==========================================
# 4. MAIN CONTENT (TABS)
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "🍌 Prediksi & Download", "📊 Performa Model", "🔍 Explainability"])

# --- TAB 1: HOME (Deskripsi Proyek) ---
with tab1:
    st.header("Selamat Datang di Banana Quality AI System")
    st.markdown("""
    Aplikasi ini dirancang untuk mendeteksi kualitas buah pisang secara otomatis menggunakan algoritma **Machine Learning (XGBoost)**.
    
    ### 🎯 Tujuan Aplikasi
    1.  Membantu proses penyortiran (*grading*) pisang secara objektif.
    2.  Mengurangi kesalahan manusia dalam membedakan pisang matang dan busuk.
    
    ### 📂 Tentang Dataset
    - **Sumber:** Kaggle Banana Quality Dataset.
    - **Kelas:** Unripe, Ripe, Overripe, Rotten.
    - **Fitur:** Diekstraksi dari rata-rata warna (Mean RGB) dan tekstur (Std Dev RGB).
    """)
    st.info("Silakan pindah ke Tab **'Prediksi'** untuk mencoba model.")

# --- TAB 2: PREDIKSI & DOWNLOAD (Inti Aplikasi) ---
with tab2:
    col_left, col_right = st.columns([1, 1], gap="medium")
    
    with col_left:
        st.subheader("1. Upload Gambar")
        uploaded_file = st.file_uploader("Format: JPG, PNG", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Preview Citra", use_container_width=True)

    with col_right:
        st.subheader("2. Hasil Analisis")
        if uploaded_file and data_model:
            if st.button("Jalankan Deteksi 🚀", type="primary"):
                with st.spinner('Sedang memproses...'):
                    time.sleep(1)
                    # Proses Prediksi
                    img_array = np.array(image)
                    features = extract_features(img_array)
                    scaler = data_model['scaler']
                    feats_scaled = scaler.transform(features)
                    model = data_model['model']
                    pred = model.predict(feats_scaled)
                    probs = model.predict_proba(feats_scaled)
                    
                    hasil = data_model['encoder'].inverse_transform(pred)[0]
                    conf = np.max(probs) * 100
                    
                    # Tampilan Hasil
                    if hasil == "unripe":
                        color, emoji, status = "#d4edda", "🍏", "MENTAH (UNRIPE)"
                    elif hasil == "ripe":
                        color, emoji, status = "#fff3cd", "🍌", "MATANG (RIPE)"
                    elif hasil == "overripe":
                        color, emoji, status = "#ffeeba", "🍂", "LEWAT MATANG"
                    else:
                        color, emoji, status = "#f8d7da", "🦠", "BUSUK (ROTTEN)"
                        
                    st.markdown(f"""
                    <div style="background-color: {color}; padding: 20px; border-radius: 10px; text-align: center;">
                        <h1 style="margin:0; font-size: 50px;">{emoji}</h1>
                        <h2 style="margin:0; color: #333;">{status}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.write(f"**Confidence:** {conf:.2f}%")
                    st.progress(int(conf))
                    
                    # Grafik RGB
                    st.caption("Analisis Warna:")
                    st.bar_chart(pd.DataFrame({
                        'Red': [features['Mean_R'][0]], 'Green': [features['Mean_G'][0]], 'Blue': [features['Mean_B'][0]]
                    }), color=["#FF0000", "#00FF00", "#0000FF"])
                    
                    # --- FITUR DOWNLOAD HASIL (Sesuai Poin F) ---
                    st.divider()
                    result_text = f"Laporan Prediksi Pisang\n=======================\nFile: {uploaded_file.name}\nHasil: {status}\nConfidence: {conf:.2f}%\n\nNilai RGB:\nR: {features['Mean_R'][0]:.2f}, G: {features['Mean_G'][0]:.2f}, B: {features['Mean_B'][0]:.2f}"
                    st.download_button(
                        label="📥 Download Laporan (TXT)",
                        data=result_text,
                        file_name="hasil_prediksi.txt",
                        mime="text/plain"
                    )

# --- TAB 3: PERFORMA MODEL (Evaluasi) ---
with tab3:
    st.header("Evaluasi Kinerja Model")
    st.markdown("Berikut adalah hasil evaluasi model XGBoost pada data uji (Test Set) di Google Colab.")
    
    col_metric1, col_metric2 = st.columns(2)
    with col_metric1:
        st.metric("Akurasi Model", "75.00%", "+11% vs Baseline")
    with col_metric2:
        st.metric("AUC-ROC Score", "0.9211", "Excellent")
        
    st.divider()
    
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.subheader("Confusion Matrix")
        # Load gambar statis jika ada
        if os.path.exists("confusion_matrix.png"):
            st.image("confusion_matrix.png", caption="Visualisasi Kesalahan Prediksi", use_container_width=True)
        else:
            st.warning("⚠️ File 'confusion_matrix.png' belum diupload ke folder app.")
            
    with col_img2:
        st.subheader("Laporan Klasifikasi")
        st.code("""
              precision    recall  f1-score
    unripe       0.82      0.93      0.87
    overripe     0.76      0.84      0.80
    ripe         0.71      0.68      0.69
    rotten       0.67      0.54      0.60
        """)

# --- TAB 4: EXPLAINABILITY (SHAP) ---
with tab4:
    st.header("Interpretasi Model (SHAP)")
    st.markdown("""
    Bagian ini menjelaskan **mengapa** model mengambil keputusan tertentu.
    Kami menggunakan **SHAP (SHapley Additive exPlanations)** untuk melihat fitur warna mana yang paling dominan.
    """)
    
    if os.path.exists("shap_summary.png"):
        st.image("shap_summary.png", caption="SHAP Summary Plot (Ranking Fitur Penting)", use_container_width=True)
        st.info("""
        **Analisis:**
        1. **Mean_G (Hijau):** Fitur paling penting untuk menentukan pisang Mentah (Unripe).
        2. **Std_R (Tekstur):** Variasi warna merah/coklat sangat mempengaruhi deteksi Busuk (Rotten).
        """)
    else:
        st.warning("⚠️ File 'shap_summary.png' belum diupload ke folder app.")