# Klasifikasi Tingkat Kematangan Buah Pisang Berbasis Pengolahan Citra Digital (PCD)

Purwarupa sistem klasifikasi empat tingkat kematangan buah pisang (*Unripe*, *Ripe*, *Overripe*, *Rotten*) menggunakan rangkaian **Pengolahan Citra Digital (PCD)**, **XGBoost**, dan interpretasi **SHAP**, terintegrasi dengan antarmuka web **Streamlit**.

## Arsitektur Pipeline PCD
1. **Pra-pemrosesan:** Penyeragaman dimensi citra `100 × 100` piksel (format BGR) dan penapisan derau *edge-preserving* menggunakan **Bilateral Filter** (`PSNR = 32,15 dB` vs `24,95 dB` pada citra berderau Gaussian).
2. **Segmentasi Citra:** Konversi BGR → **CIE $L^*a^*b^*$** dan isolasi objek pisang (*Region of Interest*) dari latar belakang melalui **K-Means Clustering (`k = 2`)** pada kanal kromatisitas $a^*$ dan $b^*$.
3. **Ekstraksi 7 Fitur Visual:**
   - **3 Fitur Warna (RGB ROI):** `Mean_R`, `Mean_G`, `Mean_B`.
   - **4 Fitur Tekstur (GLCM Grayscale ROI, 4 sudut):** `GLCM_Contrast`, `GLCM_Correlation`, `GLCM_Energy`, `GLCM_Homogeneity`.
4. **Klasifikasi & Explainability:** Normalisasi `StandardScaler`, pelatihan **XGBoost Tuned** (`GridSearchCV` + *5-Fold Stratified Cross-Validation*), dan interpretasi kontribusi fitur menggunakan **SHAP**.

## Ringkasan Hasil Simulasi (2.000 Citra Seimbang, 400 Data Uji)
- **Baseline Decision Tree (7 Fitur PCD):** Akurasi `79,00%`, Macro F1 `0,7903`
- **XGBoost Tuned (6 Fitur Warna Global, Tanpa Segmentasi & GLCM):** Akurasi `70,25%`, Macro F1 `0,6999`, ROC-AUC `0,9162`
- **XGBoost Tuned (Pipeline PCD — Masked-Only GLCM):** Akurasi **`86,00%`**, Macro F1 **`0,8588`**, ROC-AUC **`0,9686`**
- **5-Fold Stratified Cross-Validation:** **`83,94% ± 1,21%`**

## Menjalankan Aplikasi Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Menjalankan Unit Test
```bash
python -m unittest discover -s tests -v
```
