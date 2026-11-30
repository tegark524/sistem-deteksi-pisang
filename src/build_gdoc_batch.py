"""Pembangkit file JSON batch Google Docs untuk BAB IV dan BAB V berdasarkan hasil simulasi riil."""

from __future__ import annotations

import json
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def _fmt(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}"


def _p(text: str, *, bold: bool = False, italic: bool = False, alignment: str = "JUSTIFIED",
       space_above: float = 0, space_below: float = 6) -> dict:
    return {
        "op": "append",
        "text": text,
        "font_family": "Times New Roman",
        "font_size": 12,
        "text_color": "#000000",
        "bold": bold,
        "italic": italic,
        "alignment": alignment,
        "line_spacing": 115,
        "space_above": space_above,
        "space_below": space_below,
    }


def _h(text: str, level: str = "1", *, font_size: int = 12, alignment: str = "START",
       space_above: float = 12, space_below: float = 4) -> dict:
    return {
        "op": "heading",
        "text": text,
        "level": level,
        "font_family": "Times New Roman",
        "font_size": font_size,
        "text_color": "#000000",
        "bold": True,
        "alignment": alignment,
        "space_above": space_above,
        "space_below": space_below,
    }


def _caption(label: str, desc: str) -> dict:
    return {
        "op": "rich-text",
        "alignment": "CENTER",
        "space_above": 2,
        "space_below": 10,
        "runs": [
            {"text": label, "bold": True, "italic": False, "font_family": "Times New Roman", "font_size": 11, "text_color": "#000000"},
            {"text": f" {desc}", "bold": False, "italic": False, "font_family": "Times New Roman", "font_size": 11, "text_color": "#000000"},
        ],
    }


def _table_title(label: str, desc: str) -> dict:
    return {
        "op": "rich-text",
        "alignment": "START",
        "space_above": 8,
        "space_below": 3,
        "runs": [
            {"text": label, "bold": True, "italic": False, "font_family": "Times New Roman", "font_size": 11, "text_color": "#000000"},
            {"text": f" {desc}", "bold": True, "italic": False, "font_family": "Times New Roman", "font_size": 11, "text_color": "#000000"},
        ],
    }


def _table(table_data: list[list[str]]) -> dict:
    return {
        "op": "insert-table",
        "table_data": table_data,
        "table_header_bold": True,
        "table_header_bg_color": "#E8EEF5",
        "table_header_text_color": "#000000",
        "table_font_family": "Times New Roman",
        "table_font_size": 10,
        "table_border_color": "#444444",
        "table_border_width": 0.5,
    }


def _numbered_item(prefix: str, body: str) -> dict:
    return {
        "op": "rich-text",
        "alignment": "JUSTIFIED",
        "indent_start": 18,
        "indent_first_line": 18,
        "space_above": 0,
        "space_below": 4,
        "runs": [
            {"text": f"{prefix} ", "bold": True, "italic": False, "font_family": "Times New Roman", "font_size": 12, "text_color": "#000000"},
            {"text": body, "bold": False, "italic": False, "font_family": "Times New Roman", "font_size": 12, "text_color": "#000000"},
        ],
    }


def build_batch(delete_start: int | None = None, delete_end: int | None = None) -> list[dict]:
    with open(os.path.join(OUTPUT_DIR, "metrics_summary.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    with open(os.path.join(OUTPUT_DIR, "shap_importance.json"), encoding="utf-8") as f:
        shap_meta = json.load(f)

    psnr_df = pd.read_csv(os.path.join(OUTPUT_DIR, "psnr_comparison.csv"))
    seg_df = pd.read_csv(os.path.join(OUTPUT_DIR, "segmentation_stats.csv"))
    raw_scaled_df = pd.read_csv(os.path.join(OUTPUT_DIR, "sample_raw_vs_scaled.csv"))
    means_df = pd.read_csv(os.path.join(OUTPUT_DIR, "feature_means_per_class.csv"))
    comp_df = pd.read_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"))
    cv_df = pd.read_csv(os.path.join(OUTPUT_DIR, "cv_folds.csv"))
    rep_df = pd.read_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"))

    psnr_map = {row["Metode"]: row for _, row in psnr_df.iterrows()}
    noisy_psnr = float(psnr_map["Citra Berderau (Gaussian)"]["PSNR (dB)"])
    bil_psnr = float(psnr_map["Bilateral Filter"]["PSNR (dB)"])
    avg_psnr = float(psnr_map["Average Filter (5x5)"]["PSNR (dB)"])
    med_psnr = float(psnr_map["Median Filter (5x5)"]["PSNR (dB)"])

    pcd = metrics["pcd_xgb"]
    base = metrics["baseline_dt"]
    leg = metrics["legacy_xgb"]
    raw_counts = metrics["raw_class_counts"]
    best_params = metrics["best_params_pcd"]

    acc_pcd = pcd["accuracy"] * 100.0
    acc_base = base["accuracy"] * 100.0
    acc_leg = leg["accuracy"] * 100.0
    gain_vs_base = acc_pcd - acc_base
    gain_vs_leg = acc_pcd - acc_leg
    cv_mean = pcd["cv_mean"] * 100.0
    cv_std = pcd["cv_std"] * 100.0
    auc_pcd = pcd["roc_auc_ovr"]

    rep_map = {r["Kelas"].lower(): r for r in pcd["classification_report"]}
    sorted_classes = sorted(pcd["classification_report"], key=lambda x: x["F1-Score"], reverse=True)
    best_cls = sorted_classes[0]
    worst_cls = sorted_classes[-1]

    global_shap = list(shap_meta["global_mean_abs_shap"].items())
    top1_feat, top1_val = global_shap[0]
    top2_feat, top2_val = global_shap[1]
    top3_feat, top3_val = global_shap[2]
    dom_color = shap_meta["dominant_color_unripe"]
    dom_tex = shap_meta["dominant_texture_rotten"]

    roi_min_avg = float(seg_df["Rata-rata ROI (%)"].min())
    roi_max_avg = float(seg_df["Rata-rata ROI (%)"].max())

    ops: list[dict] = []
    if delete_start is not None and delete_end is not None and delete_end > delete_start:
        ops.append({"op": "delete-range", "start": delete_start, "end": delete_end})

    ops.append({
        "op": "set-default-style",
        "font_family": "Times New Roman",
        "font_size": 12,
        "text_color": "#000000",
        "alignment": "JUSTIFIED",
        "line_spacing": 115,
    })

    # =========================================================================
    # 4.1 Hasil Pra-pemrosesan dan Restorasi Citra
    # =========================================================================
    ops.append(_h("4.1 Hasil Pra-pemrosesan dan Restorasi Citra", "1"))
    ops.append(_p(
        f"Tahap pra-pemrosesan diawali dengan penyeragaman resolusi seluruh 2.000 citra pisang (masing-masing 500 citra untuk kelas Unripe, Ripe, Overripe, dan Rotten hasil penyeimbangan dari distribusi awal dataset Kaggle: Unripe {raw_counts['unripe']} citra, Ripe {raw_counts['ripe']} citra, Overripe {raw_counts['overripe']} citra, dan Rotten {raw_counts['rotten']} citra) ke dimensi 100 × 100 piksel dalam format kanal BGR. Penyeragaman ini mempercepat komputasi ekstraksi fitur sekaligus menjaga proporsi visual permukaan buah. Untuk menguji ketahanan tahap restorasi citra terhadap gangguan sensorik, dilakukan pengujian injeksi derau Gaussian (sigma = 15) pada 40 citra uji terstratifikasi (10 citra per kelas) dan dibandingkan nilai Mean Squared Error (MSE) serta Peak Signal-to-Noise Ratio (PSNR) antara metode Average Filter, Median Filter, dan Bilateral Filter."
    ))

    ops.append(_table_title("Tabel 4.1", "Perbandingan Nilai MSE dan PSNR Metode Penapisan Derau Gaussian (40 Citra Uji)"))
    t41 = [["Metode Penapisan", "Rata-rata MSE", "Rata-rata PSNR (dB)"]]
    for _, row in psnr_df.iterrows():
        t41.append([str(row["Metode"]), f"{row['MSE']:.2f}", f"{row['PSNR (dB)']:.2f}"])
    ops.append(_table(t41))

    ops.append(_p(
        f"Berdasarkan Tabel 4.1, citra yang mengalami derau Gaussian memiliki nilai PSNR rata-rata sebesar {noisy_psnr:.2f} dB. Penerapan Bilateral Filter berhasil meningkatkan kualitas citra secara signifikan menjadi {bil_psnr:.2f} dB, mengungguli Average Filter ({avg_psnr:.2f} dB) maupun Median Filter ({med_psnr:.2f} dB). Keunggulan Bilateral Filter terletak pada mekanisme pembobotan ganda berdasarkan kedekatan spasial dan kesamaan intensitas fotometrik, sehingga derau pada permukaan kulit pisang dapat ditekan tanpa mengaburkan batas tepi objek maupun detail bercak nekrotik. Perbandingan hasil restorasi citra tersebut disajikan secara visual pada Gambar 4.1."
    ))
    ops.append(_caption("Gambar 4.1", "Perbandingan Visual Citra Asli, Berderau Gaussian, dan Hasil Penapisan Bilateral Filter"))

    # =========================================================================
    # 4.2 Hasil Segmentasi Citra dan Isolasi Objek (Region of Interest)
    # =========================================================================
    ops.append(_h("4.2 Hasil Segmentasi Citra dan Isolasi Objek (Region of Interest)", "1"))
    ops.append(_p(
        "Setelah proses penapisan derau, citra dikonversi dari ruang warna BGR menuju CIE L*a*b* untuk memisahkan komponen pencahayaan (L*) dari informasi kromatisitas warna (a* dan b*). Algoritma K-Means Clustering (k = 2) diterapkan khusus pada kanal a* dan b* guna memisahkan piksel buah pisang (Region of Interest / ROI) dari piksel latar belakang, dilanjutkan operasi morfologi penutupan dan pembukaan untuk merapikan tepi masker biner. Ringkasan proporsi luas area ROI yang berhasil diisolasi pada masing-masing kelas kematangan disajikan pada Tabel 4.2."
    ))

    ops.append(_table_title("Tabel 4.2", "Statistik Proporsi Area Region of Interest (ROI) Hasil Segmentasi K-Means per Kelas"))
    t42 = [["Kelas Kematangan", "Jumlah Citra", "Rata-rata ROI (%)", "Std ROI (%)", "Rentang Min–Maks (%)"]]
    for _, row in seg_df.iterrows():
        t42.append([
            str(row["Kelas"]),
            str(int(row["Jumlah Citra"])),
            f"{row['Rata-rata ROI (%)']:.2f}%",
            f"{row['Std ROI (%)']:.2f}%",
            f"{row['Min ROI (%)']:.2f}% – {row['Max ROI (%)']:.2f}%",
        ])
    ops.append(_table(t42))

    ops.append(_p(
        f"Hasil pada Tabel 4.2 menunjukkan bahwa segmentasi K-Means pada kanal kromatisitas L*a*b* mampu mengisolasi area objek pisang secara konsisten di kisaran rata-rata {roi_min_avg:.2f}%–{roi_max_avg:.2f}% dari total luas piksel citra. Pembuangan area latar belakang memastikan nilai rata-rata kanal warna dan tekstur pada tahap berikutnya hanya merepresentasikan kulit buah pisang, bukan warna meja atau latar foto. Contoh visualisasi proses segmentasi mulai dari citra terfilter, ruang warna L*a*b*, binary mask, hingga objek ROI terisolasi untuk keempat fase kematangan pisang ditunjukkan pada Gambar 4.2."
    ))
    ops.append(_caption("Gambar 4.2", "Hasil Segmentasi K-Means pada Ruang Warna L*a*b* untuk Empat Kelas Kematangan Pisang"))

    # =========================================================================
    # 4.3 Analisis Hasil Ekstraksi Fitur Citra (Momen Warna dan Tekstur)
    # =========================================================================
    ops.append(_h("4.3 Analisis Hasil Ekstraksi Fitur Citra (Momen Warna dan Tekstur)", "1"))
    ops.append(_p(
        "Sebanyak 2.000 citra yang telah tersegmentasi diekstraksi menjadi 7 fitur visual numerik yang terdiri atas 3 fitur warna momen orde pertama (Mean_R, Mean_G, Mean_B pada piksel ROI) dan 4 fitur tekstur momen orde kedua berbasis Gray Level Co-occurrence Matrix (GLCM_Contrast, GLCM_Correlation, GLCM_Energy, dan GLCM_Homogeneity pada citra keabuan ROI dengan rata-rata empat sudut 0°, 45°, 90°, dan 135°). Dataset tabular kemudian dibagi menggunakan Stratified Random Sampling menjadi 1.600 data latih (80%) dan 400 data uji (20%), lalu dinormalisasi menggunakan StandardScaler agar seluruh fitur berada pada skala standar (rata-rata 0 dan simpangan baku 1). Tabel 4.3 memperlihatkan transformasi nilai salah satu sampel kelas Rotten sebelum dan sesudah proses scaling."
    ))

    ops.append(_table_title("Tabel 4.3", "Sampel Data Fitur Sebelum (Raw) dan Sesudah Normalisasi (StandardScaler)"))
    t43 = [["Fitur", "Sampel Data Asli (Raw)", "Sampel Ter-scale (StandardScaler)"]]
    for _, row in raw_scaled_df.iterrows():
        t43.append([str(row["Fitur"]), str(row["Sampel Asli (Raw)"]), str(row["Sampel Ter-scale (StandardScaler)"])])
    ops.append(_table(t43))

    ops.append(_p(
        "Untuk mengamati perbedaan karakteristik visual antar-tingkat kematangan secara kuantitatif, Tabel 4.4 menyajikan nilai rata-rata ketujuh fitur warna RGB dan tekstur GLCM pada masing-masing kelas."
    ))

    ops.append(_table_title("Tabel 4.4", "Rata-rata Nilai Tujuh Fitur Warna RGB dan Tekstur GLCM per Kelas Kematangan"))
    t44 = [["Kelas", "Mean_R", "Mean_G", "Mean_B", "Contrast", "Correlation", "Energy", "Homogeneity"]]
    for _, row in means_df.iterrows():
        t44.append([
            str(row["Kelas"]),
            f"{row['Mean_R_mean']:.2f}",
            f"{row['Mean_G_mean']:.2f}",
            f"{row['Mean_B_mean']:.2f}",
            f"{row['GLCM_Contrast_mean']:.2f}",
            f"{row['GLCM_Correlation_mean']:.4f}",
            f"{row['GLCM_Energy_mean']:.4f}",
            f"{row['GLCM_Homogeneity_mean']:.4f}",
        ])
    ops.append(_table(t44))

    means_map = {str(r["Kelas"]).lower(): r for _, r in means_df.iterrows()}
    r_ripe = means_map["ripe"]
    r_unripe = means_map["unripe"]
    r_over = means_map["overripe"]
    r_rot = means_map["rotten"]

    ops.append(_p(
        f"Berdasarkan Tabel 4.4 (dengan ekstraksi GLCM masked-only yang murni menghitung pasangan piksel di dalam ROI tanpa piksel latar belakang), kelas Ripe menampilkan intensitas warna paling tinggi (Mean_R = {r_ripe['Mean_R_mean']:.2f}; Mean_G = {r_ripe['Mean_G_mean']:.2f}) disertai GLCM_Energy tertinggi ({r_ripe['GLCM_Energy_mean']:.4f}). Sebaliknya, kelas Unripe secara khas menunjukkan nilai Mean_G ({r_unripe['Mean_G_mean']:.2f}) lebih tinggi daripada Mean_R ({r_unripe['Mean_R_mean']:.2f}) serta GLCM_Contrast terendah ({r_unripe['GLCM_Contrast_mean']:.2f}) dan GLCM_Correlation tertinggi ({r_unripe['GLCM_Correlation_mean']:.4f}) karena warna hijau klorofil dan permukaan yang relatif mulus. Memasuki fase Overripe, intensitas seluruh kanal warna menurun paling rendah (Mean_R = {r_over['Mean_R_mean']:.2f}; Mean_G = {r_over['Mean_G_mean']:.2f}; Mean_B = {r_over['Mean_B_mean']:.2f}) seiring penggelapan kulit, sedangkan kelas Rotten memperlihatkan GLCM_Contrast tertinggi ({r_rot['GLCM_Contrast_mean']:.2f}) serta GLCM_Energy terendah ({r_rot['GLCM_Energy_mean']:.4f}) akibat kekasaran pola bercak nekrotik. Hubungan antar-fitur selanjutnya dianalisis melalui matriks korelasi Pearson; ditemukan korelasi linier positif yang kuat antar-kanal warna RGB serta hubungan terbalik antara GLCM_Contrast dan GLCM_Homogeneity, namun arsitektur berbasis pohon keputusan seperti XGBoost mampu memisahkan kombinasi fitur tersebut tanpa memerlukan reduksi dimensi tambahan. Matriks korelasi tujuh fitur visual hasil ekstraksi dapat diamati pada Gambar 4.3."
    ))
    ops.append(_caption("Gambar 4.3", "Heatmap Matriks Korelasi Tujuh Fitur Visual (RGB ROI dan GLCM)"))

    # =========================================================================
    # 4.4 Evaluasi Kinerja Model Klasifikasi Berbasis Fitur Visual
    # =========================================================================
    ops.append(_h("4.4 Evaluasi Kinerja Model Klasifikasi Berbasis Fitur Visual", "1"))

    ops.append(_h("4.4.1 Perbandingan dengan Baseline dan Model Tanpa Segmentasi/GLCM", "2"))
    ops.append(_p(
        "Pengujian dilakukan pada 400 data uji yang identik untuk membandingkan tiga skenario model: (1) Baseline Decision Tree dengan 7 fitur PCD, (2) XGBoost Tuned berbasis 6 fitur warna global tanpa segmentasi maupun GLCM (studi ablasi), serta (3) XGBoost Tuned berbasis rangkaian lengkap PCD (Bilateral Filter, K-Means L*a*b*, 3 Mean RGB ROI, dan 4 fitur tekstur GLCM) dengan optimasi GridSearchCV."
    ))

    ops.append(_table_title("Tabel 4.5", "Perbandingan Kinerja Model Klasifikasi pada Data Uji (400 Citra)"))
    t45 = [["Model", "Akurasi", "F1-Score Macro", "Konfigurasi / Keterangan"]]
    for _, row in comp_df.iterrows():
        t45.append([str(row["Model"]), str(row["Akurasi"]), str(row["F1-Score Macro"]), str(row["Keterangan"])])
    ops.append(_table(t45))

    ops.append(_p(
        f"Tabel 4.5 membuktikan bahwa model usulan XGBoost Tuned dengan pipeline PCD mencapai akurasi tertinggi sebesar {acc_pcd:.2f}% dan Macro F1-Score {pcd['macro_f1']:.4f} dengan konfigurasi optimal learning_rate = {best_params['learning_rate']}, max_depth = {best_params['max_depth']}, dan n_estimators = {best_params['n_estimators']}. Kinerja ini meningkat sebesar {gain_vs_base:+.2f} poin persentase dibandingkan Baseline Decision Tree ({acc_base:.2f}%) dan unggul sebesar {gain_vs_leg:+.2f} poin persentase dibandingkan XGBoost tanpa segmentasi L*a*b* dan fitur GLCM ({acc_leg:.2f}%), yang menegaskan kontribusi nyata isolasi ROI dan fitur tekstur terhadap ketepatan klasifikasi."
    ))

    ops.append(_h("4.4.2 Stabilitas Model (5-Fold Stratified Cross-Validation)", "2"))
    ops.append(_p(
        "Untuk memastikan model XGBoost PCD tidak mengalami overfitting pada partisi data tertentu, dilakukan validasi silang 5-lipatan terstratifikasi (5-Fold Stratified Cross-Validation) pada 1.600 data latih. Hasil akurasi pada setiap fold disajikan pada Tabel 4.6."
    ))

    ops.append(_table_title("Tabel 4.6", "Hasil Akurasi Stratified 5-Fold Cross-Validation Model XGBoost PCD"))
    t46 = [["Iterasi (Fold)", "Akurasi Validasi (%)"]]
    for _, row in cv_df.iterrows():
        t46.append([str(row["Iterasi (Fold)"]), str(row["Akurasi (%)"])])
    ops.append(_table(t46))

    ops.append(_p(
        f"Rata-rata akurasi validasi silang mencapai {cv_mean:.2f}% dengan simpangan baku yang rendah sebesar ±{cv_std:.2f}%. Konsistensi skor antar-fold tersebut mengonfirmasi bahwa kombinasi fitur warna RGB ROI dan tekstur GLCM menghasilkan generalisasi model yang stabil di berbagai subset data latih."
    ))

    ops.append(_h("4.4.3 Analisis Detail Klasifikasi", "2"))
    ops.append(_p(
        "Evaluasi rinci tiap kelas dilakukan menggunakan Confusion Matrix dan Classification Report pada 400 data uji (100 citra per kelas) untuk mengidentifikasi pola kesalahan prediksi antar-tingkat kematangan. Visualisasi Confusion Matrix model XGBoost Tuned pada data uji ditunjukkan pada Gambar 4.4."
    ))
    ops.append(_caption("Gambar 4.4", "Confusion Matrix Model XGBoost Tuned (Pipeline PCD)"))

    ops.append(_table_title("Tabel 4.7", "Laporan Klasifikasi (Classification Report) pada Data Uji per Kelas"))
    t47 = [["Kelas Kematangan", "Precision", "Recall", "F1-Score", "Support"]]
    for _, row in rep_df.iterrows():
        t47.append([
            str(row["Kelas"]),
            f"{row['Precision']:.4f}",
            f"{row['Recall']:.4f}",
            f"{row['F1-Score']:.4f}",
            str(int(row["Support"])),
        ])
    ops.append(_table(t47))

    ops.append(_p(
        f"Berdasarkan Gambar 4.4 dan Tabel 4.7, performa terbaik diperoleh pada kelas {best_cls['Kelas']} dengan Precision {best_cls['Precision']:.4f}, Recall {best_cls['Recall']:.4f}, dan F1-Score {best_cls['F1-Score']:.4f}, karena karakteristik warna dan homogenitas permukaannya relatif kontras dibandingkan fase lain. Sebaliknya, tantangan utama masih muncul pada kelas {worst_cls['Kelas']} (F1-Score {worst_cls['F1-Score']:.4f}), terutama akibat kemiripan spektrum warna kuning-kecokelatan dan sebaran bercak pada fase transisi antara Ripe, Overripe, dan Rotten. Meskipun demikian, nilai skor ROC-AUC (One-vs-Rest) mencapai {auc_pcd:.4f}, yang menunjukkan bahwa secara probabilistik model memiliki daya pisah antar-kelas yang sangat baik."
    ))

    # =========================================================================
    # 4.5 Interpretasi Fitur Visual Menggunakan SHAP (Explainable AI)
    # =========================================================================
    ops.append(_h("4.5 Interpretasi Fitur Visual Menggunakan SHAP (Explainable AI)", "1"))
    ops.append(_p(
        f"Untuk menjawab kebutuhan transparansi model dan memverifikasi kontribusi fisik setiap fitur pengolahan citra, diterapkan metode SHAP TreeExplainer pada 400 data uji. Hasil pemeringkatan rata-rata nilai absolut SHAP global menunjukkan bahwa tiga fitur paling berpengaruh secara keseluruhan adalah {top1_feat} ({top1_val:.4f}), diikuti oleh {top2_feat} ({top2_val:.4f}) dan {top3_feat} ({top3_val:.4f}). Visualisasi kontribusi global ketujuh fitur terhadap keluaran prediksi model disajikan pada Gambar 4.5."
    ))
    ops.append(_caption("Gambar 4.5", "SHAP Summary Plot Kontribusi Tujuh Fitur Visual (RGB ROI dan GLCM)"))

    ops.append(_p(
        f"Penelusuran lebih lanjut dilakukan menggunakan SHAP Dependence Plot untuk menguji perilaku fitur warna dan fitur tekstur secara terpisah. Untuk fitur warna, {dom_color} teridentifikasi sebagai fitur warna paling berpengaruh pada kelas Unripe. Pada grafik ketergantungan terlihat pola linier negatif yang tegas: semakin rendah nilai {dom_color} (nilai ter-scale negatif), semakin tinggi nilai SHAP positif yang mendorong prediksi ke kelas Unripe—selaras dengan dominasi pigmen hijau dibanding komponen merah pada pisang mentah. Pola ketergantungan nilai {dom_color} untuk mendeteksi kelas Unripe ditunjukkan pada Gambar 4.6."
    ))
    ops.append(_caption("Gambar 4.6", f"SHAP Dependence Plot Fitur Warna Dominan ({dom_color}) pada Kelas Unripe"))

    ops.append(_p(
        f"Sementara itu, untuk fitur tekstur GLCM pada pendeteksian pembusukan, {dom_tex} tercatat sebagai fitur tekstur dengan kontribusi terbesar pada kelas Rotten. Grafik ketergantungan memperlihatkan tren naik yang tegas: semakin tinggi nilai {dom_tex} (positif setelah standardisasi), semakin tinggi nilai SHAP positif yang mendorong prediksi ke kelas Rotten, memvalidasi secara empiris bahwa kekasaran dan kontras lokal bercak nekrotik pada kulit pisang menjadi indikator utama pembusukan dibanding fase matang normal. Pola ketergantungan nilai {dom_tex} dalam mengidentifikasi kelas Rotten ditampilkan pada Gambar 4.7."
    ))
    ops.append(_caption("Gambar 4.7", f"SHAP Dependence Plot Fitur Tekstur GLCM Dominan ({dom_tex}) pada Kelas Rotten"))

    # =========================================================================
    # 4.6 Implementasi Sistem Deteksi Kualitas Pisang Berbasis Web
    # =========================================================================
    ops.append(_h("4.6 Implementasi Sistem Deteksi Kualitas Pisang Berbasis Web", "1"))
    ops.append(_p(
        "Model XGBoost PCD terbaik beserta objek StandardScaler dan LabelEncoder disimpan ke dalam berkas final_model_pisang_pcd.pkl dan diintegrasikan ke dalam aplikasi web interaktif menggunakan kerangka kerja Streamlit. Pipeline inferensi pada aplikasi menggunakan modul yang identik dengan tahap pelatihan (Resize 100 × 100 piksel, Bilateral Filter, Segmentasi K-Means L*a*b*, serta ekstraksi 3 Mean RGB ROI + 4 fitur GLCM) agar tidak terjadi perbedaan prapemrosesan (train-serve skew)."
    ))
    ops.append(_p(
        "Antarmuka aplikasi dirancang menjadi empat tab utama: (1) Tab Home yang memaparkan arsitektur pipeline PCD dan ringkasan metrik performa aktif, (2) Tab Prediksi & Pipeline PCD yang memungkinkan pengguna mengunggah citra pisang (JPG/PNG), melihat empat tahap visualisasi pemrosesan citra secara langsung beserta nilai ketujuh fitur dan grafik RGB, serta mengunduh laporan hasil analisis berformat TXT, (3) Tab Performa Model yang menampilkan metrik akurasi, 5-Fold CV, ROC-AUC, dan Confusion Matrix, serta (4) Tab Explainability (SHAP) yang menyajikan plot interpretasi model. Tampilan antarmuka web sistem deteksi kematangan pisang berbasis kerangka kerja Streamlit ditunjukkan pada Gambar 4.8."
    ))
    ops.append(_caption("Gambar 4.8", "Tampilan Antarmuka Web Streamlit Sistem Deteksi Kematangan Pisang Berbasis PCD"))

    # =========================================================================
    # BAB V: KESIMPULAN DAN SARAN
    # =========================================================================
    ops.append(_h("BAB V\u000bKESIMPULAN DAN SARAN", "TITLE", font_size=14, alignment="CENTER", space_above=18, space_below=8))

    ops.append(_h("5.1 Kesimpulan", "1"))
    ops.append(_p(
        "Berdasarkan seluruh rangkaian eksperimen pengolahan citra digital, pemodelan klasifikasi, dan analisis interpretabilitas yang telah dilakukan, diperoleh kesimpulan sebagai berikut:"
    ))
    ops.append(_numbered_item(
        "1.",
        f"Penerapan Bilateral Filter pada tahap pra-pemrosesan terbukti efektif mereduksi derau Gaussian dengan meningkatkan rata-rata PSNR dari {noisy_psnr:.2f} dB menjadi {bil_psnr:.2f} dB (lebih tinggi dibanding Average Filter sebesar {avg_psnr:.2f} dB dan Median Filter sebesar {med_psnr:.2f} dB) sekaligus mempertahankan ketajaman tepi objek. Segmentasi K-Means Clustering (k = 2) pada kanal kromatisitas a* dan b* ruang warna CIE L*a*b* juga berhasil mengisolasi area objek pisang (ROI) dari latar belakang dengan cakupan rata-rata {roi_min_avg:.2f}%–{roi_max_avg:.2f}% per kelas."
    ))
    ops.append(_numbered_item(
        "2.",
        "Ekstraksi 7 fitur visual yang menggabungkan 3 momen warna orde pertama (Mean_R, Mean_G, Mean_B pada ROI) dan 4 momen tekstur orde kedua GLCM (Contrast, Correlation, Energy, Homogeneity) berhasil merepresentasikan transisi fisikokimia kulit pisang, mulai dari karakter warna fase mentah dan matang hingga ketidakseragaman tekstur bercak pada fase lewat matang dan busuk."
    ))
    ops.append(_numbered_item(
        "3.",
        f"Algoritma XGBoost Tuned berbasis pipeline PCD mencapai akurasi uji sebesar {acc_pcd:.2f}%, Macro F1-Score {pcd['macro_f1']:.4f}, serta skor ROC-AUC (OvR) {auc_pcd:.4f}, meningkat {gain_vs_base:+.2f}% dibandingkan Baseline Decision Tree ({acc_base:.2f}%) dan unggul {gain_vs_leg:+.2f}% dibandingkan XGBoost tanpa segmentasi L*a*b* dan tekstur GLCM ({acc_leg:.2f}%). Validasi 5-Fold Stratified Cross-Validation menghasilkan rata-rata akurasi {cv_mean:.2f}% ± {cv_std:.2f}% yang menunjukkan kestabilan model."
    ))
    ops.append(_numbered_item(
        "4.",
        f"Analisis SHAP memberikan transparansi keputusan model dengan mengonfirmasi bahwa {top1_feat}, {top2_feat}, dan {top3_feat} merupakan prediktor global paling dominan, dengan {dom_color} berperan penting pada identifikasi warna kelas Unripe dan {dom_tex} berkontribusi dalam mendeteksi pola kerusakan permukaan pada kelas Rotten. Seluruh pipeline juga telah berhasil dikemas menjadi purwarupa web Streamlit yang mudah dioperasikan."
    ))

    ops.append(_h("5.2 Saran", "1"))
    ops.append(_p(
        "Untuk pengembangan penelitian selanjutnya guna mengatasi keterbatasan yang teramati selama eksperimen, disarankan beberapa langkah berikut:"
    ))
    ops.append(_numbered_item(
        "1.",
        f"Mengatasi tumpang tindih klasifikasi pada fase transisi (terutama kelas {worst_cls['Kelas']} dengan F1-Score {worst_cls['F1-Score']:.4f}) dengan menambahkan fitur statistik warna pada ruang warna CIE L*a*b* atau HSV serta menghitung GLCM pada beberapa jarak piksel (multi-distance) dan skema kuantisasi tingkat keabuan yang lebih adaptif."
    ))
    ops.append(_numbered_item(
        "2.",
        "Mengembangkan teknik segmentasi yang lebih adaptif (seperti kombinasi K-Means dengan GrabCut atau pemangkasan kontur morfologis lanjutan) untuk menangani citra dengan latar belakang yang memiliki warna mirip kulit pisang atau bayangan tajam."
    ))
    ops.append(_numbered_item(
        "3.",
        "Melakukan pembandingan langsung terhadap arsitektur Deep Learning ringan (seperti MobileNetV3 atau EfficientNetB0) pada dataset yang sama untuk mengukur trade-off antara akurasi, ukuran model, dan latensi inferensi pada perangkat berspesifikasi rendah."
    ))
    ops.append(_numbered_item(
        "4.",
        "Menguji purwarupa aplikasi pada citra akuisisi kamera langsung di kondisi pencahayaan pasar atau kebun nyata serta mengeksplorasi integrasi perangkat lunak ke platform mobile."
    ))

    return ops


def main() -> None:
    import sys
    del_start = int(sys.argv[1]) if len(sys.argv) > 2 else None
    del_end = int(sys.argv[2]) if len(sys.argv) > 2 else None
    ops = build_batch(del_start, del_end)
    out_path = os.path.join(OUTPUT_DIR, "bab4_5_batch.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ops, f, indent=2, ensure_ascii=False)
    print(f"Batch JSON berhasil ditulis ke {out_path} ({len(ops)} operasi).", flush=True)


if __name__ == "__main__":
    main()
