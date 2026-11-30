"""Skrip eksperimen end-to-end untuk simulasi pipeline PCD klasifikasi kematangan pisang.

Menjalankan:
1. Akuisisi & balancing dataset Kaggle `atrithakar/banana-classification` (500 citra/kelas)
2. Evaluasi Penapisan Derau (Bilateral vs Median vs Average Filter) dengan metrik MSE & PSNR
3. Evaluasi Segmentasi K-Means Clustering pada ruang warna CIE L*a*b*
4. Ekstraksi 7 fitur PCD (3 Mean RGB ROI + 4 GLCM) & 6 fitur legacy (ablasi)
5. Pelatihan & evaluasi Baseline Decision Tree, XGBoost Legacy, dan XGBoost Tuned PCD (5-Fold Stratified CV)
6. Interpretasi model dengan SHAP (Summary Plot + Dependence Plot Warna & Tekstur)
"""

from __future__ import annotations

import json
import os
import random
from glob import glob

import cv2
import joblib
import kagglehub
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.pcd_pipeline import (
    FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
    evaluate_denoising_psnr,
    extract_legacy_rgb_features,
    extract_pcd_features,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(BASE_DIR, "final_model_pisang_pcd.pkl")
SEED = 42
TARGET_PER_CLASS = 500
CLASS_ORDER = ["unripe", "ripe", "overripe", "rotten"]


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def detect_train_folder(raw_path: str) -> str:
    input_folder = raw_path
    subfolders = [f.path for f in os.scandir(raw_path) if f.is_dir()]
    if len(subfolders) == 1:
        input_folder = subfolders[0]
    for candidate in ("train", "TRAIN"):
        p = os.path.join(input_folder, candidate)
        if os.path.isdir(p):
            return p
    return input_folder


def collect_balanced_dataset(train_folder: str) -> tuple[dict[str, int], list[tuple[str, str]]]:
    rng = random.Random(SEED)
    raw_counts: dict[str, int] = {}
    balanced_items: list[tuple[str, str]] = []

    available_dirs = {
        d.lower(): os.path.join(train_folder, d)
        for d in sorted(os.listdir(train_folder))
        if os.path.isdir(os.path.join(train_folder, d)) and not d.startswith(".")
    }

    for cls_name in CLASS_ORDER:
        cls_path = available_dirs.get(cls_name)
        if not cls_path:
            raise FileNotFoundError(f"Kelas '{cls_name}' tidak ditemukan di {train_folder}")
        images = sorted(
            [
                x
                for x in glob(os.path.join(cls_path, "*.*"))
                if x.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
        )
        raw_counts[cls_name] = len(images)
        if len(images) >= TARGET_PER_CLASS:
            selected = rng.sample(images, TARGET_PER_CLASS)
        else:
            selected = list(images)
            while len(selected) < TARGET_PER_CLASS:
                selected.append(rng.choice(images))
        for p in selected:
            balanced_items.append((p, cls_name))

    return raw_counts, balanced_items


def save_fig_4_1_denoising(sample_bgr: np.ndarray, psnr_df: pd.DataFrame) -> None:
    ref = cv2.resize(sample_bgr, (100, 100), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(SEED)
    noisy = np.clip(ref.astype(np.float64) + rng.normal(0.0, 15.0, size=ref.shape), 0, 255).astype(np.uint8)
    avg_img = cv2.blur(noisy, (5, 5))
    bil_img = cv2.bilateralFilter(noisy, d=9, sigmaColor=75, sigmaSpace=75)

    psnr_map = dict(zip(psnr_df["Metode"], psnr_df["PSNR (dB)"]))
    panels = [
        (cv2.cvtColor(ref, cv2.COLOR_BGR2RGB), "Citra Asli (100×100)"),
        (
            cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB),
            f"Berderau Gaussian\n(PSNR: {psnr_map['Citra Berderau (Gaussian)']:.2f} dB)",
        ),
        (
            cv2.cvtColor(avg_img, cv2.COLOR_BGR2RGB),
            f"Average Filter (5×5)\n(PSNR: {psnr_map['Average Filter (5x5)']:.2f} dB)",
        ),
        (
            cv2.cvtColor(bil_img, cv2.COLOR_BGR2RGB),
            f"Bilateral Filter\n(PSNR: {psnr_map['Bilateral Filter']:.2f} dB)",
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (img_rgb, title) in zip(axes, panels):
        ax.imshow(img_rgb)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.suptitle("Perbandingan Restorasi Citra Menggunakan Penapisan Derau Spasial", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_4_1_bilateral_filter.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_fig_4_2_segmentation(sample_by_class: dict[str, dict[str, object]]) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(12, 11.5))
    col_titles = [
        "Citra Asli (Filtered)",
        "Ruang Warna CIE L*a*b*",
        "Binary Mask (K-Means k=2)",
        "Objek ROI Terisolasi",
    ]
    for row_idx, cls_name in enumerate(CLASS_ORDER):
        inter = sample_by_class[cls_name]
        orig_rgb = cv2.cvtColor(inter["filtered_bgr"], cv2.COLOR_BGR2RGB)
        lab_vis = cv2.cvtColor(inter["lab"], cv2.COLOR_BGR2RGB)
        mask = inter["mask"]
        roi_rgb = cv2.cvtColor(inter["roi_bgr"], cv2.COLOR_BGR2RGB)

        imgs = [orig_rgb, lab_vis, mask, roi_rgb]
        for col_idx, im in enumerate(imgs):
            ax = axes[row_idx, col_idx]
            if col_idx == 2:
                ax.imshow(im, cmap="gray")
            else:
                ax.imshow(im)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10.5, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(cls_name.capitalize(), fontsize=10.5, fontweight="bold", rotation=90, labelpad=8)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")

    plt.suptitle("Segmentasi K-Means Clustering pada Ruang Warna CIE L*a*b* (4 Kelas)", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_4_2_kmeans_segmentation.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def _extract_bright_item(path_cls: tuple[str, str]) -> list[float] | None:
    path, _ = path_cls
    img = cv2.imread(path)
    if img is None:
        return None
    bright = cv2.convertScaleAbs(img, alpha=1.30, beta=12)
    f_bright, _ = extract_pcd_features(bright)
    return [f_bright[c] for c in FEATURE_COLUMNS]


def extract_shap_per_class(shap_values: object, n_classes: int) -> list[np.ndarray]:
    if isinstance(shap_values, list):
        return [np.asarray(sv) for sv in shap_values]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return [arr[:, :, c] for c in range(n_classes)]
    raise ValueError(f"Format shap_values tidak dikenali: shape={arr.shape}")


def main() -> None:
    set_seeds(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    local_data_dir = os.path.join(BASE_DIR, "data", "banana_classification")
    if os.path.isdir(local_data_dir):
        print(f"1. Menggunakan dataset lokal dari {local_data_dir}...", flush=True)
        raw_path = local_data_dir
    else:
        print("1. Mengunduh dataset Kaggle atrithakar/banana-classification...", flush=True)
        raw_path = kagglehub.dataset_download("atrithakar/banana-classification")
    train_folder = detect_train_folder(raw_path)
    print(f"   Folder train: {train_folder}", flush=True)

    raw_counts, balanced_items = collect_balanced_dataset(train_folder)
    print(f"   Distribusi awal: {raw_counts}", flush=True)
    print(f"   Total seimbang: {len(balanced_items)} citra ({TARGET_PER_CLASS}/kelas)", flush=True)

    # Pilih 10 sampel/kelas untuk uji PSNR (40 citra terstratifikasi)
    psnr_samples: list[np.ndarray] = []
    first_samples_bgr: dict[str, np.ndarray] = {}
    for cls_name in CLASS_ORDER:
        cls_paths = [p for p, lbl in balanced_items if lbl == cls_name][:10]
        for idx, p in enumerate(cls_paths):
            img = cv2.imread(p)
            if img is not None:
                psnr_samples.append(img)
                if cls_name not in first_samples_bgr and idx == 0:
                    first_samples_bgr[cls_name] = img

    print("2. Mengevaluasi penapisan derau (PSNR & MSE)...", flush=True)
    psnr_df = evaluate_denoising_psnr(psnr_samples, noise_sigma=15.0, seed=SEED)
    psnr_df.to_csv(os.path.join(OUTPUT_DIR, "psnr_comparison.csv"), index=False)
    save_fig_4_1_denoising(first_samples_bgr["ripe"], psnr_df)
    print(psnr_df.to_string(index=False), flush=True)

    print("3. Mengekstrak 7 fitur PCD & 6 fitur legacy untuk 2.000 citra secara paralel...", flush=True)

    def _process_single_image(item: tuple[str, str]):
        path, cls_name = item
        img = cv2.imread(path)
        if img is None:
            return None
        pcd_feats, inter = extract_pcd_features(img)
        leg_feats = extract_legacy_rgb_features(img)
        return cls_name, pcd_feats, leg_feats, float(inter["roi_ratio"]), inter

    results = joblib.Parallel(n_jobs=-1, prefer="threads")(
        joblib.delayed(_process_single_image)(item) for item in balanced_items
    )

    pcd_rows: list[dict[str, float]] = []
    legacy_rows: list[dict[str, float]] = []
    labels: list[str] = []
    roi_ratios_by_class: dict[str, list[float]] = {c: [] for c in CLASS_ORDER}
    seg_examples: dict[str, dict[str, object]] = {}

    for res in results:
        if res is None:
            continue
        cls_name, pcd_feats, leg_feats, roi_ratio, inter = res
        pcd_rows.append(pcd_feats)
        legacy_rows.append(leg_feats)
        labels.append(cls_name)
        roi_ratios_by_class[cls_name].append(roi_ratio)
        if cls_name not in seg_examples:
            seg_examples[cls_name] = inter

    print(f"   Ekstraksi selesai untuk {len(labels)} citra.", flush=True)

    save_fig_4_2_segmentation(seg_examples)

    seg_stats_rows = []
    for cls_name in CLASS_ORDER:
        vals = np.array(roi_ratios_by_class[cls_name]) * 100.0
        seg_stats_rows.append(
            {
                "Kelas": cls_name.capitalize(),
                "Jumlah Citra": len(vals),
                "Rata-rata ROI (%)": float(np.mean(vals)),
                "Std ROI (%)": float(np.std(vals)),
                "Min ROI (%)": float(np.min(vals)),
                "Max ROI (%)": float(np.max(vals)),
            }
        )
    seg_stats_df = pd.DataFrame(seg_stats_rows)
    seg_stats_df.to_csv(os.path.join(OUTPUT_DIR, "segmentation_stats.csv"), index=False)

    df_pcd = pd.DataFrame(pcd_rows, columns=FEATURE_COLUMNS)
    df_pcd["Label"] = labels
    df_pcd.to_csv(os.path.join(OUTPUT_DIR, "banana_pcd_features.csv"), index=False)

    df_legacy = pd.DataFrame(legacy_rows, columns=LEGACY_FEATURE_COLUMNS)

    # Ekstrak juga fitur brightness-augmented (+30% kecerahan) untuk Skenario B (hanya dipakai pada data latih)
    bright_results = joblib.Parallel(n_jobs=-1, prefer="threads")(
        joblib.delayed(_extract_bright_item)(item) for item in balanced_items
    )
    df_pcd_bright = pd.DataFrame(
        [r for r in bright_results if r is not None], columns=FEATURE_COLUMNS
    )

    # Split terstratifikasi 80/20 (identik untuk pipeline PCD & legacy)
    le = LabelEncoder()
    y_encoded = le.fit_transform(df_pcd["Label"])
    indices = np.arange(len(df_pcd))
    idx_train, idx_test, y_train, y_test = train_test_split(
        indices, y_encoded, test_size=0.2, random_state=SEED, stratify=y_encoded
    )

    X_pcd = df_pcd[FEATURE_COLUMNS]
    X_train_pcd = X_pcd.iloc[idx_train]
    X_test_pcd = X_pcd.iloc[idx_test]

    scaler_pcd = StandardScaler()
    X_train_pcd_scaled = scaler_pcd.fit_transform(X_train_pcd)
    X_test_pcd_scaled = scaler_pcd.transform(X_test_pcd)

    # Sampel raw vs scaled (kelas rotten)
    rotten_test_mask = y_test == int(le.transform(["rotten"])[0])
    rotten_pos = int(np.where(rotten_test_mask)[0][0])
    sample_raw_row = X_test_pcd.iloc[rotten_pos]
    sample_scaled_row = X_test_pcd_scaled[rotten_pos]
    sample_compare_df = pd.DataFrame(
        {
            "Fitur": FEATURE_COLUMNS + ["Label"],
            "Sampel Asli (Raw)": [f"{sample_raw_row[col]:.4f}" for col in FEATURE_COLUMNS] + ["rotten"],
            "Sampel Ter-scale (StandardScaler)": [f"{val:.4f}" for val in sample_scaled_row]
            + [f"{int(le.transform(['rotten'])[0])} (rotten)"],
        }
    )
    sample_compare_df.to_csv(os.path.join(OUTPUT_DIR, "sample_raw_vs_scaled.csv"), index=False)

    # Rata-rata 7 fitur per kelas
    means_df = df_pcd.groupby("Label")[FEATURE_COLUMNS].agg(["mean", "std"]).reindex(CLASS_ORDER)
    flat_rows = []
    for cls_name in CLASS_ORDER:
        row = {"Kelas": cls_name.capitalize()}
        for col in FEATURE_COLUMNS:
            row[f"{col}_mean"] = float(means_df.loc[cls_name, (col, "mean")])
            row[f"{col}_std"] = float(means_df.loc[cls_name, (col, "std")])
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(os.path.join(OUTPUT_DIR, "feature_means_per_class.csv"), index=False)

    # Heatmap Korelasi 7 fitur
    plt.figure(figsize=(8.5, 6.8))
    corr_mat = pd.DataFrame(X_train_pcd_scaled, columns=FEATURE_COLUMNS).corr()
    sns.heatmap(corr_mat, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, vmin=-1, vmax=1)
    plt.title("Matriks Korelasi Tujuh Fitur Visual (RGB ROI & GLCM)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_4_3_correlation_heatmap.png"), dpi=220, bbox_inches="tight")
    plt.close()

    print("4. Melatih & mengevaluasi model dengan akselerator GPU (CUDA)...", flush=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Model 1: Baseline Decision Tree (7 fitur PCD)
    dt = DecisionTreeClassifier(random_state=SEED)
    dt.fit(X_train_pcd_scaled, y_train)
    y_pred_dt = dt.predict(X_test_pcd_scaled)
    acc_dt = float(accuracy_score(y_test, y_pred_dt))
    f1_dt = float(f1_score(y_test, y_pred_dt, average="macro"))

    # Model 2: XGBoost Tuned - Pipeline Lama (6 fitur warna global)
    X_train_leg = df_legacy.iloc[idx_train]
    X_test_leg = df_legacy.iloc[idx_test]
    scaler_leg = StandardScaler()
    X_train_leg_scaled = scaler_leg.fit_transform(X_train_leg)
    X_test_leg_scaled = scaler_leg.transform(X_test_leg)

    param_grid = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }
    xgb_leg_base = XGBClassifier(
        eval_metric="mlogloss",
        tree_method="hist",
        device="cuda",
        random_state=SEED,
        n_jobs=1,
    )
    grid_leg = GridSearchCV(xgb_leg_base, param_grid, cv=cv, scoring="accuracy", n_jobs=1)
    grid_leg.fit(X_train_leg_scaled, y_train)
    best_leg = grid_leg.best_estimator_
    y_pred_leg = best_leg.predict(X_test_leg_scaled)
    y_proba_leg = best_leg.predict_proba(X_test_leg_scaled)
    acc_leg = float(accuracy_score(y_test, y_pred_leg))
    f1_leg = float(f1_score(y_test, y_pred_leg, average="macro"))
    auc_leg = float(roc_auc_score(y_test, y_proba_leg, multi_class="ovr"))

    # Model 3A: Skenario A - XGBoost Tuned Pipeline PCD Murni (7 fitur RGB ROI + Masked-Only GLCM)
    xgb_pcd_base = XGBClassifier(
        eval_metric="mlogloss",
        tree_method="hist",
        device="cuda",
        random_state=SEED,
        n_jobs=1,
    )
    grid_pcd = GridSearchCV(xgb_pcd_base, param_grid, cv=cv, scoring="accuracy", n_jobs=1)
    grid_pcd.fit(X_train_pcd_scaled, y_train)
    best_pcd_a = grid_pcd.best_estimator_
    y_pred_a = best_pcd_a.predict(X_test_pcd_scaled)
    y_proba_a = best_pcd_a.predict_proba(X_test_pcd_scaled)
    acc_a = float(accuracy_score(y_test, y_pred_a))
    f1_a = float(f1_score(y_test, y_pred_a, average="macro"))
    auc_a = float(roc_auc_score(y_test, y_proba_a, multi_class="ovr"))

    best_idx_a = int(grid_pcd.best_index_)
    fold_scores_a = [
        float(grid_pcd.cv_results_[f"split{k}_test_score"][best_idx_a]) for k in range(5)
    ]

    # Model 3B: Skenario B - Pipeline PCD + Augmentasi Kecerahan (hanya pada Data Latih, bebas leakage)
    X_train_bright = df_pcd_bright.iloc[idx_train]
    fold_scores_b = []
    for tr_sub, val_sub in cv.split(X_train_pcd, y_train):
        X_tr_aug = pd.concat([X_train_pcd.iloc[tr_sub], X_train_bright.iloc[tr_sub]], ignore_index=True)
        y_tr_aug = np.concatenate([y_train[tr_sub], y_train[tr_sub]])
        sc_f = StandardScaler()
        X_tr_aug_s = sc_f.fit_transform(X_tr_aug)
        X_val_s = sc_f.transform(X_train_pcd.iloc[val_sub])
        m_f = XGBClassifier(
            **grid_pcd.best_params_,
            eval_metric="mlogloss",
            tree_method="hist",
            device="cuda",
            random_state=SEED,
            n_jobs=1,
        )
        m_f.fit(X_tr_aug_s, y_tr_aug)
        fold_scores_b.append(float(accuracy_score(y_train[val_sub], m_f.predict(X_val_s))))

    X_train_aug_full = pd.concat([X_train_pcd, X_train_bright], ignore_index=True)
    y_train_aug_full = np.concatenate([y_train, y_train])
    scaler_b = StandardScaler()
    X_train_aug_scaled = scaler_b.fit_transform(X_train_aug_full)
    X_test_b_scaled = scaler_b.transform(X_test_pcd)
    best_pcd_b = XGBClassifier(
        **grid_pcd.best_params_,
        eval_metric="mlogloss",
        tree_method="hist",
        device="cuda",
        random_state=SEED,
        n_jobs=1,
    )
    best_pcd_b.fit(X_train_aug_scaled, y_train_aug_full)
    y_pred_b = best_pcd_b.predict(X_test_b_scaled)
    y_proba_b = best_pcd_b.predict_proba(X_test_b_scaled)
    acc_b = float(accuracy_score(y_test, y_pred_b))
    f1_b = float(f1_score(y_test, y_pred_b, average="macro"))
    auc_b = float(roc_auc_score(y_test, y_proba_b, multi_class="ovr"))

    # Sanity check pada citra pisang kuning cerah berlatar putih (pola 250837.jpg)
    sanity_img = np.full((300, 400, 3), 255, dtype=np.uint8)
    cv2.ellipse(sanity_img, (200, 160), (130, 45), -15, 0, 360, (55, 220, 245), -1)
    cv2.ellipse(sanity_img, (190, 130), (120, 35), -10, 0, 360, (65, 225, 250), -1)
    s_feats, _ = extract_pcd_features(sanity_img)
    s_df = pd.DataFrame([s_feats], columns=FEATURE_COLUMNS)
    probs_s_a = dict(zip(le.classes_, [round(float(x), 4) for x in best_pcd_a.predict_proba(scaler_pcd.transform(s_df))[0]]))
    probs_s_b = dict(zip(le.classes_, [round(float(x), 4) for x in best_pcd_b.predict_proba(scaler_b.transform(s_df))[0]]))
    print(f"\n--- PERBANDINGAN SKENARIO A vs B ---", flush=True)
    print(f"Skenario A (PCD Murni)      : Acc={acc_a*100:.2f}%, F1={f1_a:.4f}, AUC={auc_a:.4f}, CV={np.mean(fold_scores_a)*100:.2f}% | Sanity={probs_s_a}", flush=True)
    print(f"Skenario B (PCD + BrightAug): Acc={acc_b*100:.2f}%, F1={f1_b:.4f}, AUC={auc_b:.4f}, CV={np.mean(fold_scores_b)*100:.2f}% | Sanity={probs_s_b}", flush=True)

    # Pilih model terbaik (prioritas akurasi uji & sanity ripe; Skenario B dipakai jika unggul atau lebih baik di sanity tanpa turun signifikan)
    use_b = (acc_b >= acc_a - 0.005) and (probs_s_b["ripe"] > probs_s_a["ripe"]) and (probs_s_b["ripe"] >= 0.5)
    if use_b or acc_b > acc_a:
        chosen_scenario = "Skenario B (PCD + BrightAug)"
        best_pcd = best_pcd_b
        scaler_final = scaler_b
        X_test_final_scaled = X_test_b_scaled
        y_pred_pcd, y_proba_pcd = y_pred_b, y_proba_b
        acc_pcd, f1_pcd, auc_pcd = acc_b, f1_b, auc_b
        fold_scores = fold_scores_b
    else:
        chosen_scenario = "Skenario A (PCD Murni)"
        best_pcd = best_pcd_a
        scaler_final = scaler_pcd
        X_test_final_scaled = X_test_pcd_scaled
        y_pred_pcd, y_proba_pcd = y_pred_a, y_proba_a
        acc_pcd, f1_pcd, auc_pcd = acc_a, f1_a, auc_a
        fold_scores = fold_scores_a
    print(f"Model terpilih: {chosen_scenario}", flush=True)
    cv_mean = float(np.mean(fold_scores))
    cv_std = float(np.std(fold_scores))

    cv_df = pd.DataFrame(
        {
            "Iterasi (Fold)": [f"Fold {k + 1}" for k in range(5)] + ["Rata-rata ± Std"],
            "Akurasi (%)": [f"{s * 100:.2f}%" for s in fold_scores]
            + [f"{cv_mean * 100:.2f}% ± {cv_std * 100:.2f}%"],
        }
    )
    cv_df.to_csv(os.path.join(OUTPUT_DIR, "cv_folds.csv"), index=False)

    comp_df = pd.DataFrame(
        [
            {
                "Model": "Baseline Decision Tree (7 Fitur PCD)",
                "Akurasi": f"{acc_dt * 100:.2f}%",
                "F1-Score Macro": f"{f1_dt:.4f}",
                "Keterangan": "Parameter Default",
            },
            {
                "Model": "XGBoost Tuned (6 Fitur Warna Global)",
                "Akurasi": f"{acc_leg * 100:.2f}%",
                "F1-Score Macro": f"{f1_leg:.4f}",
                "Keterangan": f"Tuned {grid_leg.best_params_}",
            },
            {
                "Model": "XGBoost Tuned (Pipeline PCD: RGB ROI + GLCM)",
                "Akurasi": f"{acc_pcd * 100:.2f}%",
                "F1-Score Macro": f"{f1_pcd:.4f}",
                "Keterangan": f"Tuned {grid_pcd.best_params_}",
            },
        ]
    )
    comp_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    report_dict = classification_report(y_test, y_pred_pcd, target_names=le.classes_, output_dict=True)
    report_rows = []
    for cls_name in CLASS_ORDER:
        m = report_dict[cls_name]
        report_rows.append(
            {
                "Kelas": cls_name.capitalize(),
                "Precision": round(float(m["precision"]), 4),
                "Recall": round(float(m["recall"]), 4),
                "F1-Score": round(float(m["f1-score"]), 4),
                "Support": int(m["support"]),
            }
        )
    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(os.path.join(OUTPUT_DIR, "classification_report.csv"), index=False)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_pcd)
    plt.figure(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[c.capitalize() for c in le.classes_],
        yticklabels=[c.capitalize() for c in le.classes_],
    )
    plt.title("Confusion Matrix — XGBoost Tuned (Pipeline PCD)", fontsize=12, fontweight="bold")
    plt.xlabel("Prediksi", fontsize=10.5)
    plt.ylabel("Aktual", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_4_4_confusion_matrix.png"), dpi=220, bbox_inches="tight")
    plt.close()

    print("5. Menjalankan analisis SHAP...", flush=True)
    # Pastikan model tersimpan dengan device="cpu" agar kompatibel di Streamlit Cloud (non-GPU)
    best_pcd.set_params(device="cpu")
    explainer = shap.TreeExplainer(best_pcd)
    shap_values = explainer.shap_values(X_test_final_scaled)
    shap_per_class = extract_shap_per_class(shap_values, len(le.classes_))

    # Global mean |SHAP| per fitur & per kelas
    global_abs = np.mean([np.mean(np.abs(sv), axis=0) for sv in shap_per_class], axis=0)
    per_class_abs = {
        str(cls_name): {
            feat: float(np.mean(np.abs(shap_per_class[idx][:, f_idx])))
            for f_idx, feat in enumerate(FEATURE_COLUMNS)
        }
        for idx, cls_name in enumerate(le.classes_)
    }
    global_importance = {
        feat: float(global_abs[f_idx]) for f_idx, feat in enumerate(FEATURE_COLUMNS)
    }
    sorted_global = dict(sorted(global_importance.items(), key=lambda x: x[1], reverse=True))

    # Tentukan fitur warna dominan pada unripe & fitur tekstur dominan pada rotten
    unripe_idx = int(le.transform(["unripe"])[0])
    rotten_idx = int(le.transform(["rotten"])[0])
    color_feats = ["Mean_R", "Mean_G", "Mean_B"]
    texture_feats = ["GLCM_Contrast", "GLCM_Correlation", "GLCM_Energy", "GLCM_Homogeneity"]

    dominant_color_unripe = max(color_feats, key=lambda f: per_class_abs["unripe"][f])
    dominant_texture_rotten = max(texture_feats, key=lambda f: per_class_abs["rotten"][f])

    shap_meta = {
        "global_mean_abs_shap": sorted_global,
        "per_class_mean_abs_shap": per_class_abs,
        "dominant_color_unripe": dominant_color_unripe,
        "dominant_texture_rotten": dominant_texture_rotten,
    }
    with open(os.path.join(OUTPUT_DIR, "shap_importance.json"), "w", encoding="utf-8") as f:
        json.dump(shap_meta, f, indent=2)

    # SHAP Summary Bar Plot (multi-class)
    plt.figure(figsize=(9.5, 5.5))
    shap.summary_plot(
        shap_per_class,
        X_test_final_scaled,
        feature_names=FEATURE_COLUMNS,
        class_names=[str(c).capitalize() for c in le.classes_],
        plot_type="bar",
        show=False,
    )
    plt.title("SHAP Summary Plot — Kontribusi Rata-rata Tujuh Fitur Visual", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_4_5_shap_summary.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # Dependence Plot Warna (unripe)
    plt.figure(figsize=(7.5, 5.0))
    shap.dependence_plot(
        dominant_color_unripe,
        shap_per_class[unripe_idx],
        X_test_final_scaled,
        feature_names=FEATURE_COLUMNS,
        interaction_index=None,
        show=False,
    )
    plt.title(
        f"SHAP Dependence Plot: {dominant_color_unripe} terhadap Kelas Unripe",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_4_6_shap_dependence_color.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # Dependence Plot Tekstur GLCM (rotten)
    plt.figure(figsize=(7.5, 5.0))
    shap.dependence_plot(
        dominant_texture_rotten,
        shap_per_class[rotten_idx],
        X_test_final_scaled,
        feature_names=FEATURE_COLUMNS,
        interaction_index=None,
        show=False,
    )
    plt.title(
        f"SHAP Dependence Plot: {dominant_texture_rotten} terhadap Kelas Rotten",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig_4_7_shap_dependence_texture.png"), dpi=220, bbox_inches="tight")
    plt.close()

    metrics_summary = {
        "raw_class_counts": raw_counts,
        "balanced_total": len(df_pcd),
        "train_size": int(len(idx_train)),
        "test_size": int(len(idx_test)),
        "classes": [str(c) for c in le.classes_],
        "chosen_scenario": chosen_scenario,
        "best_params_pcd": grid_pcd.best_params_,
        "best_params_legacy": grid_leg.best_params_,
        "baseline_dt": {"accuracy": acc_dt, "macro_f1": f1_dt},
        "legacy_xgb": {"accuracy": acc_leg, "macro_f1": f1_leg, "roc_auc_ovr": auc_leg},
        "scenario_a_pcd": {"accuracy": acc_a, "macro_f1": f1_a, "roc_auc_ovr": auc_a, "cv_mean": float(np.mean(fold_scores_a)), "sanity_bright_yellow": probs_s_a},
        "scenario_b_pcd": {"accuracy": acc_b, "macro_f1": f1_b, "roc_auc_ovr": auc_b, "cv_mean": float(np.mean(fold_scores_b)), "sanity_bright_yellow": probs_s_b},
        "pcd_xgb": {
            "accuracy": acc_pcd,
            "macro_f1": f1_pcd,
            "roc_auc_ovr": auc_pcd,
            "cv_folds": fold_scores,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "confusion_matrix": cm.tolist(),
            "classification_report": report_rows,
        },
        "psnr_comparison": psnr_df.to_dict(orient="records"),
        "segmentation_stats": seg_stats_rows,
        "shap_summary": shap_meta,
    }
    with open(os.path.join(OUTPUT_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    joblib.dump(
        {
            "model": best_pcd,
            "scaler": scaler_final,
            "encoder": le,
            "feature_names": FEATURE_COLUMNS,
            "metrics": metrics_summary,
        },
        MODEL_PATH,
    )

    print("\n[DONE] SIMULASI SELESAI!", flush=True)
    print(f"   Baseline DT (7 Fitur PCD): {acc_dt * 100:.2f}% (F1={f1_dt:.4f})", flush=True)
    print(f"   XGBoost Legacy (6 Fitur) : {acc_leg * 100:.2f}% (F1={f1_leg:.4f}, AUC={auc_leg:.4f})", flush=True)
    print(f"   XGBoost PCD (7 Fitur)    : {acc_pcd * 100:.2f}% (F1={f1_pcd:.4f}, AUC={auc_pcd:.4f})", flush=True)
    print(f"   5-Fold Stratified CV PCD : {cv_mean * 100:.2f}% +/- {cv_std * 100:.2f}%", flush=True)
    print(f"   Dominant Color (Unripe)  : {dominant_color_unripe}", flush=True)
    print(f"   Dominant Texture (Rotten): {dominant_texture_rotten}", flush=True)


if __name__ == "__main__":
    main()
