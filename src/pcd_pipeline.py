"""Modul pipeline Pengolahan Citra Digital (PCD) untuk klasifikasi kematangan pisang.

Tahapan pipeline:
1. Konversi citra PIL -> BGR uint8 (`pil_to_bgr`)
2. Resizing (100x100) + Penapisan Derau Bilateral Filter (`preprocess_image`)
3. Konversi ruang warna CIE L*a*b* + Segmentasi K-Means (k=2) (`segment_banana_kmeans`)
4. Ekstraksi 3 fitur warna RGB (Mean_R, Mean_G, Mean_B) pada piksel ROI +
   4 fitur tekstur GLCM (Contrast, Correlation, Energy, Homogeneity) pada Grayscale ROI (`extract_pcd_features`)
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from PIL import Image

FEATURE_COLUMNS: list[str] = [
    "Mean_R",
    "Mean_G",
    "Mean_B",
    "GLCM_Contrast",
    "GLCM_Correlation",
    "GLCM_Energy",
    "GLCM_Homogeneity",
]

LEGACY_FEATURE_COLUMNS: list[str] = [
    "Mean_R",
    "Mean_G",
    "Mean_B",
    "Std_R",
    "Std_G",
    "Std_B",
]

GLCM_OFFSETS: list[tuple[int, int]] = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
_LEVELS = np.arange(256, dtype=np.float64)
_DIFF_SQ = (_LEVELS[:, None] - _LEVELS[None, :]) ** 2
_INV_DIFF_SQ = 1.0 / (1.0 + _DIFF_SQ)


def compute_masked_glcm(gray: np.ndarray, mask_bool: np.ndarray) -> tuple[float, float, float, float]:
    """Menghitung Contrast, Correlation, Energy, dan Homogeneity GLCM khusus pada pasangan piksel di dalam mask."""
    h, w = gray.shape
    contrasts, correlations, energies, homogeneities = [], [], [], []

    for dr, dc in GLCM_OFFSETS:
        r1_start = max(0, -dr)
        r1_end = min(h, h - dr)
        c1_start = max(0, -dc)
        c1_end = min(w, w - dc)

        r2_start = r1_start + dr
        r2_end = r1_end + dr
        c2_start = c1_start + dc
        c2_end = c1_end + dc

        valid = mask_bool[r1_start:r1_end, c1_start:c1_end] & mask_bool[r2_start:r2_end, c2_start:c2_end]
        if not np.any(valid):
            continue

        v1 = gray[r1_start:r1_end, c1_start:c1_end][valid].astype(np.int32)
        v2 = gray[r2_start:r2_end, c2_start:c2_end][valid].astype(np.int32)

        idx = v1 * 256 + v2
        cooc = np.bincount(idx, minlength=65536).reshape((256, 256)).astype(np.float64)
        cooc = cooc + cooc.T
        total = cooc.sum()
        if total <= 0:
            continue

        p = cooc / total
        contrasts.append(float(np.sum(p * _DIFF_SQ)))
        homogeneities.append(float(np.sum(p * _INV_DIFF_SQ)))
        energies.append(float(np.sqrt(np.sum(p * p))))

        px = p.sum(axis=1)
        mu = float(np.sum(_LEVELS * px))
        var = float(np.sum(((_LEVELS - mu) ** 2) * px))
        if var > 1e-12:
            centered = _LEVELS - mu
            corr = float(np.sum(p * (centered[:, None] * centered[None, :])) / var)
        else:
            corr = 1.0
        correlations.append(corr)

    if not contrasts:
        return 0.0, 1.0, 1.0, 1.0

    return (
        float(np.mean(contrasts)),
        float(np.mean(correlations)),
        float(np.mean(energies)),
        float(np.mean(homogeneities)),
    )


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Konversi objek PIL Image (RGB, RGBA, atau Grayscale) menjadi array NumPy BGR uint8."""
    rgb_img = pil_image.convert("RGB")
    rgb_arr = np.array(rgb_img, dtype=np.uint8)
    return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)


def preprocess_image(
    img_bgr: np.ndarray,
    size: tuple[int, int] = (100, 100),
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Menyeragamkan dimensi spasial citra dan menerapkan Bilateral Filter."""
    resized = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)
    filtered = cv2.bilateralFilter(resized, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return resized, filtered


def segment_banana_kmeans(
    img_bgr: np.ndarray,
    k: int = 2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mengisolasi objek pisang (ROI) dari latar belakang menggunakan K-Means pada kanal a* dan b* L*a*b*."""
    lab_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    h, w, _ = lab_img.shape

    # Gunakan kanal kromatisitas a* dan b* agar segmentasi lebih tahan terhadap variasi pencahayaan (L*)
    ab_channels = lab_img[:, :, 1:3].reshape((-1, 2)).astype(np.float32)

    cv2.setRNGSeed(random_state)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, _ = cv2.kmeans(
        ab_channels,
        k,
        None,
        criteria,
        attempts=3,
        flags=cv2.KMEANS_PP_CENTERS,
    )
    label_map = labels.reshape((h, w))

    # Tentukan klaster latar belakang sebagai klaster mayoritas pada piksel tepi (border)
    border_pixels = np.concatenate(
        [
            label_map[0, :],
            label_map[-1, :],
            label_map[:, 0],
            label_map[:, -1],
        ]
    )
    bg_label = int(np.bincount(border_pixels).argmax())

    mask = (label_map != bg_label).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    roi_ratio = float(np.mean(mask > 0))
    if roi_ratio < 0.05 or roi_ratio > 0.98:
        mask = np.full((h, w), 255, dtype=np.uint8)

    roi_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
    return lab_img, mask, roi_bgr


def extract_pcd_features(img_bgr: np.ndarray) -> tuple[dict[str, float], dict[str, object]]:
    """Mengekstrak 7 fitur visual PCD (3 Mean RGB ROI + 4 GLCM) beserta citra antara untuk visualisasi."""
    resized_bgr, filtered_bgr = preprocess_image(img_bgr)
    lab_img, mask_u8, roi_bgr = segment_banana_kmeans(filtered_bgr, k=2, random_state=42)

    mask_bool = mask_u8 > 0
    roi_ratio = float(np.mean(mask_bool))

    # 1. Ekstraksi 3 Fitur Warna RGB (Momen Orde Pertama pada piksel ROI)
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    roi_pixels = roi_rgb[mask_bool]
    if roi_pixels.size == 0:
        roi_pixels = roi_rgb.reshape(-1, 3)
    mean_r, mean_g, mean_b = np.mean(roi_pixels, axis=0)

    # 2. Ekstraksi 4 Fitur Tekstur GLCM (Momen Orde Kedua khusus pasangan piksel ROI)
    gray_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    glcm_contrast, glcm_correlation, glcm_energy, glcm_homogeneity = compute_masked_glcm(
        gray_roi, mask_bool
    )

    features: dict[str, float] = {
        "Mean_R": float(mean_r),
        "Mean_G": float(mean_g),
        "Mean_B": float(mean_b),
        "GLCM_Contrast": glcm_contrast,
        "GLCM_Correlation": glcm_correlation,
        "GLCM_Energy": glcm_energy,
        "GLCM_Homogeneity": glcm_homogeneity,
    }
    intermediates: dict[str, object] = {
        "resized_bgr": resized_bgr,
        "filtered_bgr": filtered_bgr,
        "lab": lab_img,
        "mask": mask_u8,
        "roi_bgr": roi_bgr,
        "gray_roi": gray_roi,
        "roi_ratio": roi_ratio,
    }
    return features, intermediates


def extract_legacy_rgb_features(img_bgr: np.ndarray) -> dict[str, float]:
    """Ekstraksi 6 fitur warna global (pipeline ML lama) untuk pembanding ablasi yang adil."""
    resized = cv2.resize(img_bgr, (100, 100), interpolation=cv2.INTER_AREA)
    b_ch, g_ch, r_ch = cv2.split(resized)
    return {
        "Mean_R": float(np.mean(r_ch)),
        "Mean_G": float(np.mean(g_ch)),
        "Mean_B": float(np.mean(b_ch)),
        "Std_R": float(np.std(r_ch)),
        "Std_G": float(np.std(g_ch)),
        "Std_B": float(np.std(b_ch)),
    }


def _compute_mse_psnr(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((ref_bgr.astype(np.float64) - test_bgr.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 0.0, 100.0
    psnr = float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


def evaluate_denoising_psnr(
    sample_images_bgr: list[np.ndarray],
    noise_sigma: float = 15.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Membandingkan nilai rata-rata MSE dan PSNR metode penapisan pada citra berderau Gaussian."""
    rng = np.random.default_rng(seed)
    records: dict[str, dict[str, list[float]]] = {
        "Citra Berderau (Gaussian)": {"mse": [], "psnr": []},
        "Average Filter (5x5)": {"mse": [], "psnr": []},
        "Median Filter (5x5)": {"mse": [], "psnr": []},
        "Bilateral Filter": {"mse": [], "psnr": []},
    }

    for img_bgr in sample_images_bgr:
        ref = cv2.resize(img_bgr, (100, 100), interpolation=cv2.INTER_AREA)
        noise = rng.normal(0.0, noise_sigma, size=ref.shape)
        noisy = np.clip(ref.astype(np.float64) + noise, 0, 255).astype(np.uint8)

        avg_img = cv2.blur(noisy, (5, 5))
        med_img = cv2.medianBlur(noisy, 5)
        bil_img = cv2.bilateralFilter(noisy, d=9, sigmaColor=75, sigmaSpace=75)

        for name, candidate in (
            ("Citra Berderau (Gaussian)", noisy),
            ("Average Filter (5x5)", avg_img),
            ("Median Filter (5x5)", med_img),
            ("Bilateral Filter", bil_img),
        ):
            mse_val, psnr_val = _compute_mse_psnr(ref, candidate)
            records[name]["mse"].append(mse_val)
            records[name]["psnr"].append(psnr_val)

    rows = []
    for method, vals in records.items():
        rows.append(
            {
                "Metode": method,
                "MSE": float(np.mean(vals["mse"])),
                "PSNR (dB)": float(np.mean(vals["psnr"])),
            }
        )
    return pd.DataFrame(rows)
