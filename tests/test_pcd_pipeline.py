import unittest
import numpy as np
import cv2
from PIL import Image

from src.pcd_pipeline import (
    FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
    pil_to_bgr,
    preprocess_image,
    segment_banana_kmeans,
    extract_pcd_features,
    extract_legacy_rgb_features,
    evaluate_denoising_psnr,
)


class TestPCDPipeline(unittest.TestCase):
    def _make_synthetic_banana_bgr(self, size=(120, 120)):
        img = np.full((size[1], size[0], 3), 245, dtype=np.uint8)
        center = (size[0] // 2, size[1] // 2)
        axes = (size[0] // 4, size[1] // 3)
        # Yellow banana oval in BGR (B=30, G=210, R=230)
        cv2.ellipse(img, center, axes, 20, 0, 360, (30, 210, 230), -1)
        # Add minor texture/spots
        cv2.circle(img, (center[0] - 5, center[1] - 5), 4, (20, 90, 130), -1)
        cv2.circle(img, (center[0] + 8, center[1] + 6), 3, (15, 70, 110), -1)
        return img

    def test_pil_to_bgr_handles_rgb_rgba_and_grayscale(self):
        rgb_arr = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb_arr[:, :] = [200, 100, 50]  # R=200, G=100, B=50
        pil_rgb = Image.fromarray(rgb_arr, mode="RGB")

        rgba_arr = np.zeros((32, 32, 4), dtype=np.uint8)
        rgba_arr[:, :] = [200, 100, 50, 128]
        pil_rgba = Image.fromarray(rgba_arr, mode="RGBA")

        gray_arr = np.full((32, 32), 120, dtype=np.uint8)
        pil_gray = Image.fromarray(gray_arr, mode="L")

        for im in (pil_rgb, pil_rgba, pil_gray):
            bgr = pil_to_bgr(im)
            self.assertEqual(bgr.shape, (32, 32, 3))
            self.assertEqual(bgr.dtype, np.uint8)

        bgr_rgb = pil_to_bgr(pil_rgb)
        self.assertEqual(tuple(bgr_rgb[0, 0]), (50, 100, 200))

    def test_segment_banana_kmeans_isolates_foreground(self):
        synth = self._make_synthetic_banana_bgr((120, 120))
        resized, filtered = preprocess_image(synth, size=(100, 100))
        self.assertEqual(resized.shape, (100, 100, 3))
        self.assertEqual(filtered.shape, (100, 100, 3))

        lab_img, mask_u8, roi_bgr = segment_banana_kmeans(filtered, k=2, random_state=42)
        self.assertEqual(lab_img.shape, (100, 100, 3))
        self.assertEqual(mask_u8.shape, (100, 100))
        self.assertEqual(roi_bgr.shape, (100, 100, 3))
        roi_ratio = float(np.mean(mask_u8 > 0))
        self.assertGreater(roi_ratio, 0.10)
        self.assertLess(roi_ratio, 0.70)

    def test_extract_pcd_features_returns_7_finite_features(self):
        synth = self._make_synthetic_banana_bgr((120, 120))
        feats, inter = extract_pcd_features(synth)
        self.assertEqual(list(feats.keys()), FEATURE_COLUMNS)
        self.assertEqual(len(feats), 7)
        for k, v in feats.items():
            self.assertTrue(np.isfinite(v), f"Feature {k} not finite: {v}")
        self.assertIn("roi_ratio", inter)
        self.assertIn("mask", inter)

        legacy = extract_legacy_rgb_features(synth)
        self.assertEqual(list(legacy.keys()), LEGACY_FEATURE_COLUMNS)
        self.assertEqual(len(legacy), 6)

    def test_evaluate_denoising_psnr_improves_noisy_image(self):
        synth = self._make_synthetic_banana_bgr((100, 100))
        df = evaluate_denoising_psnr([synth, synth], noise_sigma=15.0, seed=42)
        self.assertIn("Metode", df.columns)
        self.assertIn("PSNR (dB)", df.columns)
        noisy_psnr = float(df.loc[df["Metode"] == "Citra Berderau (Gaussian)", "PSNR (dB)"].iloc[0])
        bilateral_psnr = float(df.loc[df["Metode"] == "Bilateral Filter", "PSNR (dB)"].iloc[0])
        self.assertGreater(bilateral_psnr, noisy_psnr)


    def test_masked_glcm_excludes_background_pixels(self):
        # Pisang kuning seragam mulus di atas latar putih bersih
        smooth_white = np.full((120, 120, 3), 255, dtype=np.uint8)
        cv2.ellipse(smooth_white, (60, 60), (28, 42), 25, 0, 360, (40, 215, 240), -1)

        feats, _ = extract_pcd_features(smooth_white)
        # Tanpa artefak tepi latar belakang 0, permukaan seragam harus punya Contrast sangat rendah
        self.assertLess(feats["GLCM_Contrast"], 35.0)
        self.assertGreater(feats["GLCM_Homogeneity"], 0.70)


if __name__ == "__main__":
    unittest.main()
