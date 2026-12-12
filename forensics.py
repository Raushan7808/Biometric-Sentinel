"""
forensics.py - Advanced Biometric & Media Forensics Engine
Performs 2D Fast Fourier Transform (FFT) spectrum analysis, Moire grid detection,
color gamut distribution, and generates visual frequency heatmaps.
"""

import cv2
import numpy as np


class ForensicsEngine:
    @staticmethod
    def generate_fft_spectrum_image(face_crop: np.ndarray, target_size: int = 256) -> tuple[np.ndarray, float]:
        """
        Computes 2D FFT magnitude spectrum and creates a colorized heatmap visualization.
        Returns:
            heatmap_bgr: 2D FFT heatmap image for UI visualization.
            moire_ratio: High-frequency energy ratio indicating screen/print artifacts.
        """
        if face_crop is None or face_crop.size == 0:
            blank = np.zeros((target_size, target_size, 3), dtype=np.uint8)
            return blank, 0.0

        # Resize to standard power-of-2 size for fast FFT
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (target_size, target_size))

        # 2D Fast Fourier Transform
        f = np.fft.fft2(resized.astype(np.float32))
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)

        # Logarithmic scaling for human visibility
        log_magnitude = np.log(magnitude + 1.0)
        norm_magnitude = cv2.normalize(log_magnitude, None, 0, 255, cv2.NORM_MINMAX)
        norm_magnitude = norm_magnitude.astype(np.uint8)

        # Generate JET heatmap for UI
        heatmap_bgr = cv2.applyColorMap(norm_magnitude, cv2.COLORMAP_JET)

        # Calculate high-frequency energy ratio
        center = target_size // 2
        y, x = np.ogrid[:target_size, :target_size]
        dist = np.sqrt((x - center) ** 2 + (y - center) ** 2)

        low_mask = dist < (target_size * 0.12)
        high_mask = (dist >= (target_size * 0.20)) & (dist < (target_size * 0.45))

        low_energy = np.sum(magnitude[low_mask]) + 1e-6
        high_energy = np.sum(magnitude[high_mask])
        moire_ratio = float(high_energy / low_energy)

        return heatmap_bgr, moire_ratio

    @staticmethod
    def analyze_chrominance_skin(face_crop: np.ndarray) -> tuple[float, bool]:
        """
        Analyzes YCrCb skin chrominance variance.
        Displays and screens emit narrow RGB peaks, causing abnormal Cr/Cb dispersion.
        """
        if face_crop is None or face_crop.size == 0:
            return 0.0, False

        ycrcb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]

        # Natural human skin values in YCrCb: Cr in [133, 173], Cb in [77, 127]
        skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
        total_pixels = face_crop.shape[0] * face_crop.shape[1]
        skin_pixel_ratio = float(np.sum(skin_mask) / max(1, total_pixels))

        # If skin pixel ratio is very low on a detected face, it points to screen backlight distortion
        is_atypical = skin_pixel_ratio < 0.25
        return skin_pixel_ratio, is_atypical

    @staticmethod
    def compute_laplacian_sharpness(face_crop: np.ndarray) -> float:
        """Computes variance of the Laplacian to evaluate focal blur and screen pixelation."""
        if face_crop is None or face_crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
