"""
Modul pengolahan citra menggunakan OpenCV (cv2).
Digunakan secara konsisten pada tahap preprocessing inferensi website
maupun pelatihan model MobileNetV2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np


def read_image_unicode(image_path: Path) -> np.ndarray:
    """Membaca gambar dengan aman pada path Windows yang mungkin mengandung spasi/unicode."""
    file_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("File tidak dapat dibaca sebagai gambar yang valid (JPG/JPEG/PNG).")
    return image_bgr


def save_image_unicode(image_bgr: np.ndarray, output_path: Path) -> None:
    """Menyimpan gambar OpenCV dengan aman pada path Windows."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower() or ".jpg"
    success, encoded = cv2.imencode(ext, image_bgr)
    if not success:
        raise IOError(f"Gagal menyimpan gambar ke {output_path}")
    encoded.tofile(str(output_path))


def apply_clahe_rgb(image_rgb: np.ndarray, clip_limit: float = 1.5, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Menerapkan CLAHE (Contrast Limited Adaptive Histogram Equalization) pada kanal
    luminance (L) ruang warna LAB untuk memperjelas tekstur permukaan enamel dan lesi karies.
    """
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)


def analyze_image_quality(image_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Menganalisis metrik kualitas foto gigi menggunakan OpenCV:
    - Resolusi (lebar x tinggi)
    - Ketajaman (Laplacian variance)
    - Tingkat pencahayaan (rata-rata intensitas grayscale)
    """
    height, width = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Estimasi ketajaman (blur detection) dengan Laplacian Variance
    sharpness_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Estimasi kecerahan rata-rata (0 - 255)
    brightness_score = float(np.mean(gray))

    warnings = []
    if min(width, height) < 160:
        warnings.append("Resolusi gambar relatif rendah (<160px); hasil identifikasi lebih optimal dengan foto beresolusi lebih tinggi.")
    if sharpness_score < 45.0:
        warnings.append("Gambar terdeteksi agak kabur (blur). Pastikan fokus kamera tepat pada permukaan gigi.")
    if brightness_score < 55.0:
        warnings.append("Pencahayaan gambar cenderung gelap. Gunakan pencahayaan yang cukup saat memotret gigi.")
    elif brightness_score > 225.0:
        warnings.append("Gambar terlalu terang (overexposed) sehingga detail permukaan enamel berkurang.")

    if not warnings:
        quality_status = "Baik"
        quality_note = "Kualitas citra memadai untuk diproses oleh model MobileNetV2."
    else:
        quality_status = "Perlu Perhatian"
        quality_note = " ".join(warnings)

    return {
        "width": int(width),
        "height": int(height),
        "resolution": f"{width} × {height} px",
        "sharpness_score": round(sharpness_score, 2),
        "brightness_score": round(brightness_score, 2),
        "status": quality_status,
        "note": quality_note,
        "warnings": warnings,
    }


def preprocess_dental_image(
    image_path: Path,
    target_size: Tuple[int, int] = (224, 224),
    use_clahe: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Pipeline pengolahan gambar OpenCV untuk MobileNetV2:
    1. Baca citra BGR dan evaluasi metrik kualitas.
    2. Konversi BGR -> RGB.
    3. Pengurangan noise ringan (GaussianBlur 3x3 opsional / terjaga detailnya) & CLAHE.
    4. Resize ke (224, 224).
    5. Normalisasi MobileNetV2 ke rentang [-1, 1] sesuai tf.keras.applications.mobilenet_v2.preprocess_input.

    Returns:
        batch_tensor: np.ndarray shape (1, H, W, 3) float32 rentang [-1, 1]
        original_bgr: np.ndarray gambar asli (BGR)
        quality_metrics: dict hasil analisis kualitas OpenCV
    """
    image_bgr = read_image_unicode(image_path)
    quality_metrics = analyze_image_quality(image_bgr)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    if use_clahe:
        image_rgb = apply_clahe_rgb(image_rgb)

    interpolation = cv2.INTER_AREA if min(image_rgb.shape[:2]) >= target_size[0] else cv2.INTER_CUBIC
    resized_rgb = cv2.resize(image_rgb, target_size, interpolation=interpolation)

    # Normalisasi eksak MobileNetV2: (x / 127.5) - 1.0 -> rentang [-1.0, 1.0]
    normalized = (resized_rgb.astype(np.float32) / 127.5) - 1.0
    batch_tensor = np.expand_dims(normalized, axis=0)

    return batch_tensor, image_bgr, quality_metrics


def create_gradcam_overlay(
    original_bgr: np.ndarray,
    heatmap: np.ndarray,
    output_path: Path,
    alpha: float = 0.42,
) -> Path:
    """
    Menggabungkan heatmap Grad-CAM (nilai 0..1) ke atas gambar asli menggunakan OpenCV
    untuk memperlihatkan area gigi yang paling mempengaruhi keputusan MobileNetV2.
    """
    h, w = original_bgr.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(original_bgr, 1.0 - alpha, heatmap_color, alpha, 0)
    save_image_unicode(overlay, output_path)
    return output_path
