"""
Membangun indeks fitur Deep k-Nearest Neighbors (Deep kNN OOD Detection)
berbasis MobileNetV2 (ImageNet embeddings) untuk memvalidasi apakah gambar
yang diunggah benar-benar citra gigi / rongga mulut, atau gambar non-gigi
(seperti sampah, benda, hewan, pemandangan, dokumen, dsb.).

Referensi metode:
Sun et al. (ICML 2022), "Out-of-Distribution Detection with Deep Nearest Neighbors".

Output:
    models/dental_ood_embeddings.npz
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# Muat Keras 3 (otomatis mendukung TensorFlow maupun backend PyTorch di Windows)
try:
    import keras
except Exception:
    for mod in list(sys.modules.keys()):
        if mod == "keras" or mod.startswith("keras."):
            del sys.modules[mod]
    os.environ["KERAS_BACKEND"] = "torch"
    import keras

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.image_processor import read_image_unicode

DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_NPZ = MODELS_DIR / "dental_ood_embeddings.npz"
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def preprocess_for_embedding(image_path: Path, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """Preprocessing standar MobileNetV2 (tanpa CLAHE agar fitur semantik ImageNet tetap murni)."""
    bgr = read_image_unicode(image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    interp = cv2.INTER_AREA if min(rgb.shape[:2]) >= target_size[0] else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, target_size, interpolation=interp)
    return (resized.astype(np.float32) / 127.5) - 1.0


def build_feature_extractor() -> keras.Model:
    return keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        pooling="avg",
        weights="imagenet",
    )


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    image_paths: List[Path] = []
    group_ids: List[str] = []

    for sub in ("gigi_karies", "gigi_sehat"):
        folder = DATASET_DIR / sub
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                image_paths.append(p)
                group_ids.append(p.stem.split("__roi")[0])

    if len(image_paths) < 20:
        raise RuntimeError(f"Dataset gigi terlalu sedikit ({len(image_paths)} gambar).")

    print(f"Mengekstrak embedding MobileNetV2 untuk {len(image_paths)} gambar gigi asli...")
    X = np.stack([preprocess_for_embedding(p) for p in image_paths], axis=0)

    extractor = build_feature_extractor()
    raw_emb = extractor.predict(X, batch_size=32, verbose=1)
    emb = l2_normalize(np.asarray(raw_emb, dtype=np.float32))

    # Hitung distribusi skor kemiripan Leave-One-Group-Out (LOGO) top-5 cosine similarity
    # pada seluruh gambar gigi asli (mengabaikan diri sendiri & pasangan ROI-nya)
    sim_matrix = emb @ emb.T
    k = 5
    logo_scores = []
    for i in range(len(image_paths)):
        gid = group_ids[i]
        row = sim_matrix[i].copy()
        for j in range(len(image_paths)):
            if group_ids[j] == gid:
                row[j] = -1.0
        top_k = np.sort(row)[-k:]
        logo_scores.append(float(np.mean(top_k)))

    logo_scores_np = np.asarray(logo_scores, dtype=np.float32)
    p01 = float(np.percentile(logo_scores_np, 1))
    p02 = float(np.percentile(logo_scores_np, 2))
    p05 = float(np.percentile(logo_scores_np, 5))
    med = float(np.median(logo_scores_np))
    mn = float(np.min(logo_scores_np))

    # Ambang batas (threshold) ilmiah berbasis persentil bawah citra gigi asli
    # Dibatasi minimal 0.50 agar gambar non-gigi (sampah/benda/dokumen) tertolak tegas.
    threshold = round(max(0.50, min(0.58, p02)), 4)

    print("\n=== Distribusi Top-5 Cosine Similarity Citra Gigi Asli (Leave-One-Group-Out) ===")
    print(f"  Min      : {mn:.4f}")
    print(f"  P1 (1%)  : {p01:.4f}")
    print(f"  P2 (2%)  : {p02:.4f}")
    print(f"  P5 (5%)  : {p05:.4f}")
    print(f"  Median   : {med:.4f}")
    print(f"  Threshold: {threshold:.4f} (k={k})")

    np.savez_compressed(
        str(OUTPUT_NPZ),
        embeddings=emb.astype(np.float16),
        threshold=np.array([threshold], dtype=np.float32),
        top_k=np.array([k], dtype=np.int32),
        stats=np.array([mn, p01, p02, p05, med], dtype=np.float32),
    )

    # Catat ke model_metadata.json bila ada
    meta_path = MODELS_DIR / "model_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["ood_validator"] = {
            "method": "Deep kNN Cosine Similarity (MobileNetV2 ImageNet Embeddings)",
            "reference_images": len(image_paths),
            "top_k": k,
            "threshold": threshold,
            "median_dental_similarity": round(med, 4),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[OK] Indeks OOD tersimpan di: {OUTPUT_NPZ} ({OUTPUT_NPZ.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
