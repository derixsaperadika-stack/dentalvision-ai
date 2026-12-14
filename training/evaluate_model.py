"""
Script Evaluasi Model MobileNetV2 Terlatih terhadap Dataset Uji (Gigi Sehat vs Gigi Karies).
Contoh menjalankan:
    python training/evaluate_model.py --model models/mobilenetv2_dental_caries.keras --dataset dataset
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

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

from training.train_mobilenetv2 import (
    DISPLAY_LABELS,
    collect_dataset_paths,
    load_and_preprocess_images,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi model MobileNetV2 Dental Caries.")
    parser.add_argument("--model", type=str, default="models/mobilenetv2_dental_caries.keras", help="Path file model .keras/.h5")
    parser.add_argument("--dataset", type=str, default="dataset", help="Path folder dataset uji")
    parser.add_argument("--no-clahe", action="store_true", help="Nonaktifkan CLAHE OpenCV")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan di {model_path}")

    print(f"Memuat model: {model_path} (Keras {keras.__version__}, backend={keras.backend.backend()})")
    model = keras.models.load_model(str(model_path), compile=False)

    paths, labels = collect_dataset_paths(Path(args.dataset))
    y_true = np.asarray(labels, dtype=np.int32)

    X = load_and_preprocess_images(paths, img_size=(224, 224), use_clahe=not args.no_clahe)
    probs = model.predict(X, batch_size=16, verbose=1)

    if probs.shape[-1] == 1:
        y_pred = (probs[:, 0] >= 0.5).astype(int)
        caries_prob = 1.0 - probs[:, 0]
    else:
        y_pred = np.argmax(probs, axis=1)
        caries_prob = probs[:, 0]

    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=DISPLAY_LABELS, digits=4))
    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_true, y_pred))
    try:
        auc = roc_auc_score((y_true == 0).astype(int), caries_prob)
        print(f"ROC-AUC (Kelas Karies): {auc:.4f}")
    except ValueError:
        pass


if __name__ == "__main__":
    main()
