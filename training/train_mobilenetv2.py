"""
Script Pelatihan Lokal Model MobileNetV2 untuk Klasifikasi Kondisi Gigi
(Gigi Sehat vs Gigi Karies / Berlubang) dengan Preprocessing OpenCV & Keras 3.

Mendukung backend TensorFlow maupun PyTorch (KERAS_BACKEND=torch) secara otomatis
sehingga menghasilkan file standar 'models/mobilenetv2_dental_caries.keras'.

Struktur folder dataset yang dibutuhkan:
    dataset/
    ├── gigi_karies/   (*.jpg, *.jpeg, *.png)
    └── gigi_sehat/    (*.jpg, *.jpeg, *.png)

Contoh menjalankan dari terminal VS Code:
    python training/train_mobilenetv2.py --dataset dataset --epochs-stage1 12 --epochs-stage2 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

# Import Keras 3 (otomatis fallback ke torch bila DLL TensorFlow diblokir Windows Smart App Control)
try:
    import keras
except Exception:
    for mod in list(sys.modules.keys()):
        if mod == "keras" or mod.startswith("keras."):
            del sys.modules[mod]
    os.environ["KERAS_BACKEND"] = "torch"
    import keras

# Pastikan root project ada pada sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.image_processor import apply_clahe_rgb, read_image_unicode

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASS_MAP = {
    "gigi_karies": 0,
    "gigi_sehat": 1,
}
DISPLAY_LABELS = ["Gigi Karies", "Gigi Sehat"]


def collect_dataset_paths(dataset_dir: Path) -> Tuple[List[Path], List[int]]:
    """Mengumpulkan seluruh path gambar gigi sehat dan gigi karies dari folder dataset."""
    image_paths: List[Path] = []
    labels: List[int] = []

    for folder_name, class_idx in CLASS_MAP.items():
        class_dir = dataset_dir / folder_name
        if not class_dir.exists():
            raise FileNotFoundError(
                f"Folder kelas '{class_dir}' tidak ditemukan. "
                "Pastikan struktur dataset berisi folder 'gigi_karies' dan 'gigi_sehat'."
            )
        files = [
            p
            for p in sorted(class_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        ]
        print(f"  - Kelas '{folder_name}' (label={class_idx}): {len(files)} gambar")
        for fpath in files:
            image_paths.append(fpath)
            labels.append(class_idx)

    if len(image_paths) < 20:
        raise ValueError(
            f"Jumlah gambar dataset terlalu sedikit ({len(image_paths)} gambar). "
            "Sediakan minimal 20 gambar untuk pelatihan yang valid."
        )

    counts = {cls: labels.count(idx) for cls, idx in CLASS_MAP.items()}
    if any(c < 10 for c in counts.values()):
        raise ValueError(
            f"Setiap kelas minimal membutuhkan 10 gambar untuk split train/val/test. Distribusi saat ini: {counts}"
        )

    return image_paths, labels


def load_and_preprocess_images(
    image_paths: List[Path],
    img_size: Tuple[int, int] = (224, 224),
    use_clahe: bool = True,
) -> np.ndarray:
    """Memproses gambar dengan pipeline OpenCV yang identik dengan tahap inferensi website."""
    processed = []
    for path in image_paths:
        bgr = read_image_unicode(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if use_clahe:
            rgb = apply_clahe_rgb(rgb)
        interp = cv2.INTER_AREA if min(rgb.shape[:2]) >= img_size[0] else cv2.INTER_CUBIC
        resized = cv2.resize(rgb, img_size, interpolation=interp)
        normalized = (resized.astype(np.float32) / 127.5) - 1.0
        processed.append(normalized)
    return np.asarray(processed, dtype=np.float32)


class DentalSequence(keras.utils.PyDataset):
    """Generator batch dengan augmentasi OpenCV ringan untuk data latih."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        batch_size: int = 16,
        augment: bool = False,
        shuffle: bool = False,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(images))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.images) / self.batch_size))

    def _augment_one(self, img: np.ndarray) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]

        # Horizontal flip
        if self.rng.random() < 0.5:
            out = cv2.flip(out, 1)

        # Rotasi & zoom/crop acak agar fokus pada tekstur enamel & lesi gigi, bukan frame/latar
        angle = float(self.rng.uniform(-15.0, 15.0))
        scale = float(self.rng.uniform(0.92, 1.22))
        tx = float(self.rng.uniform(-0.06 * w, 0.06 * w))
        ty = float(self.rng.uniform(-0.06 * h, 0.06 * h))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

        # Color / White-Balance & HSV jitter agar model tidak bias terhadap warna kamera/gusi
        rgb_u8 = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + float(self.rng.uniform(-8.0, 8.0))) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(self.rng.uniform(0.75, 1.25)), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(self.rng.uniform(0.82, 1.18)), 0, 255)
        rgb_aug = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        out = (rgb_aug.astype(np.float32) / 127.5) - 1.0
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        batch_ids = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        batch_x = self.images[batch_ids]
        batch_y = self.labels[batch_ids]
        if self.augment:
            batch_x = np.stack([self._augment_one(im) for im in batch_x], axis=0)
        return batch_x, batch_y

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


def build_mobilenetv2_model(img_size: Tuple[int, int] = (224, 224)) -> Tuple[keras.Model, keras.Model]:
    """Membangun arsitektur Transfer Learning MobileNetV2 untuk klasifikasi 2 kelas."""
    base_model = keras.applications.MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(img_size[0], img_size[1], 3), name="dental_input")
    x = base_model(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = keras.layers.BatchNormalization(name="head_bn")(x)
    x = keras.layers.Dropout(0.35, name="head_dropout_1")(x)
    x = keras.layers.Dense(128, activation="relu", name="head_dense")(x)
    x = keras.layers.Dropout(0.25, name="head_dropout_2")(x)
    outputs = keras.layers.Dense(2, activation="softmax", name="dental_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Dental_Caries")
    return model, base_model


def plot_training_history(h1: Dict[str, List[float]], h2: Dict[str, List[float]], save_path: Path) -> None:
    acc = h1.get("accuracy", []) + h2.get("accuracy", [])
    val_acc = h1.get("val_accuracy", []) + h2.get("val_accuracy", [])
    loss = h1.get("loss", []) + h2.get("loss", [])
    val_loss = h1.get("val_loss", []) + h2.get("val_loss", [])
    split_epoch = len(h1.get("accuracy", []))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(acc, label="Train Accuracy", color="#0EA5E9", linewidth=2)
    axes[0].plot(val_acc, label="Val Accuracy", color="#14B8A6", linewidth=2)
    if split_epoch > 0 and len(h2.get("accuracy", [])) > 0:
        axes[0].axvline(split_epoch - 1, color="#64748B", linestyle="--", label="Mulai Fine-Tuning")
    axes[0].set_title("Akurasi Pelatihan MobileNetV2")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(loss, label="Train Loss", color="#0EA5E9", linewidth=2)
    axes[1].plot(val_loss, label="Val Loss", color="#F97316", linewidth=2)
    if split_epoch > 0 and len(h2.get("loss", [])) > 0:
        axes[1].axvline(split_epoch - 1, color="#64748B", linestyle="--", label="Mulai Fine-Tuning")
    axes[1].set_title("Loss Pelatihan MobileNetV2")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Crossentropy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(DISPLAY_LABELS)),
        yticks=np.arange(len(DISPLAY_LABELS)),
        xticklabels=DISPLAY_LABELS,
        yticklabels=DISPLAY_LABELS,
        title="Confusion Matrix — Test Set",
        ylabel="Label Sebenarnya",
        xlabel="Label Prediksi MobileNetV2",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0F172A",
                fontsize=13,
                fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def get_group_id(path: Path) -> str:
    """Mengelompokkan gambar asli & crop ROI (__roi) pada grup yang sama agar tidak terjadi data leakage."""
    stem = path.stem
    return stem.split("__roi")[0]


def group_stratified_split(
    paths: List[Path],
    labels: np.ndarray,
    val_ratio: float = 0.12,
    test_ratio: float = 0.13,
    seed: int = 42,
) -> Tuple[List[Path], List[Path], List[Path], np.ndarray, np.ndarray, np.ndarray]:
    """Split train/val/test berbasis grup (StratifiedGroupKFold) agar gambar asli & ROI tidak bocor lintas split."""
    groups = np.array([get_group_id(p) for p in paths])
    sgkf1 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    splits1 = list(sgkf1.split(paths, labels, groups))
    trainval_idx, test_idx = splits1[0]

    trainval_paths = [paths[i] for i in trainval_idx]
    trainval_labels = labels[trainval_idx]
    trainval_groups = groups[trainval_idx]

    sgkf2 = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed + 1)
    splits2 = list(sgkf2.split(trainval_paths, trainval_labels, trainval_groups))
    tr_rel_idx, val_rel_idx = splits2[0]

    train_paths = [trainval_paths[i] for i in tr_rel_idx]
    val_paths = [trainval_paths[i] for i in val_rel_idx]
    test_paths = [paths[i] for i in test_idx]
    return train_paths, val_paths, test_paths, trainval_labels[tr_rel_idx], trainval_labels[val_rel_idx], labels[test_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Training MobileNetV2 untuk Klasifikasi Gigi Sehat vs Karies.")
    parser.add_argument("--dataset", type=str, default="dataset", help="Path folder dataset")
    parser.add_argument("--output-dir", type=str, default="models", help="Folder output model terlatih")
    parser.add_argument("--batch-size", type=int, default=16, help="Ukuran batch")
    parser.add_argument("--epochs-stage1", type=int, default=12, help="Jumlah epoch Tahap 1 (Feature Extraction)")
    parser.add_argument("--epochs-stage2", type=int, default=10, help="Jumlah epoch Tahap 2 (Fine-Tuning)")
    parser.add_argument("--no-clahe", action="store_true", help="Nonaktifkan CLAHE OpenCV")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    img_size = (224, 224)
    use_clahe = not args.no_clahe

    print("=" * 70)
    print("  PELATIHAN MODEL MOBILENETV2 — KLASIFIKASI GIGI SEHAT VS KARIES")
    print("=" * 70)
    print(f"Keras / Backend : Keras {keras.__version__} ({keras.backend.backend()})")
    print(f"Dataset dir     : {dataset_dir.resolve()}")
    print(f"Output dir      : {output_dir.resolve()}")
    print(f"CLAHE OpenCV    : {'Aktif' if use_clahe else 'Nonaktif'}")

    print("\n[1/6] Memindai dataset...")
    all_paths, all_labels = collect_dataset_paths(dataset_dir)
    all_labels_np = np.asarray(all_labels, dtype=np.int32)

    print("\n[2/6] Membagi dataset secara stratified berbasis grup (~75% Train / ~12.5% Val / ~12.5% Test)...")
    train_paths, val_paths, test_paths, y_train, y_val, y_test = group_stratified_split(
        all_paths, all_labels_np, seed=42
    )
    print(f"  Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")

    print("\n[3/6] Melakukan preprocessing citra dengan OpenCV...")
    X_train = load_and_preprocess_images(train_paths, img_size=img_size, use_clahe=use_clahe)
    X_val = load_and_preprocess_images(val_paths, img_size=img_size, use_clahe=use_clahe)
    X_test = load_and_preprocess_images(test_paths, img_size=img_size, use_clahe=use_clahe)

    # One-hot untuk CategoricalCrossentropy + label_smoothing=0.05 agar confidence terkalibrasi baik
    y_train_oh = keras.utils.to_categorical(y_train, num_classes=2)
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=2)

    train_seq = DentalSequence(X_train, y_train_oh, batch_size=args.batch_size, augment=True, shuffle=True)

    weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}
    print(f"  Class Weights: {class_weight}")

    print("\n[4/6] Membangun model MobileNetV2 & melatih Tahap 1 (Feature Extraction)...")
    model, base_model = build_mobilenetv2_model(img_size=img_size)
    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    model_save_path = output_dir / "mobilenetv2_dental_caries.keras"
    callbacks_s1 = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(str(model_save_path), monitor="val_loss", save_best_only=True),
    ]

    hist1 = model.fit(
        train_seq,
        validation_data=(X_val, y_val_oh),
        epochs=args.epochs_stage1,
        class_weight=class_weight,
        callbacks=callbacks_s1,
        verbose=1,
    )

    print("\n[5/6] Melatih Tahap 2 (Fine-Tuning 50 layer terakhir MobileNetV2)...")
    base_model.trainable = True
    for layer in base_model.layers[:-50]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    callbacks_s2 = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        keras.callbacks.ModelCheckpoint(str(model_save_path), monitor="val_loss", save_best_only=True),
    ]

    hist2 = model.fit(
        train_seq,
        validation_data=(X_val, y_val_oh),
        epochs=args.epochs_stage2,
        class_weight=class_weight,
        callbacks=callbacks_s2,
        verbose=1,
    )

    best_model = keras.models.load_model(str(model_save_path), compile=False)

    print("\n[6/6] Mengevaluasi model pada Test Set (dengan TTA flip horizontal)...")
    y_probs_orig = best_model.predict(X_test, batch_size=args.batch_size, verbose=0)
    y_probs_flip = best_model.predict(X_test[:, :, ::-1, :], batch_size=args.batch_size, verbose=0)
    y_probs = 0.5 * (y_probs_orig + y_probs_flip)
    y_pred = np.argmax(y_probs, axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=0, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=0, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=0, zero_division=0))
    try:
        auc = float(roc_auc_score((y_test == 0).astype(int), y_probs[:, 0]))
    except ValueError:
        auc = 0.0

    cm = confusion_matrix(y_test, y_pred)
    print("\nLaporan Klasifikasi (Test Set):")
    print(classification_report(y_test, y_pred, target_names=DISPLAY_LABELS, digits=4))
    print(f"ROC-AUC (Kelas Karies): {auc:.4f}")

    plot_training_history(hist1.history, hist2.history, output_dir / "training_curves.png")
    plot_confusion_matrix(cm, output_dir / "confusion_matrix.png")

    metadata = {
        "architecture": "MobileNetV2 (Transfer Learning + Fine-Tuning)",
        "version": f"mobilenetv2-{datetime.now().strftime('%Y%m%d-%H%M')}",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "preferred_backend": keras.backend.backend(),
        "img_size": list(img_size),
        "use_clahe": use_clahe,
        "use_tta": True,
        "class_indices": CLASS_MAP,
        "dataset_info": {
            "source": "Francesco/cavity-rs0uf (cleaned) + ekacare/IntraOral_Gingivitis_Image_Captioning (healthy intraoral)",
            "total_images": len(all_paths),
            "train_images": len(train_paths),
            "val_images": len(val_paths),
            "test_images": len(test_paths),
            "caries_count": int(np.sum(all_labels_np == 0)),
            "healthy_count": int(np.sum(all_labels_np == 1)),
        },
        "metrics": {
            "test_accuracy": round(acc * 100.0, 2),
            "caries_precision": round(prec * 100.0, 2),
            "caries_recall": round(rec * 100.0, 2),
            "caries_f1_score": round(f1 * 100.0, 2),
            "roc_auc": round(auc * 100.0, 2),
        },
    }

    metadata_path = output_dir / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"  Selesai! Model tersimpan di   : {model_save_path}")
    print(f"  Metadata tersimpan di         : {metadata_path}")
    print(f"  Akurasi Test Set              : {metadata['metrics']['test_accuracy']}%")
    print(f"  F1-Score Kelas Karies         : {metadata['metrics']['caries_f1_score']}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
