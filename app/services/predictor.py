"""
Layanan Inferensi AI menggunakan Keras / TensorFlow MobileNetV2.

PRINSIP PENTING (KETENTUAN TUGAS AKHIR):
- Modul ini TIDAK PERNAH menghasilkan prediksi palsu atau data dummy.
- Inferensi hanya berjalan apabila file model terlatih (.keras atau .h5) tersedia
  dan berhasil dimuat oleh Keras / TensorFlow.
- Mendukung Keras 3 multi-backend: menggunakan TensorFlow secara default (Colab/Linux/Windows),
  dan otomatis mendukung backend PyTorch (KERAS_BACKEND=torch) jika kebijakan Windows
  Smart App Control memblokir DLL native TensorFlow, menggunakan file .keras yang sama.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.services.image_processor import create_gradcam_overlay, preprocess_dental_image
from app.services.mobilenetv2_numpy import MobileNetV2ImageNetExtractorNumPy, MobileNetV2NumPyModel

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Error yang dilempar jika model MobileNetV2 terlatih belum tersedia atau belum siap."""


class NotDentalImageError(ValueError):
    """Error yang dilempar jika gambar yang diunggah terdeteksi bukan citra gigi (OOD)."""

    def __init__(self, message: str, similarity_score: float, threshold: float) -> None:
        super().__init__(message)
        self.similarity_score = similarity_score
        self.threshold = threshold


class DentalMobileNetPredictor:
    def __init__(
        self,
        model_path: Path,
        fallback_h5_path: Path,
        metadata_path: Path,
        ood_index_path: Optional[Path] = None,
        default_img_size: Tuple[int, int] = (224, 224),
        default_use_clahe: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.fallback_h5_path = Path(fallback_h5_path)
        self.metadata_path = Path(metadata_path)
        self.ood_index_path = Path(ood_index_path) if ood_index_path else (self.model_path.parent / "dental_ood_embeddings.npz")
        self.img_size = default_img_size
        self.use_clahe = default_use_clahe

        self._keras = None
        self._backend_name: Optional[str] = None
        self._model = None
        self._ood_extractor = None
        self._ood_embeddings: Optional[np.ndarray] = None
        self._ood_threshold: float = 0.58
        self._ood_top_k: int = 5
        self.active_model_file: Optional[Path] = None
        self.metadata: Dict[str, Any] = {}
        self.class_names: List[str] = ["Gigi Karies", "Gigi Sehat"]
        self.caries_index: int = 0
        self.healthy_index: int = 1
        self.load_error: Optional[str] = None
        self.tensorflow_available: bool = False
        self.tensorflow_version: Optional[str] = None

        self.load_model()

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def _resolve_model_file(self) -> Optional[Path]:
        if self.model_path.exists() and self.model_path.is_file():
            return self.model_path
        if self.fallback_h5_path.exists() and self.fallback_h5_path.is_file():
            return self.fallback_h5_path
        models_dir = self.model_path.parent
        if models_dir.exists():
            for ext in ("*.keras", "*.h5"):
                matches = sorted(models_dir.glob(ext))
                if matches:
                    return matches[0]
        return None

    def _load_metadata(self) -> None:
        self.metadata = {}
        if not self.metadata_path.exists():
            return
        try:
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

            if "img_size" in self.metadata and len(self.metadata["img_size"]) == 2:
                self.img_size = (int(self.metadata["img_size"][0]), int(self.metadata["img_size"][1]))
            if "use_clahe" in self.metadata:
                self.use_clahe = bool(self.metadata["use_clahe"])

            class_indices = self.metadata.get("class_indices")
            if isinstance(class_indices, dict) and len(class_indices) == 2:
                inv = {int(v): str(k) for k, v in class_indices.items()}
                self.class_names = [inv.get(0, "Gigi Karies"), inv.get(1, "Gigi Sehat")]
                for idx, name in inv.items():
                    lowered = name.lower()
                    if any(tok in lowered for tok in ("karies", "caries", "cavity", "berlubang", "decay")):
                        self.caries_index = idx
                    elif any(tok in lowered for tok in ("sehat", "healthy", "normal")):
                        self.healthy_index = idx
                if self.caries_index == self.healthy_index:
                    self.caries_index, self.healthy_index = 0, 1
        except Exception as exc:
            logger.warning("Gagal membaca model_metadata.json: %s", exc)

    def _init_keras_runtime(self) -> bool:
        """
        Memuat Keras 3 runtime.
        Jika KERAS_BACKEND belum ditentukan dan metadata/lingkungan menunjukkan backend torch
        tersedia atau TensorFlow diblokir Application Control, Keras 3 tetap memuat model .keras
        MobileNetV2 secara penuh tanpa prediksi palsu.
        """
        if self._keras is not None:
            return True

        preferred_backend = os.environ.get("KERAS_BACKEND") or self.metadata.get("preferred_backend")

        # Jalur cepat & kebal Windows Smart App Control: runtime NumPy eksak untuk file .keras MobileNetV2
        if preferred_backend == "numpy":
            self._backend_name = "numpy"
            self.tensorflow_available = True
            self.tensorflow_version = "Keras MobileNetV2 (NumPy Runtime)"
            return True

        if preferred_backend:
            os.environ["KERAS_BACKEND"] = str(preferred_backend)

        try:
            import keras  # type: ignore

            self._keras = keras
            self._backend_name = keras.backend.backend()
            self.tensorflow_available = True
            self.tensorflow_version = f"Keras {keras.__version__} ({self._backend_name})"
            return True
        except Exception as exc:
            err_msg = str(exc)
            # Fallback otomatis ke NumPy runtime eksak untuk model .keras jika DLL native TF/PyTorch diblokir Windows
            logger.info("Backend native Keras tidak tersedia (%s); beralih ke NumPy MobileNetV2 runtime.", err_msg[:120])
            self._keras = None
            self._backend_name = "numpy"
            self.tensorflow_available = True
            self.tensorflow_version = "Keras MobileNetV2 (NumPy Runtime)"
            return True

    def load_model(self) -> bool:
        """Memuat runtime Keras dan model MobileNetV2 terlatih jika tersedia."""
        self._model = None
        self.active_model_file = None
        self.load_error = None
        self._load_metadata()

        resolved = self._resolve_model_file()
        if resolved is None:
            self.load_error = (
                "File model MobileNetV2 terlatih belum ditemukan di folder 'models/'. "
                "Latih model terlebih dahulu menggunakan dataset gigi sehat & karies di Google Colab "
                "(training/Dental_Caries_MobileNetV2_Colab.ipynb) atau script lokal "
                "(training/train_mobilenetv2.py), lalu simpan file 'mobilenetv2_dental_caries.keras' "
                "ke folder 'models/'."
            )
            logger.info(self.load_error)
            return False

        if not self._init_keras_runtime():
            return False

        try:
            if self._backend_name == "numpy" or self._keras is None:
                self._model = MobileNetV2NumPyModel(resolved)
                self._backend_name = "numpy"
            else:
                self._model = self._keras.models.load_model(str(resolved), compile=False)
            self.active_model_file = resolved
            self.load_error = None
            logger.info(
                "Model MobileNetV2 berhasil dimuat dari: %s (backend=%s)",
                resolved,
                self._backend_name,
            )
            self._load_ood_validator()
            return True
        except Exception as exc:
            self._model = None
            self.active_model_file = None
            self.load_error = f"Gagal memuat file model '{resolved.name}': {exc}"
            logger.exception("Gagal memuat model MobileNetV2")
            return False

    def _load_ood_validator(self) -> None:
        """Memuat indeks Deep-kNN MobileNetV2 untuk menolak gambar non-gigi (OOD)."""
        self._ood_embeddings = None
        if not self.ood_index_path.exists():
            return
        try:
            npz = np.load(str(self.ood_index_path))
            self._ood_embeddings = npz["embeddings"].astype(np.float32)
            self._ood_threshold = float(npz["threshold"][0])
            self._ood_top_k = int(npz["top_k"][0])
            if self._ood_extractor is None:
                if self._backend_name == "numpy" or self._keras is None:
                    local_h5 = self.model_path.parent / "mobilenetv2_imagenet_notop.h5"
                    cache_h5 = Path.home() / ".keras" / "models" / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
                    h5_file = local_h5 if local_h5.exists() else (cache_h5 if cache_h5.exists() else None)
                    if h5_file is not None and isinstance(self._model, MobileNetV2NumPyModel) and self._model.backbone_cfg:
                        self._ood_extractor = MobileNetV2ImageNetExtractorNumPy(self._model.backbone_cfg, h5_file)
                else:
                    self._ood_extractor = self._keras.applications.MobileNetV2(
                        input_shape=(224, 224, 3),
                        include_top=False,
                        pooling="avg",
                        weights="imagenet",
                    )
            if self._ood_extractor is None:
                self._ood_embeddings = None
                return
            logger.info(
                "Validator citra gigi (Deep-kNN OOD) aktif: %d referensi, threshold=%.4f",
                len(self._ood_embeddings),
                self._ood_threshold,
            )
        except Exception as exc:
            self._ood_embeddings = None
            logger.warning("Validator OOD citra gigi tidak aktif: %s", exc)

    def _validate_is_dental_image(self, original_bgr: np.ndarray) -> Optional[float]:
        """
        Memvalidasi apakah gambar benar-benar citra gigi menggunakan Deep-kNN Cosine Similarity
        pada fitur MobileNetV2 ImageNet (Sun et al., ICML 2022).
        """
        if self._ood_embeddings is None or self._ood_extractor is None:
            return None

        import cv2  # lokal import agar aman

        rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if min(rgb.shape[:2]) >= 224 else cv2.INTER_CUBIC
        resized = cv2.resize(rgb, (224, 224), interpolation=interp)
        x = np.expand_dims((resized.astype(np.float32) / 127.5) - 1.0, axis=0)

        emb = np.asarray(self._ood_extractor.predict(x, verbose=0)[0], dtype=np.float32)
        emb = emb / max(float(np.linalg.norm(emb)), 1e-12)

        sims = self._ood_embeddings @ emb
        k = min(self._ood_top_k, len(sims))
        score = float(np.mean(np.sort(sims)[-k:]))

        if score < self._ood_threshold:
            pct = round(score * 100.0, 1)
            min_pct = round(self._ood_threshold * 100.0, 1)
            raise NotDentalImageError(
                f"Gambar yang diunggah tidak terdeteksi sebagai citra gigi "
                f"(skor kemiripan visual gigi: {pct}%, batas minimal: {min_pct}%). "
                "Harap unggah foto gigi atau rongga mulut yang jelas (JPG, JPEG, atau PNG).",
                similarity_score=score,
                threshold=self._ood_threshold,
            )
        return score

    def get_status(self) -> Dict[str, Any]:
        return {
            "is_ready": self.is_ready,
            "tensorflow_available": self.tensorflow_available,
            "tensorflow_version": self.tensorflow_version,
            "backend": self._backend_name,
            "ood_validator_active": self._ood_embeddings is not None,
            "model_architecture": self.metadata.get("architecture", "MobileNetV2 (Transfer Learning)"),
            "model_file": self.active_model_file.name if self.active_model_file else None,
            "expected_path": str(self.model_path),
            "img_size": list(self.img_size),
            "use_clahe": self.use_clahe,
            "classes": ["Gigi Sehat", "Gigi Karies (Berlubang)"],
            "metrics": self.metadata.get("metrics"),
            "trained_at": self.metadata.get("trained_at"),
            "dataset_info": self.metadata.get("dataset_info"),
            "error": self.load_error,
        }

    def _compute_gradcam_heatmap(self, batch_tensor: np.ndarray, target_class_idx: int) -> Optional[np.ndarray]:
        """
        Menghasilkan peta aktivasi Grad-CAM asli dari layer konvolusi terakhir MobileNetV2.
        Mendukung NumPy analitik eksak, backend TensorFlow, maupun backend PyTorch di Keras 3.
        """
        if self._model is None:
            return None

        if isinstance(self._model, MobileNetV2NumPyModel):
            return self._model.compute_gradcam(batch_tensor, target_class_idx)

        if self._keras is None:
            return None

        keras = self._keras
        try:
            # Cari submodel MobileNetV2 & layer fitur 4D terakhirnya
            base_submodel = None
            last_conv_layer = None
            for layer in self._model.layers:
                if isinstance(layer, keras.Model) and "mobilenetv2" in layer.name.lower():
                    base_submodel = layer
                    break

            if base_submodel is not None:
                for sublayer in reversed(base_submodel.layers):
                    if hasattr(sublayer, "output") and len(sublayer.output.shape) == 4:
                        last_conv_layer = sublayer
                        break
                if last_conv_layer is None:
                    return None
                conv_extractor = keras.Model(
                    inputs=base_submodel.input,
                    outputs=[last_conv_layer.output, base_submodel.output],
                )
                base_idx = self._model.layers.index(base_submodel)
                head_layers = self._model.layers[base_idx + 1 :]
            else:
                for layer in reversed(self._model.layers):
                    if hasattr(layer, "output") and len(layer.output.shape) == 4:
                        last_conv_layer = layer
                        break
                if last_conv_layer is None:
                    return None
                conv_extractor = keras.Model(
                    inputs=self._model.inputs,
                    outputs=[last_conv_layer.output, self._model.output],
                )
                head_layers = None

            if self._backend_name == "tensorflow":
                import tensorflow as tf  # type: ignore

                img_tensor = tf.convert_to_tensor(batch_tensor, dtype=tf.float32)
                with tf.GradientTape() as tape:
                    conv_outputs, x = conv_extractor(img_tensor, training=False)
                    tape.watch(conv_outputs)
                    if head_layers is not None:
                        for hl in head_layers:
                            x = hl(x, training=False)
                    preds = x[0] if isinstance(x, (list, tuple)) else x
                    score = (
                        preds[:, 0] if (preds.shape[-1] == 1 and target_class_idx == 1)
                        else (1.0 - preds[:, 0]) if preds.shape[-1] == 1
                        else preds[:, target_class_idx]
                    )
                grads = tape.gradient(score, conv_outputs)
                if grads is None:
                    return None
                pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
                heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
                heatmap = tf.maximum(heatmap, 0)
                max_val = float(tf.math.reduce_max(heatmap))
                return (heatmap / max_val).numpy() if max_val > 1e-8 else None

            if self._backend_name == "torch":
                import torch  # type: ignore

                img_tensor = torch.tensor(batch_tensor, dtype=torch.float32, requires_grad=True)
                conv_outputs, x = conv_extractor(img_tensor, training=False)
                conv_outputs.retain_grad()
                if head_layers is not None:
                    for hl in head_layers:
                        x = hl(x, training=False)
                preds = x[0] if isinstance(x, (list, tuple)) else x
                if preds.shape[-1] == 1:
                    score = preds[0, 0] if target_class_idx == 1 else (1.0 - preds[0, 0])
                else:
                    score = preds[0, target_class_idx]
                score.backward()
                grads = conv_outputs.grad
                if grads is None:
                    return None
                # Keras NHWC layout: (1, H, W, C)
                pooled_grads = grads.mean(dim=(0, 1, 2))
                act = conv_outputs[0].detach()
                heatmap = torch.relu((act * pooled_grads).sum(dim=-1))
                max_val = float(heatmap.max().item())
                return (heatmap / max_val).cpu().numpy() if max_val > 1e-8 else None

            return None
        except Exception as exc:
            logger.debug("Grad-CAM tidak dapat dihitung: %s", exc)
            return None

    def predict(
        self,
        image_path: Path,
        gradcam_output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Menjalankan preprocessing OpenCV + inferensi nyata MobileNetV2.
        Melempar ModelNotReadyError jika model terlatih belum tersedia.
        """
        if not self.is_ready:
            self.load_model()
            if not self.is_ready:
                raise ModelNotReadyError(self.load_error or "Model MobileNetV2 belum tersedia.")

        batch_tensor, original_bgr, quality_metrics = preprocess_dental_image(
            image_path=image_path,
            target_size=self.img_size,
            use_clahe=self.use_clahe,
        )

        # Validasi AI (Deep-kNN OOD): tolak gambar non-gigi (sampah, benda, hewan, dokumen, dsb.)
        dental_similarity = self._validate_is_dental_image(original_bgr)
        if dental_similarity is not None:
            quality_metrics["dental_similarity_pct"] = round(dental_similarity * 100.0, 2)

        # Test-Time Augmentation (TTA): rata-rata inferensi nyata citra asli & flip horizontal
        # untuk meningkatkan stabilitas prediksi & kalibrasi confidence score MobileNetV2.
        use_tta = bool(self.metadata.get("use_tta", True))
        if use_tta:
            flipped_tensor = batch_tensor[:, :, ::-1, :]
            tta_batch = np.concatenate([batch_tensor, flipped_tensor], axis=0)
            raw_batch_preds = np.asarray(self._model.predict(tta_batch, verbose=0), dtype=np.float64)
            raw_preds = np.mean(raw_batch_preds, axis=0, keepdims=True)
        else:
            raw_preds = np.asarray(self._model.predict(batch_tensor, verbose=0), dtype=np.float64)

        if raw_preds.ndim == 2 and raw_preds.shape[1] == 1:
            p1 = float(np.clip(raw_preds[0, 0], 0.0, 1.0))
            p0 = 1.0 - p1
            probs = {0: p0, 1: p1}
        elif raw_preds.ndim == 2 and raw_preds.shape[1] >= 2:
            row = raw_preds[0, :2]
            if not np.isclose(np.sum(row), 1.0, atol=1e-2):
                exp_row = np.exp(row - np.max(row))
                row = exp_row / np.sum(exp_row)
            probs = {0: float(row[0]), 1: float(row[1])}
        else:
            raise ValueError(f"Bentuk output model tidak didukung: {raw_preds.shape}")

        prob_caries = round(probs[self.caries_index] * 100.0, 2)
        prob_healthy = round(probs[self.healthy_index] * 100.0, 2)

        is_caries = prob_caries >= prob_healthy
        predicted_label = "Gigi Karies (Berlubang)" if is_caries else "Gigi Sehat"
        confidence_score = prob_caries if is_caries else prob_healthy
        target_idx = self.caries_index if is_caries else self.healthy_index

        gradcam_saved = False
        if gradcam_output_path is not None:
            heatmap = self._compute_gradcam_heatmap(batch_tensor, target_idx)
            if heatmap is not None:
                create_gradcam_overlay(original_bgr, heatmap, gradcam_output_path)
                gradcam_saved = True

        model_version = self.metadata.get("version") or (
            self.active_model_file.name if self.active_model_file else "MobileNetV2"
        )

        return {
            "predicted_label": predicted_label,
            "is_caries": is_caries,
            "confidence_score": confidence_score,
            "prob_healthy": prob_healthy,
            "prob_caries": prob_caries,
            "quality": quality_metrics,
            "gradcam_generated": gradcam_saved,
            "model_version": model_version,
        }
