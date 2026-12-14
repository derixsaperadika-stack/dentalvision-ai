"""
Konfigurasi utama aplikasi Flask:
Sistem Identifikasi Jenis dan Kondisi Gigi Menggunakan Computer Vision Berbasis Website.
"""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
STATIC_DIR = APP_DIR / "static"


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dental-vision-ai-tugas-akhir-secret-key")

    # Direktori file upload dan visualisasi
    UPLOAD_FOLDER = STATIC_DIR / "uploads"
    GRADCAM_FOLDER = STATIC_DIR / "uploads" / "gradcam"
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # Maksimal 10 MB

    # Direktori & path model MobileNetV2 terlatih
    MODELS_DIR = BASE_DIR / "models"
    MODEL_PATH = Path(
        os.environ.get(
            "DENTAL_MODEL_PATH",
            str(MODELS_DIR / "mobilenetv2_dental_caries.keras"),
        )
    )
    FALLBACK_H5_MODEL_PATH = MODELS_DIR / "mobilenetv2_dental_caries.h5"
    MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
    OOD_INDEX_PATH = MODELS_DIR / "dental_ood_embeddings.npz"

    # Parameter gambar & preprocessing (harus konsisten dengan proses training)
    IMG_SIZE = (224, 224)
    USE_CLAHE = True

    # Database SQLite untuk riwayat identifikasi pengguna
    INSTANCE_DIR = BASE_DIR / "instance"
    DATABASE_PATH = INSTANCE_DIR / "dental_history.db"

    # Label kelas default (di-override otomatis jika model_metadata.json tersedia)
    DEFAULT_CLASS_NAMES = ["Gigi Karies", "Gigi Sehat"]

    # Pilihan jenis gigi (metadata pencatatan pengguna)
    TOOTH_TYPES = [
        {"value": "Umum / Tidak Ditentukan", "label": "Umum / Tidak Ditentukan"},
        {"value": "Gigi Seri (Incisor)", "label": "Gigi Seri (Incisor) — Bagian Depan"},
        {"value": "Gigi Taring (Canine)", "label": "Gigi Taring (Canine) — Sudut Rahang"},
        {"value": "Gigi Geraham Kecil (Premolar)", "label": "Gigi Geraham Kecil (Premolar)"},
        {"value": "Gigi Geraham Besar (Molar)", "label": "Gigi Geraham Besar (Molar) — Bagian Belakang"},
    ]

    @staticmethod
    def ensure_directories() -> None:
        Config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        Config.GRADCAM_FOLDER.mkdir(parents=True, exist_ok=True)
        Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        Config.INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
