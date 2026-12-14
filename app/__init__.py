"""
App Factory Flask untuk:
Sistem Identifikasi Jenis dan Kondisi Gigi Menggunakan Computer Vision Berbasis Website.
"""

from __future__ import annotations

import logging
from flask import Flask, jsonify, render_template, request

from app.config import Config
from app.database import HistoryDatabase
from app.routes.api_routes import api_bp
from app.routes.web_routes import web_bp
from app.services.predictor import DentalMobileNetPredictor


def create_app(config_class=Config) -> Flask:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )

    config_class.ensure_directories()

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config.from_object(config_class)

    # Inisialisasi SQLite untuk riwayat identifikasi
    history_db = HistoryDatabase(app.config["DATABASE_PATH"])
    app.extensions["history_db"] = history_db

    # Inisialisasi layanan model MobileNetV2 (hanya menggunakan model nyata terlatih)
    predictor = DentalMobileNetPredictor(
        model_path=app.config["MODEL_PATH"],
        fallback_h5_path=app.config["FALLBACK_H5_MODEL_PATH"],
        metadata_path=app.config["MODEL_METADATA_PATH"],
        ood_index_path=app.config["OOD_INDEX_PATH"],
        default_img_size=app.config["IMG_SIZE"],
        default_use_clahe=app.config["USE_CLAHE"],
    )
    app.extensions["predictor"] = predictor

    # Registrasi Blueprints
    app.register_blueprint(web_bp)
    app.register_blueprint(api_bp)

    # Penanganan error umum
    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "Endpoint atau data tidak ditemukan."}), 404
        return (
            render_template(
                "error.html",
                code=404,
                title="Halaman Tidak Ditemukan",
                message="Halaman atau data hasil identifikasi yang Anda cari tidak tersedia.",
                model_status=predictor.get_status(),
                active_page="",
            ),
            404,
        )

    @app.errorhandler(413)
    def file_too_large(error):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Ukuran gambar melebihi batas maksimal 10 MB. Silakan unggah gambar dengan ukuran lebih kecil.",
                }
            ),
            413,
        )

    return app
