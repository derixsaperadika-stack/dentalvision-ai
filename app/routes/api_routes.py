"""
REST API Flask untuk proses unggah gambar, inferensi AI MobileNetV2,
status model, dan manajemen riwayat identifikasi pengguna.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from flask import Blueprint, current_app, jsonify, request, url_for
from werkzeug.utils import secure_filename

from app.services.predictor import ModelNotReadyError, NotDentalImageError

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


def _remove_static_file(relative_static_path: Optional[str]) -> None:
    if not relative_static_path:
        return
    try:
        static_root = Path(current_app.static_folder).resolve()
        target = (static_root / relative_static_path).resolve()
        if str(target).startswith(str(static_root)) and target.exists() and target.is_file():
            target.unlink()
    except Exception:
        pass


@api_bp.route("/model-status", methods=["GET"])
def model_status():
    predictor = current_app.extensions["predictor"]
    if request.args.get("reload") == "1":
        predictor.load_model()
    return jsonify({"success": True, "model": predictor.get_status()})


@api_bp.route("/model-reload", methods=["POST"])
def model_reload():
    predictor = current_app.extensions["predictor"]
    loaded = predictor.load_model()
    status_code = 200 if loaded else 200
    return jsonify({"success": loaded, "model": predictor.get_status()}), status_code


@api_bp.route("/predict", methods=["POST"])
def predict_dental_image():
    predictor = current_app.extensions["predictor"]
    db = current_app.extensions["history_db"]

    if "image" not in request.files:
        return jsonify({"success": False, "error": "Tidak ada file gambar yang diunggah."}), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"success": False, "error": "Silakan pilih file gambar gigi terlebih dahulu."}), 400

    if not _allowed_file(file.filename):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Format file tidak didukung. Gunakan gambar berformat JPG, JPEG, atau PNG.",
                }
            ),
            400,
        )

    # Cek kesiapan model MobileNetV2 nyata sebelum memproses inferensi
    if not predictor.is_ready:
        predictor.load_model()
        if not predictor.is_ready:
            return (
                jsonify(
                    {
                        "success": False,
                        "code": "MODEL_NOT_READY",
                        "error": (
                            predictor.load_error
                            or "Model MobileNetV2 terlatih belum tersedia di folder models/."
                        ),
                    }
                ),
                503,
            )

    tooth_type = request.form.get("tooth_type", "Umum / Tidak Ditentukan").strip() or "Umum / Tidak Ditentukan"
    notes = request.form.get("notes", "").strip()[:300]

    original_filename = secure_filename(file.filename) or "dental_image.jpg"
    ext = original_filename.rsplit(".", 1)[1].lower()
    unique_id = uuid.uuid4().hex[:12]
    saved_filename = f"tooth_{unique_id}.{ext}"

    upload_folder: Path = current_app.config["UPLOAD_FOLDER"]
    gradcam_folder: Path = current_app.config["GRADCAM_FOLDER"]
    upload_folder.mkdir(parents=True, exist_ok=True)
    gradcam_folder.mkdir(parents=True, exist_ok=True)

    saved_abs_path = upload_folder / saved_filename
    gradcam_filename = f"gradcam_{unique_id}.jpg"
    gradcam_abs_path = gradcam_folder / gradcam_filename

    file.save(str(saved_abs_path))

    try:
        result = predictor.predict(
            image_path=saved_abs_path,
            gradcam_output_path=gradcam_abs_path,
        )
    except ModelNotReadyError as exc:
        saved_abs_path.unlink(missing_ok=True)
        return jsonify({"success": False, "code": "MODEL_NOT_READY", "error": str(exc)}), 503
    except NotDentalImageError as exc:
        saved_abs_path.unlink(missing_ok=True)
        gradcam_abs_path.unlink(missing_ok=True)
        return (
            jsonify(
                {
                    "success": False,
                    "code": "NOT_DENTAL_IMAGE",
                    "error": str(exc),
                    "dental_similarity_pct": round(exc.similarity_score * 100.0, 2),
                    "threshold_pct": round(exc.threshold * 100.0, 2),
                }
            ),
            422,
        )
    except ValueError as exc:
        saved_abs_path.unlink(missing_ok=True)
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        saved_abs_path.unlink(missing_ok=True)
        gradcam_abs_path.unlink(missing_ok=True)
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Terjadi kesalahan saat memproses gambar dengan MobileNetV2: {exc}",
                }
            ),
            500,
        )

    rel_image_path = f"uploads/{saved_filename}"
    rel_gradcam_path = f"uploads/gradcam/{gradcam_filename}" if result["gradcam_generated"] else None

    record_id = db.add_record(
        original_filename=original_filename,
        saved_image_path=rel_image_path,
        gradcam_image_path=rel_gradcam_path,
        tooth_type=tooth_type,
        predicted_label=result["predicted_label"],
        is_caries=result["is_caries"],
        confidence_score=result["confidence_score"],
        prob_healthy=result["prob_healthy"],
        prob_caries=result["prob_caries"],
        quality_metrics=result["quality"],
        model_version=result["model_version"],
        notes=notes,
    )

    return jsonify(
        {
            "success": True,
            "record_id": record_id,
            "result_url": url_for("web.result_page", record_id=record_id),
            "prediction": {
                "predicted_label": result["predicted_label"],
                "is_caries": result["is_caries"],
                "confidence_score": result["confidence_score"],
                "prob_healthy": result["prob_healthy"],
                "prob_caries": result["prob_caries"],
                "tooth_type": tooth_type,
                "quality": result["quality"],
                "image_url": url_for("static", filename=rel_image_path),
                "gradcam_url": url_for("static", filename=rel_gradcam_path) if rel_gradcam_path else None,
            },
        }
    )


@api_bp.route("/history", methods=["GET"])
def api_list_history():
    db = current_app.extensions["history_db"]
    category = request.args.get("kategori", "").strip().lower() or None
    q = request.args.get("q", "").strip() or None
    records = db.list_records(category_filter=category, search_query=q, limit=200)
    stats = db.get_statistics()
    return jsonify({"success": True, "stats": stats, "records": records})


@api_bp.route("/history/<int:record_id>", methods=["DELETE"])
def api_delete_history_item(record_id: int):
    db = current_app.extensions["history_db"]
    deleted = db.delete_record(record_id)
    if not deleted:
        return jsonify({"success": False, "error": "Data riwayat tidak ditemukan."}), 404

    _remove_static_file(deleted.get("saved_image_path"))
    _remove_static_file(deleted.get("gradcam_image_path"))
    return jsonify({"success": True, "deleted_id": record_id, "stats": db.get_statistics()})


@api_bp.route("/history", methods=["DELETE"])
def api_clear_history():
    db = current_app.extensions["history_db"]
    records = db.clear_all()
    for rec in records:
        _remove_static_file(rec.get("saved_image_path"))
        _remove_static_file(rec.get("gradcam_image_path"))
    return jsonify({"success": True, "deleted_count": len(records), "stats": db.get_statistics()})
