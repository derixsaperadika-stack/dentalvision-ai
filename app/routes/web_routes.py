"""
Routing halaman web (Frontend Jinja2) untuk aplikasi DentalVision AI.
"""

from __future__ import annotations

from flask import Blueprint, abort, current_app, render_template, request

web_bp = Blueprint("web", __name__)


def _get_educational_recommendation(is_caries: bool, confidence: float) -> dict:
    """Memberikan informasi edukatif (bukan diagnosis medis) berdasarkan hasil klasifikasi."""
    if is_caries:
        return {
            "badge_class": "status-caries",
            "title": "Terindikasi Karies Gigi (Berlubang)",
            "summary": (
                "Model MobileNetV2 mendeteksi pola visual yang menyerupai karies gigi "
                "(seperti perubahan warna gelap, demineralisasi, atau kavitas pada permukaan enamel)."
            ),
            "confidence_note": (
                "Tingkat keyakinan tinggi — sangat disarankan melakukan pemeriksaan langsung ke dokter gigi."
                if confidence >= 80
                else "Tingkat keyakinan moderat — pastikan pencahayaan foto jelas dan lakukan konfirmasi ke dokter gigi."
            ),
            "recommendations": [
                "Jadwalkan konsultasi dan pemeriksaan klinis dengan dokter gigi untuk memastikan kondisi sebenarnya.",
                "Hindari menunda penanganan agar kerusakan enamel tidak berkembang ke lapisan dentin atau pulpa.",
                "Sikat gigi 2 kali sehari menggunakan pasta gigi berfluoride secara lembut dan menyeluruh.",
                "Kurangi konsumsi makanan serta minuman tinggi gula dan asam.",
                "Gunakan benang gigi (dental floss) untuk membersihkan sisa makanan di sela gigi.",
            ],
        }

    return {
        "badge_class": "status-healthy",
        "title": "Terindikasi Gigi Sehat",
        "summary": (
            "Model MobileNetV2 tidak mendeteksi pola visual karies yang signifikan pada area gigi "
            "yang terlihat pada citra."
        ),
        "confidence_note": (
            "Permukaan gigi pada foto tampak konsisten dengan karakteristik gigi sehat."
            if confidence >= 80
            else "Tingkat keyakinan moderat — area tersembunyi (seperti sela gigi atau bagian belakang) tetap perlu diperiksa secara berkala."
        ),
        "recommendations": [
            "Pertahankan kebiasaan menyikat gigi minimal 2 kali sehari (pagi setelah sarapan dan malam sebelum tidur).",
            "Gunakan pasta gigi yang mengandung fluoride untuk menjaga kekuatan lapisan enamel.",
            "Lakukan pemeriksaan rutin ke dokter gigi setiap 6 bulan sekali meskipun tidak ada keluhan.",
            "Perbanyak konsumsi air putih dan makanan berserat untuk membantu menjaga keseimbangan pH rongga mulut.",
            "Ganti sikat gigi setiap 3 bulan sekali atau ketika bulu sikat mulai mekar.",
        ],
    }


@web_bp.route("/")
def index():
    db = current_app.extensions["history_db"]
    predictor = current_app.extensions["predictor"]

    stats = db.get_statistics()
    recent_records = db.list_records(limit=5)
    model_status = predictor.get_status()

    return render_template(
        "index.html",
        active_page="home",
        stats=stats,
        recent_records=recent_records,
        model_status=model_status,
    )


@web_bp.route("/upload")
def upload_page():
    predictor = current_app.extensions["predictor"]
    model_status = predictor.get_status()
    tooth_types = current_app.config["TOOTH_TYPES"]

    return render_template(
        "upload.html",
        active_page="upload",
        model_status=model_status,
        tooth_types=tooth_types,
    )


@web_bp.route("/hasil/<int:record_id>")
def result_page(record_id: int):
    db = current_app.extensions["history_db"]
    predictor = current_app.extensions["predictor"]

    record = db.get_by_id(record_id)
    if not record:
        abort(404)

    guidance = _get_educational_recommendation(
        is_caries=record["is_caries"],
        confidence=record["confidence_score"],
    )

    return render_template(
        "result.html",
        active_page="history",
        record=record,
        guidance=guidance,
        model_status=predictor.get_status(),
    )


@web_bp.route("/edukasi")
def education_page():
    predictor = current_app.extensions["predictor"]
    return render_template(
        "education.html",
        active_page="education",
        model_status=predictor.get_status(),
    )


@web_bp.route("/riwayat")
def history_page():
    db = current_app.extensions["history_db"]
    predictor = current_app.extensions["predictor"]

    category_filter = request.args.get("kategori", "").strip().lower() or None
    search_query = request.args.get("q", "").strip() or None

    records = db.list_records(category_filter=category_filter, search_query=search_query, limit=200)
    stats = db.get_statistics()

    return render_template(
        "history.html",
        active_page="history",
        records=records,
        stats=stats,
        category_filter=category_filter or "semua",
        search_query=search_query or "",
        model_status=predictor.get_status(),
    )
