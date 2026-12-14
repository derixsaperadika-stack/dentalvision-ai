"""
Entry point menjalankan server Flask lokal untuk:
Sistem Identifikasi Jenis dan Kondisi Gigi Menggunakan Computer Vision Berbasis Website.

Cara menjalankan di Visual Studio Code:
    python run.py
Lalu buka browser ke http://127.0.0.1:5000
"""

import os
from app import create_app

app = create_app()

if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"

    print("=" * 72)
    print("  DentalVision AI — Sistem Identifikasi Kondisi Gigi (MobileNetV2)")
    print(f"  Server Lokal : http://{host}:{port}")
    predictor = app.extensions["predictor"]
    if predictor.is_ready:
        print(f"  Status Model : AKTIF ({predictor.active_model_file.name})")
    else:
        print("  Status Model : BELUM TERSEDIA (Latih model di Colab / script training)")
    print("=" * 72)

    app.run(host=host, port=port, debug=debug, use_reloader=False)
