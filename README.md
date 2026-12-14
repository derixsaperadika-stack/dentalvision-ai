# Sistem Identifikasi Jenis dan Kondisi Gigi Menggunakan Computer Vision Berbasis Website (DentalVision AI)

Project Tugas Akhir Mahasiswa Informatika berbasis **Computer Vision**, **Deep Learning (MobileNetV2)**, **OpenCV**, dan **Flask** untuk mengidentifikasi kondisi gigi (**Gigi Sehat** vs **Gigi Karies / Berlubang**) dari gambar gigi yang diunggah oleh pengguna melalui antarmuka website modern.

> **Disclaimer Penting:**
> Sistem ini digunakan untuk **edukasi dan penelitian**, **bukan sebagai pengganti diagnosis dokter gigi**.

---

## Fitur Utama Website

1. **Halaman Beranda & Dashboard (`/`)**
   - Menjelaskan tujuan, fungsi, dan alur kerja sistem Computer Vision.
   - Menampilkan ringkasan statistik analisis dari database lokal SQLite, status model AI MobileNetV2 secara *real-time*, serta 5 riwayat terbaru.
2. **Halaman Upload Gambar Gigi (`/upload`)**
   - Mendukung unggah *drag-and-drop* dan pemilih file untuk format **JPG, JPEG, dan PNG** (maksimal 10 MB).
   - Validasi format/ukuran di sisi frontend & backend, *preview* gambar *real-time*, pilihan pencatatan **Jenis Gigi** (*Incisor, Canine, Premolar, Molar*), serta catatan pengamatan.
3. **Pengolahan Gambar OpenCV & Inferensi MobileNetV2**
   - Preprocessing otomatis dengan **OpenCV** (analisis kualitas citra, konversi BGR→RGB, peningkatan kontras **CLAHE** pada ruang warna LAB, *resize* `224×224`, dan normalisasi MobileNetV2 `[-1, 1]`).
   - Klasifikasi biner menggunakan model terlatih **TensorFlow/Keras MobileNetV2** yang membedakan **Gigi Sehat** dan **Gigi Karies (Berlubang)**.
   - **Tanpa prediksi palsu atau data dummy:** jika file model terlatih belum tersedia di folder `models/`, sistem secara transparan menampilkan status *"Model Belum Siap"* alih-alih membuat skor palsu.
4. **Halaman Hasil Identifikasi (`/hasil/<id>`)**
   - Menampilkan gambar gigi asli dan toggle **Heatmap Grad-CAM** (dihasilkan nyata dari layer konvolusi terakhir MobileNetV2).
   - Menampilkan kategori prediksi, **Confidence Score**, grafik probabilitas kedua kelas, metrik kualitas citra OpenCV, dan saran edukatif kesehatan gigi.
5. **Halaman Informasi Edukasi (`/edukasi`)**
   - Materi edukasi mengenai **4 jenis gigi manusia**, perbandingan ciri **gigi sehat vs gigi karies**, **4 tahapan perkembangan karies**, langkah pencegahan, dan penjelasan cara kerja MobileNetV2 + OpenCV.
6. **Halaman Riwayat Identifikasi (`/riwayat`)**
   - Menyimpan seluruh hasil analisis nyata ke database **SQLite** (`instance/dental_history.db`).
   - Dilengkapi filter kategori (*Semua / Gigi Sehat / Gigi Karies*), pencarian, lihat detail kembali, hapus satuan, dan hapus semua riwayat.

---

## Teknologi yang Digunakan

| Komponen | Teknologi |
|---|---|
| Bahasa Pemrograman AI & Backend | Python 3.10 – 3.12 |
| Deep Learning / Model AI | TensorFlow / Keras (**MobileNetV2** Transfer Learning + Fine-Tuning) |
| Pengolahan Citra | OpenCV (`opencv-python`) |
| Backend Website & REST API | Flask (`Flask`, `Werkzeug`) |
| Database Riwayat | SQLite (bawaan Python `sqlite3`) |
| Frontend Website | HTML5, CSS3 (Tema Putih, Biru Muda, Turquoise), Vanilla JavaScript |
| Training Model AI | Google Colab (`training/Dental_Caries_MobileNetV2_Colab.ipynb`) & Script Lokal |

---

## Struktur Folder Project

```text
Tugas_Akhir_Komputer_Vision/
├── app/
│   ├── __init__.py                         # Flask App Factory & inisialisasi DB + Model AI
│   ├── config.py                           # Konfigurasi path, batas upload, parameter citra
│   ├── database.py                         # Lapisan SQLite untuk riwayat identifikasi
│   ├── routes/
│   │   ├── web_routes.py                   # Routing halaman web (Beranda, Upload, Hasil, Edukasi, Riwayat)
│   │   └── api_routes.py                   # REST API (/api/predict, /api/history, /api/model-status)
│   ├── services/
│   │   ├── image_processor.py              # Preprocessing OpenCV (CLAHE, kualitas citra, Grad-CAM)
│   │   └── predictor.py                    # Loader & inferensi nyata MobileNetV2 (tanpa dummy)
│   ├── static/
│   │   ├── css/style.css                   # Desain responsif (Putih, Biru Muda, Turquoise)
│   │   ├── img/dental-hero.svg             # Ilustrasi vektor bertema kesehatan gigi & AI
│   │   ├── js/
│   │   │   ├── main.js                     # Navigasi mobile, toast, reload status model
│   │   │   ├── upload.js                   # Drag-and-drop upload, preview, kirim ke /api/predict
│   │   │   └── history.js                  # Manajemen hapus riwayat
│   │   └── uploads/                        # Gambar gigi unggahan & overlay Grad-CAM
│   └── templates/
│       ├── base.html                       # Layout dashboard utama + sidebar + disclaimer
│       ├── index.html                      # Halaman Beranda & Dashboard
│       ├── upload.html                     # Halaman Upload & Identifikasi
│       ├── result.html                     # Halaman Hasil Identifikasi & Grad-CAM
│       ├── education.html                  # Halaman Edukasi Jenis & Kesehatan Gigi
│       ├── history.html                    # Halaman Riwayat Identifikasi
│       └── error.html                      # Halaman Error (404)
├── dataset/
│   ├── README.md                           # Panduan struktur & sumber dataset
│   ├── gigi_karies/                        # Letakkan gambar gigi karies di sini
│   └── gigi_sehat/                         # Letakkan gambar gigi sehat di sini
├── models/
│   └── README.md                           # Tempat meletakkan mobilenetv2_dental_caries.keras
├── instance/                               # Database SQLite dental_history.db (otomatis dibuat)
├── training/
│   ├── Dental_Caries_MobileNetV2_Colab.ipynb  # Notebook Google Colab lengkap
│   ├── train_mobilenetv2.py                # Script training lokal MobileNetV2 + OpenCV
│   └── evaluate_model.py                   # Script evaluasi model (Confusion Matrix & AUC)
├── .vscode/
│   ├── settings.json                       # Pengaturan interpreter venv otomatis di VS Code
│   └── launch.json                         # Konfigurasi Run/Debug (F5) di VS Code
├── run.py                                  # Entry point server lokal Flask
├── requirements.txt                        # Daftar pustaka Python
└── README.md                               # Dokumentasi lengkap ini
```

---

## Panduan Instalasi & Menjalankan di Visual Studio Code

### 1. Persyaratan Awal
- **Python 3.10 – 3.12** terpasang di Windows/macOS/Linux.
- **Visual Studio Code** dengan ekstensi resmi **Python** (dari Microsoft).

### 2. Membuka Project di Visual Studio Code
1. Buka **Visual Studio Code**.
2. Pilih menu **File → Open Folder...** lalu pilih folder project `Tugas_Akhir_Komputer_Vision`.
3. Buka terminal terintegrasi VS Code dengan menekan `` Ctrl + ` `` (atau menu **Terminal → New Terminal**).

### 3. Membuat Virtual Environment & Menginstal Dependensi
Jalankan perintah berikut di terminal VS Code (PowerShell Windows):

```powershell
# 1. Buat virtual environment (lewati jika folder venv sudah ada)
python -m venv venv

# 2. Aktifkan virtual environment
.\venv\Scripts\Activate.ps1

# 3. Instal seluruh pustaka Python yang diperlukan
python -m pip install -r requirements.txt
```

> **Catatan Windows PowerShell:** Jika muncul pesan *execution policy* saat mengaktifkan `Activate.ps1`, Anda dapat langsung menjalankan perintah menggunakan `.\venv\Scripts\python.exe` tanpa aktivasi, misalnya:
> `.\venv\Scripts\python.exe -m pip install -r requirements.txt`

### 4. Memilih Interpreter Python di VS Code
1. Tekan `Ctrl + Shift + P` di VS Code.
2. Ketik **Python: Select Interpreter**.
3. Pilih interpreter `./venv/Scripts/python.exe`.

---

## Proses Training Model AI MobileNetV2

Agar fitur klasifikasi gigi sehat vs karies aktif dengan **hasil AI nyata (bukan dummy)**, Anda harus melatih model MobileNetV2 menggunakan dataset gambar gigi terlebih dahulu. Tersedia dua cara:

### Opsi A (Direkomendasikan): Training di Google Colab (Gratis GPU T4)
1. Siapkan dataset gambar gigi asli (format JPG/JPEG/PNG) di Google Drive Anda dengan struktur:
   ```text
   MyDrive/dental_dataset/
   ├── gigi_karies/
   └── gigi_sehat/
   ```
   *(Lihat panduan sumber dataset terbuka pada file `dataset/README.md`.)*
2. Buka [Google Colab](https://colab.research.google.com/), lalu pilih **File → Upload notebook** dan unggah file:
   `training/Dental_Caries_MobileNetV2_Colab.ipynb`
3. Ubah runtime ke GPU melalui **Runtime → Change runtime type → T4 GPU**.
4. Sesuaikan variabel `DATASET_DIR` bila nama folder Drive Anda berbeda, lalu jalankan semua sel (*Run all*).
5. Di sel terakhir, Google Colab akan otomatis mengunduh dua file:
   - `mobilenetv2_dental_caries.keras`
   - `model_metadata.json`
6. Salin kedua file tersebut ke dalam folder **`models/`** di project lokal Anda.

### Opsi B: Training Langsung Secara Lokal di VS Code
1. Masukkan gambar dataset asli ke folder:
   - `dataset/gigi_karies/`
   - `dataset/gigi_sehat/`
2. Jalankan script pelatihan dari terminal VS Code:
   ```powershell
   .\venv\Scripts\python.exe training/train_mobilenetv2.py --dataset dataset --epochs-stage1 15 --epochs-stage2 15
   ```
3. Model dan metadata otomatis tersimpan di `models/mobilenetv2_dental_caries.keras` dan `models/model_metadata.json`, disertai grafik `models/training_curves.png` serta `models/confusion_matrix.png`.

### Evaluasi Model Tambahan
```powershell
.\venv\Scripts\python.exe training/evaluate_model.py --model models/mobilenetv2_dental_caries.keras --dataset dataset
```

---

## Cara Menjalankan Website Secara Lokal

Setelah dependensi terpasang (dan opsional setelah menaruh model terlatih di folder `models/`):

### Cara 1 — Melalui Terminal VS Code
```powershell
.\venv\Scripts\python.exe run.py
```

### Cara 2 — Melalui Tombol Run & Debug VS Code
1. Tekan **`F5`** di Visual Studio Code (konfigurasi `.vscode/launch.json` sudah disiapkan).
2. Pilih **"Jalankan Website Flask (DentalVision AI)"**.

### Membuka Aplikasi di Browser
Buka browser (Chrome/Edge/Firefox) dan kunjungi:
**http://127.0.0.1:5000**

Jika Anda menaruh file `mobilenetv2_dental_caries.keras` ke folder `models/` saat server sudah berjalan, cukup klik tombol **"Muat Ulang Model"** di sidebar kiri tanpa perlu mematikan server Flask!

---

## Daftar Endpoint API Backend (Flask)

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/api/model-status` | Melihat status kesiapan & metadata model MobileNetV2 |
| `POST` | `/api/model-reload` | Memuat ulang model dari folder `models/` |
| `POST` | `/api/predict` | Menerima gambar (`image`), memproses OpenCV + MobileNetV2, dan menyimpan riwayat |
| `GET` | `/api/history` | Mengambil daftar riwayat identifikasi dan statistik ringkasan |
| `DELETE` | `/api/history/<id>` | Menghapus satu data riwayat beserta file gambar terkait |
| `DELETE` | `/api/history` | Menghapus seluruh data riwayat |

---

## Batasan & Etika Penelitian
Aplikasi ini dikembangkan semata-mata sebagai purwarupa penelitian dan media edukasi mahasiswa Informatika di bidang Computer Vision. Hasil klasifikasi dipengaruhi oleh kualitas pencahayaan, sudut pengambilan gambar, resolusi kamera, dan keragaman dataset pelatihan, sehingga **tidak boleh digunakan sebagai pengganti pemeriksaan klinis maupun diagnosis dokter gigi profesional**.

---

## Troubleshooting (Windows)

- **Error `[WinError 4551] An Application Control policy has blocked this file` saat memuat TensorFlow:**
  Beberapa perangkat Windows 11 mengaktifkan **Smart App Control** yang dapat memblokir file DLL *native* TensorFlow (`_pywrap_tensorflow_internal.pyd` / `_pywrap_tensorflow_common.dll`). Solusinya:
  1. Lakukan proses pelatihan model di **Google Colab** menggunakan `training/Dental_Caries_MobileNetV2_Colab.ipynb`.
  2. Untuk inferensi TensorFlow lokal di Windows, pastikan kebijakan keamanan Windows (**Windows Security → App & browser control → Smart App Control**) mengizinkan pustaka Python/TensorFlow, atau jalankan aplikasi melalui **WSL2 (Ubuntu)** di dalam VS Code.
- **Perintah `pip` diblokir oleh kebijakan Windows:**
  Gunakan `.\venv\Scripts\python.exe -m pip install -r requirements.txt` alih-alih `pip install`.

