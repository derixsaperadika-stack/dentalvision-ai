# Skrip Video Presentasi Rencana Project — DentalVision AI

**Judul:** Sistem Identifikasi Jenis dan Kondisi Gigi Menggunakan Computer Vision Berbasis Website  
**Presenter:** Derix Peradika  
**Slide Pendamping:** `Presentasi_DentalVision_AI.pptx` (9 Slide)  
**Estimasi Durasi Video:** ± 4 – 5 menit (santai, jelas, tidak terburu-buru)

---

## Tips Singkat Sebelum Rekam Video
- Buka file **`Presentasi_DentalVision_AI.pptx`** di PowerPoint (atau langsung gunakan fitur **Record → From Beginning** di PowerPoint, atau rekam layar pakai OBS / Canva / Loom).
- Jika ingin sekaligus demo singkat (± 45 detik di antara Slide 8 dan Slide 9), jalankan website terlebih dahulu di `http://127.0.0.1:5000` sebelum mulai merekam.
- Bacalah dengan intonasi santai seperti sedang menjelaskan ke dosen, tidak perlu terlalu cepat.

---

## Naskah / Skrip per Slide

### Slide 1 — Pembukaan & Judul (~25 detik)
> "Assalamualaikum warahmatullahi wabarakatuh. Selamat pagi, siang, atau sore Bapak/Ibu dosen dan teman-teman semua.  
> Perkenalkan, saya **Derix Peradika**. Pada video kali ini, saya akan mempresentasikan rencana project *Computer Vision* saya yang berjudul **Sistem Identifikasi Jenis dan Kondisi Gigi Menggunakan Computer Vision Berbasis Website**, atau **DentalVision AI**.  
> Website ini dirancang untuk membantu mengidentifikasi kondisi gigi — membedakan **Gigi Sehat** dan **Gigi Karies atau berlubang** — secara otomatis menggunakan **OpenCV** dan metode *Deep Learning* **MobileNetV2**."

---

### Slide 2 — Latar Belakang & Rumusan Masalah (~30 detik)
> "Latar belakang dibuatnya project ini adalah tingginya angka kasus karies gigi di masyarakat yang sering kali baru disadari ketika lubang sudah dalam dan menimbulkan rasa nyeri.  
> Di sisi lain, masyarakat awam masih kesulitan melakukan skrining awal mandiri untuk membedakan tanda karies awal dengan gigi sehat.  
> Dengan memanfaatkan teknologi *Computer Vision* melalui **OpenCV** dan model CNN ringan **MobileNetV2** yang diintegrasikan ke dalam website, pengguna cukup mengunggah foto gigi untuk mendapatkan informasi awal secara cepat.  
> Namun perlu saya tekankan, sistem ini ditujukan semata-mata untuk **edukasi dan penelitian**, bukan sebagai pengganti diagnosis klinis dokter gigi."

---

### Slide 3 — Tujuan & Ruang Lingkup Sistem (~30 detik)
> "Tujuan utama dari project ini adalah membangun sistem klasifikasi otomatis kondisi **Gigi Sehat** dan **Gigi Karies**, menampilkan hasil secara transparan melalui **Confidence Score** dan peta aktivasi **Grad-CAM**, serta menyediakan fitur edukasi kesehatan gigi dan riwayat identifikasi.  
> Untuk ruang lingkupnya, model AI MobileNetV2 difokuskan pada klasifikasi biner 2 kategori — yaitu Gigi Sehat dan Gigi Karies — dari gambar berformat JPG, JPEG, dan PNG. Sementara informasi **jenis gigi** seperti gigi seri, taring, premolar, dan molar tersedia sebagai pencatatan pengguna dan materi edukasi. Seluruh hasil prediksi diproses nyata oleh model terlatih tanpa menggunakan data dummy."

---

### Slide 4 — Arsitektur & Alur Kerja Sistem (~35 detik)
> "Berikut alur kerja sistem *Computer Vision* yang dirancang:  
> 1. **Pertama**, pengguna mengunggah foto gigi melalui antarmuka website.  
> 2. **Kedua**, gambar diproses oleh **OpenCV** untuk mengecek kualitas foto — mulai dari resolusi, ketajaman *Laplacian*, dan pencahayaan — lalu ditingkatkan kontras enamelnya menggunakan **CLAHE** dan diubah ukurannya menjadi 224 kali 224 piksel.  
> 3. **Ketiga**, citra diproses oleh model **MobileNetV2** dengan *Test-Time Augmentation* untuk menghasilkan probabilitas kedua kelas.  
> 4. **Keempat**, sistem menampilkan kategori prediksi, *Confidence Score*, visualisasi **Grad-CAM** untuk menunjukkan area gigi yang dianalisis AI, lalu menyimpannya otomatis ke database **SQLite** melalui backend **Flask**."

---

### Slide 5 — Dataset & Strategi Pelatihan MobileNetV2 (~35 detik)
> "Untuk melatih model AI secara nyata, saya menggunakan **478 gambar gigi RGB asli** dari dataset publik yang telah melalui tahap pembersihan label ambigu dan duplikat, terdiri dari **200 gambar gigi karies** dan **278 gambar gigi sehat** termasuk variasi *close-up* intraoral.  
> Pembagian data menggunakan **StratifiedGroupKFold** agar tidak terjadi kebocoran data (*data leakage*) antara data latih, validasi, dan uji.  
> Proses training MobileNetV2 dilakukan dalam 2 tahap: tahap pertama *Feature Extraction*, dilanjutkan tahap kedua *Fine-Tuning* 50 layer terakhir dengan augmentasi rotasi, zoom, *HSV color jitter*, serta *Label Smoothing* agar nilai *confidence* lebih terkalibrasi."

---

### Slide 6 — Fitur Utama Website (~30 detik)
> "Website **DentalVision AI** dirancang dengan tampilan modern, responsif untuk laptop maupun HP, menggunakan tema warna putih, biru muda, dan turquoise.  
> Terdapat 6 fitur utama, yaitu: **Beranda & Dashboard statistik**, **Halaman Upload gambar** *drag-and-drop*, **Analisis kualitas foto OpenCV**, **Halaman Hasil Identifikasi** lengkap dengan *Confidence Score* dan **Grad-CAM**, **Halaman Edukasi** mengenai 4 jenis gigi dan pencegahan karies, serta **Halaman Riwayat** untuk memfilter, mencari, dan mengelola hasil analisis sebelumnya."

---

### Slide 7 — Hasil Evaluasi Model MobileNetV2 (~30 detik)
> "Sebagai bukti kelayakan rencana project, purwarupa model MobileNetV2 sudah selesai dilatih dan diuji pada 60 gambar uji yang terpisah.  
> Hasilnya mencapai **Akurasi Test Set sebesar 90,00%**, **Validation Accuracy 95,00%**, **Recall kelas Gigi Sehat 94,29%**, dan skor **ROC-AUC sebesar 96,46%**.  
> Pada grafik kurva pelatihan dan *Confusion Matrix* ini terlihat model belajar secara stabil dan mampu membedakan gigi sehat maupun gigi karies dengan baik."

---

### Slide 8 — Tahapan Pengerjaan & Demo Singkat Website (~20 detik + Demo ±45 detik)
> "Project ini dikerjakan melalui empat tahap utama: studi literatur dan kurasi dataset, preprocessing OpenCV dan pelatihan MobileNetV2, pengembangan website Flask, hingga pengujian akhir.  
> *(Opsional — alihkan layar ke browser `http://127.0.0.1:5000` untuk demo singkat:)*  
> Berikut tampilan langsung websitenya. Di halaman **Beranda**, kita bisa melihat ringkasan statistik dan status model MobileNetV2 yang sudah **Aktif**. Sekarang saya buka menu **Identifikasi Gigi**, saya unggah satu gambar gigi sehat, lalu klik **Mulai Identifikasi**. Dalam hitungan detik, muncul hasil prediksi **Gigi Sehat** beserta **Confidence Score**, kualitas citra OpenCV, dan tombol **Heatmap Grad-CAM AI** yang menyorot area fokus model. Selain itu tersedia juga menu **Edukasi Gigi** dan **Riwayat Identifikasi** yang otomatis menyimpan seluruh hasil pengujian."

---

### Slide 9 — Saran Pengembangan & Penutup (~25 detik)
> "Untuk pengembangan ke depannya, sistem ini masih bisa ditingkatkan dengan menambahkan deteksi objek otomatis untuk 4 jenis gigi menggunakan YOLO, penambahan kelas 'Bukan Gigi' untuk validasi input, perluasan dataset yang divalidasi langsung oleh dokter gigi, serta *deployment* ke server *cloud*.  
> Sekian presentasi rencana project **DentalVision AI** dari saya, **Derix Peradika**. Mohon maaf apabila ada kekurangan, dan terima kasih atas perhatiannya. Wassalamualaikum warahmatullahi wabarakatuh."
