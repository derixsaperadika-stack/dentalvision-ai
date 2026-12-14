 # Skrip Simpel Video Presentasi (6 Slide) — DentalVision AI

**Slide Pendamping:** `Presentasi_Simpel_DentalVision_AI.pptx` (6 Slide)  
**Presenter:** Derix Peradika  
**Estimasi Durasi:** ± 2 – 3 menit (singkat, santai, mudah dibaca)

---

### Slide 1 — Cover / Pembukaan (~20 detik)
> "Assalamualaikum warahmatullahi wabarakatuh. Halo Bapak/Ibu dosen dan teman-teman semua.  
> Perkenalkan, saya **Derix Peradika**. Di video ini saya akan memaparkan rencana project *Computer Vision* saya yang berjudul **DentalVision AI: Sistem Identifikasi Jenis dan Kondisi Gigi Berbasis Website**.  
> Aplikasi ini memanfaatkan **OpenCV**, **MobileNetV2**, dan **Flask** untuk mengidentifikasi kondisi gigi dari gambar."

---

### Slide 2 — Latar Belakang & Tujuan (~25 detik)
> "Latar belakang project ini karena masalah gigi berlubang atau karies sering terlambat disadari di tahap awal.  
> Solusinya, saya merancang website berbasis *Computer Vision* agar pengguna cukup mengunggah foto gigi untuk melihat kondisi awalnya secara otomatis.  
> Tujuannya untuk membedakan **Gigi Sehat** dan **Gigi Karies**, sekaligus menyediakan informasi edukasi kesehatan gigi.  
> Sebagai catatan, sistem ini hanya untuk **edukasi dan penelitian**, bukan pengganti diagnosis dokter gigi."

---

### Slide 3 — Cara Kerja & Teknologi (~30 detik)
> "Cara kerja sistemnya ada empat langkah sederhana:  
> **Pertama**, pengguna mengunggah foto gigi berformat JPG, JPEG, atau PNG.  
> **Kedua**, gambar diproses dengan **OpenCV** untuk mengecek kualitas foto, menerapkan CLAHE, dan mengubah ukuran ke 224 kali 224 piksel.  
> **Ketiga**, model **MobileNetV2** mengklasifikasikan apakah gigi termasuk **Gigi Sehat** atau **Gigi Karies**.  
> **Keempat**, website menampilkan hasil prediksi, *Confidence Score*, *heatmap* **Grad-CAM**, dan menyimpannya ke database **SQLite** melalui **Flask**."

---

### Slide 4 — Fitur Utama Website (~25 detik)
> "Website ini memiliki 6 fitur utama dengan desain responsif putih, biru muda, dan turquoise yang nyaman dibuka di laptop maupun HP:  
> ada halaman **Beranda & Dashboard**, halaman **Upload Gambar** beserta pilihan jenis gigi, halaman **Hasil AI & Grad-CAM**, halaman **Edukasi** tentang 4 jenis gigi dan pencegahan karies, serta halaman **Riwayat Identifikasi** yang otomatis tersimpan."

---

### Slide 5 — Dataset & Hasil Model MobileNetV2 (~25 detik)
> "Sebagai pengujian awal, model MobileNetV2 sudah dilatih menggunakan **478 citra gigi asli** — terdiri dari 200 gambar gigi karies dan 278 gambar gigi sehat.  
> Hasil pengujian pada data uji mencapai **akurasi 90 persen**, **recall gigi sehat 94,3 persen**, dan **ROC-AUC 96,5 persen**, seperti yang terlihat pada grafik pelatihan dan *confusion matrix* di layar."

---

### Slide 6 — Penutup (~15 detik)
> "Sekian presentasi singkat rencana project **DentalVision AI** dari saya, **Derix Peradika**.  
> Terima kasih atas perhatiannya, wassalamualaikum warahmatullahi wabarakatuh."
