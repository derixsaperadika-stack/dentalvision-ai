# Panduan Dataset Gambar Gigi (Gigi Sehat & Gigi Karies)

Folder ini digunakan untuk menyimpan dataset gambar gigi yang akan dipakai dalam proses pelatihan (*training*) model **MobileNetV2**.

## Struktur Folder Wajib

```text
dataset/
├── gigi_karies/   # Kumpulan foto/gambar gigi berlubang / karies (.jpg, .jpeg, .png)
└── gigi_sehat/    # Kumpulan foto/gambar gigi sehat (.jpg, .jpeg, .png)
```

## Rekomendasi Sumber Dataset Terbuka untuk Tugas Akhir

Anda dapat menggunakan dataset citra gigi asli dari sumber penelitian terbuka (misalnya Kaggle, Roboflow Universe, atau Mendeley Data) maupun koleksi citra klinis yang telah mendapat izin etik:

1. **Kaggle — Teeth / Dental Caries Classification Datasets**
   Cari dengan kata kunci: `"dental caries image dataset"`, `"oral diseases dataset"`, atau `"tooth decay classification"`.
2. **Roboflow Universe — Dental Caries / Cavities Classification**
   Ekspor dalam format *Folder Classification* lalu pisahkan kelas sehat ke `gigi_sehat/` dan kelas karies ke `gigi_karies/`.
3. **Dataset Mandiri / Penelitian Kampus**
   Pastikan pencahayaan konsisten, fokus kamera jelas pada permukaan gigi, dan label telah diverifikasi.

## Tips Kualitas Dataset

- Usahakan jumlah gambar seimbang antara `gigi_sehat` dan `gigi_karies` (minimal **200–500 gambar per kelas** agar akurasi dan generalisasi MobileNetV2 optimal).
- Hapus gambar duplikat, terlalu buram, atau tidak menampilkan gigi.
- Pastikan tidak ada gambar identik yang masuk ke data *train* dan *test* sekaligus.
