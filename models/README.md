# Folder Model AI Terlatih (MobileNetV2)

Letakkan file model hasil pelatihan Google Colab atau pelatihan lokal ke dalam folder ini:

```text
models/
├── mobilenetv2_dental_caries.keras   # File model utama hasil training MobileNetV2
└── model_metadata.json               # Metadata kelas, preprocessing CLAHE, & metrik evaluasi
```

> **Catatan Penting:**
> Aplikasi ini **tidak menggunakan prediksi palsu atau data dummy**. Apabila file `mobilenetv2_dental_caries.keras` belum diletakkan di folder ini, website tetap dapat dibuka dan dieksplorasi, tetapi fitur identifikasi AI akan menampilkan status **"Model Belum Tersedia"** hingga Anda menaruh model hasil training asli Anda.
