/**
 * DentalVision AI — Upload & Real-Time Prediction Script
 * Mendukung drag & drop, validasi JPG/JPEG/PNG, preview gambar, dan pengiriman ke API /api/predict.
 */

(function () {
  const form = document.getElementById("dentalUploadForm");
  if (!form) return;

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("imageInput");
  const previewBox = document.getElementById("previewBox");
  const previewImg = document.getElementById("previewImg");
  const fileNameLabel = document.getElementById("fileNameLabel");
  const fileSizeLabel = document.getElementById("fileSizeLabel");
  const clearFileBtn = document.getElementById("clearFileBtn");
  const submitBtn = document.getElementById("submitPredictBtn");
  const errorBox = document.getElementById("uploadErrorBox");
  const errorTitle = document.getElementById("uploadErrorTitle");
  const errorText = document.getElementById("uploadErrorText");

  const ALLOWED_TYPES = ["image/jpeg", "image/png"];
  const ALLOWED_EXTS = ["jpg", "jpeg", "png"];
  const MAX_BYTES = 10 * 1024 * 1024; // 10 MB

  let selectedFile = null;

  function showError(msg, title = "Proses Tidak Dapat Dilanjutkan") {
    if (!errorBox || !errorText) return;
    if (errorTitle) errorTitle.textContent = title;
    errorText.textContent = msg;
    errorBox.style.display = "flex";
    errorBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function hideError() {
    if (!errorBox) return;
    errorBox.style.display = "none";
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function validateFile(file) {
    if (!file) return "Silakan pilih file gambar terlebih dahulu.";
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!ALLOWED_EXTS.includes(ext) && !ALLOWED_TYPES.includes(file.type)) {
      return "Format file tidak valid. Harap unggah gambar berformat JPG, JPEG, atau PNG.";
    }
    if (file.size > MAX_BYTES) {
      return "Ukuran gambar melebihi batas maksimal 10 MB.";
    }
    return null;
  }

  function handleFileSelection(file) {
    hideError();
    const validationErr = validateFile(file);
    if (validationErr) {
      selectedFile = null;
      previewBox.classList.remove("visible");
      showError(validationErr);
      return;
    }

    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      fileNameLabel.textContent = file.name;
      fileSizeLabel.textContent = formatBytes(file.size);
      previewBox.classList.add("visible");
    };
    reader.readAsDataURL(file);
  }

  dropzone.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFileSelection(fileInput.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files[0]) {
      handleFileSelection(files[0]);
    }
  });

  if (clearFileBtn) {
    clearFileBtn.addEventListener("click", () => {
      selectedFile = null;
      fileInput.value = "";
      previewImg.src = "";
      previewBox.classList.remove("visible");
      hideError();
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();

    if (!selectedFile) {
      showError("Silakan pilih atau seret file gambar gigi (JPG, JPEG, PNG) terlebih dahulu.");
      return;
    }

    const formData = new FormData();
    formData.append("image", selectedFile);
    formData.append("tooth_type", document.getElementById("toothTypeSelect").value);
    formData.append("notes", document.getElementById("notesInput").value);

    const originalHtml = submitBtn.innerHTML;
    submitBtn.disabled = true;
    submitBtn.innerHTML = `<span class="spinner"></span> Memproses OpenCV & MobileNetV2...`;

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok || !data.success) {
        const title =
          data.code === "NOT_DENTAL_IMAGE"
            ? "Gambar Tidak Terdeteksi sebagai Foto Gigi"
            : "Proses Tidak Dapat Dilanjutkan";
        showError(data.error || "Gagal menjalankan identifikasi kondisi gigi.", title);
        window.showToast(data.error || "Identifikasi gagal.", "error");
        return;
      }

      window.showToast("Identifikasi selesai! Membuka halaman hasil...", "success");
      window.location.href = data.result_url;
    } catch (err) {
      showError("Tidak dapat terhubung ke server Flask lokal. Pastikan aplikasi sedang berjalan.");
      window.showToast("Kesalahan koneksi ke server.", "error");
    } finally {
      submitBtn.disabled = false;
      submitBtn.innerHTML = originalHtml;
    }
  });
})();
