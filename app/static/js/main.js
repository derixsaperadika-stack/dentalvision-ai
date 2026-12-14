/**
 * DentalVision AI — Global Frontend Controller
 * Menangani navigasi mobile, notifikasi toast, dan pemuatan ulang status model MobileNetV2.
 */

(function () {
  const sidebar = document.getElementById("appSidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const menuBtn = document.getElementById("mobileMenuBtn");

  if (menuBtn && sidebar && backdrop) {
    const closeSidebar = () => {
      sidebar.classList.remove("open");
      backdrop.classList.remove("show");
    };
    menuBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("show");
    });
    backdrop.addEventListener("click", closeSidebar);
  }

  window.showToast = function (message, type = "info") {
    let container = document.getElementById("toastContainer");
    if (!container) {
      container = document.createElement("div");
      container.id = "toastContainer";
      container.className = "toast-container";
      document.body.appendChild(container);
    }
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.25s ease";
      setTimeout(() => toast.remove(), 260);
    }, 3600);
  };

  // Tombol Muat Ulang Model MobileNetV2 tanpa restart server
  const reloadBtn = document.getElementById("reloadModelBtn");
  if (reloadBtn) {
    reloadBtn.addEventListener("click", async () => {
      const originalText = reloadBtn.textContent;
      reloadBtn.disabled = true;
      reloadBtn.textContent = "Memeriksa folder models/...";
      try {
        const res = await fetch("/api/model-reload", { method: "POST" });
        const data = await res.json();
        if (data.model && data.model.is_ready) {
          window.showToast(
            `Model MobileNetV2 aktif (${data.model.model_file}). Memuat ulang halaman...`,
            "success"
          );
          setTimeout(() => window.location.reload(), 900);
        } else {
          window.showToast(
            "Model terlatih belum ditemukan di folder models/. Silakan latih model di Colab terlebih dahulu.",
            "error"
          );
        }
      } catch (err) {
        window.showToast("Gagal memeriksa status model.", "error");
      } finally {
        reloadBtn.disabled = false;
        reloadBtn.textContent = originalText;
      }
    });
  }
})();
