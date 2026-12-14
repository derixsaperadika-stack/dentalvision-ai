/**
 * DentalVision AI — History Management Script
 * Menangani penghapusan item riwayat dan pembersihan seluruh riwayat via REST API.
 */

(function () {
  const deleteButtons = document.querySelectorAll(".btn-delete-history");
  deleteButtons.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-id");
      if (!id) return;
      if (!window.confirm("Hapus catatan hasil identifikasi ini dari riwayat?")) return;

      btn.disabled = true;
      try {
        const res = await fetch(`/api/history/${id}`, { method: "DELETE" });
        const data = await res.json();
        if (res.ok && data.success) {
          const row = document.getElementById(`history-row-${id}`);
          if (row) row.remove();
          window.showToast("Data riwayat berhasil dihapus.", "success");
          setTimeout(() => window.location.reload(), 450);
        } else {
          window.showToast(data.error || "Gagal menghapus data riwayat.", "error");
          btn.disabled = false;
        }
      } catch (err) {
        window.showToast("Terjadi kesalahan saat menghapus data.", "error");
        btn.disabled = false;
      }
    });
  });

  const clearAllBtn = document.getElementById("clearAllHistoryBtn");
  if (clearAllBtn) {
    clearAllBtn.addEventListener("click", async () => {
      if (!window.confirm("Apakah Anda yakin ingin menghapus SELURUH riwayat identifikasi?")) return;
      clearAllBtn.disabled = true;
      try {
        const res = await fetch("/api/history", { method: "DELETE" });
        const data = await res.json();
        if (res.ok && data.success) {
          window.showToast(`Berhasil menghapus ${data.deleted_count} riwayat.`, "success");
          setTimeout(() => window.location.reload(), 450);
        } else {
          window.showToast("Gagal membersihkan riwayat.", "error");
          clearAllBtn.disabled = false;
        }
      } catch (err) {
        window.showToast("Terjadi kesalahan jaringan.", "error");
        clearAllBtn.disabled = false;
      }
    });
  }
})();
