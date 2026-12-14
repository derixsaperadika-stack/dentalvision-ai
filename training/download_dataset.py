"""
Script otomatis untuk menyiapkan dataset citra gigi bersih, seimbang, dan bebas bias latar:
1. Francesco/cavity-rs0uf:
   - gigi_karies : gambar dengan dominasi karies (n_cavity >= n_normal).
   - gigi_sehat  : gambar murni normal (n_cavity == 0 & n_normal > 0) +
                   crop ROI area gigi (berdasarkan union bounding box gigi normal)
                   agar kelas gigi sehat kaya akan foto close-up gigi & gusi.
2. ekacare/IntraOral_Gingivitis_Image_Captioning:
   - Foto close-up intraoral gigi sehat (non-inflamed) yang di-crop 1:1 dan
     diselaraskan pencahayaan/white-balance-nya agar selaras secara natural.

Catatan ilmiah:
Penamaan file mempertahankan ID grup asal (mis. `sehat_cavity_<split>_<id>`)
sehingga train_mobilenetv2.py melakukan split berbasis grup (tanpa data leakage).
"""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
CARIES_DIR = DATASET_DIR / "gigi_karies"
HEALTHY_DIR = DATASET_DIR / "gigi_sehat"

CAVITY_DATASET = "Francesco/cavity-rs0uf"
INTRAORAL_DATASET = "ekacare/IntraOral_Gingivitis_Image_Captioning"
SPLITS = ["train", "validation", "test"]
TARGET_EXTRA_INTRAORAL_HEALTHY = 45


def fetch_cavity_rows(split: str) -> List[Dict]:
    rows = []
    offset = 0
    page_size = 100
    while True:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={CAVITY_DATASET}&config=default&split={split}"
            f"&offset={offset}&length={page_size}"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = data.get("rows", [])
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def fetch_clean_intraoral_healthy_urls(max_images: int = 45) -> List[Tuple[str, Path]]:
    """Mengambil foto close-up intraoral gigi bersih (non-inflamed) secara paralel dari ekacare."""
    page_jobs = [("train", off) for off in range(0, 700, 25)] + [("validation", off) for off in range(0, 150, 25)]

    def fetch_page(job: Tuple[str, int]) -> List[Tuple[str, Path]]:
        split, offset = job
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={INTRAORAL_DATASET}&config=default&split={split}"
            f"&offset={offset}&length=25"
        )
        found: List[Tuple[str, Path]] = []
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return found

        for entry in data.get("rows", []):
            row = entry["row"]
            row_idx = entry["row_idx"]
            cap = (
                str(row.get("Dentist_1_caption") or "")
                + " "
                + str(row.get("Dentist_2_caption") or "")
            ).lower()
            if (
                "non-inflamed" in cap
                and "gingivitis 2" not in cap
                and "gingivitis 3" not in cap
                and "caries" not in cap
                and "cavity" not in cap
                and "decay" not in cap
            ):
                src = row["Image"]["src"]
                dest = HEALTHY_DIR / f"sehat_intraoral_{split}_{row_idx}.jpg"
                found.append((src, dest))
        return found

    selected: List[Tuple[str, Path]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_page, job) for job in page_jobs]
        for fut in as_completed(futures):
            selected.extend(fut.result())
            if len(selected) >= max_images:
                break

    # Jika filter ketat < max_images, longgarkan gingivitis 2 (tetap bebas karies & ada non-inflamed)
    if len(selected) < max_images:
        existing_names = {p.name for _, p in selected}
        with ThreadPoolExecutor(max_workers=8) as pool:
            def fetch_relaxed(job: Tuple[str, int]) -> List[Tuple[str, Path]]:
                split, offset = job
                url = (
                    f"https://datasets-server.huggingface.co/rows"
                    f"?dataset={INTRAORAL_DATASET}&config=default&split={split}"
                    f"&offset={offset}&length=25"
                )
                found: List[Tuple[str, Path]] = []
                try:
                    with urllib.request.urlopen(url, timeout=20) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                except Exception:
                    return found
                for entry in data.get("rows", []):
                    row = entry["row"]
                    row_idx = entry["row_idx"]
                    cap = (
                        str(row.get("Dentist_1_caption") or "")
                        + " "
                        + str(row.get("Dentist_2_caption") or "")
                    ).lower()
                    dest = HEALTHY_DIR / f"sehat_intraoral_{split}_{row_idx}.jpg"
                    if (
                        dest.name not in existing_names
                        and "non-inflamed" in cap
                        and "gingivitis 3" not in cap
                        and "caries" not in cap
                        and "cavity" not in cap
                    ):
                        found.append((row["Image"]["src"], dest))
                return found

            for fut in as_completed([pool.submit(fetch_relaxed, j) for j in page_jobs[:20]]):
                for item in fut.result():
                    if item[1].name not in existing_names:
                        selected.append(item)
                        existing_names.add(item[1].name)
                        if len(selected) >= max_images:
                            return selected[:max_images]

    return selected[:max_images]


def auto_white_balance_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Menyelaraskan white-balance (Gray-World halus) agar warna kamera klinis kekuningan tampak natural."""
    result = img_bgr.astype(np.float32)
    avg_b, avg_g, avg_r = np.mean(result[:, :, 0]), np.mean(result[:, :, 1]), np.mean(result[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    # Koreksi parsial (70%) agar tetap alami dan tidak over-saturated
    for idx, ch_avg in enumerate((avg_b, avg_g, avg_r)):
        if ch_avg > 1.0:
            gain = 1.0 + 0.7 * ((avg_gray / ch_avg) - 1.0)
            result[:, :, idx] *= np.clip(gain, 0.8, 1.35)
    # Sedikit naikkan kecerahan bila terlalu redup
    mean_lum = float(np.mean(result))
    if mean_lum < 120.0 and mean_lum > 10.0:
        result *= min(132.0 / mean_lum, 1.35)
    return np.clip(result, 0, 255).astype(np.uint8)


def save_jpg(img_bgr: np.ndarray, dest: Path) -> bool:
    ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return False
    enc.tofile(str(dest))
    return True


def download_cavity_item(
    url: str,
    dest: Path,
    roi_dest: Optional[Path] = None,
    bboxes: Optional[List[List[float]]] = None,
) -> Tuple[bool, int]:
    """Mengunduh gambar utama dan opsional membuat crop ROI area gigi dari bounding box."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DentalVisionAI-Thesis/1.2"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False, 0

        h, w = img.shape[:2]
        if max(h, w) > 640:
            scale = 640.0 / float(max(h, w))
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        if not save_jpg(img, dest):
            return False, 0

        saved_count = 1
        # Buat crop close-up area mulut/gigi jika wajah/latar masih cukup luas
        if roi_dest is not None and bboxes:
            ih, iw = img.shape[:2]
            sx = iw / float(w)
            sy = ih / float(h)
            xs1, ys1, xs2, ys2 = [], [], [], []
            for box in bboxes:
                # COCO format: [x, y, bw, bh]
                bx, by, bw, bh = box
                if bw > 5 and bh > 5:
                    xs1.append(bx * sx)
                    ys1.append(by * sy)
                    xs2.append((bx + bw) * sx)
                    ys2.append((by + bh) * sy)
            if xs1:
                x1, y1 = min(xs1), min(ys1)
                x2, y2 = max(xs2), max(ys2)
                bw_u, bh_u = x2 - x1, y2 - y1
                area_ratio = (bw_u * bh_u) / float(iw * ih)
                # Hanya buat crop close-up jika gigi menempati < 60% luas gambar asli
                if 0.04 < area_ratio < 0.60:
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    side = max(bw_u, bh_u) * 1.45
                    side = max(side, 180.0)
                    rx1 = int(max(0, cx - side / 2.0))
                    ry1 = int(max(0, cy - side / 2.0))
                    rx2 = int(min(iw, cx + side / 2.0))
                    ry2 = int(min(ih, cy + side / 2.0))
                    crop = img[ry1:ry2, rx1:rx2]
                    if crop.shape[0] >= 120 and crop.shape[1] >= 120:
                        crop_sq = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
                        if save_jpg(crop_sq, roi_dest):
                            saved_count += 1

        return True, saved_count
    except Exception:
        return False, 0


def download_intraoral_item(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DentalVisionAI-Thesis/1.2"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False
        h, w = img.shape[:2]
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = img[y0 : y0 + side, x0 : x0 + side]
        crop = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)
        crop = auto_white_balance_bgr(crop)
        return save_jpg(crop, dest)
    except Exception:
        return False


def remove_cross_class_duplicates(caries_dir: Path, healthy_dir: Path, mae_threshold: float = 15.0) -> int:
    def thumb(p: Path) -> np.ndarray:
        arr = np.fromfile(str(p), dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return cv2.resize(im, (32, 32)).astype(np.float32)

    sehat_list = [(p, thumb(p)) for p in sorted(healthy_dir.glob("*.jpg"))]
    karies_list = [(p, thumb(p)) for p in sorted(caries_dir.glob("*.jpg"))]

    removed = 0
    for kp, kt in karies_list:
        for _, st in sehat_list:
            if float(np.mean(np.abs(kt - st))) < mae_threshold:
                kp.unlink(missing_ok=True)
                removed += 1
                break
    return removed


def main() -> None:
    CARIES_DIR.mkdir(parents=True, exist_ok=True)
    HEALTHY_DIR.mkdir(parents=True, exist_ok=True)

    for old_f in list(CARIES_DIR.glob("*.jpg")) + list(HEALTHY_DIR.glob("*.jpg")):
        old_f.unlink(missing_ok=True)

    print("=" * 70)
    print("  Menyiapkan Dataset Gigi Bersih + ROI Close-up + White-Balance")
    print("=" * 70)

    cavity_jobs = []
    caries_base = 0
    healthy_base = 0
    dropped_ambiguous = 0

    for split in SPLITS:
        print(f"[1/3] Mengambil metadata {CAVITY_DATASET} split '{split}'...")
        rows = fetch_cavity_rows(split)
        for entry in rows:
            row = entry["row"]
            img_id = row["image_id"]
            img_url = row["image"]["src"]
            objs = row.get("objects", {})
            cats = objs.get("category", [])
            bboxes = objs.get("bbox", [])
            n_cav = cats.count(1)
            n_norm = cats.count(2)

            if n_cav > 0 and n_cav >= n_norm:
                dest = CARIES_DIR / f"karies_{split}_{img_id}.jpg"
                cavity_jobs.append((img_url, dest, None, None))
                caries_base += 1
            elif n_cav == 0 and n_norm > 0:
                dest = HEALTHY_DIR / f"sehat_{split}_{img_id}.jpg"
                roi_dest = HEALTHY_DIR / f"sehat_{split}_{img_id}__roi.jpg"
                cavity_jobs.append((img_url, dest, roi_dest, bboxes))
                healthy_base += 1
            else:
                dropped_ambiguous += 1

    print(
        f"  Dari {CAVITY_DATASET}: Karies={caries_base}, "
        f"Sehat murni={healthy_base} (+ROI close-up), Ambigu dibuang={dropped_ambiguous}"
    )

    print(f"\n[2/3] Mengambil foto close-up intraoral sehat dari {INTRAORAL_DATASET}...")
    extra_healthy = fetch_clean_intraoral_healthy_urls(max_images=TARGET_EXTRA_INTRAORAL_HEALTHY)
    print(f"  Ditemukan {len(extra_healthy)} foto intraoral sehat tambahan.")

    print(f"\n[3/3] Mengunduh & memproses gambar...")
    saved_cavity = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(download_cavity_item, u, d, rd, bb) for u, d, rd, bb in cavity_jobs]
        for idx, f in enumerate(as_completed(futs), 1):
            ok, n = f.result()
            saved_cavity += n
            if idx % 100 == 0 or idx == len(cavity_jobs):
                print(f"  cavity-rs0uf: {idx}/{len(cavity_jobs)} (tersimpan={saved_cavity})")

    saved_extra = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(download_intraoral_item, u, d) for u, d in extra_healthy]
        for f in as_completed(futs):
            if f.result():
                saved_extra += 1
    print(f"  intraoral sehat tambahan tersimpan: {saved_extra}/{len(extra_healthy)}")

    dup_removed = remove_cross_class_duplicates(CARIES_DIR, HEALTHY_DIR)
    final_caries = len(list(CARIES_DIR.glob("*.jpg")))
    final_healthy = len(list(HEALTHY_DIR.glob("*.jpg")))

    print("\n" + "=" * 70)
    print("  Dataset Siap!")
    print(f"  - Duplikat lintas kelas dihapus : {dup_removed}")
    print(f"  - dataset/gigi_karies           : {final_caries} gambar")
    print(f"  - dataset/gigi_sehat            : {final_healthy} gambar")
    print(f"  - Total dataset                 : {final_caries + final_healthy} gambar")
    print("=" * 70)


if __name__ == "__main__":
    main()
