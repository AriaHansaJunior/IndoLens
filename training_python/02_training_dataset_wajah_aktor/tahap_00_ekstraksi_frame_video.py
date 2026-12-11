"""Tahap 00 (Opsional — Ekstraksi Video): Mengekstrak kandidat potongan wajah tajam dari rekaman video film menggunakan YOLOv8 mandiri untuk kurasi manual sebelum masuk ke dataset FaceNet."""

import json
import re
import sys
import time
from pathlib import Path
import cv2
import numpy as np

# Menambahkan root proyek, folder training_python, dan folder python ke sys.path
FOLDER_SUBMODUL_INI = Path(__file__).resolve().parent
FOLDER_TRAINING_PYTHON = FOLDER_SUBMODUL_INI.parent
FOLDER_ROOT = FOLDER_TRAINING_PYTHON.parent
for path_tambahan in [FOLDER_ROOT, FOLDER_TRAINING_PYTHON, FOLDER_SUBMODUL_INI, FOLDER_ROOT / "python"]:
    if str(path_tambahan) not in sys.path:
        sys.path.insert(0, str(path_tambahan))

import konfigurasi_training as konfig
from yolo.detector import (
    muat_model_hasil_training_yolo,
    deteksi_kotak_wajah_pada_frame,
)
from yolo.face_cropper import (
    potong_kotak_wajah_dengan_margin,
    validasi_potongan_wajah,
    validasi_ukuran_bbox_yolo,
)
from utils.image_preprocessor import evaluasi_kualitas_potongan_wajah
from tahap_01_crop_dan_preprocess_wajah import (
    hitung_sidik_visual_wajah,
    apakah_duplikat_visual,
)


def bentuk_nama_klip_aman(teks_nama: str) -> str:
    """Menyederhanakan nama file video menjadi prefix snake_case bersih agar aman untuk nama file kandidat."""
    teks_bersih = re.sub(r"[^a-zA-Z0-9]+", "_", str(teks_nama or "").strip()).lower().strip("_")
    return teks_bersih[:40] or "klip_video"


def ekstrak_kandidat_wajah_dari_satu_video(
    path_video: str | Path,
    folder_output: str | Path,
    prefix_nama: str | None = None,
    nomor_video: int = 1,
    interval_detik: float = 0.8,
    batas_maks_potongan: int = 80,
    ambang_conf_yolo: float = 0.60,
    ukuran_minimum_bbox: int = 64,
    ambang_blur_laplacian: float = 35.0,
    batas_luminansi_gelap: float = 38.0,
    batas_luminansi_terang: float = 230.0,
    rasio_margin_crop: float = konfig.RASIO_MARGIN_CROP_WAJAH,
) -> dict:
    """
    Membaca satu file video dengan interval waktu tertentu, mendeteksi seluruh wajah memakai bobot
    hasil_training_yolov8_wajah.pt (tanpa pre-trained), menyaring ukuran bbox (>= 64x64), ketajaman
    Laplacian, luminansi, dan deduplikasi visual, lalu menyimpan kandidat potongan wajah persegi ke
    folder_output untuk kurasi manual pengguna sebelum dipindah ke wajah_aktor_target/.
    """
    path_vid = Path(path_video).resolve()
    if not path_vid.exists():
        raise FileNotFoundError(f"File video tidak ditemukan di: {path_vid}")

    folder_tujuan = Path(folder_output).resolve()
    folder_tujuan.mkdir(parents=True, exist_ok=True)
    muat_model_hasil_training_yolo(konfig.FILE_BOBOT_HASIL_TRAINING_YOLO)

    cap = cv2.VideoCapture(str(path_vid))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka file video: {path_vid}")

    fps_video = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frame_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    durasi_detik = round(total_frame_video / max(fps_video, 1.0), 2)
    langkah_frame = max(1, int(round(fps_video * max(0.2, float(interval_detik)))))

    prefix_bersih = bentuk_nama_klip_aman(prefix_nama or path_vid.stem)
    daftar_sidik_tersimpan: list[np.ndarray] = []
    daftar_file_tersimpan: list[str] = []

    jumlah_frame_diperiksa = 0
    jumlah_wajah_terdeteksi = 0
    jumlah_ditolak_conf_atau_kecil = 0
    jumlah_ditolak_kualitas = 0
    jumlah_ditolak_duplikat = 0

    waktu_mulai = time.time()
    indeks_frame_saat_ini = 0
    nomor_sampel_frame = 0

    while indeks_frame_saat_ini < total_frame_video and len(daftar_file_tersimpan) < int(batas_maks_potongan):
        cap.set(cv2.CAP_PROP_POS_FRAMES, indeks_frame_saat_ini)
        berhasil_baca, frame_bgr = cap.read()
        if not berhasil_baca or frame_bgr is None:
            break

        jumlah_frame_diperiksa += 1
        nomor_sampel_frame += 1
        daftar_hasil_yolo = deteksi_kotak_wajah_pada_frame(frame_bgr)

        indeks_wajah_di_frame = 0
        for hasil_item in daftar_hasil_yolo:
            kumpulan_kotak = getattr(hasil_item, "boxes", None)
            if kumpulan_kotak is None:
                continue

            for kotak in kumpulan_kotak:
                if len(daftar_file_tersimpan) >= int(batas_maks_potongan):
                    break

                jumlah_wajah_terdeteksi += 1
                skor_conf = float(kotak.conf[0].cpu().numpy().item())
                xyxy = kotak.xyxy[0].cpu().numpy().tolist()
                bbox = [int(round(v)) for v in xyxy]

                if skor_conf < float(ambang_conf_yolo) or not validasi_ukuran_bbox_yolo(
                    bbox,
                    ukuran_minimum_piksel=int(ukuran_minimum_bbox),
                ):
                    jumlah_ditolak_conf_atau_kecil += 1
                    continue

                potongan_bgr = potong_kotak_wajah_dengan_margin(
                    frame_bgr,
                    bbox,
                    rasio_margin=float(rasio_margin_crop),
                    wajib_persegi=True,
                )
                if not validasi_potongan_wajah(potongan_bgr, ukuran_minimum_piksel=int(ukuran_minimum_bbox)):
                    jumlah_ditolak_conf_atau_kecil += 1
                    continue

                lolos_kualitas, _, _ = evaluasi_kualitas_potongan_wajah(
                    potongan_bgr,
                    ambang_blur_laplacian=float(ambang_blur_laplacian),
                    batas_luminansi_gelap=float(batas_luminansi_gelap),
                    batas_luminansi_terang=float(batas_luminansi_terang),
                )
                if not lolos_kualitas:
                    jumlah_ditolak_kualitas += 1
                    continue

                potongan_rgb = cv2.cvtColor(potongan_bgr, cv2.COLOR_BGR2RGB)
                sidik_visual = hitung_sidik_visual_wajah(potongan_rgb)
                if apakah_duplikat_visual(sidik_visual, daftar_sidik_tersimpan):
                    jumlah_ditolak_duplikat += 1
                    continue

                indeks_wajah_di_frame += 1
                nama_file_out = (
                    f"{prefix_bersih}_vid{int(nomor_video):02d}"
                    f"_f{nomor_sampel_frame:03d}_w{indeks_wajah_di_frame:02d}.jpg"
                )
                path_file_out = folder_tujuan / nama_file_out
                cv2.imwrite(str(path_file_out), potongan_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                daftar_sidik_tersimpan.append(sidik_visual)
                daftar_file_tersimpan.append(nama_file_out)

        indeks_frame_saat_ini += langkah_frame

    cap.release()
    ringkasan = {
        "path_video": str(path_vid),
        "folder_output": str(folder_tujuan),
        "durasi_detik": durasi_detik,
        "fps_video": round(fps_video, 2),
        "interval_detik": float(interval_detik),
        "jumlah_frame_diperiksa": jumlah_frame_diperiksa,
        "jumlah_wajah_terdeteksi": jumlah_wajah_terdeteksi,
        "jumlah_kandidat_tersimpan": len(daftar_file_tersimpan),
        "jumlah_ditolak_conf_atau_kecil": jumlah_ditolak_conf_atau_kecil,
        "jumlah_ditolak_kualitas": jumlah_ditolak_kualitas,
        "jumlah_ditolak_duplikat": jumlah_ditolak_duplikat,
        "durasi_ekstraksi_detik": round(time.time() - waktu_mulai, 2),
        "daftar_file_tersimpan": daftar_file_tersimpan,
    }
    (folder_tujuan / "ringkasan_ekstraksi_video.json").write_text(
        json.dumps(ringkasan, indent=2),
        encoding="utf-8",
    )
    return ringkasan


def ekstrak_semua_video_sumber_dataset(
    folder_video_sumber: Path = konfig.FOLDER_VIDEO_SUMBER_AKTOR,
    folder_kandidat_output: Path = konfig.FOLDER_KANDIDAT_FRAME_VIDEO,
    interval_detik: float = 0.8,
    batas_maks_potongan_per_video: int = 60,
) -> dict:
    """
    Memindai seluruh file video di dalam folder_video_sumber/<slug_aktor_atau_kategori>/,
    mengekstrak kandidat potongan wajah menggunakan YOLOv8 mandiri ke folder_kandidat_output/,
    dan mengembalikan rekapitulasi jumlah kandidat yang siap dikurasi manual oleh pengguna.
    """
    konfig.pastikan_semua_folder_tersedia()
    folder_sumber = Path(folder_video_sumber)
    folder_out = Path(folder_kandidat_output)
    hasil_per_video: list[dict] = []

    if not folder_sumber.exists():
        return {"total_video_diproses": 0, "total_kandidat_tersimpan": 0, "rincian": []}

    for sub_folder in sorted(folder_sumber.iterdir()):
        if not sub_folder.is_dir() or sub_folder.name.startswith("."):
            continue
        daftar_video = [
            f
            for f in sorted(sub_folder.iterdir())
            if f.is_file() and f.suffix.lower() in konfig.DAFTAR_EKSTENSI_VIDEO_VALID
        ]
        for idx_vid, path_vid in enumerate(daftar_video, start=1):
            tujuan_klip = folder_out / sub_folder.name / bentuk_nama_klip_aman(path_vid.stem)
            ringkasan = ekstrak_kandidat_wajah_dari_satu_video(
                path_video=path_vid,
                folder_output=tujuan_klip,
                prefix_nama=sub_folder.name,
                nomor_video=idx_vid,
                interval_detik=interval_detik,
                batas_maks_potongan=batas_maks_potongan_per_video,
            )
            hasil_per_video.append(ringkasan)

    total_tersimpan = sum(item["jumlah_kandidat_tersimpan"] for item in hasil_per_video)
    print(
        f"[OK] Ekstraksi video selesai: {len(hasil_per_video)} video diproses -> "
        f"{total_tersimpan} kandidat potongan wajah disimpan ke {folder_out}"
    )
    print(
        "[!] Wajib lakukan kurasi manual (hapus wajah yang bukan aktor target) sebelum memindahkan "
        "file ke wajah_aktor_target/<slug_aktor>/ atau wajah_orang_random/."
    )
    return {
        "total_video_diproses": len(hasil_per_video),
        "total_kandidat_tersimpan": total_tersimpan,
        "rincian": hasil_per_video,
    }


if __name__ == "__main__":
    ekstrak_semua_video_sumber_dataset()
