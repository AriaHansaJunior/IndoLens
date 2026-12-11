"""Tahap 01: Deteksi kotak wajah dengan YOLOv8 (>=48x48), pemotongan persegi margin 8%, augmentasi train, dan normalisasi 160x160."""

from collections import Counter
import hashlib
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path
import cv2
import numpy as np

# Menambahkan root proyek, folder training_python, dan folder python ke sys.path untuk eksekusi Jupyter Notebook
FOLDER_SUBMODUL_INI = Path(__file__).resolve().parent
FOLDER_TRAINING_PYTHON = FOLDER_SUBMODUL_INI.parent
FOLDER_ROOT = FOLDER_TRAINING_PYTHON.parent
for path_tambahan in [FOLDER_ROOT, FOLDER_TRAINING_PYTHON, FOLDER_SUBMODUL_INI, FOLDER_ROOT / "python"]:
    if str(path_tambahan) not in sys.path:
        sys.path.insert(0, str(path_tambahan))

import konfigurasi_training as konfig
from config.dataset import (
    KONFIGURASI_PREPROCESSING_BAKU,
    PREPROCESSING_SIGNATURE_AKTIF,
    UKURAN_MINIMUM_BBOX_WAJAH_YOLO,
)
from yolo.detector import muat_model_hasil_training_yolo, deteksi_kotak_wajah_pada_frame
from yolo.face_cropper import (
    potong_kotak_wajah_dengan_margin,
    validasi_potongan_wajah,
    validasi_ukuran_bbox_yolo,
)
from utils.image_loader import baca_file_gambar_ke_array, ubah_format_bgr_ke_rgb
from utils.image_preprocessor import (
    ubah_ukuran_piksel_wajah,
    normalisasi_piksel_standar,
    buat_augmentasi_citra_wajah,
)


def bentuk_slug_nama_aktor(teks_nama: str) -> str:
    """
    Mengubah nama lengkap atau nama folder aktor menjadi format huruf kecil dengan garis bawah (snake_case).
    """
    teks_tanpa_id = re.sub(r"^\d+[-_]+", "", str(teks_nama).strip())
    return re.sub(r"[^a-zA-Z0-9]+", "_", teks_tanpa_id).lower().strip("_")


def hitung_sidik_visual_wajah(citra_rgb_160x160: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Menghitung sidik visual 32x32 skala abu-abu mentah dan ternormalisasi dari crop wajah 160x160
    untuk menyaring duplikat foto identik/nyaris-identik beda format (.png/.jpg) atau beda resolusi pada aktor target.
    """
    abu_kecil = cv2.resize(
        cv2.cvtColor(citra_rgb_160x160, cv2.COLOR_RGB2GRAY),
        (32, 32),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    norm_rata = abu_kecil - float(np.mean(abu_kecil))
    panjang_norm = float(np.linalg.norm(norm_rata))
    sidik_norm = (norm_rata / panjang_norm) if panjang_norm > 1e-6 else norm_rata
    return abu_kecil, sidik_norm


def apakah_duplikat_visual(
    sidik_kandidat: tuple[np.ndarray, np.ndarray],
    daftar_sidik_tersimpan: list[tuple[np.ndarray, np.ndarray]],
) -> bool:
    """
    Membandingkan sidik visual wajah kandidat (asli dan flip horizontal) terhadap daftar wajah aktor
    yang sudah diproses agar foto kembar lintas ekstensi/kompresi tidak masuk ganda ke data latih dan validasi.
    """
    abu_kandidat, norm_kandidat = sidik_kandidat
    abu_cermin = abu_kandidat[:, ::-1]
    norm_cermin = norm_kandidat[:, ::-1]

    for abu_ada, norm_ada in daftar_sidik_tersimpan:
        mae_asli = float(np.mean(np.abs(abu_kandidat - abu_ada)))
        mae_cermin = float(np.mean(np.abs(abu_cermin - abu_ada)))
        mae_terkecil = min(mae_asli, mae_cermin)

        cos_asli = float(np.sum(norm_kandidat * norm_ada))
        cos_cermin = float(np.sum(norm_cermin * norm_ada))
        cos_terbesar = max(cos_asli, cos_cermin)

        if mae_terkecil <= 7.5 or (cos_terbesar >= 0.965 and mae_terkecil <= 12.0):
            return True
    return False


def hitung_hash_md5_file(path_file: Path) -> str:
    """
    Menghitung nilai hash MD5 dari isi biner file gambar untuk menyaring duplikasi file biner identik
    tanpa menghapus file asli di penyimpanan.
    """
    objek_md5 = hashlib.md5()
    with open(path_file, "rb") as file_baca:
        for potongan in iter(lambda: file_baca.read(65536), b""):
            objek_md5.update(potongan)
    return objek_md5.hexdigest()


def kumpulkan_inventaris_sumber_filesystem() -> dict:
    """
    Mencatat statistik eksak jumlah file dan rincian ekstensi pada folder dataset sumber
    (wajah_aktor_target dan wajah_orang_random) ke dalam manifest agar dapat diaudit secara deterministik.
    """
    inventaris_aktor: dict[str, dict] = {}
    total_file_aktor_valid = 0

    if konfig.FOLDER_WAJAH_AKTOR_TARGET.exists():
        for folder_aktor in sorted(konfig.FOLDER_WAJAH_AKTOR_TARGET.iterdir()):
            if not folder_aktor.is_dir() or folder_aktor.name.startswith("."):
                continue
            slug_aktor = bentuk_slug_nama_aktor(folder_aktor.name)
            if slug_aktor not in konfig.PETA_SLUG_AKTOR_TARGET_RESMI:
                continue
            semua_file = [f for f in sorted(folder_aktor.iterdir()) if f.is_file()]
            file_valid = [f for f in semua_file if f.suffix.lower() in konfig.DAFTAR_EKSTENSI_GAMBAR_VALID]
            hitung_ext = dict(sorted(Counter(f.suffix.lower() for f in file_valid).items()))
            inventaris_aktor[slug_aktor] = {
                "total_file_di_folder": len(semua_file),
                "total_gambar_valid": len(file_valid),
                "rincian_ekstensi": hitung_ext,
            }
            total_file_aktor_valid += len(file_valid)

    file_random_semua = (
        [f for f in sorted(konfig.FOLDER_WAJAH_ORANG_RANDOM.rglob("*")) if f.is_file()]
        if konfig.FOLDER_WAJAH_ORANG_RANDOM.exists()
        else []
    )
    file_random_valid = [
        f for f in file_random_semua if f.suffix.lower() in konfig.DAFTAR_EKSTENSI_GAMBAR_VALID
    ]
    ext_random = dict(sorted(Counter(f.suffix.lower() for f in file_random_valid).items()))

    return {
        "sumber_aktor_tunggal": str(konfig.FOLDER_WAJAH_AKTOR_TARGET),
        "sumber_random_tunggal": str(konfig.FOLDER_WAJAH_ORANG_RANDOM),
        "total_gambar_aktor_valid": total_file_aktor_valid,
        "aktor_per_slug": inventaris_aktor,
        "total_file_random_di_folder": len(file_random_semua),
        "total_gambar_random_valid": len(file_random_valid),
        "rincian_ekstensi_random": ext_random,
    }


def ambil_daftar_foto_aktor_dari_dataset() -> tuple[dict[str, dict], int]:
    """
    Mengumpulkan foto wajah 7 aktor target dari satu sumber tunggal tetap yaitu
    python/datasets/dataset_facenet_aktor/wajah_aktor_target/<slug_aktor> dengan deduplikasi hash MD5.
    Tidak bergantung pada MySQL atau folder storage aplikasi agar image_id dan nama file .npy 100% konsisten.
    """
    peta_aktor: dict[str, dict] = {}
    total_duplikat_md5_aktor = 0

    if not konfig.FOLDER_WAJAH_AKTOR_TARGET.exists():
        return peta_aktor, total_duplikat_md5_aktor

    for folder_aktor in sorted(konfig.FOLDER_WAJAH_AKTOR_TARGET.iterdir()):
        if not folder_aktor.is_dir() or folder_aktor.name.startswith("."):
            continue

        slug_aktor = bentuk_slug_nama_aktor(folder_aktor.name)
        if slug_aktor not in konfig.PETA_SLUG_AKTOR_TARGET_RESMI:
            continue

        kumpulan_hash_aktor: set[str] = set()
        daftar_foto_unik: list[dict] = []

        for file_gambar in sorted(folder_aktor.iterdir()):
            if not file_gambar.is_file() or file_gambar.suffix.lower() not in konfig.DAFTAR_EKSTENSI_GAMBAR_VALID:
                continue

            nilai_hash = hitung_hash_md5_file(file_gambar)
            if nilai_hash in kumpulan_hash_aktor:
                total_duplikat_md5_aktor += 1
                continue

            kumpulan_hash_aktor.add(nilai_hash)
            daftar_foto_unik.append(
                {
                    "image_id": file_gambar.stem,
                    "path_file": file_gambar.resolve(),
                    "hash_md5": nilai_hash,
                    "sumber_data": "dataset_wajah_aktor_target",
                }
            )

        if daftar_foto_unik:
            peta_aktor[slug_aktor] = {
                "actor_id": konfig.PETA_ID_AKTOR_TARGET_RESMI[slug_aktor],
                "full_name": konfig.PETA_SLUG_AKTOR_TARGET_RESMI[slug_aktor],
                "slug_aktor": slug_aktor,
                "daftar_foto": daftar_foto_unik,
            }

    return peta_aktor, total_duplikat_md5_aktor


# Menyediakan alias kompatibilitas pemanggilan modul
def ambil_daftar_foto_aktor_dari_mysql_dan_folder() -> dict[str, dict]:
    peta_aktor, _ = ambil_daftar_foto_aktor_dari_dataset()
    return peta_aktor


def pilih_potongan_wajah_utama_dari_gambar(
    gambar_bgr: np.ndarray,
    rasio_margin: float = konfig.RASIO_MARGIN_CROP_WAJAH,
    ukuran_minimum_bbox: int = UKURAN_MINIMUM_BBOX_WAJAH_YOLO,
) -> tuple[np.ndarray | None, list[int] | None, float, str]:
    """
    Mendeteksi kotak wajah pada gambar_bgr menggunakan model YOLOv8 tanpa fallback potong tengah.
    Memilih satu wajah utama dengan skor (confidence * luas_kotak) tertinggi, lalu memeriksa:
    1. Apakah terdapat wajah terdeteksi (jika tidak ada -> 'no_face_detected').
    2. Apakah ukuran bounding box asli YOLO sebelum margin >= 48x48 piksel (jika kurang -> 'skipped_too_small').
    3. Apakah potongan persegi 1:1 dengan margin 8% dapat dibentuk murni dari piksel asli gambar sumber
       tanpa padding buatan dan tanpa peregangan aspek (jika melebihi batas gambar -> 'skipped_invalid_crop').
    """
    if gambar_bgr is None or gambar_bgr.size == 0:
        return None, None, 0.0, "no_face_detected"

    daftar_hasil_mentah = deteksi_kotak_wajah_pada_frame(gambar_bgr)
    kandidat_kotak: list[dict] = []

    for hasil_item in daftar_hasil_mentah:
        kumpulan_kotak = getattr(hasil_item, "boxes", None)
        if kumpulan_kotak is None:
            continue
        for kotak in kumpulan_kotak:
            xyxy = kotak.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            skor_conf = float(kotak.conf[0].cpu().numpy().item())
            luas = max(1, (x2 - x1) * (y2 - y1))
            kandidat_kotak.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": skor_conf,
                    "skor_utama": skor_conf * luas,
                }
            )

    if not kandidat_kotak:
        return None, None, 0.0, "no_face_detected"

    kandidat_terbaik = max(kandidat_kotak, key=lambda item: item["skor_utama"])
    bbox_utama = kandidat_terbaik["bbox"]
    conf_utama = float(kandidat_terbaik["confidence"])

    # 1. Memeriksa ukuran minimum bounding box asli YOLO sebelum perluasan margin (>= 48x48 piksel)
    if not validasi_ukuran_bbox_yolo(bbox_utama, ukuran_minimum_piksel=ukuran_minimum_bbox):
        return None, bbox_utama, conf_utama, "skipped_too_small"

    # 2. Membentuk potongan persegi 1:1 dari gambar sumber asli dengan pergeseran jendela di dalam batas frame
    potongan_persegi = potong_kotak_wajah_dengan_margin(
        gambar_bgr,
        bbox_utama,
        rasio_margin=rasio_margin,
        wajib_persegi=True,
    )
    if not validasi_potongan_wajah(
        potongan_persegi,
        ukuran_minimum_piksel=ukuran_minimum_bbox,
        wajib_persegi=True,
    ):
        return None, bbox_utama, conf_utama, "skipped_invalid_crop"

    return potongan_persegi, bbox_utama, conf_utama, "valid"


def baca_peta_split_tersimpan(path_manifest: Path) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """
    Membaca assignment split ('train' / 'val') yang sudah tersimpan di manifest_preprocessing_wajah.json
    agar penetapan split image_id bersifat persisten dan tidak berubah saat Tahap 01 dijalankan ulang.
    """
    peta_split_aktor_lama: dict[str, dict[str, str]] = {}
    peta_split_random_lama: dict[str, str] = {}

    if not path_manifest.exists():
        return peta_split_aktor_lama, peta_split_random_lama

    try:
        data_lama = json.loads(path_manifest.read_text(encoding="utf-8"))
        for slug_aktor, info_aktor in data_lama.get("aktor", {}).items():
            peta_slug = peta_split_aktor_lama.setdefault(slug_aktor, {})
            for item_asli in info_aktor.get("sampel_asli", []):
                id_gbr = str(item_asli.get("image_id", ""))
                nilai_split = item_asli.get("split")
                if id_gbr and nilai_split in {"train", "val"}:
                    peta_slug[id_gbr] = nilai_split

        for item_rand in data_lama.get("orang_random", []):
            kunci_rand = str(item_rand.get("hash_md5") or item_rand.get("id_sampel") or "")
            nilai_split_r = item_rand.get("split")
            if kunci_rand and nilai_split_r in {"train", "val"}:
                peta_split_random_lama[kunci_rand] = nilai_split_r
    except Exception:
        pass

    return peta_split_aktor_lama, peta_split_random_lama


def ekstrak_kunci_grup_sampel(kunci_sampel: str) -> str:
    """
    Mengekstrak kunci grup video dari nama/ID sampel agar seluruh frame yang berasal dari satu klip video
    (misalnya 'brandon_salim_vid01_f004_w01' -> grup 'brandon_salim_vid01') selalu masuk utuh ke satu split
    (100% train atau 100% val) dan bebas data leakage. Foto non-video tetap berdiri sebagai grup tunggal.
    """
    import re

    cocok_video = re.match(r"^(.+_vid\d+)_f\d+(?:_w\d+)?$", str(kunci_sampel).strip(), flags=re.IGNORECASE)
    if cocok_video:
        return cocok_video.group(1).lower()
    return str(kunci_sampel).strip()


def tetapkan_split_train_val_persisten(
    daftar_kunci_unik: list[str],
    peta_split_lama: dict[str, str],
    rasio_train: float = konfig.RASIO_SPLIT_TRAIN_FACENET,
    seed_acak: int = konfig.NILAI_SEED_ACAK,
) -> dict[str, str]:
    """
    Menetapkan pembagian 'train' (80%) dan 'val' (20%) secara deterministik berbasis grup video (group-aware):
    1. Mempertahankan assignment split lama untuk seluruh foto/grup yang sudah tercatat di manifest sebelumnya.
    2. Mengelompokkan frame dari klip video yang sama (_vidNN_fNNN) ke satu grup atomik agar tidak pernah
       terpecah ke train dan val secara bersamaan (anti data leakage).
    """
    if not daftar_kunci_unik:
        return {}

    grup_ke_kunci: dict[str, list[str]] = {}
    for kunci in sorted(daftar_kunci_unik):
        kunci_grup = ekstrak_kunci_grup_sampel(kunci)
        grup_ke_kunci.setdefault(kunci_grup, []).append(kunci)

    peta_hasil: dict[str, str] = {}
    daftar_grup_baru: list[str] = []
    jumlah_train_saat_ini = 0
    jumlah_val_saat_ini = 0

    for kunci_grup, anggota_grup in sorted(grup_ke_kunci.items()):
        split_anggota_lama = {peta_split_lama[k] for k in anggota_grup if k in peta_split_lama}
        if len(split_anggota_lama) == 1 and all(k in peta_split_lama for k in anggota_grup):
            split_tetap = next(iter(split_anggota_lama))
            for k in anggota_grup:
                peta_hasil[k] = split_tetap
            if split_tetap == "train":
                jumlah_train_saat_ini += len(anggota_grup)
            else:
                jumlah_val_saat_ini += len(anggota_grup)
        else:
            daftar_grup_baru.append(kunci_grup)

    if not daftar_grup_baru:
        if "train" in peta_hasil.values() and "val" in peta_hasil.values():
            return peta_hasil
        if len(grup_ke_kunci) <= 2:
            return {k: "train" for k in daftar_kunci_unik}

    generator_acak = random.Random(seed_acak)
    generator_acak.shuffle(daftar_grup_baru)

    total_seluruh_sampel = len(daftar_kunci_unik)
    target_train_total = max(1, int(round(total_seluruh_sampel * float(rasio_train))))

    for idx_g, kunci_grup in enumerate(daftar_grup_baru):
        anggota_grup = grup_ke_kunci[kunci_grup]
        sisa_grup_setelah_ini = len(daftar_grup_baru) - idx_g - 1

        # Menjamin subset val tidak kosong bila tersedia lebih dari 1 grup dan masih ada grup tersisa
        if jumlah_val_saat_ini == 0 and sisa_grup_setelah_ini == 0 and jumlah_train_saat_ini > 0:
            split_pilih = "val"
        elif jumlah_train_saat_ini == 0:
            split_pilih = "train"
        elif (jumlah_train_saat_ini + len(anggota_grup)) <= target_train_total or (
            abs((jumlah_train_saat_ini + len(anggota_grup)) - target_train_total)
            <= abs(jumlah_train_saat_ini - target_train_total)
            and (jumlah_val_saat_ini > 0 or sisa_grup_setelah_ini > 0)
        ):
            split_pilih = "train"
        else:
            split_pilih = "val"

        for k in anggota_grup:
            peta_hasil[k] = split_pilih
        if split_pilih == "train":
            jumlah_train_saat_ini += len(anggota_grup)
        else:
            jumlah_val_saat_ini += len(anggota_grup)

    return peta_hasil


def simpan_citra_dan_tensor_wajah(
    citra_rgb_160x160: np.ndarray,
    path_file_jpg: Path,
    path_file_npy: Path,
) -> dict:
    """
    Menyimpan citra wajah RGB 160x160 sebelum normalisasi ke dalam file .jpg (untuk inspeksi visual)
    dan menyimpan array piksel ternormalisasi (float32 160x160x3 HWC) ke dalam file .npy.
    """
    path_file_jpg.parent.mkdir(parents=True, exist_ok=True)
    path_file_npy.parent.mkdir(parents=True, exist_ok=True)

    citra_bgr_160x160 = cv2.cvtColor(citra_rgb_160x160, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path_file_jpg), citra_bgr_160x160)

    tensor_ternormalisasi = normalisasi_piksel_standar(citra_rgb_160x160)
    np.save(str(path_file_npy), tensor_ternormalisasi)

    return {
        "path_preview_jpg": str(path_file_jpg),
        "path_tensor_npy": str(path_file_npy),
        "resolusi": list(konfig.UKURAN_RESOLUSI_WAJAH_FACENET),
    }


def ekstrak_dan_preprocess_wajah_dataset(
    aktifkan_augmentasi_aktor: bool = True,
    rasio_margin_crop: float = konfig.RASIO_MARGIN_CROP_WAJAH,
    ukuran_minimum_bbox: int = UKURAN_MINIMUM_BBOX_WAJAH_YOLO,
) -> dict:
    """
    Memuat model YOLOv8 (hasil_training_yolov8_wajah.pt) di GPU RTX 4060,
    membaca sumber tunggal wajah_aktor_target/ dan wajah_orang_random/ dengan deduplikasi MD5,
    memvalidasi ukuran bbox asli YOLO (>= 48x48 piksel sebelum margin),
    membentuk crop persegi 1:1 murni dari piksel sumber dengan margin 8% tanpa BORDER_REPLICATE,
    menetapkan pembagian split train/val persisten (augmentasi offline hanya dibuat untuk split train),
    serta menyimpan preview .jpg dan tensor .npy ke folder crop_wajah_160x160/.
    """
    konfig.aktifkan_output_notebook_unlimited()
    konfig.pastikan_semua_folder_tersedia()
    _, _, info_perangkat_gpu = konfig.pilih_perangkat_gpu_rtx_wajib(wajib_cuda=True)

    print("=" * 78)
    print("  TAHAP 01: DETEKSI CROP WAJAH PERSEGI (YOLOV8) & PREPROCESSING 160x160 RGB")
    print("=" * 78)
    print(f"[*] Perangkat Komputasi GPU     : {info_perangkat_gpu['nama_gpu']}")
    print(f"[*] Bobot Detektor YOLOv8       : {konfig.FILE_BOBOT_HASIL_TRAINING_YOLO}")
    print(
        f"[*] Kontrak Crop & Resolusi     : {konfig.UKURAN_RESOLUSI_WAJAH_FACENET[0]}x{konfig.UKURAN_RESOLUSI_WAJAH_FACENET[1]} RGB | "
        f"Min BBox Asli = {ukuran_minimum_bbox}x{ukuran_minimum_bbox}px | Margin = {int(round(rasio_margin_crop * 100))}% | Tanpa BORDER_REPLICATE"
    )
    print(f"[*] Preprocessing Signature     : {PREPROCESSING_SIGNATURE_AKTIF}")

    path_manifest_utama = konfig.FOLDER_CROP_WAJAH_160X160 / "manifest_preprocessing_wajah.json"
    peta_split_aktor_lama, peta_split_random_lama = baca_peta_split_tersimpan(path_manifest_utama)
    inventaris_filesystem = kumpulkan_inventaris_sumber_filesystem()

    muat_model_hasil_training_yolo(konfig.FILE_BOBOT_HASIL_TRAINING_YOLO)

    peta_data_aktor, total_duplikat_md5_aktor = ambil_daftar_foto_aktor_dari_dataset()
    if not peta_data_aktor:
        raise RuntimeError(
            "Tidak ditemukan foto wajah aktor pada folder dataset penelitian:\n"
            f"  {konfig.FOLDER_WAJAH_AKTOR_TARGET}"
        )

    # Membersihkan isi folder output crop_wajah_160x160 lama sebelum ekstraksi baru
    folder_output_aktor = konfig.FOLDER_CROP_WAJAH_160X160 / "aktor"
    folder_output_random = konfig.FOLDER_CROP_WAJAH_160X160 / "orang_random"
    for folder_target in [folder_output_aktor, folder_output_random]:
        if folder_target.exists():
            shutil.rmtree(folder_target, ignore_errors=True)
        folder_target.mkdir(parents=True, exist_ok=True)

    waktu_mulai = time.time()
    manifest_aktor_terproses: dict[str, dict] = {}
    daftar_sampel_orang_random: list[dict] = []

    total_foto_aktor_sumber = 0
    total_crop_aktor_asli = 0
    total_crop_aktor_train_asli = 0
    total_crop_aktor_val_asli = 0
    total_crop_aktor_augmentasi = 0
    total_gagal_deteksi_aktor = 0
    total_skipped_too_small_aktor = 0
    total_skipped_invalid_crop_aktor = 0
    total_duplikat_visual_aktor = 0
    daftar_skipped_aktor: list[dict] = []

    for slug_aktor, info_aktor in sorted(peta_data_aktor.items()):
        sidik_tersimpan_aktor: list[tuple[np.ndarray, np.ndarray]] = []
        kandidat_lolos_aktor: list[dict] = []

        for indeks_foto, item_foto in enumerate(info_aktor["daftar_foto"], start=1):
            total_foto_aktor_sumber += 1
            path_sumber = item_foto["path_file"]
            id_gambar = str(item_foto["image_id"])

            try:
                gambar_bgr = baca_file_gambar_ke_array(path_sumber)
            except Exception as galat_baca:
                total_gagal_deteksi_aktor += 1
                daftar_skipped_aktor.append(
                    {
                        "slug_aktor": slug_aktor,
                        "image_id": id_gambar,
                        "path_sumber_asli": str(path_sumber),
                        "alasan": f"read_error: {galat_baca}",
                    }
                )
                continue

            potongan_bgr, koordinat_bbox, skor_conf, status_crop = pilih_potongan_wajah_utama_dari_gambar(
                gambar_bgr,
                rasio_margin=rasio_margin_crop,
                ukuran_minimum_bbox=ukuran_minimum_bbox,
            )

            if status_crop == "no_face_detected":
                total_gagal_deteksi_aktor += 1
                daftar_skipped_aktor.append(
                    {
                        "slug_aktor": slug_aktor,
                        "image_id": id_gambar,
                        "path_sumber_asli": str(path_sumber),
                        "alasan": "no_face_detected",
                    }
                )
                continue

            if status_crop == "skipped_too_small":
                total_skipped_too_small_aktor += 1
                daftar_skipped_aktor.append(
                    {
                        "slug_aktor": slug_aktor,
                        "image_id": id_gambar,
                        "path_sumber_asli": str(path_sumber),
                        "bbox_yolo": koordinat_bbox,
                        "alasan": "skipped_too_small",
                    }
                )
                continue

            if status_crop == "skipped_invalid_crop" or potongan_bgr is None or potongan_bgr.size == 0:
                total_skipped_invalid_crop_aktor += 1
                daftar_skipped_aktor.append(
                    {
                        "slug_aktor": slug_aktor,
                        "image_id": id_gambar,
                        "path_sumber_asli": str(path_sumber),
                        "bbox_yolo": koordinat_bbox,
                        "ukuran_gambar_sumber": [int(gambar_bgr.shape[1]), int(gambar_bgr.shape[0])],
                        "alasan": "skipped_invalid_crop",
                    }
                )
                continue

            potongan_rgb = ubah_format_bgr_ke_rgb(potongan_bgr)
            wajah_rgb_160x160 = ubah_ukuran_piksel_wajah(
                potongan_rgb,
                ukuran_target=konfig.UKURAN_RESOLUSI_WAJAH_FACENET,
                wajib_persegi=True,
            )

            sidik_baru = hitung_sidik_visual_wajah(wajah_rgb_160x160)
            if apakah_duplikat_visual(sidik_baru, sidik_tersimpan_aktor):
                total_duplikat_visual_aktor += 1
                daftar_skipped_aktor.append(
                    {
                        "slug_aktor": slug_aktor,
                        "image_id": id_gambar,
                        "path_sumber_asli": str(path_sumber),
                        "bbox_yolo": koordinat_bbox,
                        "alasan": "visual_duplicate",
                    }
                )
                continue
            sidik_tersimpan_aktor.append(sidik_baru)

            kandidat_lolos_aktor.append(
                {
                    "indeks_foto": indeks_foto,
                    "image_id": id_gambar,
                    "hash_md5": item_foto["hash_md5"],
                    "path_sumber": path_sumber,
                    "sumber_data": item_foto["sumber_data"],
                    "koordinat_bbox": koordinat_bbox,
                    "skor_conf": skor_conf,
                    "wajah_rgb_160x160": wajah_rgb_160x160,
                }
            )

        # Menetapkan pembagian split train (80%) dan val (20%) secara persisten per aktor
        daftar_id_aktor = [item["image_id"] for item in kandidat_lolos_aktor]
        peta_split_aktor_ini = tetapkan_split_train_val_persisten(
            daftar_id_aktor,
            peta_split_lama=peta_split_aktor_lama.get(slug_aktor, {}),
            rasio_train=konfig.RASIO_SPLIT_TRAIN_FACENET,
            seed_acak=konfig.NILAI_SEED_ACAK,
        )

        manifest_aktor_terproses[slug_aktor] = {
            "actor_id": info_aktor["actor_id"],
            "full_name": info_aktor["full_name"],
            "slug_aktor": slug_aktor,
            "train_image_ids": sorted([k for k, v in peta_split_aktor_ini.items() if v == "train"]),
            "val_image_ids": sorted([k for k, v in peta_split_aktor_ini.items() if v == "val"]),
            "sampel_asli": [],
            "sampel_augmentasi": [],
        }

        folder_aktor_tujuan = folder_output_aktor / slug_aktor
        for item_lolos in kandidat_lolos_aktor:
            id_gambar = item_lolos["image_id"]
            indeks_foto = item_lolos["indeks_foto"]
            split_item = peta_split_aktor_ini.get(id_gambar, "train")
            wajah_rgb_160x160 = item_lolos["wajah_rgb_160x160"]
            koordinat_bbox = item_lolos["koordinat_bbox"]
            lebar_bbox = int(koordinat_bbox[2] - koordinat_bbox[0])
            tinggi_bbox = int(koordinat_bbox[3] - koordinat_bbox[1])

            nama_dasar = f"{slug_aktor}_{indeks_foto:03d}_{id_gambar}"

            # Foto validation hanya menyimpan sampel_asli tanpa augmentasi offline; foto train membuat variasi augmentasi
            if aktifkan_augmentasi_aktor and split_item == "train":
                peta_variasi = buat_augmentasi_citra_wajah(wajah_rgb_160x160)
            else:
                peta_variasi = {"asli": wajah_rgb_160x160}

            for nama_variasi, citra_variasi in peta_variasi.items():
                path_jpg = folder_aktor_tujuan / "previews" / f"{nama_dasar}_{nama_variasi}.jpg"
                path_npy = folder_aktor_tujuan / "tensors" / f"{nama_dasar}_{nama_variasi}.npy"
                info_simpan = simpan_citra_dan_tensor_wajah(citra_variasi, path_jpg, path_npy)

                data_rekaman_crop = {
                    "image_id": id_gambar,
                    "split": split_item,
                    "nama_variasi": nama_variasi,
                    "hash_md5_sumber": item_lolos["hash_md5"],
                    "path_sumber_asli": str(item_lolos["path_sumber"]),
                    "sumber_data": item_lolos["sumber_data"],
                    "bbox_yolo": koordinat_bbox,
                    "ukuran_bbox_asli": [lebar_bbox, tinggi_bbox],
                    "confidence_yolo": round(item_lolos["skor_conf"], 4),
                    "path_preview_jpg": info_simpan["path_preview_jpg"],
                    "path_tensor_npy": info_simpan["path_tensor_npy"],
                }

                if nama_variasi == "asli":
                    total_crop_aktor_asli += 1
                    if split_item == "train":
                        total_crop_aktor_train_asli += 1
                    else:
                        total_crop_aktor_val_asli += 1
                    manifest_aktor_terproses[slug_aktor]["sampel_asli"].append(data_rekaman_crop)
                else:
                    total_crop_aktor_augmentasi += 1
                    manifest_aktor_terproses[slug_aktor]["sampel_augmentasi"].append(data_rekaman_crop)

    # Memproses foto wajah orang random murni dari wajah_orang_random/ (tanpa pencampuran raw_wajah_manusia)
    semua_file_random = sorted(
        [
            file_item
            for file_item in konfig.FOLDER_WAJAH_ORANG_RANDOM.rglob("*")
            if file_item.is_file() and file_item.suffix.lower() in konfig.DAFTAR_EKSTENSI_GAMBAR_VALID
        ]
    )

    total_foto_random_sumber = len(semua_file_random)
    total_duplikat_md5_random = 0
    total_gagal_deteksi_random = 0
    total_skipped_too_small_random = 0
    total_skipped_invalid_crop_random = 0
    kumpulan_hash_random: set[str] = set()
    kandidat_random_lolos: list[dict] = []

    for indeks_random, path_random in enumerate(semua_file_random, start=1):
        nilai_hash_rand = hitung_hash_md5_file(path_random)
        if nilai_hash_rand in kumpulan_hash_random:
            total_duplikat_md5_random += 1
            continue
        kumpulan_hash_random.add(nilai_hash_rand)

        try:
            gambar_random_bgr = baca_file_gambar_ke_array(path_random)
        except Exception:
            total_gagal_deteksi_random += 1
            continue

        potongan_random_bgr, bbox_random, conf_random, status_crop_rand = pilih_potongan_wajah_utama_dari_gambar(
            gambar_random_bgr,
            rasio_margin=rasio_margin_crop,
            ukuran_minimum_bbox=ukuran_minimum_bbox,
        )
        if status_crop_rand == "no_face_detected":
            total_gagal_deteksi_random += 1
            continue
        if status_crop_rand == "skipped_too_small":
            total_skipped_too_small_random += 1
            continue
        if status_crop_rand == "skipped_invalid_crop" or potongan_random_bgr is None or potongan_random_bgr.size == 0:
            total_skipped_invalid_crop_random += 1
            continue

        potongan_random_rgb = ubah_format_bgr_ke_rgb(potongan_random_bgr)
        wajah_random_160x160 = ubah_ukuran_piksel_wajah(
            potongan_random_rgb,
            ukuran_target=konfig.UKURAN_RESOLUSI_WAJAH_FACENET,
            wajib_persegi=True,
        )

        nama_random = f"random_{indeks_random:04d}_{path_random.stem}"
        tinggi_sumber_rand, lebar_sumber_rand = int(gambar_random_bgr.shape[0]), int(gambar_random_bgr.shape[1])
        berada_di_subfolder = path_random.parent.resolve() != konfig.FOLDER_WAJAH_ORANG_RANDOM.resolve()
        # Menandai foto dari subfolder (misal negatif_lokal/webcam) atau resolusi >150px sebagai negatif satu-domain
        kelompok_domain_negatif = (
            "satu_domain"
            if (berada_di_subfolder or max(lebar_sumber_rand, tinggi_sumber_rand) > 150)
            else "umum"
        )
        kandidat_random_lolos.append(
            {
                "id_sampel": nama_random,
                "hash_md5": nilai_hash_rand,
                "path_random": path_random,
                "bbox_random": bbox_random,
                "conf_random": conf_random,
                "ukuran_gambar_sumber": [lebar_sumber_rand, tinggi_sumber_rand],
                "kelompok_domain_negatif": kelompok_domain_negatif,
                "wajah_random_160x160": wajah_random_160x160,
            }
        )

    # Membagi split train (80%) dan val (20%) secara terstratifikasi antara negatif satu-domain dan negatif umum
    kunci_random_satu_domain = [
        item["hash_md5"] for item in kandidat_random_lolos if item["kelompok_domain_negatif"] == "satu_domain"
    ]
    kunci_random_umum = [
        item["hash_md5"] for item in kandidat_random_lolos if item["kelompok_domain_negatif"] != "satu_domain"
    ]
    peta_split_random = {}
    if kunci_random_satu_domain:
        peta_split_random.update(
            tetapkan_split_train_val_persisten(
                kunci_random_satu_domain,
                peta_split_lama=peta_split_random_lama,
                rasio_train=konfig.RASIO_SPLIT_TRAIN_FACENET,
                seed_acak=konfig.NILAI_SEED_ACAK + 17,
            )
        )
    if kunci_random_umum:
        peta_split_random.update(
            tetapkan_split_train_val_persisten(
                kunci_random_umum,
                peta_split_lama=peta_split_random_lama,
                rasio_train=konfig.RASIO_SPLIT_TRAIN_FACENET,
                seed_acak=konfig.NILAI_SEED_ACAK,
            )
        )

    total_random_train = 0
    total_random_val = 0
    total_random_satu_domain_train = 0
    total_random_satu_domain_val = 0
    for item_rand in kandidat_random_lolos:
        nama_random = item_rand["id_sampel"]
        id_orang_random = f"tunggal_{nama_random}"
        split_rand = peta_split_random.get(item_rand["hash_md5"], "train")
        kelompok_dom = item_rand["kelompok_domain_negatif"]
        if split_rand == "train":
            total_random_train += 1
            if kelompok_dom == "satu_domain":
                total_random_satu_domain_train += 1
        else:
            total_random_val += 1
            if kelompok_dom == "satu_domain":
                total_random_satu_domain_val += 1

        bbox_random = item_rand["bbox_random"]
        path_jpg_rand = folder_output_random / "previews" / f"{nama_random}.jpg"
        path_npy_rand = folder_output_random / "tensors" / f"{nama_random}.npy"
        info_simpan_rand = simpan_citra_dan_tensor_wajah(
            item_rand["wajah_random_160x160"],
            path_jpg_rand,
            path_npy_rand,
        )

        daftar_sampel_orang_random.append(
            {
                "id_sampel": nama_random,
                "id_orang": id_orang_random,
                "split": split_rand,
                "kelompok_domain_negatif": kelompok_dom,
                "ukuran_gambar_sumber": item_rand["ukuran_gambar_sumber"],
                "hash_md5": item_rand["hash_md5"],
                "status_validasi_identitas": "belum_tervalidasi",
                "boleh_positive_pair_triplet": False,
                "bebas_overlap_aktor_target": True,
                "path_sumber_asli": str(item_rand["path_random"]),
                "bbox_yolo": bbox_random,
                "ukuran_bbox_asli": [int(bbox_random[2] - bbox_random[0]), int(bbox_random[3] - bbox_random[1])],
                "confidence_yolo": round(item_rand["conf_random"], 4),
                "path_preview_jpg": info_simpan_rand["path_preview_jpg"],
                "path_tensor_npy": info_simpan_rand["path_tensor_npy"],
            }
        )

    durasi_detik = round(time.time() - waktu_mulai, 2)
    ringkasan_preprocessing = {
        "waktu_selesai": time.strftime("%Y-%m-%d %H:%M:%S"),
        "durasi_proses_detik": durasi_detik,
        "preprocessing_signature": PREPROCESSING_SIGNATURE_AKTIF,
        "konfigurasi_preprocessing": KONFIGURASI_PREPROCESSING_BAKU,
        "inventaris_sumber_filesystem": inventaris_filesystem,
        "resolusi_wajah": list(konfig.UKURAN_RESOLUSI_WAJAH_FACENET),
        "rasio_margin_crop": rasio_margin_crop,
        "ukuran_minimum_bbox_yolo": ukuran_minimum_bbox,
        "jumlah_aktor_terdaftar": len(manifest_aktor_terproses),
        "total_foto_aktor_sumber": total_foto_aktor_sumber,
        "total_duplikat_md5_aktor": total_duplikat_md5_aktor,
        "total_crop_aktor_asli": total_crop_aktor_asli,
        "total_crop_aktor_train_asli": total_crop_aktor_train_asli,
        "total_crop_aktor_val_asli": total_crop_aktor_val_asli,
        "total_duplikat_visual_aktor": total_duplikat_visual_aktor,
        "total_skipped_invalid_crop_aktor": total_skipped_invalid_crop_aktor,
        "total_skipped_too_small_aktor": total_skipped_too_small_aktor,
        "total_gagal_deteksi_aktor": total_gagal_deteksi_aktor,
        "daftar_skipped_aktor": daftar_skipped_aktor,
        "total_crop_aktor_augmentasi": total_crop_aktor_augmentasi,
        "total_foto_random_sumber": total_foto_random_sumber,
        "total_duplikat_md5_random": total_duplikat_md5_random,
        "total_skipped_invalid_crop_random": total_skipped_invalid_crop_random,
        "total_skipped_too_small_random": total_skipped_too_small_random,
        "total_gagal_deteksi_random": total_gagal_deteksi_random,
        "total_sampel_orang_random": len(daftar_sampel_orang_random),
        "total_sampel_orang_random_train": total_random_train,
        "total_sampel_orang_random_val": total_random_val,
        "total_sampel_random_satu_domain_train": total_random_satu_domain_train,
        "total_sampel_random_satu_domain_val": total_random_satu_domain_val,
        "aktor": manifest_aktor_terproses,
        "orang_random": daftar_sampel_orang_random,
    }

    path_manifest_utama.write_text(json.dumps(ringkasan_preprocessing, indent=2), encoding="utf-8")

    path_salinan_artefak = konfig.FOLDER_HASIL_PREPROCESSING_WAJAH / "manifest_preprocessing_wajah.json"
    path_salinan_artefak.write_text(json.dumps(ringkasan_preprocessing, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("  TAHAP 01: PREPROCESSING & CROP WAJAH PERSEGI 160x160 SELESAI")
    print("=" * 78)
    print(f"[OK] Jumlah aktor terproses           : {len(manifest_aktor_terproses)} aktor")
    print(
        f"[OK] Crop wajah aktor asli            : {total_crop_aktor_asli} dari {total_foto_aktor_sumber} foto "
        f"(Train={total_crop_aktor_train_asli}, Val={total_crop_aktor_val_asli})"
    )
    print(
        f"[OK] Rincian foto aktor dilewati      : duplikat_visual={total_duplikat_visual_aktor}, "
        f"skipped_invalid_crop={total_skipped_invalid_crop_aktor}, "
        f"skipped_too_small={total_skipped_too_small_aktor}, "
        f"no_face={total_gagal_deteksi_aktor}"
    )
    print(f"[OK] Variasi augmentasi aktor (Train) : {total_crop_aktor_augmentasi} tensor (Val augmentasi = 0)")
    print(
        f"[OK] Sampel wajah orang random        : {len(daftar_sampel_orang_random)} dari {total_foto_random_sumber} foto "
        f"(Train={total_random_train}, Val={total_random_val} | "
        f"Satu-Domain: Train={total_random_satu_domain_train}, Val={total_random_satu_domain_val} | "
        f"duplikat_md5={total_duplikat_md5_random})"
    )
    print(f"[OK] Manifest disimpan ke             : {path_manifest_utama}")

    return ringkasan_preprocessing


if __name__ == "__main__":
    ekstrak_dan_preprocess_wajah_dataset()
