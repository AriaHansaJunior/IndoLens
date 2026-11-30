"""
Layanan Micro-Service FastAPI Deteksi Wajah YOLOv8 & Pengenalan Aktor FaceNet.
Memuat bobot hasil_training_yolov8_wajah.pt dan hasil_training_facenet_aktor.pth di GPU RTX 4060
serta mencocokkan vektor embedding 512-D menggunakan jarak Euclidean dan batas ambang terkalibrasi.
"""

import io
import json
import os
import re
import shutil
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# Menambahkan direktori modul python ke sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.config import (
    FILE_BOBOT_HASIL_TRAINING_YOLO,
    FILE_BOBOT_HASIL_TRAINING_FACENET,
    BATAS_CONFIDENCE_DETEKSI_YOLO,
    BATAS_AMBANG_JARAK_EUCLIDEAN,
    RASIO_MARGIN_CROP_WAJAH,
)
from config.dataset import (
    DIMENSI_EMBEDDING_FACENET,
    PETA_SLUG_AKTOR_TARGET_RESMI,
    PETA_ID_AKTOR_TARGET_RESMI,
    PREPROCESSING_SIGNATURE_AKTIF,
    ambil_nama_resmi_aktor_target,
    normalisasi_slug_identitas_aktor,
)
from yolo.detector import (
    muat_model_hasil_training_yolo,
    prediksi_wajah_pada_frame,
    pilih_perangkat_komputasi_yolo,
)
from facenet.embedding_generator import (
    muat_model_hasil_training_facenet,
    ambil_metadata_model_facenet_aktif,
    ekstrak_vektor_embedding_wajah,
    ekstrak_batch_embedding_wajah_tahan_tolehan,
    ekstrak_embedding_wajah_tahan_tolehan as ekstrak_embedding_tahan_tolehan_batched,
    pilih_perangkat_komputasi_facenet,
)
from recognition.embedding_matcher import (
    SELISIH_MARGIN_UNKNOWN_DEFAULT,
    muat_semua_database_embedding_aktor,
    muat_database_embedding_unknown,
    muat_embedding_satu_aktor,
    validasi_sinkronisasi_manifest_dan_model,
    cari_kecocokan_aktor_terdekat,
)

# Menyimpan instance model hasil training, status sinkronisasi signature, dan database embedding referensi di memori
MODEL_YOLO_AKTIF = None
MODEL_FACENET_AKTIF = None
KAMUS_EMBEDDING_AKTOR_AKTIF: dict = {}
DAFTAR_EMBEDDING_UNKNOWN_AKTIF: list[np.ndarray] = []
GALLERY_EMBEDDING_SINKRON: bool = False
PESAN_SINKRONISASI_GALLERY: str = "Belum diverifikasi."
_MTIME_BOBOT_FACENET: float = 0.0
_MTIME_MANIFEST_EMBEDDING: float = 0.0

PATH_MANIFEST_EMBEDDING = BASE_DIR / "embeddings" / "manifest.json"
PATH_LAPORAN_KALIBRASI_THRESHOLD = (
    BASE_DIR.parent
    / "training_python"
    / "artefak_hasil_training"
    / "04_hasil_evaluasi_dan_matrix_score"
    / "laporan_evaluasi_matrix_dan_f1.json"
)


def ambil_batas_ambang_jarak_aktif() -> float:
    """
    Membaca nilai batas_ambang_jarak_optimal hasil kalibrasi Tahap 04 apabila tersedia,
    dengan dukungan override opsional lewat environment variable FACE_DISTANCE_THRESHOLD_OVERRIDE
    untuk pengujian ketatnya threshold di kamera web.
    """
    override_env = os.getenv("FACE_DISTANCE_THRESHOLD_OVERRIDE", "").strip()
    if override_env:
        try:
            return float(override_env)
        except ValueError:
            pass

    if PATH_LAPORAN_KALIBRASI_THRESHOLD.exists():
        try:
            isi_laporan = json.loads(PATH_LAPORAN_KALIBRASI_THRESHOLD.read_text(encoding="utf-8"))
            ambang_kalibrasi = isi_laporan.get("batas_ambang_jarak_optimal")
            if ambang_kalibrasi is not None:
                return float(ambang_kalibrasi)
        except Exception:
            pass
    return float(BATAS_AMBANG_JARAK_EUCLIDEAN)


def ambil_selisih_margin_unknown_aktif() -> float:
    """Membaca margin pembanding gallery Unknown yang dikalibrasi Tahap 04."""
    if PATH_LAPORAN_KALIBRASI_THRESHOLD.exists():
        try:
            isi_laporan = json.loads(PATH_LAPORAN_KALIBRASI_THRESHOLD.read_text(encoding="utf-8"))
            konfigurasi_matcher = isi_laporan.get("konfigurasi_matcher", {})
            nilai_margin = konfigurasi_matcher.get("selisih_margin_unknown")
            if nilai_margin is not None:
                return float(nilai_margin)
        except Exception:
            pass
    return float(SELISIH_MARGIN_UNKNOWN_DEFAULT)


def pastikan_model_hasil_training_siap(wajib_sinkron_manifest: bool = True) -> tuple[bool, str]:
    """
    Memeriksa dan memuat bobot hasil_training_yolov8_wajah.pt serta hasil_training_facenet_aktor.pth
    ke memori GPU RTX 4060, sekaligus memvalidasi kecocokan 64-karakter SHA-256 model_signature,
    preprocessing_signature, arsitektur, dan dimensi_embedding terhadap python/embeddings/manifest.json.
    """
    global MODEL_YOLO_AKTIF, MODEL_FACENET_AKTIF, KAMUS_EMBEDDING_AKTOR_AKTIF, DAFTAR_EMBEDDING_UNKNOWN_AKTIF
    global GALLERY_EMBEDDING_SINKRON, PESAN_SINKRONISASI_GALLERY
    global _MTIME_BOBOT_FACENET, _MTIME_MANIFEST_EMBEDDING

    if not FILE_BOBOT_HASIL_TRAINING_YOLO.exists():
        GALLERY_EMBEDDING_SINKRON = False
        PESAN_SINKRONISASI_GALLERY = "Bobot YOLOv8 belum tersedia."
        return (
            False,
            f"Bobot YOLOv8 belum ditraining ({FILE_BOBOT_HASIL_TRAINING_YOLO.name} belum tersedia). "
            "Jalankan Notebook_01_Training_Model_YOLOv8.ipynb terlebih dahulu.",
        )

    if not FILE_BOBOT_HASIL_TRAINING_FACENET.exists():
        GALLERY_EMBEDDING_SINKRON = False
        PESAN_SINKRONISASI_GALLERY = "Bobot FaceNet belum tersedia."
        return (
            False,
            f"Bobot FaceNet belum ditraining ({FILE_BOBOT_HASIL_TRAINING_FACENET.name} belum tersedia). "
            "Jalankan Notebook_02_Training_Dataset_Wajah_Aktor.ipynb terlebih dahulu.",
        )

    try:
        if MODEL_YOLO_AKTIF is None:
            MODEL_YOLO_AKTIF = muat_model_hasil_training_yolo(FILE_BOBOT_HASIL_TRAINING_YOLO)

        mtime_fn_baru = FILE_BOBOT_HASIL_TRAINING_FACENET.stat().st_mtime
        model_fn_diperbarui = False
        if MODEL_FACENET_AKTIF is None or abs(mtime_fn_baru - _MTIME_BOBOT_FACENET) > 1e-3:
            MODEL_FACENET_AKTIF = muat_model_hasil_training_facenet(FILE_BOBOT_HASIL_TRAINING_FACENET)
            _MTIME_BOBOT_FACENET = mtime_fn_baru
            model_fn_diperbarui = True

        sinkron, pesan_sinkron, _ = validasi_sinkronisasi_manifest_dan_model(
            folder_dasar_embedding=BASE_DIR / "embeddings",
            path_bobot_facenet=FILE_BOBOT_HASIL_TRAINING_FACENET,
        )
        GALLERY_EMBEDDING_SINKRON = sinkron
        PESAN_SINKRONISASI_GALLERY = pesan_sinkron

        if PATH_MANIFEST_EMBEDDING.exists():
            mtime_man_baru = PATH_MANIFEST_EMBEDDING.stat().st_mtime
            if (
                not KAMUS_EMBEDDING_AKTOR_AKTIF
                or model_fn_diperbarui
                or abs(mtime_man_baru - _MTIME_MANIFEST_EMBEDDING) > 1e-3
            ):
                KAMUS_EMBEDDING_AKTOR_AKTIF = muat_semua_database_embedding_aktor(BASE_DIR / "embeddings")
                DAFTAR_EMBEDDING_UNKNOWN_AKTIF = muat_database_embedding_unknown(BASE_DIR / "embeddings")
                _MTIME_MANIFEST_EMBEDDING = mtime_man_baru

        if wajib_sinkron_manifest and not sinkron:
            return False, pesan_sinkron

        return True, "Model YOLOv8, FaceNet, dan gallery embedding sinkron di GPU."
    except Exception as galat_muat:
        GALLERY_EMBEDDING_SINKRON = False
        PESAN_SINKRONISASI_GALLERY = str(galat_muat)
        return False, f"Gagal memuat bobot model: {galat_muat}"


def ekstrak_embedding_wajah_tahan_tolehan(potongan_wajah_bgr: np.ndarray) -> np.ndarray:
    """
    Mendelegasikan ekstraksi vektor embedding 512-D gabungan pandangan asli dan cermin horizontal (flip)
    dalam satu batch GPU melalui facenet/embedding_generator.py agar selaras penuh dengan Tahap 03 & Tahap 04.
    """
    return ekstrak_embedding_tahan_tolehan_batched(
        potongan_wajah_bgr,
        model_facenet_aktif=MODEL_FACENET_AKTIF,
    )


@asynccontextmanager
async def siklus_hidup_service(aplikasi: FastAPI):
    """
    Memuat model YOLOv8, FaceNet, dan database embedding referensi (.npy)
    saat server dinyalakan agar inferensi kamera real-time berjalan tanpa jeda inisialisasi.
    """
    global KAMUS_EMBEDDING_AKTOR_AKTIF, DAFTAR_EMBEDDING_UNKNOWN_AKTIF
    perangkat_yolo = pilih_perangkat_komputasi_yolo()
    perangkat_facenet = pilih_perangkat_komputasi_facenet()
    print(f"[YOLO Service] Perangkat Komputasi Aktif: YOLO={perangkat_yolo} | FaceNet={perangkat_facenet}")

    siap, pesan_status = pastikan_model_hasil_training_siap()
    print(f"[Pipeline Service] Status Model: {pesan_status}")

    KAMUS_EMBEDDING_AKTOR_AKTIF = muat_semua_database_embedding_aktor()
    DAFTAR_EMBEDDING_UNKNOWN_AKTIF = muat_database_embedding_unknown()
    print(
        f"[Recognition Service] Database embedding dimuat untuk {len(KAMUS_EMBEDDING_AKTOR_AKTIF)} aktor: "
        f"{list(KAMUS_EMBEDDING_AKTOR_AKTIF.keys())}"
    )

    if siap:
        frame_pemanasan = np.zeros((384, 384, 3), dtype=np.uint8)
        _ = prediksi_wajah_pada_frame(frame_pemanasan)
        crop_pemanasan = np.zeros((160, 160, 3), dtype=np.uint8)
        _ = ekstrak_vektor_embedding_wajah(crop_pemanasan, model_facenet_aktif=MODEL_FACENET_AKTIF)
        print("[Pipeline Service] Pemanasan GPU RTX 4060 selesai. Siap melayani pengenalan real-time.")

    yield
    print("[Pipeline Service] Layanan dimatikan.")


app = FastAPI(
    title="IndoLens YOLOv8 & FaceNet Recognition Service",
    description="Real-time face detection, 512-D FaceNet embedding, and Euclidean matching",
    version="2.0.0",
    lifespan=siklus_hidup_service,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def periksa_kesehatan_service():
    """Mengembalikan status kesiapan model, sinkronisasi signature, dan jumlah aktor yang dimuat."""
    siap, pesan_status = pastikan_model_hasil_training_siap(wajib_sinkron_manifest=True)
    dimensi_aktif = int(getattr(MODEL_FACENET_AKTIF, "dimensi_embedding", DIMENSI_EMBEDDING_FACENET))
    meta_model = {}
    if MODEL_FACENET_AKTIF is not None and FILE_BOBOT_HASIL_TRAINING_FACENET.exists():
        try:
            meta_model = ambil_metadata_model_facenet_aktif(FILE_BOBOT_HASIL_TRAINING_FACENET)
        except Exception:
            meta_model = {}
    return {
        "status": "ready" if siap else "not_ready",
        "models_trained": siap,
        "gallery_synchronized": GALLERY_EMBEDDING_SINKRON,
        "sync_message": PESAN_SINKRONISASI_GALLERY,
        "models_message": pesan_status,
        "service": "IndoLens YOLOv8 + FaceNet Recognition Service",
        "yolo_loaded": MODEL_YOLO_AKTIF is not None,
        "facenet_loaded": MODEL_FACENET_AKTIF is not None,
        "actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
        "unknown_embeddings_loaded": len(DAFTAR_EMBEDDING_UNKNOWN_AKTIF),
        "actors_list": list(KAMUS_EMBEDDING_AKTOR_AKTIF.keys()),
        "distance_threshold": round(ambil_batas_ambang_jarak_aktif(), 4),
        "unknown_margin": round(ambil_selisih_margin_unknown_aktif(), 4),
        "confidence_threshold": BATAS_CONFIDENCE_DETEKSI_YOLO,
        "embedding_dim": dimensi_aktif,
        "model_signature": meta_model.get("model_signature"),
        "preprocessing_signature": PREPROCESSING_SIGNATURE_AKTIF,
    }


def baca_file_gambar_bgr(path_atau_str: str | Path) -> np.ndarray | None:
    """Membaca file gambar dari penyimpanan lokal menjadi array BGR OpenCV."""
    teks_path = str(path_atau_str)
    try:
        gambar_bgr = cv2.imread(teks_path)
        if gambar_bgr is not None:
            return gambar_bgr
    except Exception:
        pass

    try:
        with Image.open(teks_path) as gambar_pil:
            array_rgb = np.array(gambar_pil.convert("RGB"))
            return cv2.cvtColor(array_rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def muat_manifest_embedding() -> dict:
    """Membaca file manifest.json dari folder python/embeddings/."""
    if PATH_MANIFEST_EMBEDDING.exists():
        try:
            return json.loads(PATH_MANIFEST_EMBEDDING.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"actors": {}, "updated_at": 0}


KUNCI_METADATA_ROOT_MANIFEST = (
    "model_signature",
    "preprocessing_signature",
    "arsitektur",
    "checkpoint_version",
    "embedding_dim",
    "model_source",
    "pretrained_used",
)


def pertahankan_metadata_root_manifest(
    data_manifest: dict,
    sumber_manifest_lama: dict | None = None,
) -> dict:
    """
    Memastikan metadata tingkat root (model_signature, preprocessing_signature, arsitektur,
    checkpoint_version, embedding_dim, model_source, pretrained_used) tidak pernah hilang
    atau terhapus ketika manifest.json diperbarui oleh sinkronisasi/penghapusan CAMP.
    """
    if isinstance(sumber_manifest_lama, dict):
        for kunci_meta in KUNCI_METADATA_ROOT_MANIFEST:
            if kunci_meta not in data_manifest and kunci_meta in sumber_manifest_lama:
                data_manifest[kunci_meta] = sumber_manifest_lama[kunci_meta]

    if "preprocessing_signature" not in data_manifest:
        data_manifest["preprocessing_signature"] = PREPROCESSING_SIGNATURE_AKTIF

    if MODEL_FACENET_AKTIF is not None and FILE_BOBOT_HASIL_TRAINING_FACENET.exists():
        try:
            meta_model = ambil_metadata_model_facenet_aktif(FILE_BOBOT_HASIL_TRAINING_FACENET)
            if not data_manifest.get("model_signature") and meta_model.get("model_signature"):
                data_manifest["model_signature"] = meta_model["model_signature"]
            if not data_manifest.get("arsitektur") and meta_model.get("arsitektur"):
                data_manifest["arsitektur"] = meta_model["arsitektur"]
            if not data_manifest.get("checkpoint_version") and meta_model.get("checkpoint_version"):
                data_manifest["checkpoint_version"] = meta_model["checkpoint_version"]
            if not data_manifest.get("embedding_dim") and meta_model.get("dimensi_embedding"):
                data_manifest["embedding_dim"] = int(meta_model["dimensi_embedding"])
        except Exception:
            pass

    return data_manifest


def simpan_manifest_embedding(data_manifest: dict):
    """Menyimpan pembaruan manifest.json ke folder python/embeddings/ sambil menjaga keutuhan metadata model."""
    manifest_disk_lama = muat_manifest_embedding()
    pertahankan_metadata_root_manifest(data_manifest, manifest_disk_lama)
    data_manifest["updated_at"] = time.time()
    PATH_MANIFEST_EMBEDDING.parent.mkdir(parents=True, exist_ok=True)
    PATH_MANIFEST_EMBEDDING.write_text(json.dumps(data_manifest, indent=2), encoding="utf-8")


def apakah_file_embedding_penelitian(
    slug_aktor: str,
    nama_file_npy: str,
    meta_aktor_manifest: dict | None = None,
) -> bool:
    """
    Menentukan apakah sebuah file .npy merupakan milik gallery penelitian (Tahap 03)
    yang wajib dilindungi dari penghapusan/prune oleh sinkronisasi CAMP.
    """
    nama_bersih = str(nama_file_npy).strip()
    if isinstance(meta_aktor_manifest, dict):
        set_penelitian = set(meta_aktor_manifest.get("research_files", []) or [])
        set_train = set(meta_aktor_manifest.get("train_files", []) or [])
        set_val = set(meta_aktor_manifest.get("val_files", []) or [])
        set_camp = set(meta_aktor_manifest.get("camp_files", []) or [])
        if nama_bersih in (set_penelitian | set_train | set_val):
            return True
        if nama_bersih in set_camp:
            return False
        # Fallback untuk manifest lama sebelum kolom research_files tersedia:
        # bila belum ada research_files, file lama di 'files' yang bukan camp_files dilindungi
        if not set_penelitian and nama_bersih in set(meta_aktor_manifest.get("files", []) or []):
            return True

    awalan_underscore = f"{slug_aktor}_"
    awalan_strip = f"{slug_aktor.replace('_', '-')}-"
    return nama_bersih.startswith(awalan_underscore) or nama_bersih.startswith(awalan_strip)


def sinkronkan_manifest_dan_prune_camp_aktor(
    slug_aktor: str,
    nama_lengkap: str,
    id_aktor_resmi: int | None,
    folder_aktor: Path,
    set_nama_file_camp_aktif: set[str],
    hapus_file_tidak_terdaftar: bool,
    data_manifest: dict,
) -> list[str]:
    """
    Menghapus hanya file .npy milik CAMP yang sudah tidak terdaftar (apabila prune_unlisted=True)
    tanpa pernah menyentuh file embedding penelitian (research_files / train_files / val_files),
    lalu memperbarui struktur kepemilikan file pada data_manifest.
    """
    peta_aktor = data_manifest.setdefault("actors", {})
    meta_lama = peta_aktor.get(slug_aktor, {}) if isinstance(peta_aktor.get(slug_aktor), dict) else {}

    file_terhapus: list[str] = []
    if hapus_file_tidak_terdaftar and folder_aktor.exists():
        for file_lama in sorted(folder_aktor.glob("*.npy")):
            nama_file = file_lama.name
            if apakah_file_embedding_penelitian(slug_aktor, nama_file, meta_lama):
                continue
            if nama_file not in set_nama_file_camp_aktif:
                file_lama.unlink(missing_ok=True)
                file_terhapus.append(nama_file)

    semua_file_disk = sorted([f.name for f in folder_aktor.glob("*.npy")]) if folder_aktor.exists() else []
    daftar_research = [
        nama for nama in semua_file_disk if apakah_file_embedding_penelitian(slug_aktor, nama, meta_lama)
    ]
    set_research = set(daftar_research)
    daftar_camp = [nama for nama in semua_file_disk if nama not in set_research]

    meta_baru = dict(meta_lama)
    meta_baru.update(
        {
            "actor_id": id_aktor_resmi,
            "full_name": nama_lengkap,
            "slug": slug_aktor,
            "files": semua_file_disk,
            "research_files": daftar_research,
            "camp_files": daftar_camp,
            "total_embeddings": len(semua_file_disk),
        }
    )
    peta_aktor[slug_aktor] = meta_baru
    pertahankan_metadata_root_manifest(data_manifest)
    return file_terhapus


def bersihkan_embedding_yatim_berbasis_kepemilikan(
    daftar_aktor_aktif: list[dict],
    folder_embedding: Path,
    data_manifest: dict,
) -> dict:
    """
    Membersihkan embedding yatim (orphaned) yang sudah tidak terdaftar aktif di MySQL CAMP
    berdasarkan kepemilikan file (research_files vs camp_files):
    - Untuk aktor penelitian yang tidak ada di daftar_aktor_aktif MySQL: seluruh camp_files miliknya
      dibersihkan, sedangkan seluruh research_files (train_files / val_files) tetap dilindungi 100%.
    - Untuk folder non-penelitian yang tidak memiliki research_files: folder dan entri manifest dihapus.
    """
    set_slug_mysql_aktif = set()
    for item_aktor in daftar_aktor_aktif:
        if not isinstance(item_aktor, dict):
            continue
        nama_resmi = ambil_nama_resmi_aktor_target(
            item_aktor.get("full_name") or item_aktor.get("actor_slug") or ""
        )
        if nama_resmi:
            slug = normalisasi_slug_identitas_aktor(nama_resmi)
            if slug in PETA_SLUG_AKTOR_TARGET_RESMI:
                set_slug_mysql_aktif.add(slug)

    peta_aktor_manifest = data_manifest.setdefault("actors", {})
    folder_yatim_dihapus: list[str] = []
    file_camp_yatim_dihapus: dict[str, list[str]] = {}
    manifest_berubah = False

    if folder_embedding.exists():
        for item_folder in sorted(folder_embedding.iterdir()):
            if not item_folder.is_dir() or item_folder.name.startswith("."):
                continue
            slug_folder = item_folder.name
            if slug_folder in set_slug_mysql_aktif:
                continue

            if slug_folder in PETA_SLUG_AKTOR_TARGET_RESMI:
                nama_resmi = PETA_SLUG_AKTOR_TARGET_RESMI[slug_folder]
                id_resmi = PETA_ID_AKTOR_TARGET_RESMI.get(slug_folder)
                terhapus_camp = sinkronkan_manifest_dan_prune_camp_aktor(
                    slug_aktor=slug_folder,
                    nama_lengkap=nama_resmi,
                    id_aktor_resmi=id_resmi,
                    folder_aktor=item_folder,
                    set_nama_file_camp_aktif=set(),
                    hapus_file_tidak_terdaftar=True,
                    data_manifest=data_manifest,
                )
                if terhapus_camp:
                    file_camp_yatim_dihapus[slug_folder] = terhapus_camp
                    manifest_berubah = True
            else:
                shutil.rmtree(str(item_folder), ignore_errors=True)
                folder_yatim_dihapus.append(slug_folder)
                if slug_folder in peta_aktor_manifest:
                    del peta_aktor_manifest[slug_folder]
                    manifest_berubah = True

    for slug_lama in list(peta_aktor_manifest.keys()):
        if slug_lama not in set_slug_mysql_aktif and slug_lama not in PETA_SLUG_AKTOR_TARGET_RESMI:
            del peta_aktor_manifest[slug_lama]
            manifest_berubah = True

    pertahankan_metadata_root_manifest(data_manifest)
    return {
        "pruned_orphans": folder_yatim_dihapus,
        "pruned_camp_files": file_camp_yatim_dihapus,
        "active_mysql_actors": sorted(set_slug_mysql_aktif),
        "manifest_changed": manifest_berubah,
    }


@app.post("/prune-orphaned-actors")
async def bersihkan_aktor_yatim_endpoint(request: Request):
    """
    Membersihkan folder non-target yatim serta file camp_files yatim pada aktor yang tidak lagi
    terdaftar aktif di MySQL, sambil melindungi seluruh research_files milik 7 aktor penelitian.
    """
    global KAMUS_EMBEDDING_AKTOR_AKTIF, DAFTAR_EMBEDDING_UNKNOWN_AKTIF
    try:
        isi_body = await request.json()
    except Exception:
        return {"status": "error", "message": "Body JSON tidak valid"}

    daftar_aktor_aktif = isi_body.get("active_actors", [])
    folder_embedding = BASE_DIR / "embeddings"
    manifest = muat_manifest_embedding()

    hasil_prune = bersihkan_embedding_yatim_berbasis_kepemilikan(
        daftar_aktor_aktif=daftar_aktor_aktif,
        folder_embedding=folder_embedding,
        data_manifest=manifest,
    )

    for slug_hapus in hasil_prune["pruned_orphans"]:
        KAMUS_EMBEDDING_AKTOR_AKTIF.pop(slug_hapus, None)

    for slug_camp_bersih in hasil_prune["pruned_camp_files"]:
        nama_resmi = PETA_SLUG_AKTOR_TARGET_RESMI.get(slug_camp_bersih)
        koleksi_baru = muat_embedding_satu_aktor(
            slug_camp_bersih,
            folder_dasar_embedding=folder_embedding,
            nama_lengkap_aktor=nama_resmi,
        )
        if koleksi_baru:
            KAMUS_EMBEDDING_AKTOR_AKTIF[slug_camp_bersih] = koleksi_baru

    if hasil_prune["manifest_changed"]:
        simpan_manifest_embedding(manifest)

    return {
        "status": "success",
        "pruned_orphans": hasil_prune["pruned_orphans"],
        "pruned_camp_files": hasil_prune["pruned_camp_files"],
        "active_actors_count": len(hasil_prune["active_mysql_actors"]),
        "total_actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
    }


@app.post("/sync-actor-embedding")
async def sinkronkan_embedding_aktor_endpoint(request: Request):
    """
    Menyinkronkan foto wajah aktor yang diunggah melalui halaman web Camp menjadi file .npy (512-D)
    menggunakan model YOLOv8 dan FaceNet.
    """
    global KAMUS_EMBEDDING_AKTOR_AKTIF
    try:
        isi_body = await request.json()
    except Exception:
        return {"status": "error", "message": "Body JSON tidak valid"}

    id_aktor = isi_body.get("actor_id")
    nama_input = str(isi_body.get("full_name", "")).strip()
    paksa_hitung_ulang = bool(isi_body.get("force", False))
    hapus_file_tidak_terdaftar = bool(isi_body.get("prune_unlisted", False))
    if not nama_input:
        return {"status": "error", "message": "Field full_name wajib diisi"}

    nama_lengkap = ambil_nama_resmi_aktor_target(nama_input)
    if nama_lengkap is None:
        return {
            "status": "skipped",
            "in_active_experiment": False,
            "actor_id": id_aktor,
            "full_name": nama_input,
            "generated_count": 0,
            "total_embeddings_for_actor": 0,
            "total_actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
            "message": (
                f"Aktor '{nama_input}' tersimpan di aplikasi, namun dilewati dari gallery reference "
                "karena belum termasuk dalam scope model eksperimen aktif (7 aktor target)."
            ),
        }

    siap, pesan_model = pastikan_model_hasil_training_siap()
    if not siap:
        return {"status": "error", "message": pesan_model}

    daftar_gambar = isi_body.get("images", [])
    if not daftar_gambar and "image_id" in isi_body and "image_path" in isi_body:
        daftar_gambar = [{"image_id": isi_body["image_id"], "image_path": isi_body["image_path"]}]

    slug_aktor = normalisasi_slug_identitas_aktor(nama_lengkap)
    id_aktor_resmi = PETA_ID_AKTOR_TARGET_RESMI.get(slug_aktor, id_aktor)
    folder_aktor = BASE_DIR / "embeddings" / slug_aktor
    folder_aktor.mkdir(parents=True, exist_ok=True)
    dimensi_aktif = int(getattr(MODEL_FACENET_AKTIF, "dimensi_embedding", DIMENSI_EMBEDDING_FACENET))

    manifest = muat_manifest_embedding()
    meta_aktor_lama = manifest.get("actors", {}).get(slug_aktor, {})

    daftar_berhasil = []
    daftar_tanpa_wajah = []
    daftar_tidak_ditemukan = []
    set_nama_file_camp_aktif = set()

    for item_gbr in daftar_gambar:
        id_gambar = item_gbr.get("image_id")
        path_gbr_str = item_gbr.get("image_path")
        if not path_gbr_str or id_gambar is None:
            continue

        nama_file_kandidat = f"{id_gambar}.npy"
        if apakah_file_embedding_penelitian(slug_aktor, nama_file_kandidat, meta_aktor_lama):
            nama_file_kandidat = f"camp_{id_gambar}.npy"

        file_npy_target = folder_aktor / nama_file_kandidat
        set_nama_file_camp_aktif.add(nama_file_kandidat)

        if not paksa_hitung_ulang and file_npy_target.exists():
            try:
                emb_lama = np.load(str(file_npy_target))
                if len(emb_lama) == dimensi_aktif:
                    daftar_berhasil.append(id_gambar)
                    continue
            except Exception:
                pass

        path_gbr = Path(path_gbr_str)
        if not path_gbr.exists():
            daftar_tidak_ditemukan.append(id_gambar)
            continue

        gambar_bgr = baca_file_gambar_bgr(path_gbr)
        if gambar_bgr is None:
            daftar_tidak_ditemukan.append(id_gambar)
            continue

        deteksi_wajah = prediksi_wajah_pada_frame(gambar_bgr, rasio_margin_crop=RASIO_MARGIN_CROP_WAJAH)
        if not deteksi_wajah:
            daftar_tanpa_wajah.append(id_gambar)
            continue

        deteksi_utama = max(deteksi_wajah, key=lambda d: d.get("confidence", 0.0))
        potongan_wajah = deteksi_utama.get("crop")
        if potongan_wajah is None or getattr(potongan_wajah, "size", 0) == 0:
            daftar_tanpa_wajah.append(id_gambar)
            continue

        vektor_wajah = ekstrak_embedding_wajah_tahan_tolehan(potongan_wajah)
        if vektor_wajah is not None and len(vektor_wajah) == dimensi_aktif:
            np.save(str(file_npy_target), vektor_wajah.astype(np.float32))
            daftar_berhasil.append(id_gambar)
        else:
            daftar_tanpa_wajah.append(id_gambar)

    file_terhapus = sinkronkan_manifest_dan_prune_camp_aktor(
        slug_aktor=slug_aktor,
        nama_lengkap=nama_lengkap,
        id_aktor_resmi=id_aktor_resmi,
        folder_aktor=folder_aktor,
        set_nama_file_camp_aktif=set_nama_file_camp_aktif,
        hapus_file_tidak_terdaftar=bool(daftar_gambar and hapus_file_tidak_terdaftar),
        data_manifest=manifest,
    )
    simpan_manifest_embedding(manifest)

    KAMUS_EMBEDDING_AKTOR_AKTIF[slug_aktor] = muat_embedding_satu_aktor(
        slug_aktor,
        folder_dasar_embedding=BASE_DIR / "embeddings",
        nama_lengkap_aktor=nama_lengkap,
        dimensi_diharapkan=dimensi_aktif,
    )

    return {
        "status": "success",
        "actor_id": id_aktor,
        "full_name": nama_lengkap,
        "actor_slug": slug_aktor,
        "generated_count": len(daftar_berhasil),
        "generated_image_ids": daftar_berhasil,
        "pruned_files": file_terhapus,
        "skipped_no_face": daftar_tanpa_wajah,
        "skipped_not_found": daftar_tidak_ditemukan,
        "total_embeddings_for_actor": len(KAMUS_EMBEDDING_AKTOR_AKTIF.get(slug_aktor, [])),
        "total_actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
    }


@app.delete("/delete-actor-embedding")
async def hapus_satu_embedding_aktor_endpoint(request: Request):
    """Menghapus satu file .npy milik CAMP ketika foto wajah dihapus pada halaman Camp tanpa menyentuh file penelitian."""
    global KAMUS_EMBEDDING_AKTOR_AKTIF
    try:
        isi_body = await request.json()
    except Exception:
        return {"status": "error", "message": "Body JSON tidak valid"}

    nama_input = str(isi_body.get("full_name", "")).strip()
    id_gambar = isi_body.get("image_id")
    if not nama_input or id_gambar is None:
        return {"status": "error", "message": "Field full_name dan image_id wajib diisi"}

    nama_lengkap = ambil_nama_resmi_aktor_target(nama_input)
    if nama_lengkap is None:
        return {
            "status": "skipped",
            "in_active_experiment": False,
            "deleted": False,
            "actor_slug": normalisasi_slug_identitas_aktor(nama_input),
            "remaining_embeddings": 0,
            "total_actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
        }

    slug_aktor = normalisasi_slug_identitas_aktor(nama_lengkap)
    manifest = muat_manifest_embedding()
    meta_aktor_lama = manifest.get("actors", {}).get(slug_aktor, {})

    nama_npy = f"{id_gambar}.npy"
    folder_aktor = BASE_DIR / "embeddings" / slug_aktor
    file_target = folder_aktor / nama_npy
    file_camp_alternatif = folder_aktor / f"camp_{id_gambar}.npy"

    # Melindungi file embedding penelitian (research_files / train_files / val_files) dari penghapusan CAMP
    adalah_file_penelitian = apakah_file_embedding_penelitian(slug_aktor, nama_npy, meta_aktor_lama)
    berhasil_hapus = False
    nama_terhapus = None

    if adalah_file_penelitian and file_camp_alternatif.exists():
        file_camp_alternatif.unlink(missing_ok=True)
        berhasil_hapus = True
        nama_terhapus = file_camp_alternatif.name
    elif file_target.exists() and not adalah_file_penelitian:
        file_target.unlink(missing_ok=True)
        berhasil_hapus = True
        nama_terhapus = nama_npy

    if berhasil_hapus and slug_aktor in manifest.get("actors", {}):
        meta_aktor = manifest["actors"][slug_aktor]
        for kunci_daftar in ("files", "camp_files"):
            daftar_file = meta_aktor.get(kunci_daftar, [])
            if isinstance(daftar_file, list) and nama_terhapus in daftar_file:
                daftar_file.remove(nama_terhapus)
                meta_aktor[kunci_daftar] = daftar_file
        meta_aktor["total_embeddings"] = len(meta_aktor.get("files", []))
        simpan_manifest_embedding(manifest)

    koleksi_baru = muat_embedding_satu_aktor(
        slug_aktor,
        folder_dasar_embedding=BASE_DIR / "embeddings",
        nama_lengkap_aktor=nama_lengkap,
    )
    if koleksi_baru:
        KAMUS_EMBEDDING_AKTOR_AKTIF[slug_aktor] = koleksi_baru
    else:
        KAMUS_EMBEDDING_AKTOR_AKTIF.pop(slug_aktor, None)

    return {
        "status": "protected" if (adalah_file_penelitian and not berhasil_hapus) else "success",
        "deleted": berhasil_hapus,
        "protected_research_file": bool(adalah_file_penelitian and not berhasil_hapus),
        "actor_slug": slug_aktor,
        "remaining_embeddings": len(KAMUS_EMBEDDING_AKTOR_AKTIF.get(slug_aktor, [])),
        "total_actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
    }


@app.delete("/delete-actor")
async def hapus_seluruh_aktor_endpoint(request: Request):
    """Menghapus seluruh folder embedding referensi milik aktor yang dihapus dari Camp."""
    global KAMUS_EMBEDDING_AKTOR_AKTIF
    try:
        isi_body = await request.json()
    except Exception:
        return {"status": "error", "message": "Body JSON tidak valid"}

    nama_input = str(isi_body.get("full_name", "")).strip()
    if not nama_input:
        return {"status": "error", "message": "Field full_name wajib diisi"}

    nama_lengkap = ambil_nama_resmi_aktor_target(nama_input)
    if nama_lengkap is None:
        return {
            "status": "skipped",
            "in_active_experiment": False,
            "deleted": False,
            "actor_slug": normalisasi_slug_identitas_aktor(nama_input),
            "total_actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
        }

    slug_aktor = normalisasi_slug_identitas_aktor(nama_lengkap)
    id_aktor_resmi = PETA_ID_AKTOR_TARGET_RESMI.get(slug_aktor)
    folder_aktor = BASE_DIR / "embeddings" / slug_aktor
    manifest = muat_manifest_embedding()

    # Membersihkan hanya camp_files milik aktor tersebut sementara seluruh research_files dilindungi
    terhapus_camp = sinkronkan_manifest_dan_prune_camp_aktor(
        slug_aktor=slug_aktor,
        nama_lengkap=nama_lengkap,
        id_aktor_resmi=id_aktor_resmi,
        folder_aktor=folder_aktor,
        set_nama_file_camp_aktif=set(),
        hapus_file_tidak_terdaftar=True,
        data_manifest=manifest,
    )
    if terhapus_camp:
        simpan_manifest_embedding(manifest)
        KAMUS_EMBEDDING_AKTOR_AKTIF[slug_aktor] = muat_embedding_satu_aktor(
            slug_aktor,
            folder_dasar_embedding=BASE_DIR / "embeddings",
            nama_lengkap_aktor=nama_lengkap,
        )

    return {
        "status": "protected",
        "in_active_experiment": True,
        "deleted": False,
        "pruned_camp_files": terhapus_camp,
        "actor_slug": slug_aktor,
        "message": "Embedding penelitian milik 7 aktor eksperimen dilindungi; hanya file tambahan CAMP yang dibersihkan.",
        "total_actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
    }


@app.post("/reload-embeddings")
def muat_ulang_semua_embedding_endpoint():
    """Memuat ulang seluruh file .npy dari python/embeddings/ serta memastikan model terbaru aktif."""
    global KAMUS_EMBEDDING_AKTOR_AKTIF, DAFTAR_EMBEDDING_UNKNOWN_AKTIF
    pastikan_model_hasil_training_siap()
    KAMUS_EMBEDDING_AKTOR_AKTIF = muat_semua_database_embedding_aktor(
        folder_dasar_embedding=BASE_DIR / "embeddings"
    )
    DAFTAR_EMBEDDING_UNKNOWN_AKTIF = muat_database_embedding_unknown(
        folder_dasar_embedding=BASE_DIR / "embeddings"
    )
    return {
        "status": "success",
        "actors_loaded": len(KAMUS_EMBEDDING_AKTOR_AKTIF),
        "unknown_embeddings_loaded": len(DAFTAR_EMBEDDING_UNKNOWN_AKTIF),
        "actors_list": list(KAMUS_EMBEDDING_AKTOR_AKTIF.keys()),
    }


@app.post("/detect")
async def deteksi_dan_kenali_wajah_endpoint(request: Request):
    """
    Menerima frame kamera dari browser, mendeteksi kotak wajah dengan YOLOv8 (margin persegi 8%, min bbox 48x48),
    menampilkan kotak wajah < 48x48 atau crop tepi tidak valid sebagai Unknown (face_too_small / skipped_invalid_crop),
    mengekstrak vektor embedding tahan-tolehan dengan FaceNet di GPU RTX 4060,
    dan mengembalikan telemetri pencocokan 4 desimal lengkap tanpa penalti jarak palsu.
    """
    waktu_mulai_total = time.perf_counter()

    bytes_frame = await request.body()
    if not bytes_frame:
        return {
            "status": "error",
            "message": "Data frame kosong.",
            "faces_count": 0,
            "faces": [],
        }

    siap, pesan_model = pastikan_model_hasil_training_siap(wajib_sinkron_manifest=True)
    if not siap:
        return {
            "status": "success",
            "models_trained": False,
            "gallery_synchronized": GALLERY_EMBEDDING_SINKRON,
            "message": pesan_model,
            "faces_count": 0,
            "facenet_processed_count": 0,
            "known_faces_count": 0,
            "unknown_faces_count": 0,
            "faces": [],
            "frame_dimensions": [960, 540],
            "inference_time_ms": 0.0,
            "yolo_time_ms": 0.0,
            "facenet_time_ms": 0.0,
            "recognition_time_ms": 0.0,
        }

    array_buffer = np.frombuffer(bytes_frame, np.uint8)
    gambar_bgr = cv2.imdecode(array_buffer, cv2.IMREAD_COLOR)

    if gambar_bgr is None:
        try:
            with Image.open(io.BytesIO(bytes_frame)) as gambar_pil:
                array_rgb = np.array(gambar_pil.convert("RGB"))
                gambar_bgr = cv2.cvtColor(array_rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            gambar_bgr = None

    if gambar_bgr is None:
        return {
            "status": "error",
            "message": "Gagal mendekode frame gambar.",
            "faces_count": 0,
            "faces": [],
        }

    tinggi_frame, lebar_frame = gambar_bgr.shape[:2]
    batas_ambang_aktif = round(ambil_batas_ambang_jarak_aktif(), 4)
    dimensi_aktif = int(getattr(MODEL_FACENET_AKTIF, "dimensi_embedding", DIMENSI_EMBEDDING_FACENET))

    waktu_mulai_yolo = time.perf_counter()
    daftar_deteksi_yolo = prediksi_wajah_pada_frame(
        gambar_bgr,
        rasio_margin_crop=RASIO_MARGIN_CROP_WAJAH,
        sertakan_deteksi_ditolak=True,
    )
    durasi_yolo_ms = round((time.perf_counter() - waktu_mulai_yolo) * 1000, 2)

    waktu_mulai_facenet = time.perf_counter()
    daftar_indeks_crop_valid = [
        indeks_deteksi
        for indeks_deteksi, item_deteksi in enumerate(daftar_deteksi_yolo)
        if str(item_deteksi.get("crop_status", "valid")) == "valid"
        and item_deteksi.get("crop") is not None
        and getattr(item_deteksi.get("crop"), "size", 0) > 0
    ]
    kamus_embedding_per_deteksi: dict[int, np.ndarray] = {}
    galat_embedding_batch: Exception | None = None

    if daftar_indeks_crop_valid:
        try:
            perangkat_facenet = next(MODEL_FACENET_AKTIF.parameters()).device
            if perangkat_facenet.type == "cuda":
                torch.cuda.synchronize(perangkat_facenet)

            daftar_potongan_valid = [
                daftar_deteksi_yolo[indeks_deteksi]["crop"]
                for indeks_deteksi in daftar_indeks_crop_valid
            ]
            daftar_embedding_valid = ekstrak_batch_embedding_wajah_tahan_tolehan(
                daftar_potongan_valid,
                model_facenet_aktif=MODEL_FACENET_AKTIF,
            )

            if perangkat_facenet.type == "cuda":
                torch.cuda.synchronize(perangkat_facenet)

            kamus_embedding_per_deteksi = dict(
                zip(daftar_indeks_crop_valid, daftar_embedding_valid, strict=True)
            )
        except Exception as galat_batch:
            galat_embedding_batch = galat_batch

    durasi_facenet_ms = round((time.perf_counter() - waktu_mulai_facenet) * 1000, 2)

    daftar_wajah_keluaran = []
    total_durasi_matching_ms = 0.0

    for indeks_deteksi, item_deteksi in enumerate(daftar_deteksi_yolo):
        koordinat_bbox = item_deteksi["bbox"]
        skor_confidence = float(item_deteksi["confidence"])
        potongan_wajah = item_deteksi.get("crop")
        status_crop = str(item_deteksi.get("crop_status", "valid"))

        data_satu_wajah = {
            "bbox": koordinat_bbox,
            "confidence": round(skor_confidence, 4),
            "embedding_dim": 0,
            "embedding": None,
            "facenet_status": status_crop if status_crop != "valid" else "no_crop",
            "actor": "Unknown",
            "candidate_actor": None,
            "distance": None,
            "match_score": None,
            "threshold": batas_ambang_aktif,
            "second_actor": None,
            "second_score": None,
            "margin_diff": None,
            "status": "unknown",
            "rejection_reason": status_crop if status_crop != "valid" else "no_crop",
        }

        if status_crop == "valid" and potongan_wajah is not None and getattr(potongan_wajah, "size", 0) > 0:
            try:
                if galat_embedding_batch is not None:
                    raise galat_embedding_batch

                vektor_embedding_wajah = kamus_embedding_per_deteksi.get(indeks_deteksi)
                if vektor_embedding_wajah is not None and len(vektor_embedding_wajah) == dimensi_aktif:
                    data_satu_wajah["embedding_dim"] = int(len(vektor_embedding_wajah))
                    data_satu_wajah["facenet_status"] = "success"

                    waktu_mulai_cocok = time.perf_counter()
                    hasil_pencocokan = cari_kecocokan_aktor_terdekat(
                        vektor_embedding_wajah,
                        KAMUS_EMBEDDING_AKTOR_AKTIF,
                        batas_ambang_jarak=batas_ambang_aktif,
                        daftar_embedding_unknown=DAFTAR_EMBEDDING_UNKNOWN_AKTIF,
                        selisih_margin_unknown=ambil_selisih_margin_unknown_aktif(),
                    )
                    total_durasi_matching_ms += (time.perf_counter() - waktu_mulai_cocok) * 1000

                    data_satu_wajah["actor"] = (
                        hasil_pencocokan["actor"] if hasil_pencocokan["status"] == "known" else "Unknown"
                    )
                    data_satu_wajah["candidate_actor"] = hasil_pencocokan.get("candidate_actor")
                    data_satu_wajah["distance"] = hasil_pencocokan["distance"]
                    data_satu_wajah["match_score"] = hasil_pencocokan["match_score"]
                    data_satu_wajah["threshold"] = hasil_pencocokan["threshold"]
                    data_satu_wajah["second_actor"] = hasil_pencocokan.get("second_actor")
                    data_satu_wajah["second_score"] = hasil_pencocokan.get("second_score")
                    data_satu_wajah["margin_diff"] = hasil_pencocokan.get("margin_diff")
                    data_satu_wajah["unknown_distance"] = hasil_pencocokan.get("unknown_distance")
                    data_satu_wajah["unknown_margin"] = hasil_pencocokan.get("unknown_margin")
                    data_satu_wajah["status"] = hasil_pencocokan["status"]
                    data_satu_wajah["rejection_reason"] = hasil_pencocokan.get("rejection_reason")
                else:
                    data_satu_wajah["facenet_status"] = "invalid_dimension"
                    data_satu_wajah["rejection_reason"] = "invalid_dimension"
            except Exception as galat_fn:
                data_satu_wajah["facenet_status"] = f"error: {galat_fn}"
                data_satu_wajah["rejection_reason"] = "facenet_exception"

        daftar_wajah_keluaran.append(data_satu_wajah)

    durasi_total_ms = round((time.perf_counter() - waktu_mulai_total) * 1000, 2)
    jumlah_terproses = sum(1 for f in daftar_wajah_keluaran if f["facenet_status"] == "success")
    jumlah_dikenali = sum(1 for f in daftar_wajah_keluaran if f.get("status") == "known")
    jumlah_tidak_dikenali = sum(1 for f in daftar_wajah_keluaran if f.get("status") == "unknown")

    return {
        "status": "success",
        "models_trained": True,
        "gallery_synchronized": GALLERY_EMBEDDING_SINKRON,
        "faces_count": len(daftar_wajah_keluaran),
        "facenet_processed_count": jumlah_terproses,
        "known_faces_count": jumlah_dikenali,
        "unknown_faces_count": jumlah_tidak_dikenali,
        "faces": daftar_wajah_keluaran,
        "frame_dimensions": [lebar_frame, tinggi_frame],
        "inference_time_ms": durasi_total_ms,
        "yolo_time_ms": durasi_yolo_ms,
        "facenet_time_ms": durasi_facenet_ms,
        "embedding_time_ms": durasi_facenet_ms,
        "recognition_time_ms": round(total_durasi_matching_ms, 2),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002, log_level="warning", timeout_keep_alive=65)
