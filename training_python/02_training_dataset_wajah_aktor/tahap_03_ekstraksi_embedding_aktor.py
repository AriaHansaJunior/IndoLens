"""Tahap 03 (Dataset Aktor): Ekstraksi vektor reference embedding (.npy) memakai JaringanFaceNet beserta metadata split Train/Val dan fingerprint model."""

import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
import numpy as np

# Menambahkan root proyek, folder training_python, dan folder python ke sys.path untuk eksekusi Jupyter Notebook
FOLDER_SUBMODUL_INI = Path(__file__).resolve().parent
FOLDER_TRAINING_PYTHON = FOLDER_SUBMODUL_INI.parent
FOLDER_ROOT = FOLDER_TRAINING_PYTHON.parent
for path_tambahan in [FOLDER_ROOT, FOLDER_TRAINING_PYTHON, FOLDER_SUBMODUL_INI, FOLDER_ROOT / "python"]:
    if str(path_tambahan) not in sys.path:
        sys.path.insert(0, str(path_tambahan))

import konfigurasi_training as konfig
from config.dataset import PREPROCESSING_SIGNATURE_AKTIF
from facenet.embedding_generator import (
    muat_model_hasil_training_facenet,
    ambil_metadata_model_facenet_aktif,
    ekstrak_embedding_wajah_tahan_tolehan,
    simpan_vektor_embedding_ke_npy,
)
from recognition.embedding_matcher import bentuk_centroid_tahan_outlier
from recognition.euclidean_distance import hitung_jarak_euclidean
from tahap_02_training_facenet_triplet import pisahkan_tensor_aktor_train_dan_val


def kirim_sinyal_reload_ke_yolo_service(url_dasar_service: str = "http://127.0.0.1:8002") -> tuple[bool, str]:
    """
    Mengirim permintaan HTTP POST ke endpoint /reload-embeddings pada python/yolo_service.py
    apabila layanan kamera web sedang berjalan, agar vektor .npy terbaru langsung dimuat ke memori.
    """
    url_target = f"{url_dasar_service.rstrip('/')}/reload-embeddings"
    try:
        permintaan = urllib.request.Request(
            url_target,
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(permintaan, timeout=3) as respons:
            if respons.status == 200:
                return True, "Layanan runtime berhasil memuat ulang database embedding."
            return False, f"Status HTTP {respons.status}"
    except (urllib.error.URLError, ConnectionRefusedError, TimeoutError):
        return (
            False,
            "Layanan yolo_service (port 8002) sedang tidak dijalankan (vektor .npy di disk akan dimuat otomatis saat web dinyalakan).",
        )
    except Exception as galat:
        return False, f"Gagal menghubungi layanan runtime: {galat}"


def buat_database_embedding_referensi(
    path_bobot_facenet: Path = konfig.FILE_BOBOT_HASIL_TRAINING_FACENET,
) -> dict:
    """
    Memuat model hasil_training_facenet_aktor.pth (hasil Tahap 02) di GPU RTX 4060,
    menghitung vektor embedding ternormalisasi L2 (ensemble asli + flip horizontal setelah normalisasi)
    untuk setiap foto wajah asli aktor, serta menyimpannya ke folder python/embeddings/<slug_aktor>/<image_id>.npy.
    Mencatat metadata train_files, val_files, research_files, model_signature (SHA-256 file .pth final),
    dan preprocessing_signature di dalam python/embeddings/manifest.json.
    """
    konfig.aktifkan_output_notebook_unlimited()
    konfig.pastikan_semua_folder_tersedia()
    path_manifest_crop = konfig.FOLDER_CROP_WAJAH_160X160 / "manifest_preprocessing_wajah.json"
    if not path_manifest_crop.exists():
        raise FileNotFoundError(
            f"Manifest preprocessing wajah belum ditemukan di: {path_manifest_crop}\n"
            "Jalankan Tahap 01 (ekstrak_dan_preprocess_wajah_dataset) terlebih dahulu."
        )

    _, _, info_perangkat_gpu = konfig.pilih_perangkat_gpu_rtx_wajib(wajib_cuda=True)
    model_facenet = muat_model_hasil_training_facenet(path_bobot_facenet)
    meta_model = ambil_metadata_model_facenet_aktif(path_bobot_facenet)
    dimensi_aktif = int(meta_model["dimensi_embedding"])

    manifest_crop = json.loads(path_manifest_crop.read_text(encoding="utf-8"))
    preprocessing_sig = str(manifest_crop.get("preprocessing_signature") or PREPROCESSING_SIGNATURE_AKTIF)

    # Mengambil pembagian image_id train dan val yang sama persis dengan Tahap 01 & Tahap 02 (tanpa membagi ulang)
    peta_train_aktor, peta_val_aktor, peta_random_train, peta_random_val = pisahkan_tensor_aktor_train_dan_val(manifest_crop)

    print("=" * 78)
    print(f"  TAHAP 03: EKSTRAKSI DATABASE EMBEDDING REFERENSI {dimensi_aktif}-D (FACENET)")
    print("=" * 78)
    print(f"[*] Perangkat Komputasi GPU     : {info_perangkat_gpu['nama_gpu']}")
    print(f"[*] Bobot FaceNet Digunakan     : {path_bobot_facenet}")
    print(
        f"[*] Identitas & Fingerprint     : {meta_model['arsitektur']} (v{meta_model['checkpoint_version']}) | "
        f"Model Sig = {meta_model['model_signature']} | Preproc Sig = {preprocessing_sig}"
    )
    print(f"[*] Folder Tujuan Embedding     : {konfig.FOLDER_EMBEDDING_PRODUKSI}")

    # Membersihkan folder embedding lama (kecuali .gitkeep) sebelum menulis vektor hasil model baru
    for item_lama in konfig.FOLDER_EMBEDDING_PRODUKSI.iterdir():
        if item_lama.name == ".gitkeep":
            continue
        if item_lama.is_dir():
            shutil.rmtree(item_lama, ignore_errors=True)
        else:
            item_lama.unlink(missing_ok=True)

    waktu_mulai = time.time()
    peta_manifest_produksi: dict[str, dict] = {}
    total_vektor_tersimpan = 0
    total_vektor_train = 0
    total_vektor_val = 0
    total_embedding_unknown_train = 0
    total_embedding_unknown_val = 0
    daftar_peringatan_outlier: list[str] = []

    for slug_aktor, info_aktor in sorted(manifest_crop.get("aktor", {}).items()):
        if slug_aktor not in konfig.PETA_SLUG_AKTOR_TARGET_RESMI:
            continue

        set_id_train_slug = set(peta_train_aktor.get(slug_aktor, {}).keys())
        set_id_val_slug = set(peta_val_aktor.get(slug_aktor, {}).keys())

        daftar_file_npy_aktor: list[str] = []
        daftar_file_train_aktor: list[str] = []
        daftar_file_val_aktor: list[str] = []
        daftar_vektor_aktor_ini: list[tuple[str, np.ndarray]] = []

        folder_aktor_embedding = konfig.FOLDER_EMBEDDING_PRODUKSI / slug_aktor
        folder_aktor_embedding.mkdir(parents=True, exist_ok=True)

        for indeks_sampel, item_sampel in enumerate(info_aktor.get("sampel_asli", []), start=1):
            path_tensor_npy = Path(item_sampel["path_tensor_npy"])
            if not path_tensor_npy.exists():
                continue

            array_ternormalisasi = np.load(str(path_tensor_npy)).astype(np.float32)
            # Mengekstrak vektor gabungan asli + flip setelah normalisasi agar identik 1:1 dengan evaluasi dan kamera live
            vektor_embedding = ekstrak_embedding_wajah_tahan_tolehan(
                array_ternormalisasi,
                model_facenet_aktif=model_facenet,
                sudah_ternormalisasi=True,
            )

            if vektor_embedding.shape != (dimensi_aktif,):
                raise ValueError(
                    f"Dimensi vektor tidak sesuai ({vektor_embedding.shape} vs {(dimensi_aktif,)})"
                )

            id_gambar = str(item_sampel.get("image_id") or indeks_sampel)
            split_sampel = item_sampel.get("split")
            if split_sampel not in {"train", "val"}:
                split_sampel = "val" if id_gambar in set_id_val_slug and id_gambar not in set_id_train_slug else "train"

            nama_file_npy = f"{id_gambar}.npy"
            path_tujuan_npy = folder_aktor_embedding / nama_file_npy
            simpan_vektor_embedding_ke_npy(vektor_embedding, path_tujuan_npy)

            daftar_file_npy_aktor.append(nama_file_npy)
            if split_sampel == "val":
                daftar_file_val_aktor.append(nama_file_npy)
                total_vektor_val += 1
            else:
                daftar_file_train_aktor.append(nama_file_npy)
                total_vektor_train += 1

            daftar_vektor_aktor_ini.append((nama_file_npy, vektor_embedding))
            total_vektor_tersimpan += 1

        if len(daftar_vektor_aktor_ini) >= 4:
            pusat_aktor = bentuk_centroid_tahan_outlier([v for _, v in daftar_vektor_aktor_ini])
            for nama_npy, vektor_item in daftar_vektor_aktor_ini:
                jarak_pusat = hitung_jarak_euclidean(vektor_item, pusat_aktor)
                if jarak_pusat > 0.55:
                    daftar_peringatan_outlier.append(
                        f"  [!] Outlier kandidat di {slug_aktor}/{nama_npy}: jarak_centroid={jarak_pusat:.3f}"
                    )

        if daftar_file_npy_aktor:
            semua_urut = sorted(daftar_file_npy_aktor)
            peta_manifest_produksi[slug_aktor] = {
                "actor_id": konfig.PETA_ID_AKTOR_TARGET_RESMI[slug_aktor],
                "full_name": konfig.PETA_SLUG_AKTOR_TARGET_RESMI[slug_aktor],
                "slug": slug_aktor,
                "files": semua_urut,
                "train_files": sorted(daftar_file_train_aktor),
                "val_files": sorted(daftar_file_val_aktor),
                "research_files": semua_urut,
                "camp_files": [],
            }

    folder_embedding_unknown = konfig.FOLDER_EMBEDDING_PRODUKSI / "unknown"
    folder_embedding_unknown.mkdir(parents=True, exist_ok=True)
    path_random_train = {
        str(Path(path_tensor).resolve())
        for daftar_path in peta_random_train.values()
        for path_tensor in daftar_path
    }
    path_random_val = {
        str(Path(path_tensor).resolve())
        for daftar_path in peta_random_val.values()
        for path_tensor in daftar_path
    }
    daftar_file_unknown_train: list[str] = []
    daftar_file_unknown_val: list[str] = []

    for indeks_random, item_random in enumerate(manifest_crop.get("orang_random", []), start=1):
        nilai_path_tensor_random = item_random.get("path_tensor_npy")
        if not nilai_path_tensor_random:
            continue
        path_tensor_random = Path(nilai_path_tensor_random)
        if not path_tensor_random.exists():
            continue
        path_random_resolved = str(path_tensor_random.resolve())
        split_random = item_random.get("split")
        if split_random not in {"train", "val"}:
            split_random = "val" if path_random_resolved in path_random_val and path_random_resolved not in path_random_train else "train"

        tensor_random = np.load(str(path_tensor_random)).astype(np.float32)
        vektor_unknown = ekstrak_embedding_wajah_tahan_tolehan(
            tensor_random,
            model_facenet_aktif=model_facenet,
            sudah_ternormalisasi=True,
        )
        nama_file_unknown = f"unknown_{split_random}_{indeks_random:04d}.npy"
        simpan_vektor_embedding_ke_npy(vektor_unknown, folder_embedding_unknown / nama_file_unknown)
        if split_random == "val":
            daftar_file_unknown_val.append(nama_file_unknown)
            total_embedding_unknown_val += 1
        else:
            daftar_file_unknown_train.append(nama_file_unknown)
            total_embedding_unknown_train += 1

    isi_manifest_produksi = {
        "actors": peta_manifest_produksi,
        "unknown": {
            "files": sorted(daftar_file_unknown_train + daftar_file_unknown_val),
            "train_files": sorted(daftar_file_unknown_train),
            "val_files": sorted(daftar_file_unknown_val),
        },
        "embedding_dim": dimensi_aktif,
        "arsitektur": meta_model["arsitektur"],
        "checkpoint_version": meta_model["checkpoint_version"],
        "model_signature": meta_model["model_signature"],
        "preprocessing_signature": preprocessing_sig,
        "model_source": str(path_bobot_facenet),
        "pretrained_used": False,
        "total_embeddings": total_vektor_tersimpan,
        "total_train_embeddings": total_vektor_train,
        "total_val_embeddings": total_vektor_val,
        "total_unknown_embeddings": total_embedding_unknown_train + total_embedding_unknown_val,
        "total_unknown_train_embeddings": total_embedding_unknown_train,
        "total_unknown_val_embeddings": total_embedding_unknown_val,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    konfig.FILE_MANIFEST_EMBEDDING_PRODUKSI.write_text(
        json.dumps(isi_manifest_produksi, indent=2),
        encoding="utf-8",
    )

    berhasil_reload, pesan_reload = kirim_sinyal_reload_ke_yolo_service()
    durasi_detik = round(time.time() - waktu_mulai, 2)

    ringkasan_ekstraksi_embedding = {
        "status": "berhasil",
        "jumlah_aktor_terdaftar": len(peta_manifest_produksi),
        "dimensi_embedding": dimensi_aktif,
        "arsitektur": meta_model["arsitektur"],
        "checkpoint_version": meta_model["checkpoint_version"],
        "model_signature": meta_model["model_signature"],
        "preprocessing_signature": preprocessing_sig,
        "total_vektor_embedding_512d": total_vektor_tersimpan,
        "total_vektor_train": total_vektor_train,
        "total_vektor_val": total_vektor_val,
        "total_embedding_unknown_train": total_embedding_unknown_train,
        "total_embedding_unknown_val": total_embedding_unknown_val,
        "path_folder_embedding": str(konfig.FOLDER_EMBEDDING_PRODUKSI),
        "path_manifest_json": str(konfig.FILE_MANIFEST_EMBEDDING_PRODUKSI),
        "service_reload_aktif": berhasil_reload,
        "catatan_service_reload": pesan_reload,
        "durasi_proses_detik": durasi_detik,
    }

    print(f"[OK] Total aktor memiliki embedding : {len(peta_manifest_produksi)} aktor")
    print(
        f"[OK] Total file .npy disimpan       : {total_vektor_tersimpan} file "
        f"(Train Gallery = {total_vektor_train}, Val Probe = {total_vektor_val})"
    )
    print(
        f"[OK] Gallery Unknown disimpan        : {total_embedding_unknown_train + total_embedding_unknown_val} file "
        f"(Train = {total_embedding_unknown_train}, Val = {total_embedding_unknown_val})"
    )
    print(f"[OK] File manifest.json ditulis ke  : {konfig.FILE_MANIFEST_EMBEDDING_PRODUKSI}")
    print(f"[*] Status sinkronisasi runtime     : {pesan_reload}")
    if daftar_peringatan_outlier:
        print(f"[*] Foto dengan jarak terjauh (>0.55 dari centroid) untuk tinjauan dataset:")
        for baris_peringatan in daftar_peringatan_outlier[:15]:
            print(baris_peringatan)

    return ringkasan_ekstraksi_embedding


if __name__ == "__main__":
    buat_database_embedding_referensi()
