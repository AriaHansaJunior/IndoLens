"""Tahap 04 (Dataset Aktor): Kalibrasi & Evaluasi Validasi (Train Gallery vs Validation Probe) pada rentang threshold 0.00-2.00 beserta Confusion Matrix 8x8, Macro-F1, FAR, FRR-Reject, dan Misidentification Rate."""

import csv
import json
import math
import sys
import time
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
from config.dataset import DAFTAR_AKTOR_TARGET_RESMI
from facenet.embedding_generator import (
    muat_model_hasil_training_facenet,
    ambil_metadata_model_facenet_aktif,
    ekstrak_embedding_wajah_tahan_tolehan,
)
from recognition.embedding_matcher import (
    BOBOT_CENTROID_MATCHER,
    BOBOT_TOPK_MATCHER,
    JUMLAH_TOPK_MATCHER,
    SELISIH_MARGIN_AMBIGUITAS_DEFAULT,
    muat_semua_database_embedding_aktor,
    validasi_sinkronisasi_manifest_dan_model,
    bentuk_centroid_tahan_outlier,
    hitung_peringkat_kandidat_aktor,
    evaluasi_keputusan_kandidat_aktor,
)
from recognition.threshold import format_nama_tampilan_aktor
from evaluation.confusion_matrix import (
    bangun_matriks_konfusi,
    ekspor_matriks_konfusi_ke_dict,
    simpan_visualisasi_matriks_konfusi,
)
from evaluation.metrics import hitung_seluruh_metrik_evaluasi
from tahap_02_training_facenet_triplet import pisahkan_tensor_aktor_train_dan_val


def hitung_distribusi_jarak_intra_dan_inter_kelas(
    kamus_embedding_gallery_train: dict[str, list[dict]],
    daftar_vektor_orang_random_val: list[np.ndarray],
) -> dict:
    """
    Menghitung statistik jarak Euclidean intra-class (pasangan wajah dari aktor yang sama pada gallery train)
    dan inter-class (pasangan wajah antar-aktor berbeda atau terhadap probe orang random validasi).
    """
    jarak_intra_blok: list[np.ndarray] = []
    jarak_inter_blok: list[np.ndarray] = []

    daftar_slug = sorted(kamus_embedding_gallery_train.keys())
    matriks_per_aktor = {
        slug: np.stack(
            [np.asarray(it["embedding"], dtype=np.float32).flatten() for it in kamus_embedding_gallery_train[slug]],
            axis=0,
        )
        for slug in daftar_slug
        if kamus_embedding_gallery_train[slug]
    }
    matriks_random = (
        np.stack([np.asarray(v, dtype=np.float32).flatten() for v in daftar_vektor_orang_random_val], axis=0)
        if daftar_vektor_orang_random_val
        else None
    )

    def jarak_antar_matriks(mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        dot = np.clip(mat_a @ mat_b.T, -1.0, 1.0)
        return np.sqrt(np.maximum(0.0, 2.0 - (2.0 * dot))).astype(np.float32)

    for idx_a, slug_a in enumerate(daftar_slug):
        mat_a = matriks_per_aktor.get(slug_a)
        if mat_a is None:
            continue
        if len(mat_a) >= 2:
            dist_aa = jarak_antar_matriks(mat_a, mat_a)
            indeks_atas = np.triu_indices(len(mat_a), k=1)
            jarak_intra_blok.append(dist_aa[indeks_atas])

        for slug_b in daftar_slug[idx_a + 1 :]:
            mat_b = matriks_per_aktor.get(slug_b)
            if mat_b is not None:
                jarak_inter_blok.append(jarak_antar_matriks(mat_a, mat_b).ravel())

        if matriks_random is not None and len(matriks_random) > 0:
            jarak_inter_blok.append(jarak_antar_matriks(mat_a, matriks_random).ravel())

    def rangkum_blok_jarak(daftar_blok: list[np.ndarray]) -> dict:
        if not daftar_blok:
            return {"jumlah_pasangan": 0, "rata_rata": 0.0, "std": 0.0, "minimum": 0.0, "maksimum": 0.0}
        arr = np.concatenate(daftar_blok, axis=0)
        return {
            "jumlah_pasangan": int(arr.size),
            "rata_rata": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "minimum": round(float(np.min(arr)), 4),
            "maksimum": round(float(np.max(arr)), 4),
        }

    return {
        "statistik_jarak_intra_kelas": rangkum_blok_jarak(jarak_intra_blok),
        "statistik_jarak_inter_kelas": rangkum_blok_jarak(jarak_inter_blok),
    }


def hitung_kesehatan_dimensi_embedding(kamus_embedding_referensi: dict[str, list[dict]]) -> dict:
    """
    Menganalisis sebaran dimensi efektif ruang vektor embedding menggunakan SVD
    untuk memantau apakah embedding referensi tersebar luas tanpa dimensional collapse.
    """
    semua_vektor = [
        np.asarray(item["embedding"], dtype=np.float32)
        for daftar_item in kamus_embedding_referensi.values()
        for item in daftar_item
    ]
    if len(semua_vektor) < 4:
        return {"dimensi_efektif_95_persen": 0, "rasio_variansi_top3": 0.0}

    matriks = np.stack(semua_vektor, axis=0)
    matriks_pusat = matriks - np.mean(matriks, axis=0, keepdims=True)
    _, nilai_singular, _ = np.linalg.svd(matriks_pusat, full_matrices=False)
    total_variansi = float(np.sum(nilai_singular ** 2))
    if total_variansi <= 1e-12:
        return {"dimensi_efektif_95_persen": 0, "rasio_variansi_top3": 1.0}

    rasio_variansi = (nilai_singular ** 2) / total_variansi
    kumulatif = np.cumsum(rasio_variansi)
    return {
        "dimensi_efektif_95_persen": int(np.searchsorted(kumulatif, 0.95) + 1),
        "rasio_variansi_top3": round(float(np.sum(rasio_variansi[:3])), 4),
    }


def kumpulkan_probe_validasi_bebas_leakage(
    manifest_crop: dict,
    model_facenet_aktif,
    kamus_gallery_train: dict[str, list[dict]],
) -> tuple[list[dict], list[np.ndarray]]:
    """
    Menyusun sampel uji (Probe) khusus dari subset Validation (20% val_files aktor + 20% random_val)
    yang tidak pernah digunakan dalam training maupun di dalam Gallery Referensi Train (80% train_files).
    Memverifikasi bahwa tidak ada satu pun file probe yang bocor ke dalam kamus_gallery_train.
    """
    _, peta_val_aktor, _, peta_random_val = pisahkan_tensor_aktor_train_dan_val(manifest_crop)

    set_file_di_gallery_train: dict[str, set[str]] = {
        slug: {str(it.get("file", "")) for it in daftar_item}
        for slug, daftar_item in kamus_gallery_train.items()
    }

    daftar_sampel_probe_val: list[dict] = []
    daftar_vektor_random_val: list[np.ndarray] = []

    for slug_aktor, info_aktor in sorted(manifest_crop.get("aktor", {}).items()):
        nama_resmi = format_nama_tampilan_aktor(info_aktor.get("full_name") or slug_aktor)
        set_id_val_resmi = set(peta_val_aktor.get(slug_aktor, {}).keys())
        file_gallery_slug = set_file_di_gallery_train.get(slug_aktor, set())

        for indeks_sampel, item_uji in enumerate(info_aktor.get("sampel_asli", []), start=1):
            id_gambar = str(item_uji.get("image_id") or indeks_sampel)
            split_item = item_uji.get("split")
            adalah_val = (split_item == "val") if split_item in {"train", "val"} else (id_gambar in set_id_val_resmi)
            if not adalah_val:
                continue

            nama_file_npy = f"{id_gambar}.npy"
            if nama_file_npy in file_gallery_slug:
                raise RuntimeError(
                    f"Pelanggaran Data Leakage terdeteksi: file probe validasi {slug_aktor}/{nama_file_npy} "
                    "ditemukan di dalam Gallery Referensi Train!"
                )

            path_npy = Path(item_uji["path_tensor_npy"])
            if not path_npy.exists():
                continue
            tensor_norm = np.load(str(path_npy)).astype(np.float32)
            vektor_uji = ekstrak_embedding_wajah_tahan_tolehan(
                tensor_norm,
                model_facenet_aktif=model_facenet_aktif,
                sudah_ternormalisasi=True,
            )
            daftar_sampel_probe_val.append(
                {
                    "label_sebenarnya": nama_resmi,
                    "vektor_embedding": vektor_uji,
                    "id_gambar": id_gambar,
                    "nama_file_npy": nama_file_npy,
                    "split": "val",
                    "tipe_data": "aktor_terdaftar_val",
                }
            )

    set_path_random_val = {
        str(Path(p).resolve())
        for daftar_p in peta_random_val.values()
        for p in daftar_p
    }

    for item_rand in manifest_crop.get("orang_random", []):
        path_npy_rand = Path(item_rand["path_tensor_npy"])
        if not path_npy_rand.exists():
            continue
        split_rand = item_rand.get("split")
        adalah_rand_val = (
            (split_rand == "val")
            if split_rand in {"train", "val"}
            else (str(path_npy_rand.resolve()) in set_path_random_val)
        )
        if not adalah_rand_val:
            continue

        tensor_rand = np.load(str(path_npy_rand)).astype(np.float32)
        vektor_rand = ekstrak_embedding_wajah_tahan_tolehan(
            tensor_rand,
            model_facenet_aktif=model_facenet_aktif,
            sudah_ternormalisasi=True,
        )
        daftar_vektor_random_val.append(vektor_rand)
        daftar_sampel_probe_val.append(
            {
                "label_sebenarnya": "Tidak Dikenali",
                "vektor_embedding": vektor_rand,
                "id_gambar": str(item_rand.get("id_sampel", "random_val")),
                "nama_file_npy": None,
                "split": "val",
                "tipe_data": "orang_random_unknown_val",
                "kelompok_domain_negatif": str(item_rand.get("kelompok_domain_negatif", "umum")),
                "path_sumber_asli": str(item_rand.get("path_sumber_asli", "")),
                "path_preview_jpg": str(item_rand.get("path_preview_jpg", "")),
            }
        )

    return daftar_sampel_probe_val, daftar_vektor_random_val


def rangkum_distribusi_skor_validasi(
    daftar_skor_aktor_val: list[float],
    daftar_skor_unknown_val: list[float],
) -> dict:
    """
    Merangkum distribusi skor jarak pencocokan pada data validasi (yang belum pernah dilihat saat training)
    sebagai dasar pemilihan batas atas threshold yang bebas dari efek hafalan data train.
    """
    def stat_array(daftar_nilai: list[float]) -> dict:
        if not daftar_nilai:
            return {"jumlah": 0, "rata_rata": 0.0, "std": 0.0, "minimum": 0.0, "p10": 0.0, "median": 0.0, "p90": 0.0, "maksimum": 0.0}
        arr = np.asarray(daftar_nilai, dtype=np.float32)
        return {
            "jumlah": int(arr.size),
            "rata_rata": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "minimum": round(float(np.min(arr)), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "median": round(float(np.median(arr)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "maksimum": round(float(np.max(arr)), 4),
        }

    stat_aktor = stat_array(daftar_skor_aktor_val)
    stat_unk = stat_array(daftar_skor_unknown_val)
    skor_unk_terurut = sorted(float(x) for x in daftar_skor_unknown_val)
    skor_unk_terkecil_ke_2 = (
        round(skor_unk_terurut[1], 4)
        if len(skor_unk_terurut) >= 2
        else (round(skor_unk_terurut[0], 4) if skor_unk_terurut else 0.0)
    )

    if daftar_skor_aktor_val:
        batas_atas_aktor = min(
            1.00,
            max(0.42, stat_aktor["p90"] + 0.06, stat_aktor["rata_rata"] + (1.75 * stat_aktor["std"])),
        )
        # Menjaga margin keamanan di bawah persentil-10 Unknown dan ekor terkecil kedua Unknown (tahan 1 outlier tunggal)
        if len(daftar_skor_unknown_val) >= 5:
            batas_aman_p10 = max(0.42, stat_unk["p10"] - 0.03)
            if len(daftar_skor_unknown_val) >= 10:
                batas_aman_ekor_kedua = max(0.42, skor_unk_terkecil_ke_2 - 0.02)
                batas_aman_unknown = min(batas_aman_p10, batas_aman_ekor_kedua)
            else:
                batas_aman_unknown = batas_aman_p10

            if batas_aman_unknown >= stat_aktor["median"]:
                batas_atas_val = round(min(batas_atas_aktor, batas_aman_unknown), 4)
            else:
                batas_atas_val = round(
                    min(batas_atas_aktor, max(stat_aktor["median"], batas_aman_unknown)),
                    4,
                )
        else:
            batas_atas_val = round(batas_atas_aktor, 4)
    else:
        batas_atas_val = 0.65

    return {
        "skor_probe_aktor_val": stat_aktor,
        "skor_probe_unknown_val": stat_unk,
        "skor_unknown_terkecil_ke_2": skor_unk_terkecil_ke_2,
        "gap_median_unknown_vs_aktor": round(stat_unk["median"] - stat_aktor["median"], 4),
        "batas_atas_threshold_validasi": batas_atas_val,
    }


def pilih_threshold_optimal_tahan_outlier(
    tabel_uji_threshold: list[dict],
    batas_atas_threshold_validasi: float,
    jumlah_probe_unknown_val: int,
) -> tuple[dict | None, dict]:
    """
    Memilih threshold optimal berbasis distribusi validasi yang tahan terhadap 1 sampel outlier tunggal:
    - Toleransi False Accept ketat disesuaikan proporsional terhadap ukuran sampel Unknown validasi
      (maks(1, floor(5% * N_unknown)) sehingga pada 26 sampel Unknown, 1 foto outlier tidak membanting threshold ke 0.144).
    - Mensyaratkan batas minimal Recall aktor (>= 50% pada tier utama, >= 35% pada tier moderat) agar sistem
      tidak melumpuhkan pengenalan seluruh aktor hanya demi 1 sampel anomali.
    """
    batas_fa_ketat = max(1, int(math.floor(0.05 * max(1, int(jumlah_probe_unknown_val)))))
    batas_fa_moderat = max(2, int(math.ceil(0.08 * max(1, int(jumlah_probe_unknown_val)))))

    def lebih_unggul(baru: dict, lama: dict | None) -> bool:
        if lama is None:
            return True
        if baru["skor_seimbang"] > lama["skor_seimbang"] + 1e-4:
            return True
        if abs(baru["skor_seimbang"] - lama["skor_seimbang"]) <= 1e-4:
            if baru["f1_score"] > lama["f1_score"] + 1e-4:
                return True
            if abs(baru["f1_score"] - lama["f1_score"]) <= 1e-4:
                if baru["far"] < lama["far"] - 1e-4:
                    return True
                return baru["batas_ambang_jarak"] < lama["batas_ambang_jarak"]
        return False

    terbaik_utama: dict | None = None
    terbaik_moderat: dict | None = None
    terbaik_batas_val: dict | None = None
    terbaik_global: dict | None = None

    for baris in tabel_uji_threshold:
        dalam_batas_val = float(baris["batas_ambang_jarak"]) <= float(batas_atas_threshold_validasi)
        fa_unk = int(baris["false_accept_unknown"])
        nilai_recall = float(baris["recall"])

        if dalam_batas_val and fa_unk <= batas_fa_ketat and nilai_recall >= 0.45:
            if lebih_unggul(baris, terbaik_utama):
                terbaik_utama = baris

        if dalam_batas_val and fa_unk <= batas_fa_moderat and nilai_recall >= 0.35:
            if lebih_unggul(baris, terbaik_moderat):
                terbaik_moderat = baris

        if dalam_batas_val and nilai_recall >= 0.25:
            if lebih_unggul(baris, terbaik_batas_val):
                terbaik_batas_val = baris

        if lebih_unggul(baris, terbaik_global):
            terbaik_global = baris

    terpilih = terbaik_utama or terbaik_moderat or terbaik_batas_val or terbaik_global
    nama_tier = (
        "tier_1_ketat_tahan_outlier"
        if terpilih is terbaik_utama and terbaik_utama is not None
        else (
            "tier_2_moderat_tahan_outlier"
            if terpilih is terbaik_moderat and terbaik_moderat is not None
            else (
                "tier_3_batas_validasi"
                if terpilih is terbaik_batas_val and terbaik_batas_val is not None
                else "tier_4_seimbang_global"
            )
        )
    )
    info_kebijakan = {
        "operating_point_aktif": nama_tier,
        "batas_atas_threshold_validasi": batas_atas_threshold_validasi,
        "maks_false_accept_tier_ketat": batas_fa_ketat,
        "maks_false_accept_tier_moderat": batas_fa_moderat,
    }
    return terpilih, info_kebijakan


def kalibrasi_threshold_dan_evaluasi_matrix_f1(
    path_bobot_facenet: Path = konfig.FILE_BOBOT_HASIL_TRAINING_FACENET,
    folder_embedding_produksi: Path = konfig.FOLDER_EMBEDDING_PRODUKSI,
    selisih_margin_ambiguitas: float = SELISIH_MARGIN_AMBIGUITAS_DEFAULT,
    jumlah_topk: int = JUMLAH_TOPK_MATCHER,
) -> dict:
    """
    Menjalankan Kalibrasi & Evaluasi Validasi dengan protokol bebas data leakage:
    - Gallery Referensi : train_files (80% foto asli aktor dari subset Train).
    - Probe Pengujian   : val_files (20% foto asli aktor dari subset Validation) + random_val (20% foto orang random Validation).
    - Single Source of Truth Matcher : menggunakan hitung_peringkat_kandidat_aktor() dan evaluasi_keputusan_kandidat_aktor()
      dari python/recognition/embedding_matcher.py pada presisi penuh.
    - Threshold Sweep   : menyapu seluruh rentang teoritis L2 [0.00 s/d 2.00] dengan interval 0.01 diikuti penyempitan halus 0.002.
    - Metrik & Output   : Confusion Matrix 8x8, Macro-F1, Micro-F1, FAR, Specificity Unknown, FRR-Reject, Misidentification Rate,
      dan Identification Failure Rate.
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

    sinkron, pesan_sinkron, _ = validasi_sinkronisasi_manifest_dan_model(
        folder_dasar_embedding=folder_embedding_produksi,
        path_bobot_facenet=path_bobot_facenet,
    )
    if not sinkron:
        raise RuntimeError(f"Validasi sinkronisasi model dan gallery gagal: {pesan_sinkron}")

    # Memuat khusus train_files (80%) sebagai Gallery Referensi Evaluasi agar foto val_files (20%) tidak pernah berada di gallery
    kamus_gallery_train = muat_semua_database_embedding_aktor(
        folder_dasar_embedding=folder_embedding_produksi,
        subset_split="train",
    )
    if not kamus_gallery_train:
        raise RuntimeError(
            f"Gallery referensi Train kosong di: {folder_embedding_produksi}\n"
            "Jalankan Tahap 03 (buat_database_embedding_referensi) terlebih dahulu."
        )

    manifest_crop = json.loads(path_manifest_crop.read_text(encoding="utf-8"))
    _, _, peta_random_train, peta_random_val = pisahkan_tensor_aktor_train_dan_val(manifest_crop)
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
    path_random_bocor = sorted(path_random_train & path_random_val)
    if path_random_bocor:
        raise RuntimeError(
            "Data Leakage Unknown terdeteksi: sampel orang_random berada pada Train Gallery dan Validation Probe. "
            "Perbaiki split orang_random di Tahap 01 sebelum menjalankan evaluasi."
        )
    waktu_mulai = time.time()

    total_gallery_train = sum(len(v) for v in kamus_gallery_train.values())
    daftar_probe_val, daftar_vektor_random_val = kumpulkan_probe_validasi_bebas_leakage(
        manifest_crop=manifest_crop,
        model_facenet_aktif=model_facenet,
        kamus_gallery_train=kamus_gallery_train,
    )
    total_probe_aktor_val = sum(1 for s in daftar_probe_val if s["label_sebenarnya"] != "Tidak Dikenali")
    total_probe_random_val = len(daftar_vektor_random_val)

    print("=" * 78)
    print("  TAHAP 04: EVALUASI EUCLIDEAN DISTANCE, KALIBRASI THRESHOLD, & CONFUSION MATRIX")
    print("=" * 78)
    print(f"[*] Perangkat Komputasi GPU     : {info_perangkat_gpu['nama_gpu']}")
    print(
        f"[*] Model & Fingerprint (.pth)  : {meta_model['arsitektur']} ({meta_model['dimensi_embedding']}-D) | "
        f"Sig = {meta_model['model_signature'][:16]}..."
    )
    print(
        f"[*] Komposisi Protokol Evaluasi : Gallery Train = {total_gallery_train} foto ({len(kamus_gallery_train)} aktor) | "
        f"Probe Aktor Val = {total_probe_aktor_val} foto | Probe Random Val = {total_probe_random_val} foto"
    )
    print(
        f"[*] Konfigurasi Matcher Resmi   : {BOBOT_CENTROID_MATCHER}*Centroid + {BOBOT_TOPK_MATCHER}*Top-{JUMLAH_TOPK_MATCHER} | "
        f"Ambiguity Margin = {selisih_margin_ambiguitas} | Sweep Threshold = 0.00 s/d 2.00"
    )

    distribusi_jarak = hitung_distribusi_jarak_intra_dan_inter_kelas(
        kamus_gallery_train,
        daftar_vektor_random_val,
    )
    kesehatan_dimensi = hitung_kesehatan_dimensi_embedding(kamus_gallery_train)

    peta_centroid_gallery: dict[str, np.ndarray] = {
        slug: bentuk_centroid_tahan_outlier([np.asarray(it["embedding"], dtype=np.float32).flatten() for it in items])
        for slug, items in kamus_gallery_train.items()
        if items
    }

    cache_peringkat_probe: list[dict] = []
    skor_probe_aktor_val: list[float] = []
    skor_probe_unknown_val: list[float] = []
    daftar_outlier_unknown_terdekat: list[dict] = []
    jumlah_probe_satu_domain_val = 0

    for sampel in daftar_probe_val:
        vektor_uji = np.asarray(sampel["vektor_embedding"], dtype=np.float32).flatten()
        peringkat_kandidat = hitung_peringkat_kandidat_aktor(
            vektor_wajah_input=vektor_uji,
            kamus_semua_embedding_aktor=kamus_gallery_train,
            jumlah_topk=jumlah_topk,
            kecualikan_file_npy=None,
            peta_centroid_pratinjau=peta_centroid_gallery,
        )
        adalah_neg_satu_domain = (
            sampel.get("tipe_data") == "orang_random_unknown_val"
            and sampel.get("kelompok_domain_negatif") == "satu_domain"
        )
        if adalah_neg_satu_domain:
            jumlah_probe_satu_domain_val += 1

        if peringkat_kandidat:
            skor_teratas = float(peringkat_kandidat[0]["match_score"])
            if sampel["label_sebenarnya"] == "Tidak Dikenali":
                skor_probe_unknown_val.append(skor_teratas)
                daftar_outlier_unknown_terdekat.append(
                    {
                        "id_gambar": sampel.get("id_gambar"),
                        "kandidat_aktor_terdekat": peringkat_kandidat[0]["full_name"],
                        "match_score": round(skor_teratas, 4),
                        "path_sumber_asli": sampel.get("path_sumber_asli", ""),
                        "path_preview_jpg": sampel.get("path_preview_jpg", ""),
                    }
                )
            else:
                skor_probe_aktor_val.append(skor_teratas)

        cache_peringkat_probe.append(
            {
                "label_sebenarnya": sampel["label_sebenarnya"],
                "peringkat_kandidat": peringkat_kandidat,
                "adalah_neg_satu_domain": adalah_neg_satu_domain,
            }
        )

    daftar_outlier_unknown_terdekat.sort(key=lambda item: item["match_score"])
    ringkasan_skor_validasi = rangkum_distribusi_skor_validasi(
        skor_probe_aktor_val,
        skor_probe_unknown_val,
    )
    batas_atas_threshold_validasi = ringkasan_skor_validasi["batas_atas_threshold_validasi"]
    stat_intra = distribusi_jarak.get("statistik_jarak_intra_kelas", {})
    rata_intra = float(stat_intra.get("rata_rata", 0.35))
    std_intra = float(stat_intra.get("std", 0.08))

    daftar_kelas_8x8 = list(DAFTAR_AKTOR_TARGET_RESMI) + ["Tidak Dikenali"]

    def prediksi_probe_pada_ambang(ambang_uji: float) -> tuple[list[str], list[str], int]:
        asli_list: list[str] = []
        pred_list: list[str] = []
        false_accept_satu_domain = 0
        for item_cache in cache_peringkat_probe:
            keputusan = evaluasi_keputusan_kandidat_aktor(
                daftar_peringkat_aktor=item_cache["peringkat_kandidat"],
                batas_ambang_jarak=float(ambang_uji),
                selisih_margin_terdekat=float(selisih_margin_ambiguitas),
            )
            asli_list.append(item_cache["label_sebenarnya"])
            pred_label = keputusan["actor"] if keputusan["status"] == "known" else "Tidak Dikenali"
            pred_list.append(pred_label)
            if item_cache["adalah_neg_satu_domain"] and keputusan["status"] == "known":
                false_accept_satu_domain += 1
        return asli_list, pred_list, false_accept_satu_domain

    def evaluasi_satu_ambang(ambang_uji: float) -> dict:
        label_asli_uji, label_prediksi_uji, fa_satu_domain = prediksi_probe_pada_ambang(ambang_uji)
        metrik_uji = hitung_seluruh_metrik_evaluasi(
            label_asli_uji,
            label_prediksi_uji,
            label_unknown="Tidak Dikenali",
            daftar_kelas_target=daftar_kelas_8x8,
        )
        far_satu_domain = (
            round(fa_satu_domain / float(jumlah_probe_satu_domain_val), 4)
            if jumlah_probe_satu_domain_val > 0
            else 0.0
        )
        skor_seimbang = round(
            (0.45 * metrik_uji["f1_score"])
            + (0.25 * metrik_uji["macro_f1_aktor"])
            + (0.30 * metrik_uji["specificity_unknown"]),
            4,
        )
        return {
            "batas_ambang_jarak": round(float(ambang_uji), 4),
            "accuracy": metrik_uji["accuracy"],
            "precision": metrik_uji["precision"],
            "recall": metrik_uji["recall"],
            "f1_score": metrik_uji["f1_score"],
            "macro_f1": metrik_uji["macro_f1"],
            "macro_f1_aktor": metrik_uji["macro_f1_aktor"],
            "far": metrik_uji["far"],
            "far_satu_domain": far_satu_domain,
            "false_accept_satu_domain": fa_satu_domain,
            "specificity_unknown": metrik_uji["specificity_unknown"],
            "frr_reject": metrik_uji["frr_reject"],
            "misidentification_rate": metrik_uji["misidentification_rate"],
            "identification_failure_rate": metrik_uji["identification_failure_rate"],
            "true_positives": metrik_uji["true_positives"],
            "true_negatives": metrik_uji["true_negatives"],
            "false_positives": metrik_uji["false_positives"],
            "false_negatives": metrik_uji["false_negatives"],
            "false_accept_unknown": metrik_uji["false_accept_unknown"],
            "false_reject_actor": metrik_uji["false_reject_actor"],
            "misidentified_actor": metrik_uji["misidentified_actor"],
            "skor_seimbang": skor_seimbang,
        }

    # Tahap 1 Sweep Kasar: menyapu seluruh rentang teoritis L2 [0.00 s/d 2.00] dengan interval 0.01 (201 titik)
    peta_hasil_threshold: dict[float, dict] = {}
    for idx_kasar in range(201):
        ambang_uji = round(idx_kasar * 0.01, 2)
        baris = evaluasi_satu_ambang(ambang_uji)
        peta_hasil_threshold[baris["batas_ambang_jarak"]] = baris

    jangkar_kasar, _ = pilih_threshold_optimal_tahan_outlier(
        [peta_hasil_threshold[k] for k in sorted(peta_hasil_threshold.keys())],
        batas_atas_threshold_validasi=batas_atas_threshold_validasi,
        jumlah_probe_unknown_val=total_probe_random_val,
    )
    pusat_halus = float(jangkar_kasar["batas_ambang_jarak"]) if jangkar_kasar else konfig.BATAS_AMBANG_JARAK_AWAL

    # Tahap 2 Sweep Halus: menyempitkan pencarian +-0.05 di sekitar wilayah terbaik dengan interval 0.002
    batas_bawah_halus = max(0.0, round(pusat_halus - 0.05, 4))
    batas_atas_halus = min(2.0, round(pusat_halus + 0.05, 4))
    jumlah_titik_halus = int(round((batas_atas_halus - batas_bawah_halus) / 0.002)) + 1

    for idx_h in range(max(1, jumlah_titik_halus)):
        ambang_halus = round(batas_bawah_halus + (idx_h * 0.002), 4)
        if ambang_halus in peta_hasil_threshold:
            continue
        baris_h = evaluasi_satu_ambang(ambang_halus)
        peta_hasil_threshold[baris_h["batas_ambang_jarak"]] = baris_h

    tabel_uji_threshold = [peta_hasil_threshold[k] for k in sorted(peta_hasil_threshold.keys())]
    baris_terpilih, kebijakan_threshold = pilih_threshold_optimal_tahan_outlier(
        tabel_uji_threshold,
        batas_atas_threshold_validasi=batas_atas_threshold_validasi,
        jumlah_probe_unknown_val=total_probe_random_val,
    )
    threshold_optimal = (
        float(baris_terpilih["batas_ambang_jarak"]) if baris_terpilih else float(konfig.BATAS_AMBANG_JARAK_AWAL)
    )
    skor_unk_min = float(ringkasan_skor_validasi["skor_probe_unknown_val"]["minimum"])
    skor_unk_ke_2 = float(ringkasan_skor_validasi["skor_unknown_terkecil_ke_2"])
    kebijakan_threshold["margin_keamanan_ke_unknown_terdekat"] = round(skor_unk_min - threshold_optimal, 4)
    kebijakan_threshold["margin_keamanan_ke_unknown_ke_2"] = round(skor_unk_ke_2 - threshold_optimal, 4)

    # Menghitung prediksi akhir dan Confusion Matrix menggunakan threshold_optimal
    daftar_label_asli_final, daftar_label_prediksi_final, fa_satu_domain_final = prediksi_probe_pada_ambang(
        threshold_optimal
    )
    metrik_final = hitung_seluruh_metrik_evaluasi(
        daftar_label_asli_final,
        daftar_label_prediksi_final,
        label_unknown="Tidak Dikenali",
        daftar_kelas_target=daftar_kelas_8x8,
    )

    matriks_konfusi, daftar_kelas_urut = bangun_matriks_konfusi(
        daftar_label_asli_final,
        daftar_label_prediksi_final,
        daftar_kelas_urut=daftar_kelas_8x8,
    )
    dict_matriks_konfusi = ekspor_matriks_konfusi_ke_dict(matriks_konfusi, daftar_kelas_urut)

    path_gambar_cm = konfig.FOLDER_HASIL_EVALUASI_METRIK / "confusion_matrix_pengenalan_aktor.png"
    simpan_visualisasi_matriks_konfusi(
        matriks_konfusi,
        daftar_kelas_urut,
        path_gambar_cm,
        judul_grafik="Confusion Matrix 8x8 Validasi (Train Gallery vs Val Probe)",
    )

    path_csv_threshold = konfig.FOLDER_HASIL_EVALUASI_METRIK / "tabel_perbandingan_threshold.csv"
    if tabel_uji_threshold:
        with open(path_csv_threshold, "w", newline="", encoding="utf-8") as file_csv:
            penulis_csv = csv.DictWriter(file_csv, fieldnames=list(tabel_uji_threshold[0].keys()))
            penulis_csv.writeheader()
            penulis_csv.writerows(tabel_uji_threshold)

    durasi_detik = round(time.time() - waktu_mulai, 2)
    laporan_evaluasi_lengkap = {
        "waktu_evaluasi": time.strftime("%Y-%m-%d %H:%M:%S"),
        "durasi_evaluasi_detik": durasi_detik,
        "perangkat_gpu": info_perangkat_gpu["nama_gpu"],
        "jenis_evaluasi": "Kalibrasi & Evaluasi Validasi (Train Gallery vs Validation Probe)",
        "metode_evaluasi": "Train Gallery (80%) vs Validation Probe (20% Aktor + 20% Random) + Centroid-TopK Matcher",
        "catatan_metodologis": (
            "Threshold dipilih dan dievaluasi pada subset Validation (bebas kebocoran terhadap Train Gallery). "
            "Hasil ini merepresentasikan Kalibrasi & Evaluasi Validasi, bukan independent test set terpisah."
        ),
        "identitas_model": {
            "arsitektur": meta_model["arsitektur"],
            "checkpoint_version": meta_model["checkpoint_version"],
            "dimensi_embedding": meta_model["dimensi_embedding"],
            "model_signature": meta_model["model_signature"],
            "preprocessing_signature": meta_model["preprocessing_signature"],
        },
        "konfigurasi_matcher": {
            "bobot_centroid": BOBOT_CENTROID_MATCHER,
            "bobot_topk": BOBOT_TOPK_MATCHER,
            "jumlah_topk": int(jumlah_topk),
            "selisih_margin_ambiguitas": float(selisih_margin_ambiguitas),
            "rentang_sweep_threshold": [0.0, 2.0],
            "interval_sweep_kasar": 0.01,
            "interval_sweep_halus": 0.002,
        },
        "kebijakan_pemilihan_threshold": kebijakan_threshold,
        "distribusi_skor_validasi": ringkasan_skor_validasi,
        "outlier_unknown_terdekat_val": daftar_outlier_unknown_terdekat[:5],
        "komposisi_data_evaluasi": {
            "jumlah_aktor_target": len(kamus_gallery_train),
            "total_foto_gallery_train": total_gallery_train,
            "total_probe_aktor_val": total_probe_aktor_val,
            "total_probe_random_val": total_probe_random_val,
            "total_seluruh_probe_val": len(daftar_probe_val),
        },
        "batas_ambang_jarak_optimal": threshold_optimal,
        "kesehatan_dimensi_embedding": kesehatan_dimensi,
        "metrik_utama_skripsi": metrik_final,
        "distribusi_jarak_euclidean": distribusi_jarak,
        "confusion_matrix": dict_matriks_konfusi,
        "path_visualisasi_confusion_matrix": str(path_gambar_cm),
        "path_csv_perbandingan_threshold": str(path_csv_threshold),
        "tabel_uji_threshold": tabel_uji_threshold,
    }

    path_json_laporan = konfig.FOLDER_HASIL_EVALUASI_METRIK / "laporan_evaluasi_matrix_dan_f1.json"
    path_json_laporan.write_text(json.dumps(laporan_evaluasi_lengkap, indent=2), encoding="utf-8")

    print(
        f"[OK] Batas Ambang Jarak Optimal (Threshold) : {threshold_optimal:.4f} "
        f"(Batas atas validasi = {batas_atas_threshold_validasi:.4f}, Mode = {kebijakan_threshold['operating_point_aktif']})"
    )
    print(
        f"[OK] Median Skor Validasi (Aktor vs Unknown): "
        f"Aktor Val = {ringkasan_skor_validasi['skor_probe_aktor_val']['median']:.4f} | "
        f"Unknown Val = {ringkasan_skor_validasi['skor_probe_unknown_val']['median']:.4f} "
        f"(Gap = {ringkasan_skor_validasi['gap_median_unknown_vs_aktor']:+.4f})"
    )
    print(
        f"[OK] Jarak Euclidean Gallery Train vs Inter : "
        f"Intra={rata_intra:.4f} (±{std_intra:.4f}) | Inter={distribusi_jarak['statistik_jarak_inter_kelas']['rata_rata']:.4f}"
    )
    print(f"[OK] Accuracy                               : {metrik_final['accuracy'] * 100:.2f}%")
    print(f"[OK] Precision                              : {metrik_final['precision'] * 100:.2f}%")
    print(f"[OK] Recall                                 : {metrik_final['recall'] * 100:.2f}%")
    print(f"[OK] F1-Score                               : {metrik_final['f1_score'] * 100:.2f}%")
    print(
        f"[OK] Penolakan Wajah Asing (Unknown)        : {metrik_final['specificity_unknown'] * 100:.2f}% "
        f"(Lolos={metrik_final['false_accept_unknown']}/{total_probe_random_val})"
    )
    print(
        f"[OK] Komponen Confusion Matrix              : "
        f"TP={metrik_final['true_positives']}, TN={metrik_final['true_negatives']}, "
        f"FP={metrik_final['false_positives']}, FN={metrik_final['false_negatives']}"
    )
    if daftar_outlier_unknown_terdekat:
        print("[*] 3 Sampel Unknown Validasi Terdekat ke Gallery Aktor (Audit Outlier):")
        for item_out in daftar_outlier_unknown_terdekat[:3]:
            nama_file_sumber = Path(item_out["path_sumber_asli"]).name if item_out["path_sumber_asli"] else item_out["id_gambar"]
            print(
                f"    - {nama_file_sumber} -> {item_out['kandidat_aktor_terdekat']} "
                f"(skor={item_out['match_score']:.4f})"
            )
    print(f"[OK] Gambar Confusion Matrix disimpan ke    : {path_gambar_cm}")
    print(f"[OK] Laporan JSON evaluasi disimpan ke      : {path_json_laporan}")

    return laporan_evaluasi_lengkap


if __name__ == "__main__":
    kalibrasi_threshold_dan_evaluasi_matrix_f1()
