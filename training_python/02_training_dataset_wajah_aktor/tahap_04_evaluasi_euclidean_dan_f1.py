"""Tahap 04 (Dataset Aktor): Kalibrasi & Evaluasi Validasi (Train Gallery vs Validation Probe) pada rentang threshold 0.00-2.00 beserta Confusion Matrix 8x8, Macro-F1, FAR, FRR-Reject, dan Misidentification Rate."""

import csv
import json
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
    SELISIH_MARGIN_UNKNOWN_DEFAULT,
    muat_semua_database_embedding_aktor,
    muat_database_embedding_unknown,
    validasi_sinkronisasi_manifest_dan_model,
    bentuk_centroid_tahan_outlier,
    hitung_peringkat_kandidat_aktor,
    evaluasi_keputusan_kandidat_aktor,
    hitung_jarak_unknown_terdekat,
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
            }
        )

    return daftar_sampel_probe_val, daftar_vektor_random_val


def kalibrasi_threshold_dan_evaluasi_matrix_f1(
    path_bobot_facenet: Path = konfig.FILE_BOBOT_HASIL_TRAINING_FACENET,
    folder_embedding_produksi: Path = konfig.FOLDER_EMBEDDING_PRODUKSI,
    selisih_margin_ambiguitas: float = SELISIH_MARGIN_AMBIGUITAS_DEFAULT,
    selisih_margin_unknown: float = SELISIH_MARGIN_UNKNOWN_DEFAULT,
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

    daftar_embedding_unknown_train = muat_database_embedding_unknown(
        folder_dasar_embedding=folder_embedding_produksi,
        subset_split="train",
    )
    if not daftar_embedding_unknown_train:
        raise RuntimeError(
            "Gallery Unknown Train kosong. Jalankan ulang Tahap 03 untuk membentuk embedding orang_random."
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
        f"Probe Aktor Val = {total_probe_aktor_val} foto | Probe Random Val = {total_probe_random_val} foto | "
        f"Gallery Unknown Train = {len(daftar_embedding_unknown_train)} foto"
    )
    print(
        f"[*] Konfigurasi Matcher Resmi   : {BOBOT_CENTROID_MATCHER}*Centroid + {BOBOT_TOPK_MATCHER}*Top-{JUMLAH_TOPK_MATCHER} | "
        f"Ambiguity Margin = {selisih_margin_ambiguitas} | Unknown Margin = {selisih_margin_unknown} | Sweep Threshold = 0.00 s/d 2.00"
    )

    distribusi_jarak = hitung_distribusi_jarak_intra_dan_inter_kelas(
        kamus_gallery_train,
        daftar_vektor_random_val,
    )
    kesehatan_dimensi = hitung_kesehatan_dimensi_embedding(kamus_gallery_train)

    # Menghitung centroid gallery train satu kali per aktor, lalu menghitung peringkat kandidat setiap probe melalui embedding_matcher.py
    peta_centroid_gallery: dict[str, np.ndarray] = {
        slug: bentuk_centroid_tahan_outlier([np.asarray(it["embedding"], dtype=np.float32).flatten() for it in items])
        for slug, items in kamus_gallery_train.items()
        if items
    }

    cache_peringkat_probe: list[dict] = []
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
        cache_peringkat_probe.append(
            {
                "label_sebenarnya": sampel["label_sebenarnya"],
                "peringkat_kandidat": peringkat_kandidat,
                "jarak_unknown_terdekat": hitung_jarak_unknown_terdekat(
                    vektor_uji,
                    daftar_embedding_unknown_train,
                ),
                "adalah_neg_satu_domain": adalah_neg_satu_domain,
            }
        )

    # Menentukan batas atas threshold ketat secara statistik dari jarak intra-kelas aktor (mean + 3*std)
    # agar sampel negatif thumbnail yang terlalu mudah tidak menarik threshold menjadi terlalu longgar di kamera nyata
    stat_intra = distribusi_jarak.get("statistik_jarak_intra_kelas", {})
    rata_intra = float(stat_intra.get("rata_rata", 0.35))
    std_intra = float(stat_intra.get("std", 0.08))
    batas_atas_threshold_ketat = round(
        min(0.65, max(0.45, rata_intra + (3.0 * std_intra))),
        4,
    )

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
                jarak_unknown_terdekat=item_cache["jarak_unknown_terdekat"],
                selisih_margin_unknown=float(selisih_margin_unknown),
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
        # Skor keseimbangan pemilihan threshold: mengutamakan F1-Score, Precision tinggi, dan penolakan Unknown
        skor_seimbang = round(
            (0.45 * metrik_uji["f1_score"])
            + (0.30 * metrik_uji["precision"])
            + (0.25 * metrik_uji["specificity_unknown"]),
            4,
        )
        baris = {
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
        return baris

    def apakah_baris_lebih_baik(kandidat_baru: dict, kandidat_lama: dict | None) -> bool:
        if kandidat_lama is None:
            return True
        if kandidat_baru["skor_seimbang"] > kandidat_lama["skor_seimbang"] + 1e-4:
            return True
        if abs(kandidat_baru["skor_seimbang"] - kandidat_lama["skor_seimbang"]) <= 1e-4:
            if kandidat_baru["far"] < kandidat_lama["far"] - 1e-4:
                return True
            if abs(kandidat_baru["far"] - kandidat_lama["far"]) <= 1e-4:
                return kandidat_baru["batas_ambang_jarak"] < kandidat_lama["batas_ambang_jarak"]
        return False

    # Tahap 1 Sweep Kasar: menyapu seluruh rentang teoritis L2 [0.00 s/d 2.00] dengan interval 0.01 (201 titik)
    kandidat_threshold_kasar = [round(i * 0.01, 2) for i in range(201)]
    peta_hasil_threshold: dict[float, dict] = {}
    terbaik_ketat_penuh: dict | None = None
    terbaik_ketat_aman: dict | None = None
    terbaik_dalam_batas_intra: dict | None = None
    terbaik_seimbang: dict | None = None

    def perbarui_kandidat_terbaik(baris_uji: dict):
        nonlocal terbaik_ketat_penuh, terbaik_ketat_aman, terbaik_dalam_batas_intra, terbaik_seimbang
        dalam_batas_ketat = baris_uji["batas_ambang_jarak"] <= batas_atas_threshold_ketat
        aman_satu_domain = (
            (baris_uji["false_accept_satu_domain"] == 0)
            if jumlah_probe_satu_domain_val > 0
            else True
        )
        if dalam_batas_ketat and aman_satu_domain and baris_uji["far"] <= 0.005:
            if apakah_baris_lebih_baik(baris_uji, terbaik_ketat_penuh):
                terbaik_ketat_penuh = baris_uji
        if dalam_batas_ketat and baris_uji["far_satu_domain"] <= 0.02 and baris_uji["far"] <= 0.010:
            if apakah_baris_lebih_baik(baris_uji, terbaik_ketat_aman):
                terbaik_ketat_aman = baris_uji
        if dalam_batas_ketat:
            if apakah_baris_lebih_baik(baris_uji, terbaik_dalam_batas_intra):
                terbaik_dalam_batas_intra = baris_uji
        if apakah_baris_lebih_baik(baris_uji, terbaik_seimbang):
            terbaik_seimbang = baris_uji

    for ambang_uji in kandidat_threshold_kasar:
        baris = evaluasi_satu_ambang(ambang_uji)
        peta_hasil_threshold[baris["batas_ambang_jarak"]] = baris
        perbarui_kandidat_terbaik(baris)

    # Memusatkan sweep halus pada operating point tanpa False Accept Unknown agar wajah non-aktor
    # tidak pernah diprioritaskan sebagai artis hanya demi menaikkan recall aktor pada validasi.
    jangkar_kasar = terbaik_ketat_penuh or terbaik_ketat_aman or terbaik_dalam_batas_intra or terbaik_seimbang
    pusat_halus = float(jangkar_kasar["batas_ambang_jarak"]) if jangkar_kasar else konfig.BATAS_AMBANG_JARAK_AWAL

    # Tahap 2 Sweep Halus: menyempitkan pencarian +-0.03 di sekitar wilayah terbaik dengan interval 0.002
    batas_bawah_halus = max(0.0, round(pusat_halus - 0.03, 4))
    batas_atas_halus = min(2.0, round(pusat_halus + 0.03, 4))
    jumlah_titik_halus = int(round((batas_atas_halus - batas_bawah_halus) / 0.002)) + 1

    for idx_h in range(max(1, jumlah_titik_halus)):
        ambang_halus = round(batas_bawah_halus + (idx_h * 0.002), 4)
        if ambang_halus in peta_hasil_threshold:
            continue
        baris_h = evaluasi_satu_ambang(ambang_halus)
        peta_hasil_threshold[baris_h["batas_ambang_jarak"]] = baris_h
        perbarui_kandidat_terbaik(baris_h)

    tabel_uji_threshold = [peta_hasil_threshold[k] for k in sorted(peta_hasil_threshold.keys())]
    # Mengutamakan penolakan wajah non-aktor (False Accept Unknown = 0) untuk mencegah identitas artis palsu.
    baris_terpilih = terbaik_ketat_penuh or terbaik_ketat_aman or terbaik_dalam_batas_intra or terbaik_seimbang
    threshold_optimal = (
        float(baris_terpilih["batas_ambang_jarak"]) if baris_terpilih else float(konfig.BATAS_AMBANG_JARAK_AWAL)
    )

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
            "selisih_margin_unknown": float(selisih_margin_unknown),
            "rentang_sweep_threshold": [0.0, 2.0],
            "interval_sweep_kasar": 0.01,
            "interval_sweep_halus": 0.002,
        },
        "kebijakan_pemilihan_threshold": {
            "operating_point_aktif": "far_nol_prioritas_penolakan_unknown",
            "batas_atas_threshold_ketat_monitoring": batas_atas_threshold_ketat,
            "threshold_ketat_fAR_nol": (
                terbaik_ketat_penuh["batas_ambang_jarak"] if terbaik_ketat_penuh else None
            ),
        },
        "komposisi_data_evaluasi": {
            "jumlah_aktor_target": len(kamus_gallery_train),
            "total_foto_gallery_train": total_gallery_train,
            "total_embedding_unknown_train": len(daftar_embedding_unknown_train),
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

    print(f"[OK] Batas Ambang Jarak Optimal (Threshold) : {threshold_optimal:.4f} (Batas atas ketat intra = {batas_atas_threshold_ketat:.4f})")
    print(
        f"[OK] Jarak Euclidean Intra vs Inter Kelas   : "
        f"Intra={rata_intra:.4f} (±{std_intra:.4f}) | Inter={distribusi_jarak['statistik_jarak_inter_kelas']['rata_rata']:.4f}"
    )
    print(f"[OK] Accuracy                               : {metrik_final['accuracy'] * 100:.2f}%")
    print(f"[OK] Precision                              : {metrik_final['precision'] * 100:.2f}%")
    print(f"[OK] Recall                                 : {metrik_final['recall'] * 100:.2f}%")
    print(f"[OK] F1-Score                               : {metrik_final['f1_score'] * 100:.2f}%")
    print(
        f"[OK] Penolakan Wajah Asing (Unknown)        : {metrik_final['specificity_unknown'] * 100:.2f}% "
        f"(Lolos umum={metrik_final['false_accept_unknown']}/{total_probe_random_val}"
        + (f", Lolos satu-domain={fa_satu_domain_final}/{jumlah_probe_satu_domain_val})" if jumlah_probe_satu_domain_val > 0 else ")")
    )
    print(
        f"[OK] Komponen Confusion Matrix              : "
        f"TP={metrik_final['true_positives']}, TN={metrik_final['true_negatives']}, "
        f"FP={metrik_final['false_positives']}, FN={metrik_final['false_negatives']}"
    )
    print(f"[OK] Gambar Confusion Matrix disimpan ke    : {path_gambar_cm}")
    print(f"[OK] Laporan JSON evaluasi disimpan ke      : {path_json_laporan}")

    return laporan_evaluasi_lengkap


if __name__ == "__main__":
    kalibrasi_threshold_dan_evaluasi_matrix_f1()
