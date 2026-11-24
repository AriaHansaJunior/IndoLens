"""Tahap 04 (Dataset Aktor): Kalibrasi batas ambang jarak Euclidean, Confusion Matrix, Accuracy, Precision, Recall, & F1-Score."""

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
from facenet.embedding_generator import (
    muat_model_hasil_training_facenet,
    ekstrak_embedding_wajah_tahan_tolehan,
)
from recognition.euclidean_distance import hitung_jarak_euclidean
from recognition.embedding_matcher import (
    muat_semua_database_embedding_aktor,
    cari_kecocokan_aktor_terdekat,
    bentuk_centroid_tahan_outlier,
)
from recognition.threshold import format_nama_tampilan_aktor
from evaluation.confusion_matrix import (
    bangun_matriks_konfusi,
    ekspor_matriks_konfusi_ke_dict,
    simpan_visualisasi_matriks_konfusi,
)
from evaluation.metrics import hitung_seluruh_metrik_evaluasi


def hitung_distribusi_jarak_intra_dan_inter_kelas(
    kamus_embedding_referensi: dict[str, list[dict]],
    daftar_vektor_orang_random: list[np.ndarray],
) -> dict:
    """
    Menghitung statistik jarak Euclidean intra-class (pasangan wajah dari aktor yang sama)
    dan inter-class (pasangan wajah antar-aktor berbeda atau terhadap wajah orang random) secara tervektorisasi.
    """
    jarak_intra_blok: list[np.ndarray] = []
    jarak_inter_blok: list[np.ndarray] = []

    daftar_slug = sorted(kamus_embedding_referensi.keys())
    matriks_per_aktor = {
        slug: np.stack([np.asarray(it["embedding"], dtype=np.float32).flatten() for it in kamus_embedding_referensi[slug]], axis=0)
        for slug in daftar_slug
        if kamus_embedding_referensi[slug]
    }
    matriks_random = (
        np.stack([np.asarray(v, dtype=np.float32).flatten() for v in daftar_vektor_orang_random], axis=0)
        if daftar_vektor_orang_random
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
    Menganalisis sebaran dimensi efektif ruang vektor 512-D menggunakan SVD
    untuk memastikan embedding referensi tersebar luas tanpa dimensional collapse.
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


def kumpulkan_sampel_uji_evaluasi(
    manifest_crop: dict,
    model_facenet_aktif,
) -> tuple[list[dict], list[np.ndarray]]:
    """
    Mengekstrak vektor embedding 512-D dari sampel asli wajah aktor (untuk evaluasi Leave-One-Image-Out)
    dan sampel wajah orang random (Unknown) agar rasio kelas uji seimbang dan bebas data leakage.
    """
    daftar_sampel_evaluasi: list[dict] = []
    daftar_vektor_random: list[np.ndarray] = []

    for slug_aktor, info_aktor in sorted(manifest_crop.get("aktor", {}).items()):
        nama_resmi = format_nama_tampilan_aktor(info_aktor.get("full_name") or slug_aktor)
        koleksi_uji = info_aktor.get("sampel_asli", [])

        for indeks_sampel, item_uji in enumerate(koleksi_uji, start=1):
            path_npy = Path(item_uji["path_tensor_npy"])
            if not path_npy.exists():
                continue
            tensor_norm = np.load(str(path_npy)).astype(np.float32)
            # Memakai ekstraksi tahan-tolehan (asli + flip) agar kalibrasi identik 1:1 dengan inferensi kamera web
            vektor_uji = ekstrak_embedding_wajah_tahan_tolehan(
                tensor_norm,
                model_facenet_aktif=model_facenet_aktif,
                sudah_ternormalisasi=True,
            )
            id_gambar = str(item_uji.get("image_id") or indeks_sampel)
            daftar_sampel_evaluasi.append(
                {
                    "label_sebenarnya": nama_resmi,
                    "vektor_embedding": vektor_uji,
                    "id_gambar": id_gambar,
                    "nama_file_npy": f"{id_gambar}.npy",
                    "tipe_data": "aktor_terdaftar",
                }
            )

    for item_rand in manifest_crop.get("orang_random", []):
        path_npy_rand = Path(item_rand["path_tensor_npy"])
        if not path_npy_rand.exists():
            continue
        tensor_rand = np.load(str(path_npy_rand)).astype(np.float32)
        vektor_rand = ekstrak_embedding_wajah_tahan_tolehan(
            tensor_rand,
            model_facenet_aktif=model_facenet_aktif,
            sudah_ternormalisasi=True,
        )
        daftar_vektor_random.append(vektor_rand)
        daftar_sampel_evaluasi.append(
            {
                "label_sebenarnya": "Tidak Dikenali",
                "vektor_embedding": vektor_rand,
                "id_gambar": str(item_rand.get("id_sampel", "random")),
                "nama_file_npy": None,
                "tipe_data": "orang_random_unknown",
            }
        )

    return daftar_sampel_evaluasi, daftar_vektor_random


def kalibrasi_threshold_dan_evaluasi_matrix_f1(
    path_bobot_facenet: Path = konfig.FILE_BOBOT_HASIL_TRAINING_FACENET,
    folder_embedding_produksi: Path = konfig.FOLDER_EMBEDDING_PRODUKSI,
) -> dict:
    """
    Memuat database embedding referensi (.npy) dari python/embeddings/ dan model FaceNet di GPU RTX 4060,
    menguji rentang batas ambang jarak Euclidean (0.45 s/d 1.15) untuk menemukan threshold dengan F1-Score tertinggi,
    serta menghasilkan tabel Confusion Matrix (TP, TN, FP, FN), Accuracy, Precision, Recall, dan F1-Score.
    """
    # Mengaktifkan mode output Jupyter unlimited sebelum mencetak kalibrasi threshold dan Confusion Matrix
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
    kamus_embedding_referensi = muat_semua_database_embedding_aktor(folder_embedding_produksi)

    if not kamus_embedding_referensi:
        raise RuntimeError(
            f"Database embedding referensi kosong di: {folder_embedding_produksi}\n"
            "Jalankan Tahap 03 (buat_database_embedding_referensi) terlebih dahulu."
        )

    manifest_crop = json.loads(path_manifest_crop.read_text(encoding="utf-8"))
    waktu_mulai = time.time()

    print("=" * 78)
    print("  TAHAP 04: EVALUASI EUCLIDEAN DISTANCE, CONFUSION MATRIX, & F1-SCORE")
    print("=" * 78)
    print(f"[*] Perangkat Komputasi GPU     : {info_perangkat_gpu['nama_gpu']}")
    print(f"[*] Jumlah Aktor Referensi      : {len(kamus_embedding_referensi)} aktor")

    daftar_sampel_evaluasi, daftar_vektor_random = kumpulkan_sampel_uji_evaluasi(
        manifest_crop,
        model_facenet,
    )
    distribusi_jarak = hitung_distribusi_jarak_intra_dan_inter_kelas(
        kamus_embedding_referensi,
        daftar_vektor_random,
    )
    kesehatan_dimensi = hitung_kesehatan_dimensi_embedding(kamus_embedding_referensi)

    # Menghitung skor kandidat terbaik & kedua satu kali per sampel (LOIO bebas leakage), lalu menyapu 20 threshold dengan cepat
    cache_pencocokan_sampel: list[dict] = []
    daftar_slug_ref = sorted(kamus_embedding_referensi.keys())
    nama_tampilan_per_slug = {}
    matriks_ref_per_slug = {}
    nama_file_per_slug = {}
    centroid_penuh_per_slug = {}

    for slug_ref in daftar_slug_ref:
        items_ref = kamus_embedding_referensi[slug_ref]
        if not items_ref:
            continue
        nama_tampilan_per_slug[slug_ref] = format_nama_tampilan_aktor(
            items_ref[0].get("full_name") or slug_ref
        )
        vecs_ref = [np.asarray(it["embedding"], dtype=np.float32).flatten() for it in items_ref]
        matriks_ref_per_slug[slug_ref] = np.stack(vecs_ref, axis=0)
        nama_file_per_slug[slug_ref] = [str(it.get("file", "")) for it in items_ref]
        centroid_penuh_per_slug[slug_ref] = bentuk_centroid_tahan_outlier(vecs_ref)

    for sampel in daftar_sampel_evaluasi:
        vektor_uji = np.asarray(sampel["vektor_embedding"], dtype=np.float32).flatten()
        file_dikecualikan = sampel.get("nama_file_npy")
        skor_aktor_sampel: list[tuple[float, str]] = []

        for slug_ref, mat_ref in matriks_ref_per_slug.items():
            daftar_nama_file = nama_file_per_slug[slug_ref]
            if file_dikecualikan and file_dikecualikan in daftar_nama_file:
                indeks_valid = [idx for idx, fn in enumerate(daftar_nama_file) if fn != file_dikecualikan]
                if not indeks_valid:
                    continue
                mat_efektif = mat_ref[indeks_valid]
                centroid_efektif = (
                    mat_efektif[0]
                    if len(mat_efektif) == 1
                    else bentuk_centroid_tahan_outlier([mat_efektif[i] for i in range(len(mat_efektif))])
                )
            else:
                mat_efektif = mat_ref
                centroid_efektif = centroid_penuh_per_slug[slug_ref]

            jarak_individu = np.linalg.norm(mat_efektif - vektor_uji[None, :], axis=1)
            if len(mat_efektif) == 1:
                skor_gabungan = float(jarak_individu[0])
            else:
                jarak_centroid = float(np.linalg.norm(vektor_uji - centroid_efektif))
                k_efektif = min(3, len(jarak_individu))
                jarak_topk = float(np.mean(np.partition(jarak_individu, k_efektif - 1)[:k_efektif]))
                skor_gabungan = (0.35 * jarak_centroid) + (0.65 * jarak_topk)

            skor_aktor_sampel.append((skor_gabungan, slug_ref))

        skor_aktor_sampel.sort(key=lambda item: item[0])
        if skor_aktor_sampel:
            jarak_min, slug_terbaik = skor_aktor_sampel[0]
            nama_terbaik = nama_tampilan_per_slug[slug_terbaik]
            jarak_kedua = skor_aktor_sampel[1][0] if len(skor_aktor_sampel) >= 2 else float("inf")
        else:
            jarak_min, nama_terbaik, jarak_kedua = float("inf"), "Tidak Dikenali", float("inf")

        cache_pencocokan_sampel.append(
            {
                "label_sebenarnya": sampel["label_sebenarnya"],
                "nama_terbaik": nama_terbaik,
                "jarak_min": jarak_min,
                "jarak_kedua": jarak_kedua,
            }
        )

    def prediksi_dari_cache(ambang_batas: float, selisih_margin: float = 0.04) -> tuple[list[str], list[str]]:
        asli_list = []
        pred_list = []
        for item_cache in cache_pencocokan_sampel:
            lolos = item_cache["jarak_min"] <= float(ambang_batas)
            if lolos and item_cache["jarak_kedua"] != float("inf") and selisih_margin > 0.0:
                if (item_cache["jarak_kedua"] - item_cache["jarak_min"]) < float(selisih_margin):
                    lolos = False
            asli_list.append(item_cache["label_sebenarnya"])
            pred_list.append(item_cache["nama_terbaik"] if lolos else "Tidak Dikenali")
        return asli_list, pred_list

    # Menguji rentang threshold lebih luas (0.20 s/d 1.15) dengan evaluasi Leave-One-Image-Out bebas leakage
    total_sampel_unknown_asli = sum(
        1 for item_c in cache_pencocokan_sampel if item_c["label_sebenarnya"] == "Tidak Dikenali"
    )
    kandidat_threshold = [round(0.20 + (i * 0.05), 2) for i in range(20)]
    tabel_uji_threshold: list[dict] = []
    kandidat_terbaik_aman_ketat: dict | None = None
    kandidat_terbaik_aman: dict | None = None
    kandidat_terbaik_seimbang: dict | None = None

    for ambang_uji in kandidat_threshold:
        label_asli_uji, label_prediksi_uji = prediksi_dari_cache(ambang_uji)

        metrik_uji = hitung_seluruh_metrik_evaluasi(
            label_asli_uji,
            label_prediksi_uji,
            label_unknown="Tidak Dikenali",
        )
        specificity_unknown = (
            round(metrik_uji["true_negatives"] / total_sampel_unknown_asli, 4)
            if total_sampel_unknown_asli > 0
            else 1.0
        )
        skor_seimbang = round((0.65 * metrik_uji["f1_score"]) + (0.35 * specificity_unknown), 4)

        baris_threshold = {
            "batas_ambang_jarak": ambang_uji,
            **metrik_uji,
            "specificity_unknown": specificity_unknown,
            "skor_seimbang": skor_seimbang,
        }
        tabel_uji_threshold.append(baris_threshold)

        # Memprioritaskan threshold (0.50 s/d 0.75) dengan penolakan Unknown >= 99.0% dan recall memadai (>= 70%)
        if specificity_unknown >= 0.990 and 0.50 <= ambang_uji <= 0.75 and metrik_uji["recall"] >= 0.70:
            if kandidat_terbaik_aman_ketat is None or (
                baris_threshold["skor_seimbang"] > kandidat_terbaik_aman_ketat["skor_seimbang"] + 1e-4
            ) or (
                abs(baris_threshold["skor_seimbang"] - kandidat_terbaik_aman_ketat["skor_seimbang"]) <= 1e-4
                and baris_threshold["batas_ambang_jarak"] < kandidat_terbaik_aman_ketat["batas_ambang_jarak"]
            ):
                kandidat_terbaik_aman_ketat = baris_threshold

        # Cadangan konservatif (0.45 s/d 0.75) apabila tingkat penolakan Unknown >= 98.0%
        if specificity_unknown >= 0.980 and 0.45 <= ambang_uji <= 0.75:
            if kandidat_terbaik_aman is None or (
                baris_threshold["skor_seimbang"] > kandidat_terbaik_aman["skor_seimbang"] + 1e-4
            ) or (
                abs(baris_threshold["skor_seimbang"] - kandidat_terbaik_aman["skor_seimbang"]) <= 1e-4
                and baris_threshold["batas_ambang_jarak"] < kandidat_terbaik_aman["batas_ambang_jarak"]
            ):
                kandidat_terbaik_aman = baris_threshold

        if kandidat_terbaik_seimbang is None or (
            baris_threshold["skor_seimbang"] > kandidat_terbaik_seimbang["skor_seimbang"] + 1e-4
        ) or (
            abs(baris_threshold["skor_seimbang"] - kandidat_terbaik_seimbang["skor_seimbang"]) <= 1e-4
            and baris_threshold["batas_ambang_jarak"] < kandidat_terbaik_seimbang["batas_ambang_jarak"]
        ):
            kandidat_terbaik_seimbang = baris_threshold

    baris_terpilih = kandidat_terbaik_aman_ketat or kandidat_terbaik_aman or kandidat_terbaik_seimbang
    threshold_optimal = float(baris_terpilih["batas_ambang_jarak"]) if baris_terpilih else konfig.BATAS_AMBANG_JARAK_AWAL

    # Menghitung prediksi akhir dan Confusion Matrix menggunakan threshold_optimal (Leave-One-Image-Out)
    daftar_label_asli_final, daftar_label_prediksi_final = prediksi_dari_cache(threshold_optimal)

    metrik_final = hitung_seluruh_metrik_evaluasi(
        daftar_label_asli_final,
        daftar_label_prediksi_final,
        label_unknown="Tidak Dikenali",
    )
    metrik_final["specificity_unknown"] = (
        round(metrik_final["true_negatives"] / total_sampel_unknown_asli, 4)
        if total_sampel_unknown_asli > 0
        else 1.0
    )
    matriks_konfusi, daftar_kelas_urut = bangun_matriks_konfusi(
        daftar_label_asli_final,
        daftar_label_prediksi_final,
    )
    dict_matriks_konfusi = ekspor_matriks_konfusi_ke_dict(matriks_konfusi, daftar_kelas_urut)

    path_gambar_cm = konfig.FOLDER_HASIL_EVALUASI_METRIK / "confusion_matrix_pengenalan_aktor.png"
    simpan_visualisasi_matriks_konfusi(matriks_konfusi, daftar_kelas_urut, path_gambar_cm)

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
        "metode_evaluasi": "Leave-One-Image-Out (LOIO) + Centroid-TopK Matching",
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

    print(f"[OK] Batas Ambang Jarak Optimal (Threshold) : {threshold_optimal}")
    print(f"[OK] Accuracy                               : {metrik_final['accuracy'] * 100:.2f}%")
    print(f"[OK] Precision                              : {metrik_final['precision'] * 100:.2f}%")
    print(f"[OK] Recall                                 : {metrik_final['recall'] * 100:.2f}%")
    print(f"[OK] F1-Score                               : {metrik_final['f1_score'] * 100:.2f}%")
    print(f"[OK] Penolakan Unknown (Specificity / TNR)  : {metrik_final['specificity_unknown'] * 100:.2f}%")
    print(f"[OK] Dimensi Efektif 95% (SVD)              : {kesehatan_dimensi['dimensi_efektif_95_persen']} dimensi (Top-3 var = {kesehatan_dimensi['rasio_variansi_top3'] * 100:.1f}%)")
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
