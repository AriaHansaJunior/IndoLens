"""Modul tunggal pencocokan vektor embedding wajah (Single Source of Truth) terhadap database referensi (.npy) di python/embeddings/."""

import json
import sys
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.dataset import (
    EMBEDDING_PATH,
    DIMENSI_EMBEDDING_FACENET,
    BATAS_AMBANG_JARAK_EUCLIDEAN,
    PETA_SLUG_AKTOR_TARGET_RESMI,
    PREPROCESSING_SIGNATURE_AKTIF,
    ambil_nama_resmi_aktor_target,
    normalisasi_slug_identitas_aktor,
)
from recognition.euclidean_distance import (
    hitung_jarak_euclidean,
    hitung_semua_jarak_ke_database,
)
from recognition.threshold import (
    verifikasi_batas_ambang_jarak,
    klasifikasikan_hasil_pencocokan_wajah,
)

# Menetapkan parameter baseline pencocokan gabungan Centroid + Top-K dan Ambiguity Margin
BOBOT_CENTROID_MATCHER = 0.35
BOBOT_TOPK_MATCHER = 0.65
JUMLAH_TOPK_MATCHER = 3
SELISIH_MARGIN_AMBIGUITAS_DEFAULT = 0.04
SELISIH_MARGIN_UNKNOWN_DEFAULT = 0.05


def muat_embedding_satu_aktor(
    nama_slug_aktor: str,
    folder_dasar_embedding: str | Path = EMBEDDING_PATH,
    daftar_file_diizinkan: set | list | None = None,
    nama_lengkap_aktor: str | None = None,
    dimensi_diharapkan: int | None = None,
) -> list[dict]:
    """
    Membaca file vektor .npy milik satu aktor dari folder python/embeddings/<nama_slug_aktor>
    beserta nama lengkap resmi aktor dari manifest.json.
    """
    slug_bersih = normalisasi_slug_identitas_aktor(nama_slug_aktor)
    nama_resmi = PETA_SLUG_AKTOR_TARGET_RESMI.get(slug_bersih)
    if nama_resmi is None:
        return []
    if nama_lengkap_aktor is not None and ambil_nama_resmi_aktor_target(nama_lengkap_aktor) != nama_resmi:
        return []

    folder_aktor = Path(folder_dasar_embedding) / slug_bersih
    daftar_embedding = []
    if not folder_aktor.exists() or not folder_aktor.is_dir():
        return daftar_embedding

    set_diizinkan = set(daftar_file_diizinkan) if daftar_file_diizinkan is not None else None

    for file_npy in sorted(folder_aktor.glob("*.npy")):
        if set_diizinkan is not None and file_npy.name not in set_diizinkan:
            continue
        try:
            vektor_npy = np.load(str(file_npy)).astype(np.float32).flatten()
            if dimensi_diharapkan is not None and len(vektor_npy) != int(dimensi_diharapkan):
                continue
            if dimensi_diharapkan is None and len(vektor_npy) not in {128, 256, DIMENSI_EMBEDDING_FACENET}:
                continue
            daftar_embedding.append(
                {
                    "file": file_npy.name,
                    "path": str(file_npy),
                    "embedding": vektor_npy,
                    "full_name": nama_resmi,
                }
            )
        except Exception:
            continue

    return daftar_embedding


def muat_semua_database_embedding_aktor(
    folder_dasar_embedding: str | Path = EMBEDDING_PATH,
    subset_split: str | None = None,
) -> dict[str, list[dict]]:
    """
    Memuat embedding referensi (.npy) untuk seluruh aktor target di python/embeddings/manifest.json:
    - Apabila subset_split == None (runtime kamera): memuat seluruh 'files' aktif.
    - Apabila subset_split == 'train' (gallery evaluasi Tahap 04): hanya memuat 'train_files' (80%).
    - Apabila subset_split == 'val': hanya memuat 'val_files' (20%).
    """
    path_dasar = Path(folder_dasar_embedding)
    kamus_semua_embedding: dict[str, list[dict]] = {}
    if not path_dasar.exists() or not path_dasar.is_dir():
        return kamus_semua_embedding

    file_manifest = path_dasar / "manifest.json"
    data_aktor_manifest = {}
    dimensi_manifest = None
    if file_manifest.exists():
        try:
            isi_json = json.loads(file_manifest.read_text(encoding="utf-8"))
            data_aktor_manifest = isi_json.get("actors", {})
            if isi_json.get("embedding_dim") is not None:
                dimensi_manifest = int(isi_json["embedding_dim"])
        except Exception:
            data_aktor_manifest = {}

    for item_folder in sorted(path_dasar.iterdir()):
        if item_folder.is_dir() and not item_folder.name.startswith("."):
            slug_aktor = item_folder.name
            if slug_aktor not in PETA_SLUG_AKTOR_TARGET_RESMI:
                continue
            meta_aktor = (
                data_aktor_manifest.get(slug_aktor, {})
                if isinstance(data_aktor_manifest, dict)
                else {}
            )
            nama_lengkap = PETA_SLUG_AKTOR_TARGET_RESMI[slug_aktor]

            if subset_split == "train" and isinstance(meta_aktor, dict) and "train_files" in meta_aktor:
                file_aktif = meta_aktor.get("train_files", [])
                set_file_aktif = set(file_aktif)
            elif subset_split == "val" and isinstance(meta_aktor, dict) and "val_files" in meta_aktor:
                file_aktif = meta_aktor.get("val_files", [])
                set_file_aktif = set(file_aktif)
            else:
                file_aktif = meta_aktor.get("files") if isinstance(meta_aktor, dict) else None
                set_file_aktif = set(file_aktif) if isinstance(file_aktif, list) and file_aktif else None

            koleksi_embedding_aktor = muat_embedding_satu_aktor(
                slug_aktor,
                folder_dasar_embedding=path_dasar,
                daftar_file_diizinkan=set_file_aktif,
                nama_lengkap_aktor=nama_lengkap,
                dimensi_diharapkan=dimensi_manifest,
            )
            if koleksi_embedding_aktor:
                kamus_semua_embedding[slug_aktor] = koleksi_embedding_aktor

    return kamus_semua_embedding


def muat_database_embedding_unknown(
    folder_dasar_embedding: str | Path = EMBEDDING_PATH,
    subset_split: str | None = None,
) -> list[np.ndarray]:
    """Membaca embedding wajah Unknown hasil Tahap 03 sebagai gallery penolak open-set runtime."""
    path_dasar = Path(folder_dasar_embedding)
    path_manifest = path_dasar / "manifest.json"
    if not path_manifest.exists():
        return []

    try:
        isi_manifest = json.loads(path_manifest.read_text(encoding="utf-8"))
        meta_unknown = isi_manifest.get("unknown", {})
        dimensi_manifest = int(isi_manifest.get("embedding_dim", DIMENSI_EMBEDDING_FACENET))
    except Exception:
        return []

    if not isinstance(meta_unknown, dict):
        return []
    if subset_split == "train":
        nama_file_aktif = meta_unknown.get("train_files", [])
    elif subset_split == "val":
        nama_file_aktif = meta_unknown.get("val_files", [])
    else:
        nama_file_aktif = meta_unknown.get("files", [])

    daftar_embedding: list[np.ndarray] = []
    for nama_file in nama_file_aktif if isinstance(nama_file_aktif, list) else []:
        try:
            vektor = np.load(str(path_dasar / "unknown" / str(nama_file))).astype(np.float32).flatten()
            if len(vektor) == dimensi_manifest and np.isfinite(vektor).all():
                daftar_embedding.append(vektor)
        except Exception:
            continue
    return daftar_embedding


def hitung_jarak_unknown_terdekat(
    vektor_wajah_input: np.ndarray,
    daftar_embedding_unknown: list[np.ndarray] | None,
) -> float | None:
    """Menghitung jarak Euclidean minimum dari wajah input ke seluruh gallery Unknown."""
    if not daftar_embedding_unknown:
        return None
    vektor_input = np.asarray(vektor_wajah_input, dtype=np.float32).flatten()
    matriks_unknown = np.asarray(daftar_embedding_unknown, dtype=np.float32)
    if matriks_unknown.ndim != 2 or matriks_unknown.shape[1] != len(vektor_input):
        return None
    return float(np.min(np.linalg.norm(matriks_unknown - vektor_input[None, :], axis=1)))


def validasi_sinkronisasi_manifest_dan_model(
    folder_dasar_embedding: str | Path = EMBEDDING_PATH,
    path_bobot_facenet: str | Path | None = None,
) -> tuple[bool, str, dict]:
    """
    Memeriksa kecocokan identitas model_signature (SHA-256 64 karakter file .pth final),
    preprocessing_signature (SHA-256 64 karakter konfigurasi preprocessing), arsitektur,
    dan dimensi_embedding antara checkpoint .pth aktif dengan python/embeddings/manifest.json.
    """
    from facenet.embedding_generator import ambil_metadata_model_facenet_aktif

    path_manifest = Path(folder_dasar_embedding) / "manifest.json"
    if not path_manifest.exists():
        return False, f"File manifest embedding belum ditemukan di: {path_manifest}", {}

    try:
        isi_manifest = json.loads(path_manifest.read_text(encoding="utf-8"))
    except Exception as galat_json:
        return False, f"Gagal membaca manifest.json: {galat_json}", {}

    meta_model = ambil_metadata_model_facenet_aktif(path_bobot_facenet)
    sig_model_aktif = str(meta_model.get("model_signature", ""))
    sig_model_manifest = str(isi_manifest.get("model_signature", ""))

    if not sig_model_manifest:
        return (
            False,
            "Gallery embedding (manifest.json) belum memiliki model_signature. Jalankan ulang Tahap 03 pada Notebook 02.",
            isi_manifest,
        )

    if sig_model_aktif != sig_model_manifest:
        return (
            False,
            f"Fingerprint model_signature tidak cocok antara .pth aktif ({sig_model_aktif[:12]}...) dan manifest.json ({sig_model_manifest[:12]}...). "
            "Jalankan ulang Tahap 03 (buat_database_embedding_referensi) untuk menyinkronkan gallery .npy.",
            isi_manifest,
        )

    dim_model = int(meta_model.get("dimensi_embedding", DIMENSI_EMBEDDING_FACENET))
    dim_manifest = int(isi_manifest.get("embedding_dim", -1))
    if dim_model != dim_manifest:
        return (
            False,
            f"Dimensi embedding model ({dim_model}-D) tidak cocok dengan manifest.json ({dim_manifest}-D).",
            isi_manifest,
        )

    ars_model = str(meta_model.get("arsitektur", ""))
    ars_manifest = str(isi_manifest.get("arsitektur", ""))
    if ars_manifest and ars_model != ars_manifest:
        return (
            False,
            f"Arsitektur model ({ars_model}) tidak cocok dengan manifest.json ({ars_manifest}).",
            isi_manifest,
        )

    preproc_manifest = str(isi_manifest.get("preprocessing_signature", ""))
    if preproc_manifest and preproc_manifest != PREPROCESSING_SIGNATURE_AKTIF:
        return (
            False,
            f"Konfigurasi preprocessing berubah ({PREPROCESSING_SIGNATURE_AKTIF[:12]}... vs manifest {preproc_manifest[:12]}...). "
            "Jalankan ulang Tahap 01 s/d Tahap 03.",
            isi_manifest,
        )

    return True, "Fingerprint model_signature dan preprocessing_signature sinkron.", isi_manifest


def bandingkan_dua_vektor_embedding(vektor_input: np.ndarray, vektor_target: np.ndarray) -> float:
    """
    Menghitung jarak Euclidean antara dua vektor embedding melalui modul euclidean_distance.py.
    """
    return hitung_jarak_euclidean(vektor_input, vektor_target)


def bentuk_centroid_tahan_outlier(daftar_vektor: list[np.ndarray]) -> np.ndarray:
    """
    Membentuk vektor pusat (centroid) ternormalisasi L2 milik satu aktor dengan menyaring
    sampel outlier ekstrem terhadap median vektor agar foto buram/ekstrem tidak menggeser pusat identitas.
    """
    matriks_vektor = np.stack(daftar_vektor, axis=0).astype(np.float32)
    if len(matriks_vektor) <= 4:
        vektor_centroid = np.mean(matriks_vektor, axis=0)
        norma_c = float(np.linalg.norm(vektor_centroid))
        return (vektor_centroid / norma_c).astype(np.float32) if norma_c > 0.0 else vektor_centroid

    vektor_median = np.median(matriks_vektor, axis=0)
    norma_median = float(np.linalg.norm(vektor_median))
    if norma_median > 0.0:
        vektor_median = vektor_median / norma_median

    jarak_ke_median = np.linalg.norm(matriks_vektor - vektor_median[None, :], axis=1)
    median_jarak = float(np.median(jarak_ke_median))
    mad_jarak = float(np.median(np.abs(jarak_ke_median - median_jarak)))
    batas_outlier = max(0.50, median_jarak + max(0.30, 2.5 * mad_jarak))

    masker_valid = jarak_ke_median <= batas_outlier
    if int(np.sum(masker_valid)) >= max(3, len(matriks_vektor) // 2):
        matriks_bersih = matriks_vektor[masker_valid]
    else:
        matriks_bersih = matriks_vektor

    vektor_centroid = np.mean(matriks_bersih, axis=0)
    norma_centroid = float(np.linalg.norm(vektor_centroid))
    if norma_centroid > 0.0:
        return (vektor_centroid / norma_centroid).astype(np.float32)
    return vektor_centroid.astype(np.float32)


def hitung_jarak_gabungan_per_aktor(
    vektor_wajah_input: np.ndarray,
    daftar_embedding_aktor: list[dict] | np.ndarray,
    jumlah_topk: int = JUMLAH_TOPK_MATCHER,
    kecualikan_file_npy: set[str] | None = None,
    centroid_pratinjau: np.ndarray | None = None,
) -> float | None:
    """
    Menghitung skor jarak Euclidean gabungan pada presisi floating-point penuh:
    35% jarak ke centroid L2 tahan-outlier + 65% rata-rata Top-K (K=3) jarak terdekat.
    """
    vektor_uji = np.asarray(vektor_wajah_input, dtype=np.float32).flatten()
    kumpulan_vektor: list[np.ndarray] = []
    daftar_jarak_individu: list[float] = []

    if isinstance(daftar_embedding_aktor, list):
        for item_ref in daftar_embedding_aktor:
            if isinstance(item_ref, dict):
                nama_file = str(item_ref.get("file", ""))
                if kecualikan_file_npy and nama_file in kecualikan_file_npy:
                    continue
                vektor_ref = np.asarray(item_ref["embedding"], dtype=np.float32).flatten()
            else:
                vektor_ref = np.asarray(item_ref, dtype=np.float32).flatten()

            if len(vektor_ref) != len(vektor_uji):
                raise ValueError(
                    f"Ketidakcocokan dimensi vektor input ({len(vektor_uji)}-D) terhadap referensi ({len(vektor_ref)}-D)."
                )
            kumpulan_vektor.append(vektor_ref)
            daftar_jarak_individu.append(hitung_jarak_euclidean(vektor_uji, vektor_ref))
    else:
        arr_ref = np.asarray(daftar_embedding_aktor, dtype=np.float32)
        if arr_ref.ndim == 2:
            if arr_ref.shape[1] != len(vektor_uji):
                raise ValueError(
                    f"Ketidakcocokan dimensi vektor input ({len(vektor_uji)}-D) terhadap matriks referensi ({arr_ref.shape[1]}-D)."
                )
            jarak_vektor = np.linalg.norm(arr_ref - vektor_uji[None, :], axis=1)
            daftar_jarak_individu = [float(d) for d in jarak_vektor]
            kumpulan_vektor = [arr_ref[i] for i in range(len(arr_ref))]
        else:
            vektor_ref = arr_ref.flatten()
            if len(vektor_ref) != len(vektor_uji):
                raise ValueError(
                    f"Ketidakcocokan dimensi vektor input ({len(vektor_uji)}-D) terhadap referensi ({len(vektor_ref)}-D)."
                )
            kumpulan_vektor.append(vektor_ref)
            daftar_jarak_individu.append(hitung_jarak_euclidean(vektor_uji, vektor_ref))

    if not kumpulan_vektor:
        return None

    if len(kumpulan_vektor) == 1:
        return float(daftar_jarak_individu[0])

    if centroid_pratinjau is not None and not kecualikan_file_npy:
        vektor_centroid = centroid_pratinjau
    else:
        vektor_centroid = bentuk_centroid_tahan_outlier(kumpulan_vektor)

    jarak_ke_centroid = hitung_jarak_euclidean(vektor_uji, vektor_centroid)
    daftar_jarak_individu.sort()
    k_efektif = min(max(1, int(jumlah_topk)), len(daftar_jarak_individu))
    rata_jarak_topk = float(np.mean(daftar_jarak_individu[:k_efektif]))

    return float((BOBOT_CENTROID_MATCHER * jarak_ke_centroid) + (BOBOT_TOPK_MATCHER * rata_jarak_topk))


def hitung_peringkat_kandidat_aktor(
    vektor_wajah_input: np.ndarray,
    kamus_semua_embedding_aktor: dict,
    jumlah_topk: int = JUMLAH_TOPK_MATCHER,
    kecualikan_file_npy: set[str] | None = None,
    peta_centroid_pratinjau: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    """
    Menghitung dan mengurutkan skor gabungan (0.35 * centroid + 0.65 * Top-3) untuk seluruh aktor target
    menggunakan presisi floating-point penuh tanpa pembulatan dini.
    Digunakan sebagai single source of truth baik oleh evaluasi Tahap 04 maupun runtime kamera yolo_service.py.
    """
    if vektor_wajah_input is None or len(vektor_wajah_input) == 0 or not kamus_semua_embedding_aktor:
        return []

    daftar_peringkat: list[dict] = []
    for kunci_aktor, daftar_item in kamus_semua_embedding_aktor.items():
        nama_resmi = ambil_nama_resmi_aktor_target(kunci_aktor)
        if nama_resmi is None:
            continue

        centroid_slug = (
            peta_centroid_pratinjau.get(kunci_aktor)
            if isinstance(peta_centroid_pratinjau, dict)
            else None
        )
        skor_jarak_aktor = hitung_jarak_gabungan_per_aktor(
            vektor_wajah_input,
            daftar_item,
            jumlah_topk=jumlah_topk,
            kecualikan_file_npy=kecualikan_file_npy,
            centroid_pratinjau=centroid_slug,
        )
        if skor_jarak_aktor is not None:
            daftar_peringkat.append(
                {
                    "slug": normalisasi_slug_identitas_aktor(nama_resmi),
                    "full_name": nama_resmi,
                    "match_score": float(skor_jarak_aktor),
                }
            )

    daftar_peringkat.sort(key=lambda item: item["match_score"])
    return daftar_peringkat


def evaluasi_keputusan_kandidat_aktor(
    daftar_peringkat_aktor: list[dict],
    batas_ambang_jarak: float = BATAS_AMBANG_JARAK_EUCLIDEAN,
    selisih_margin_terdekat: float = SELISIH_MARGIN_AMBIGUITAS_DEFAULT,
    jarak_unknown_terdekat: float | None = None,
    selisih_margin_unknown: float = SELISIH_MARGIN_UNKNOWN_DEFAULT,
) -> dict:
    """
    Mengevaluasi kandidat aktor peringkat pertama dan kedua terhadap batas_ambang_jarak dan selisih_margin_terdekat
    menggunakan skor presisi penuh (tanpa pembulatan dini dan tanpa manipulasi penalti jarak buatan),
    lalu mengembalikan dictionary hasil yang dibulatkan 4 desimal pada tahap akhir.
    """
    if not daftar_peringkat_aktor:
        return klasifikasikan_hasil_pencocokan_wajah(
            nama_aktor_terdekat=None,
            jarak_euclidean_minimum=float("inf"),
            memenuhi_batas_ambang=False,
            batas_ambang_jarak=batas_ambang_jarak,
            alasan_penolakan="empty_gallery",
        )

    kandidat_1 = daftar_peringkat_aktor[0]
    skor_1 = float(kandidat_1["match_score"])
    nama_1 = str(kandidat_1["full_name"])

    if len(daftar_peringkat_aktor) >= 2:
        kandidat_2 = daftar_peringkat_aktor[1]
        skor_2 = float(kandidat_2["match_score"])
        nama_2 = str(kandidat_2["full_name"])
        selisih_aktual = skor_2 - skor_1
    else:
        skor_2 = None
        nama_2 = None
        selisih_aktual = None

    lolos_ambang = verifikasi_batas_ambang_jarak(
        skor_1,
        batas_ambang_jarak=batas_ambang_jarak,
    )
    alasan_penolakan = None if lolos_ambang else "above_threshold"

    # Memeriksa ambiguity margin pada presisi penuh tanpa mengubah/merekayasa nilai skor_1
    if lolos_ambang and selisih_aktual is not None and float(selisih_margin_terdekat) > 0.0:
        if selisih_aktual < float(selisih_margin_terdekat):
            lolos_ambang = False
            alasan_penolakan = "ambiguous_margin"

    margin_unknown = None
    if jarak_unknown_terdekat is not None and np.isfinite(jarak_unknown_terdekat):
        margin_unknown = float(jarak_unknown_terdekat) - skor_1
        if lolos_ambang and margin_unknown < float(selisih_margin_unknown):
            lolos_ambang = False
            alasan_penolakan = "unknown_closer"

    hasil_keputusan = klasifikasikan_hasil_pencocokan_wajah(
        nama_aktor_terdekat=nama_1,
        jarak_euclidean_minimum=skor_1,
        memenuhi_batas_ambang=lolos_ambang,
        batas_ambang_jarak=batas_ambang_jarak,
        nama_aktor_kedua=nama_2,
        skor_kandidat_kedua=skor_2,
        selisih_margin=selisih_aktual,
        alasan_penolakan=alasan_penolakan,
    )
    hasil_keputusan["unknown_distance"] = (
        round(float(jarak_unknown_terdekat), 4) if jarak_unknown_terdekat is not None else None
    )
    hasil_keputusan["unknown_margin"] = round(margin_unknown, 4) if margin_unknown is not None else None
    return hasil_keputusan


def cari_kecocokan_aktor_terdekat(
    vektor_wajah_input: np.ndarray,
    kamus_semua_embedding_aktor: dict,
    batas_ambang_jarak: float = BATAS_AMBANG_JARAK_EUCLIDEAN,
    kecualikan_file_npy: set[str] | None = None,
    selisih_margin_terdekat: float = SELISIH_MARGIN_AMBIGUITAS_DEFAULT,
    jumlah_topk: int = JUMLAH_TOPK_MATCHER,
    daftar_embedding_unknown: list[np.ndarray] | None = None,
    selisih_margin_unknown: float = SELISIH_MARGIN_UNKNOWN_DEFAULT,
) -> dict:
    """
    Mencari aktor dengan skor jarak gabungan (0.35 * centroid + 0.65 * Top-3) paling minimum,
    memverifikasi terhadap batas_ambang_jarak serta selisih_margin_terdekat dalam presisi penuh,
    dan mengembalikan hasil pencocokan tanpa penalti jarak palsu.
    """
    if vektor_wajah_input is None or len(vektor_wajah_input) == 0:
        return klasifikasikan_hasil_pencocokan_wajah(
            nama_aktor_terdekat=None,
            jarak_euclidean_minimum=float("inf"),
            memenuhi_batas_ambang=False,
            batas_ambang_jarak=batas_ambang_jarak,
            alasan_penolakan="invalid_vector",
        )

    daftar_peringkat = hitung_peringkat_kandidat_aktor(
        vektor_wajah_input=vektor_wajah_input,
        kamus_semua_embedding_aktor=kamus_semua_embedding_aktor,
        jumlah_topk=jumlah_topk,
        kecualikan_file_npy=kecualikan_file_npy,
    )
    jarak_unknown_terdekat = hitung_jarak_unknown_terdekat(
        vektor_wajah_input,
        daftar_embedding_unknown,
    )
    return evaluasi_keputusan_kandidat_aktor(
        daftar_peringkat_aktor=daftar_peringkat,
        batas_ambang_jarak=batas_ambang_jarak,
        selisih_margin_terdekat=selisih_margin_terdekat,
        jarak_unknown_terdekat=jarak_unknown_terdekat,
        selisih_margin_unknown=selisih_margin_unknown,
    )


# Menyediakan alias fungsi untuk menjaga kompatibilitas pemanggilan di yolo_service.py dan modul lainnya
load_actor_embeddings = muat_embedding_satu_aktor
load_all_embeddings = muat_semua_database_embedding_aktor
compare_embedding = bandingkan_dua_vektor_embedding
find_best_match = cari_kecocokan_aktor_terdekat
