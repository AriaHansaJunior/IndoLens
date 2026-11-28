"""Modul verifikasi batas ambang jarak Euclidean (threshold) dan penentuan status identitas aktor dengan presisi 4 desimal."""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.config import BATAS_AMBANG_JARAK_EUCLIDEAN


def verifikasi_batas_ambang_jarak(
    jarak_euclidean_minimum: float | None,
    batas_ambang_jarak: float = BATAS_AMBANG_JARAK_EUCLIDEAN,
) -> bool:
    """
    Membandingkan jarak_euclidean_minimum terhadap batas_ambang_jarak (threshold) menggunakan presisi floating-point penuh.
    Mengembalikan nilai True apabila jarak <= batas_ambang_jarak (dikenali sebagai kandidat aktor terdaftar).
    """
    if jarak_euclidean_minimum is None:
        return False
    return bool(float(jarak_euclidean_minimum) <= float(batas_ambang_jarak))


def format_nama_tampilan_aktor(nama_aktor_mentah: str | None) -> str:
    """
    Mengubah nama slug folder aktor (misal 'bayu_eko_moektito') menjadi format huruf kapital ('Bayu Eko Moektito')
    atau mempertahankan nama lengkap asli untuk ditampilkan pada layar kamera web.
    """
    if not nama_aktor_mentah or nama_aktor_mentah in {"Tidak Dikenali", "Unknown"}:
        return "Tidak Dikenali"
    if "_" not in nama_aktor_mentah and any(karakter.isupper() for karakter in nama_aktor_mentah):
        return nama_aktor_mentah
    return nama_aktor_mentah.replace("_", " ").title()


def klasifikasikan_hasil_pencocokan_wajah(
    nama_aktor_terdekat: str | None,
    jarak_euclidean_minimum: float,
    memenuhi_batas_ambang: bool,
    batas_ambang_jarak: float = BATAS_AMBANG_JARAK_EUCLIDEAN,
    nama_aktor_kedua: str | None = None,
    skor_kandidat_kedua: float | None = None,
    selisih_margin: float | None = None,
    alasan_penolakan: str | None = None,
) -> dict:
    """
    Menetapkan keputusan akhir pengenalan wajah tanpa penalti jarak buatan.
    Seluruh pembandingan dilakukan pada presisi penuh, sedangkan pembulatan 4 angka desimal
    hanya diterapkan pada dictionary keluaran untuk kebutuhan pelaporan dan tampilan UI.
    Catatan: field 'distance' dipertahankan sebagai alias kompatibilitas UI untuk 'match_score'
    (skor gabungan 0.35 * centroid + 0.65 * Top-3).
    """
    nilai_skor_aman = (
        round(float(jarak_euclidean_minimum), 4)
        if jarak_euclidean_minimum is not None and jarak_euclidean_minimum != float("inf")
        else 999.0
    )
    nilai_ambang_bulat = round(float(batas_ambang_jarak), 4)
    nilai_kedua_bulat = (
        round(float(skor_kandidat_kedua), 4)
        if skor_kandidat_kedua is not None and skor_kandidat_kedua != float("inf")
        else None
    )
    nilai_margin_bulat = (
        round(float(selisih_margin), 4)
        if selisih_margin is not None and selisih_margin != float("inf")
        else None
    )
    kandidat_pertama_tampilan = (
        format_nama_tampilan_aktor(nama_aktor_terdekat)
        if nama_aktor_terdekat and nama_aktor_terdekat not in {"Tidak Dikenali", "Unknown"}
        else None
    )
    kandidat_kedua_tampilan = (
        format_nama_tampilan_aktor(nama_aktor_kedua)
        if nama_aktor_kedua and nama_aktor_kedua not in {"Tidak Dikenali", "Unknown"}
        else None
    )

    if memenuhi_batas_ambang and kandidat_pertama_tampilan:
        return {
            "actor": kandidat_pertama_tampilan,
            "distance": nilai_skor_aman,
            "match_score": nilai_skor_aman,
            "threshold": nilai_ambang_bulat,
            "candidate_actor": kandidat_pertama_tampilan,
            "second_actor": kandidat_kedua_tampilan,
            "second_score": nilai_kedua_bulat,
            "margin_diff": nilai_margin_bulat,
            "status": "known",
            "rejection_reason": None,
        }

    alasan_final = alasan_penolakan or (
        "empty_gallery" if nilai_skor_aman >= 999.0 else "above_threshold"
    )
    return {
        "actor": "Tidak Dikenali",
        "distance": nilai_skor_aman,
        "match_score": nilai_skor_aman,
        "threshold": nilai_ambang_bulat,
        "candidate_actor": kandidat_pertama_tampilan,
        "second_actor": kandidat_kedua_tampilan,
        "second_score": nilai_kedua_bulat,
        "margin_diff": nilai_margin_bulat,
        "status": "unknown",
        "rejection_reason": alasan_final,
    }


# Menyediakan alias fungsi untuk menjaga kompatibilitas pemanggilan lintas modul
verify_threshold = verifikasi_batas_ambang_jarak
format_actor_name = format_nama_tampilan_aktor
classify_result = klasifikasikan_hasil_pencocokan_wajah
