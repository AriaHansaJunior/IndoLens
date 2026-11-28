"""Modul perhitungan metrik evaluasi pengenalan wajah open-set (TP, TN, FP, FN, FAR, FRR-Reject, Misidentification Rate, Macro-F1, & Micro-F1)."""

from config.dataset import DAFTAR_AKTOR_TARGET_RESMI

SET_LABEL_UNKNOWN_STANDAR = {"Unknown", "Tidak Dikenali", "unknown"}


def normalisasi_label_evaluasi(label: str | None, label_unknown_kanonik: str = "Tidak Dikenali") -> str:
    """Menyeragamkan variasi penulisan label unknown menjadi satu label kanonik."""
    teks = str(label or "").strip()
    if not teks or teks in SET_LABEL_UNKNOWN_STANDAR:
        return label_unknown_kanonik
    return teks


def hitung_komponen_tp_tn_fp_fn(
    daftar_label_asli: list[str],
    daftar_label_prediksi: list[str],
    label_unknown: str = "Tidak Dikenali",
) -> dict[str, int]:
    """
    Menghitung rincian hasil klasifikasi open-set secara eksplisit:
    - TP (True Positive)            : Aktor A dikenali dengan benar sebagai Aktor A.
    - TN (True Negative)            : Wajah orang asing (Unknown) ditolak dengan benar sebagai Unknown.
    - false_accept_unknown          : Wajah orang asing (Unknown) salah diterima sebagai salah satu aktor.
    - false_reject_actor            : Aktor terdaftar salah ditolak sebagai Unknown.
    - misidentified_actor           : Aktor A salah dikenali sebagai Aktor B (A != B).
    - FP (False Positive klaim)     : false_accept_unknown + misidentified_actor (seluruh klaim identitas aktor yang salah).
    - FN (False Negative identitas) : false_reject_actor + misidentified_actor (seluruh kegagalan mengenali identitas asli aktor,
                                      sehingga TP + FN == total_sampel_aktor_asli dan penyebut Recall mencakup 100% foto aktor).
    """
    jumlah_tp = 0
    jumlah_tn = 0
    jumlah_false_accept_unknown = 0
    jumlah_false_reject_actor = 0
    jumlah_misidentified_actor = 0

    set_label_unknown = set(SET_LABEL_UNKNOWN_STANDAR) | {str(label_unknown)}

    for label_asli, label_prediksi in zip(daftar_label_asli, daftar_label_prediksi):
        asli_adalah_unknown = label_asli in set_label_unknown
        prediksi_adalah_unknown = label_prediksi in set_label_unknown

        if not asli_adalah_unknown and label_asli == label_prediksi:
            jumlah_tp += 1
        elif asli_adalah_unknown and prediksi_adalah_unknown:
            jumlah_tn += 1
        elif asli_adalah_unknown and not prediksi_adalah_unknown:
            jumlah_false_accept_unknown += 1
        elif not asli_adalah_unknown and prediksi_adalah_unknown:
            jumlah_false_reject_actor += 1
        else:
            # Aktor A ditebak sebagai Aktor B: merupakan FP bagi kelas B sekaligus FN bagi kelas asli A
            jumlah_misidentified_actor += 1

    jumlah_fp = jumlah_false_accept_unknown + jumlah_misidentified_actor
    jumlah_fn = jumlah_false_reject_actor + jumlah_misidentified_actor

    return {
        "true_positives": jumlah_tp,
        "true_negatives": jumlah_tn,
        "false_positives": jumlah_fp,
        "false_negatives": jumlah_fn,
        "false_accept_unknown": jumlah_false_accept_unknown,
        "false_reject_actor": jumlah_false_reject_actor,
        "misidentified_actor": jumlah_misidentified_actor,
        "total_sampel_aktor_asli": jumlah_tp + jumlah_fn,
        "total_sampel_unknown_asli": jumlah_tn + jumlah_false_accept_unknown,
    }


def hitung_nilai_accuracy(
    daftar_label_asli: list[str],
    daftar_label_prediksi: list[str],
) -> float:
    """
    Menghitung nilai Overall Accuracy menggunakan rumus: (jumlah prediksi tepat) / (total seluruh sampel uji).
    """
    if not daftar_label_asli or len(daftar_label_asli) != len(daftar_label_prediksi):
        return 0.0
    jumlah_tepat = sum(
        1
        for asli, pred in zip(daftar_label_asli, daftar_label_prediksi)
        if normalisasi_label_evaluasi(asli) == normalisasi_label_evaluasi(pred)
    )
    return float(jumlah_tepat / len(daftar_label_asli))


def hitung_metrik_per_kelas_dan_macro(
    daftar_label_asli: list[str],
    daftar_label_prediksi: list[str],
    label_unknown: str = "Tidak Dikenali",
    daftar_kelas_target: list[str] | None = None,
) -> dict:
    """
    Menghitung Precision, Recall, dan F1-Score untuk masing-masing kelas (7 aktor + 1 kelas Unknown),
    dimana kesalahan Aktor A -> Aktor B dihitung sebagai FN bagi Aktor A dan FP bagi Aktor B.
    Mengembalikan Macro-F1 seluruh kelas (8 kelas) serta Macro-F1 khusus kelas aktor.
    """
    asli_norm = [normalisasi_label_evaluasi(lbl, label_unknown) for lbl in daftar_label_asli]
    pred_norm = [normalisasi_label_evaluasi(lbl, label_unknown) for lbl in daftar_label_prediksi]

    if daftar_kelas_target is None:
        kelas_muncul = sorted(set(asli_norm) | set(pred_norm))
        kelas_aktor = [k for k in kelas_muncul if k != label_unknown]
        daftar_kelas_urut = kelas_aktor + ([label_unknown] if label_unknown in kelas_muncul else [])
    else:
        daftar_kelas_urut = list(daftar_kelas_target)

    metrik_per_kelas: dict[str, dict] = {}
    daftar_f1_semua: list[float] = []
    daftar_prec_semua: list[float] = []
    daftar_rec_semua: list[float] = []
    daftar_f1_aktor: list[float] = []

    for nama_kelas in daftar_kelas_urut:
        tp_k = sum(1 for a, p in zip(asli_norm, pred_norm) if a == nama_kelas and p == nama_kelas)
        fp_k = sum(1 for a, p in zip(asli_norm, pred_norm) if a != nama_kelas and p == nama_kelas)
        fn_k = sum(1 for a, p in zip(asli_norm, pred_norm) if a == nama_kelas and p != nama_kelas)
        dukungan_k = tp_k + fn_k

        prec_k = float(tp_k / (tp_k + fp_k)) if (tp_k + fp_k) > 0 else 0.0
        rec_k = float(tp_k / (tp_k + fn_k)) if (tp_k + fn_k) > 0 else 0.0
        f1_k = float((2.0 * prec_k * rec_k) / (prec_k + rec_k)) if (prec_k + rec_k) > 0.0 else 0.0

        metrik_per_kelas[nama_kelas] = {
            "tp": tp_k,
            "fp": fp_k,
            "fn": fn_k,
            "support": dukungan_k,
            "precision": round(prec_k, 4),
            "recall": round(rec_k, 4),
            "f1_score": round(f1_k, 4),
        }

        if dukungan_k > 0 or fp_k > 0:
            daftar_prec_semua.append(prec_k)
            daftar_rec_semua.append(rec_k)
            daftar_f1_semua.append(f1_k)
            if nama_kelas != label_unknown and dukungan_k > 0:
                daftar_f1_aktor.append(f1_k)

    macro_prec = float(sum(daftar_prec_semua) / len(daftar_prec_semua)) if daftar_prec_semua else 0.0
    macro_rec = float(sum(daftar_rec_semua) / len(daftar_rec_semua)) if daftar_rec_semua else 0.0
    macro_f1_semua = float(sum(daftar_f1_semua) / len(daftar_f1_semua)) if daftar_f1_semua else 0.0
    macro_f1_khusus_aktor = float(sum(daftar_f1_aktor) / len(daftar_f1_aktor)) if daftar_f1_aktor else 0.0

    return {
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1_semua, 4),
        "macro_f1_aktor": round(macro_f1_khusus_aktor, 4),
        "per_kelas": metrik_per_kelas,
    }


def hitung_nilai_precision(
    daftar_label_asli: list[str],
    daftar_label_prediksi: list[str],
    label_unknown: str = "Tidak Dikenali",
    average: str = "micro_open_set",
    zero_division: int = 0,
) -> float:
    """
    Menghitung nilai Precision klaim identitas aktor:
    - Apabila average == 'macro': rata-rata Precision lintas seluruh kelas aktif.
    - Default ('micro_open_set'): TP / (TP + FP_unknown_ke_aktor + Misidentified_antar_aktor).
    """
    if not daftar_label_asli or len(daftar_label_asli) != len(daftar_label_prediksi):
        return float(zero_division)

    if str(average).lower() == "macro":
        return hitung_metrik_per_kelas_dan_macro(
            daftar_label_asli,
            daftar_label_prediksi,
            label_unknown=label_unknown,
        )["macro_precision"]

    komponen = hitung_komponen_tp_tn_fp_fn(daftar_label_asli, daftar_label_prediksi, label_unknown=label_unknown)
    tp = komponen["true_positives"]
    fp = komponen["false_positives"]
    penyebut = tp + fp
    if penyebut == 0:
        return float(zero_division)
    return float(tp / penyebut)


def hitung_nilai_recall(
    daftar_label_asli: list[str],
    daftar_label_prediksi: list[str],
    label_unknown: str = "Tidak Dikenali",
    average: str = "micro_open_set",
    zero_division: int = 0,
) -> float:
    """
    Menghitung nilai Recall pengenalan aktor terdaftar:
    - Apabila average == 'macro': rata-rata Recall lintas seluruh kelas aktif.
    - Default ('micro_open_set'): TP / (TP + FN_aktor_ke_unknown + Misidentified_antar_aktor) == TP / Total_Foto_Aktor_Asli.
    """
    if not daftar_label_asli or len(daftar_label_asli) != len(daftar_label_prediksi):
        return float(zero_division)

    if str(average).lower() == "macro":
        return hitung_metrik_per_kelas_dan_macro(
            daftar_label_asli,
            daftar_label_prediksi,
            label_unknown=label_unknown,
        )["macro_recall"]

    komponen = hitung_komponen_tp_tn_fp_fn(daftar_label_asli, daftar_label_prediksi, label_unknown=label_unknown)
    tp = komponen["true_positives"]
    fn = komponen["false_negatives"]
    penyebut = tp + fn
    if penyebut == 0:
        return float(zero_division)
    return float(tp / penyebut)


def hitung_nilai_f1_score(
    daftar_label_asli: list[str],
    daftar_label_prediksi: list[str],
    label_unknown: str = "Tidak Dikenali",
    average: str = "micro_open_set",
    zero_division: int = 0,
) -> float:
    """
    Menghitung nilai F1-Score:
    - Apabila average == 'macro': rata-rata F1 per kelas (Macro-F1).
    - Default ('micro_open_set'): rata-rata harmonik dari Micro Open-Set Precision dan Recall.
    """
    if str(average).lower() == "macro":
        return hitung_metrik_per_kelas_dan_macro(
            daftar_label_asli,
            daftar_label_prediksi,
            label_unknown=label_unknown,
        )["macro_f1"]

    nilai_precision = hitung_nilai_precision(
        daftar_label_asli, daftar_label_prediksi, label_unknown=label_unknown, average=average, zero_division=zero_division
    )
    nilai_recall = hitung_nilai_recall(
        daftar_label_asli, daftar_label_prediksi, label_unknown=label_unknown, average=average, zero_division=zero_division
    )
    jumlah_pr = nilai_precision + nilai_recall
    if jumlah_pr == 0.0:
        return float(zero_division)
    return float((2.0 * nilai_precision * nilai_recall) / jumlah_pr)


def hitung_jumlah_sampel_uji(daftar_label_asli: list[str]) -> int:
    """Mengembalikan jumlah total sampel evaluasi."""
    return len(daftar_label_asli)


def hitung_seluruh_metrik_evaluasi(
    daftar_label_asli: list[str],
    daftar_label_prediksi: list[str],
    label_unknown: str = "Tidak Dikenali",
    daftar_kelas_target: list[str] | None = None,
) -> dict:
    """
    Menghitung dan merangkum seluruh metrik evaluasi open-set skripsi secara eksplisit:
    - TP, TN, FP, FN (dengan Misidentification antar-aktor masuk ke FN kelas asli dan FP kelas tebakan)
    - Accuracy, Micro Open-Set Precision, Micro Open-Set Recall, Micro Open-Set F1-Score
    - Macro-F1 (8 kelas: 7 aktor + Unknown) dan Macro-F1 khusus 7 kelas aktor
    - FAR (False Accept Rate wajah Unknown), Specificity Unknown (TNR = 1 - FAR)
    - FRR-Reject (aktor terdaftar ditolak sebagai Unknown)
    - Misidentification Rate (aktor terdaftar salah dikenali sebagai aktor lain)
    - Identification Failure Rate (FRR-Reject + Misidentification Rate = 1 - Recall)
    """
    if len(daftar_label_asli) != len(daftar_label_prediksi):
        raise ValueError(
            f"Panjang daftar_label_asli ({len(daftar_label_asli)}) tidak sama dengan daftar_label_prediksi ({len(daftar_label_prediksi)})"
        )

    komponen = hitung_komponen_tp_tn_fp_fn(
        daftar_label_asli,
        daftar_label_prediksi,
        label_unknown=label_unknown,
    )
    akurasi = hitung_nilai_accuracy(daftar_label_asli, daftar_label_prediksi)
    presisi_micro = hitung_nilai_precision(
        daftar_label_asli,
        daftar_label_prediksi,
        label_unknown=label_unknown,
        average="micro_open_set",
    )
    recall_micro = hitung_nilai_recall(
        daftar_label_asli,
        daftar_label_prediksi,
        label_unknown=label_unknown,
        average="micro_open_set",
    )
    f1_micro = (
        float((2.0 * presisi_micro * recall_micro) / (presisi_micro + recall_micro))
        if (presisi_micro + recall_micro) > 0.0
        else 0.0
    )

    info_macro = hitung_metrik_per_kelas_dan_macro(
        daftar_label_asli,
        daftar_label_prediksi,
        label_unknown=label_unknown,
        daftar_kelas_target=daftar_kelas_target,
    )

    total_aktor = komponen["total_sampel_aktor_asli"]
    total_unknown = komponen["total_sampel_unknown_asli"]

    nilai_far = float(komponen["false_accept_unknown"] / total_unknown) if total_unknown > 0 else 0.0
    nilai_specificity = float(komponen["true_negatives"] / total_unknown) if total_unknown > 0 else 1.0
    nilai_frr_reject = float(komponen["false_reject_actor"] / total_aktor) if total_aktor > 0 else 0.0
    nilai_misid_rate = float(komponen["misidentified_actor"] / total_aktor) if total_aktor > 0 else 0.0
    nilai_id_failure = nilai_frr_reject + nilai_misid_rate

    return {
        "metode_perhitungan": "micro_open_set_positive_claim_dan_macro_per_kelas",
        "accuracy": round(akurasi, 4),
        "precision": round(presisi_micro, 4),
        "recall": round(recall_micro, 4),
        "f1_score": round(f1_micro, 4),
        "macro_precision": info_macro["macro_precision"],
        "macro_recall": info_macro["macro_recall"],
        "macro_f1": info_macro["macro_f1"],
        "macro_f1_aktor": info_macro["macro_f1_aktor"],
        "far": round(nilai_far, 4),
        "specificity_unknown": round(nilai_specificity, 4),
        "frr_reject": round(nilai_frr_reject, 4),
        "misidentification_rate": round(nilai_misid_rate, 4),
        "identification_failure_rate": round(nilai_id_failure, 4),
        "support": hitung_jumlah_sampel_uji(daftar_label_asli),
        "true_positives": komponen["true_positives"],
        "true_negatives": komponen["true_negatives"],
        "false_positives": komponen["false_positives"],
        "false_negatives": komponen["false_negatives"],
        "false_accept_unknown": komponen["false_accept_unknown"],
        "false_reject_actor": komponen["false_reject_actor"],
        "misidentified_actor": komponen["misidentified_actor"],
        "total_sampel_aktor_asli": total_aktor,
        "total_sampel_unknown_asli": total_unknown,
        "metrik_per_kelas": info_macro["per_kelas"],
    }


# Menyediakan alias nama fungsi untuk menjaga kompatibilitas pemanggilan lintas modul
compute_accuracy = hitung_nilai_accuracy
compute_precision = hitung_nilai_precision
compute_recall = hitung_nilai_recall
compute_f1 = hitung_nilai_f1_score
compute_support = hitung_jumlah_sampel_uji
compute_all_metrics = hitung_seluruh_metrik_evaluasi
