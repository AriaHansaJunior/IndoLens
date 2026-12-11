"""Tahap 02 (Dataset Aktor): Pelatihan JaringanFaceNet Dual Spatial Pooling dari Epoch 0 dengan Triplet Margin Loss Murni (Multi-Identitas + Semi-Hard Mining), Augmentasi Stokastik On-the-Fly, Kalibrasi Statistik BatchNorm, dan Seleksi Checkpoint Validasi Nyata di GPU RTX 4060."""

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn

# Menambahkan root proyek, folder training_python, dan folder python ke sys.path untuk eksekusi Jupyter Notebook
FOLDER_SUBMODUL_INI = Path(__file__).resolve().parent
FOLDER_TRAINING_PYTHON = FOLDER_SUBMODUL_INI.parent
FOLDER_ROOT = FOLDER_TRAINING_PYTHON.parent
for path_tambahan in [FOLDER_ROOT, FOLDER_TRAINING_PYTHON, FOLDER_SUBMODUL_INI, FOLDER_ROOT / "python"]:
    if str(path_tambahan) not in sys.path:
        sys.path.insert(0, str(path_tambahan))

import konfigurasi_training as konfig
from config.dataset import (
    DAFTAR_AKTOR_TARGET_RESMI,
    PETA_SLUG_AKTOR_TARGET_RESMI,
    PREPROCESSING_SIGNATURE_AKTIF,
)
from facenet.arsitektur_facenet_manual import (
    JaringanFaceNet,
    FungsiTripletMarginLoss,
)
from facenet.embedding_generator import ekstrak_batch_embedding_wajah_tahan_tolehan
from recognition.embedding_matcher import (
    SELISIH_MARGIN_AMBIGUITAS_DEFAULT,
    JUMLAH_TOPK_MATCHER,
    bentuk_centroid_tahan_outlier,
    hitung_peringkat_kandidat_aktor,
    evaluasi_keputusan_kandidat_aktor,
)
from evaluation.metrics import hitung_seluruh_metrik_evaluasi
from utils.image_preprocessor import normalisasi_piksel_standar

# Menyimpan cache citra RGB uint8 160x160 di memori agar augmentasi on-the-fly berjalan cepat tanpa hambatan baca disk
_CACHE_CITRA_RGB_ASLI: dict[str, np.ndarray | None] = {}
_SUFFIX_VARIASI_OFFLINE = (
    "_flip_horizontal",
    "_rotasi_kiri",
    "_rotasi_kanan",
    "_gamma_bayangan",
    "_degradasi_resolusi",
)


def muat_kelas_progress_bar_training():
    """
    Memuat kelas progress bar Ultralytics TQDM agar tampilan epoch dan progres x/y (%)
    FaceNet seragam dengan tampilan pelatihan YOLOv8 serta tetap mematuhi batas IOPub Jupyter.
    """
    try:
        from ultralytics.utils import TQDM as KelasProgressBar

        konfig.aktifkan_output_notebook_unlimited()
        return KelasProgressBar
    except Exception:
        from tqdm.std import tqdm as KelasProgressBarFallback

        konfig.aktifkan_output_notebook_unlimited()
        return KelasProgressBarFallback


def muat_tensor_npy_ke_chw(path_file_npy: str | Path) -> torch.Tensor:
    """
    Membaca file array piksel wajah 160x160x3 ternormalisasi (.npy) dari folder crop_wajah_160x160
    dan mengubah dimensinya tepat satu kali dari HWC menjadi tensor PyTorch CHW [3, 160, 160].
    """
    array_hwc = np.load(str(path_file_npy)).astype(np.float32)
    if array_hwc.ndim == 3 and array_hwc.shape[2] == 3:
        return torch.from_numpy(array_hwc).permute(2, 0, 1).float()
    return torch.from_numpy(array_hwc).float()


def temukan_citra_rgb_160_dari_path_npy(path_file_npy: str | Path) -> np.ndarray | None:
    """
    Mencari dan memuat citra preview RGB 160x160 uint8 asli (sebelum normalisasi CLAHE/Z-score)
    yang berpasangan dengan file tensor .npy hasil Tahap 01, lalu menyimpannya di cache RAM.
    Mengutamakan varian '_asli.jpg' agar augmentasi stokastik on-the-fly bekerja pada citra sumber murni.
    """
    kunci_path = str(path_file_npy)
    if kunci_path in _CACHE_CITRA_RGB_ASLI:
        citra_cache = _CACHE_CITRA_RGB_ASLI[kunci_path]
        return citra_cache.copy() if citra_cache is not None else None

    obj_path = Path(path_file_npy)
    kandidat_jpg: list[Path] = []
    if obj_path.parent.name == "tensors":
        folder_previews = obj_path.parent.parent / "previews"
        stem_bersih = obj_path.stem
        for suf in _SUFFIX_VARIASI_OFFLINE:
            if stem_bersih.endswith(suf):
                stem_asli = stem_bersih[: -len(suf)] + "_asli"
                kandidat_jpg.append(folder_previews / f"{stem_asli}.jpg")
                break
        kandidat_jpg.append(folder_previews / f"{obj_path.stem}.jpg")

    citra_rgb: np.ndarray | None = None
    for path_jpg in kandidat_jpg:
        if path_jpg.exists():
            bgr = cv2.imread(str(path_jpg), cv2.IMREAD_COLOR)
            if bgr is not None and bgr.ndim == 3 and bgr.shape[2] == 3:
                citra_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                break

    if len(_CACHE_CITRA_RGB_ASLI) >= 2048:
        _CACHE_CITRA_RGB_ASLI.clear()
    _CACHE_CITRA_RGB_ASLI[kunci_path] = citra_rgb
    return citra_rgb.copy() if citra_rgb is not None else None


def terapkan_kacamata_sintetis_pada_rgb(
    citra_rgb_160: np.ndarray,
    generator_acak: random.Random,
    peluang: float = konfig.PELUANG_AUGMENTASI_KACAMATA_SINTETIS,
) -> np.ndarray:
    """
    Menggambar bingkai kacamata sintetis (bulat, oval, atau kotak tumpul) beserta pantulan tipis
    lensa secara acak pada area mata citra wajah RGB 160x160 untuk seluruh aktor maupun orang random.
    Tujuannya memutus shortcut learning atribut kacamata agar CNN tidak mengasosiasikan kacamata
    dengan satu aktor tertentu (misalnya Yudha Keling) dan wajib mempelajari struktur wajah asli.
    """
    if generator_acak.random() >= float(peluang):
        return citra_rgb_160

    citra = np.asarray(citra_rgb_160, dtype=np.uint8).copy()
    tinggi, lebar = citra.shape[:2]

    # Menentukan pusat lensa kiri/kanan pada area mata wajah persegi 160x160 yang sudah selaras
    y_mata = int(round(tinggi * generator_acak.uniform(0.37, 0.44)))
    jarak_setengah_mata = int(round(lebar * generator_acak.uniform(0.165, 0.215)))
    pusat_x = int(round(lebar * generator_acak.uniform(0.47, 0.53)))
    x_kiri = max(14, pusat_x - jarak_setengah_mata)
    x_kanan = min(lebar - 14, pusat_x + jarak_setengah_mata)

    radius_x = int(round(lebar * generator_acak.uniform(0.115, 0.155)))
    radius_y = int(round(tinggi * generator_acak.uniform(0.085, 0.130)))
    ketebalan = generator_acak.choice([1, 2, 2, 3])
    bentuk_bingkai = generator_acak.choice(["bulat_oval", "bulat_oval", "kotak_tumpul"])

    # Memilih variasi warna bingkai: hitam pekat, cokelat tua, metalik tipis, atau transparan abu
    palet_bingkai = [
        (20, 20, 22),
        (45, 36, 30),
        (72, 72, 78),
        (118, 114, 108),
        (150, 145, 138),
    ]
    warna_bingkai = generator_acak.choice(palet_bingkai)

    # Menerapkan efek tipis pantulan lampu ruangan pada area lensa (6%-16% alpha) secara opsional
    if generator_acak.random() < 0.65:
        lapisan_lensa = citra.copy()
        warna_pantulan = generator_acak.choice([(235, 240, 248), (225, 225, 220), (195, 210, 225)])
        for cx_lensa in (x_kiri, x_kanan):
            if bentuk_bingkai == "bulat_oval":
                cv2.ellipse(
                    lapisan_lensa,
                    (cx_lensa, y_mata),
                    (max(4, radius_x - 1), max(4, radius_y - 1)),
                    0,
                    0,
                    360,
                    warna_pantulan,
                    -1,
                    lineType=cv2.LINE_AA,
                )
            else:
                cv2.rectangle(
                    lapisan_lensa,
                    (cx_lensa - radius_x + 1, y_mata - radius_y + 1),
                    (cx_lensa + radius_x - 1, y_mata + radius_y - 1),
                    warna_pantulan,
                    -1,
                )
        alpha_pantulan = generator_acak.uniform(0.06, 0.16)
        citra = cv2.addWeighted(lapisan_lensa, alpha_pantulan, citra, 1.0 - alpha_pantulan, 0.0)

    # Menggambar bingkai lensa kiri dan kanan, jembatan hidung, serta gagang samping
    lapisan_bingkai = citra.copy()
    for cx_lensa in (x_kiri, x_kanan):
        if bentuk_bingkai == "bulat_oval":
            cv2.ellipse(
                lapisan_bingkai,
                (cx_lensa, y_mata),
                (radius_x, radius_y),
                0,
                0,
                360,
                warna_bingkai,
                ketebalan,
                lineType=cv2.LINE_AA,
            )
        else:
            cv2.rectangle(
                lapisan_bingkai,
                (cx_lensa - radius_x, y_mata - radius_y),
                (cx_lensa + radius_x, y_mata + radius_y),
                warna_bingkai,
                ketebalan,
                lineType=cv2.LINE_AA,
            )

    jembatan_y = y_mata - int(round(radius_y * generator_acak.uniform(0.05, 0.25)))
    cv2.line(
        lapisan_bingkai,
        (x_kiri + radius_x, jembatan_y),
        (x_kanan - radius_x, jembatan_y),
        warna_bingkai,
        max(1, ketebalan),
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        lapisan_bingkai,
        (max(0, x_kiri - radius_x), y_mata - max(1, radius_y // 4)),
        (max(0, x_kiri - radius_x - int(lebar * 0.14)), y_mata - max(2, radius_y // 3)),
        warna_bingkai,
        max(1, ketebalan),
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        lapisan_bingkai,
        (min(lebar - 1, x_kanan + radius_x), y_mata - max(1, radius_y // 4)),
        (min(lebar - 1, x_kanan + radius_x + int(lebar * 0.14)), y_mata - max(2, radius_y // 3)),
        warna_bingkai,
        max(1, ketebalan),
        lineType=cv2.LINE_AA,
    )

    opasitas_bingkai = generator_acak.uniform(0.68, 0.96)
    return cv2.addWeighted(lapisan_bingkai, opasitas_bingkai, citra, 1.0 - opasitas_bingkai, 0.0)


def terapkan_augmentasi_stokastik_rgb_sebelum_normalisasi(
    citra_rgb_160: np.ndarray,
    generator_acak: random.Random,
) -> np.ndarray:
    """
    Menerapkan variasi geometris, atribut kacamata sintetis, dan fotometris stokastik pada citra
    wajah RGB uint8 160x160 SEBELUM masuk ke normalisasi CLAHE + Z-Score agar jaringan tidak
    menghafal piksel statis atau shortcut kacamata serta tahan terhadap kondisi kamera live / layar HP.
    """
    citra = np.asarray(citra_rgb_160, dtype=np.uint8).copy()
    tinggi, lebar = citra.shape[:2]

    # 1. Cermin horizontal acak (50%)
    if generator_acak.random() < 0.50:
        citra = cv2.flip(citra, 1)

    # 1b. Kacamata sintetis acak sebelum rotasi/blur/JPEG agar seluruh kelas tahan terhadap atribut kacamata
    citra = terapkan_kacamata_sintetis_pada_rgb(
        citra,
        generator_acak,
        peluang=konfig.PELUANG_AUGMENTASI_KACAMATA_SINTETIS,
    )

    # 2. Jitter kotak deteksi YOLOv8: skala (0.90-1.08), translasi (+-6%), dan rotasi kepala (+-10 derajat)
    if generator_acak.random() < 0.85:
        sudut = generator_acak.uniform(-10.0, 10.0)
        skala = generator_acak.uniform(0.90, 1.08)
        geser_x = generator_acak.uniform(-0.06, 0.06) * lebar
        geser_y = generator_acak.uniform(-0.06, 0.06) * tinggi
        matriks_affine = cv2.getRotationMatrix2D((lebar / 2.0, tinggi / 2.0), sudut, skala)
        matriks_affine[0, 2] += geser_x
        matriks_affine[1, 2] += geser_y
        citra = cv2.warpAffine(
            citra,
            matriks_affine,
            (lebar, tinggi),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    # 3. Variasi pencahayaan ruangan, silau layar HP, gamma non-linear, dan keseimbangan warna RGB
    if generator_acak.random() < 0.80:
        piksel_01 = np.clip(citra.astype(np.float32) / 255.0, 0.0, 1.0)
        nilai_gamma = generator_acak.uniform(0.76, 1.34)
        piksel_01 = np.power(piksel_01, nilai_gamma)

        # Gradien pencahayaan terarah (mensimulasikan pantulan layar HP atau lampu ruangan dari satu sisi)
        sudut_cahaya = generator_acak.uniform(0.0, 2.0 * math.pi)
        kuat_gradien = generator_acak.uniform(0.05, 0.18)
        koordinat_y, koordinat_x = np.meshgrid(
            np.linspace(-1.0, 1.0, tinggi, dtype=np.float32),
            np.linspace(-1.0, 1.0, lebar, dtype=np.float32),
            indexing="ij",
        )
        peta_cahaya = 1.0 + kuat_gradien * (
            (math.cos(sudut_cahaya) * koordinat_x) + (math.sin(sudut_cahaya) * koordinat_y)
        )
        piksel_01 = piksel_01 * peta_cahaya[:, :, None]

        # Pergeseran penguatan kanal warna RGB (layar OLED dingin vs lampu ruangan hangat)
        penguat_kanal = np.array(
            [
                generator_acak.uniform(0.90, 1.10),
                generator_acak.uniform(0.92, 1.08),
                generator_acak.uniform(0.90, 1.10),
            ],
            dtype=np.float32,
        )[None, None, :]
        citra = np.clip(piksel_01 * penguat_kanal * 255.0, 0.0, 255.0).astype(np.uint8)

    # 4. Simulasi optik webcam jarak menengah/jauh (downscale-upscale, blur ringan, derau sensor, kompresi JPEG)
    if generator_acak.random() < 0.65:
        sisi_kecil = generator_acak.randint(68, 124)
        citra_kecil = cv2.resize(citra, (sisi_kecil, sisi_kecil), interpolation=cv2.INTER_AREA)
        citra = cv2.resize(citra_kecil, (lebar, tinggi), interpolation=cv2.INTER_LINEAR)

    if generator_acak.random() < 0.25:
        citra = cv2.GaussianBlur(citra, (3, 3), sigmaX=generator_acak.uniform(0.4, 1.0))

    if generator_acak.random() < 0.25:
        seed_lokal = generator_acak.randint(0, 2**31 - 1)
        rng_np = np.random.default_rng(seed_lokal)
        derau = rng_np.normal(0.0, generator_acak.uniform(2.0, 6.0), size=citra.shape).astype(np.float32)
        citra = np.clip(citra.astype(np.float32) + derau, 0.0, 255.0).astype(np.uint8)

    if generator_acak.random() < 0.45:
        kualitas_jpg = generator_acak.randint(55, 88)
        citra_bgr = cv2.cvtColor(citra, cv2.COLOR_RGB2BGR)
        berhasil_enc, buf_jpg = cv2.imencode(".jpg", citra_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), kualitas_jpg])
        if berhasil_enc:
            hasil_dec = cv2.imdecode(buf_jpg, cv2.IMREAD_COLOR)
            if hasil_dec is not None:
                citra = cv2.cvtColor(hasil_dec, cv2.COLOR_BGR2RGB)

    return citra


def terapkan_random_erasing_tensor_chw(
    tensor_chw: torch.Tensor,
    generator_acak: random.Random,
    peluang: float = 0.30,
) -> torch.Tensor:
    """
    Menutup satu petak persegi kecil secara acak dengan nilai rata-rata nol (0.0 setelah Z-score)
    agar CNN menggunakan struktur wajah menyeluruh (mata, hidung, bibir, rahang) dan tidak menghafal 1 titik lokal.
    """
    if generator_acak.random() >= peluang or tensor_chw.ndim != 3:
        return tensor_chw

    _, tinggi, lebar = tensor_chw.shape
    tinggi_hapus = generator_acak.randint(12, 26)
    lebar_hapus = generator_acak.randint(12, 26)
    y0 = generator_acak.randint(12, max(12, tinggi - tinggi_hapus - 12))
    x0 = generator_acak.randint(12, max(12, lebar - lebar_hapus - 12))

    hasil = tensor_chw.clone()
    hasil[:, y0 : y0 + tinggi_hapus, x0 : x0 + lebar_hapus] = 0.0
    return hasil


def muat_sampel_wajah_ke_chw(
    path_file_npy: str | Path,
    aktifkan_augmentasi_online: bool = False,
    generator_acak: random.Random | None = None,
) -> torch.Tensor:
    """
    Memuat satu sampel wajah menjadi tensor CHW [3, 160, 160]:
    - Saat evaluasi/validasi (aktifkan_augmentasi_online=False): memuat tensor .npy bersih secara deterministik.
    - Saat training (aktifkan_augmentasi_online=True): mengambil citra RGB 160x160 asli dari preview,
      menerapkan augmentasi stokastik on-the-fly, menormalisasi dengan CLAHE + Z-score standar,
      lalu menerapkan random erasing ringan.
    """
    if not aktifkan_augmentasi_online or generator_acak is None:
        return muat_tensor_npy_ke_chw(path_file_npy)

    citra_rgb = temukan_citra_rgb_160_dari_path_npy(path_file_npy)
    if citra_rgb is not None:
        citra_aug = terapkan_augmentasi_stokastik_rgb_sebelum_normalisasi(citra_rgb, generator_acak)
        array_norm = normalisasi_piksel_standar(citra_aug)
        tensor_chw = torch.from_numpy(array_norm).permute(2, 0, 1).float()
        return terapkan_random_erasing_tensor_chw(tensor_chw, generator_acak, peluang=0.30)

    # Fallback apabila yang tersedia hanya tensor .npy (misalnya pada pengujian unit sintetis)
    tensor_chw = muat_tensor_npy_ke_chw(path_file_npy)
    if generator_acak.random() < 0.50:
        tensor_chw = torch.flip(tensor_chw, dims=[2])
    return terapkan_random_erasing_tensor_chw(tensor_chw, generator_acak, peluang=0.25)


def hitung_model_signature_file(path_file_bobot: Path) -> str:
    """
    Menghitung fingerprint SHA-256 lengkap (64 karakter heksadesimal) dari file bobot .pth final di disk
    sebagai identitas unik checkpoint untuk memvalidasi sinkronisasi terhadap gallery .npy.
    """
    if not path_file_bobot.exists():
        return ""
    penghitung_sha = hashlib.sha256()
    with open(path_file_bobot, "rb") as file_baca:
        for potongan in iter(lambda: file_baca.read(65536), b""):
            penghitung_sha.update(potongan)
    return penghitung_sha.hexdigest()


def _pilih_dua_indeks_negatif_semihard_dan_moderat(
    jarak_ke_negatif: torch.Tensor,
    kandidat_negatif: torch.Tensor,
    nilai_d_pos_1: float,
    nilai_d_pos_2: float,
    batas_margin: float,
) -> tuple[int, int]:
    """
    Memilih 2 indeks negatif berdasarkan prinsip Semi-Hard & Moderately-Hard Negative Mining (FaceNet, Schroff et al.):
    - Pasangan 1: mengutamakan negatif Semi-Hard (d_pos < d_neg < d_pos + margin). Apabila belum ada yang berada
      di zona semi-hard, memilih negatif terdekat ke-2 (moderately-hard) agar gradien tidak dimonopoli 1 outlier ekstrem.
    - Pasangan 2: mengutamakan negatif Semi-Hard untuk positif ke-2, atau negatif terdekat yang melanggar margin.
    """
    urutan_neg = torch.argsort(jarak_ke_negatif, descending=False)
    indeks_moderat = min(1, len(urutan_neg) - 1)

    masker_sh_1 = (jarak_ke_negatif > nilai_d_pos_1) & (jarak_ke_negatif < (nilai_d_pos_1 + float(batas_margin)))
    if masker_sh_1.any():
        kandidat_sh_1 = kandidat_negatif[masker_sh_1]
        jarak_sh_1 = jarak_ke_negatif[masker_sh_1]
        idx_neg_1 = int(kandidat_sh_1[int(torch.argmin(jarak_sh_1).item())].item())
    else:
        idx_neg_1 = int(kandidat_negatif[int(urutan_neg[indeks_moderat].item())].item())

    masker_sh_2 = (jarak_ke_negatif > nilai_d_pos_2) & (jarak_ke_negatif < (nilai_d_pos_2 + float(batas_margin)))
    if masker_sh_2.any():
        kandidat_sh_2 = kandidat_negatif[masker_sh_2]
        jarak_sh_2 = jarak_ke_negatif[masker_sh_2]
        urutan_sh_2 = torch.argsort(jarak_sh_2, descending=False)
        pilihan_sh_2 = int(urutan_sh_2[min(1, len(urutan_sh_2) - 1)].item())
        idx_neg_2 = int(kandidat_sh_2[pilihan_sh_2].item())
    else:
        # Menghindari pasangan kolaps ekstrem (< 0.05) bila terdapat kandidat lain
        jarak_terdekat_0 = float(jarak_ke_negatif[int(urutan_neg[0].item())].item())
        if jarak_terdekat_0 > 0.08 or len(urutan_neg) == 1:
            idx_neg_2 = int(kandidat_negatif[int(urutan_neg[0].item())].item())
        else:
            idx_neg_2 = int(kandidat_negatif[int(urutan_neg[min(2, len(urutan_neg) - 1)].item())].item())

    return idx_neg_1, idx_neg_2


def tambang_triplet_online_dua_jalur(
    vektor_batch: torch.Tensor,
    label_batch: torch.Tensor,
    fungsi_loss_triplet_aktor: FungsiTripletMarginLoss,
    fungsi_loss_triplet_random: FungsiTripletMarginLoss,
    batas_margin_aktor: float = konfig.BATAS_MARGIN_TRIPLET_LOSS,
    batas_margin_random: float = konfig.BATAS_MARGIN_TRIPLET_RANDOM,
    fungsi_loss_triplet_identitas_random: FungsiTripletMarginLoss | None = None,
    batas_margin_identitas_random: float = konfig.BATAS_MARGIN_TRIPLET_IDENTITAS_RANDOM,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Menjalankan Online Triplet Mining murni berbasis FungsiTripletMarginLoss tanpa loss tambahan luar-scope:
    1. Jalur Antar-Aktor (0 <= label < 1000):
       - Anchor = Aktor A, Positive = Aktor A (foto berbeda), Negative = 6 Aktor Target Lainnya (Semi-Hard + Moderately-Hard).
    2. Jalur Open-Set Random (label >= 1000):
       - Anchor = Aktor A, Positive = Aktor A (foto berbeda), Negative = Wajah Orang Random (Semi-Hard + Moderately-Hard).
    3. Jalur Multi-Identitas Non-Aktor (aktif otomatis saat sampel orang_random memiliki >= 2 view augmentasi):
       - Anchor = Orang Random R (view 1), Positive = Orang Random R (view 2), Negative = Identitas Lain (Random R' != R atau Aktor).
       - Mencegah seluruh ruang embedding 512-D kolaps menjadi hanya 6 dimensi (7 aktor + 1 titik unknown).
    """
    matriks_jarak = torch.cdist(vektor_batch, vektor_batch, p=2.0)
    indeks_aktor = torch.where((label_batch >= 0) & (label_batch < 1000))[0]
    indeks_random = torch.where((label_batch >= 1000) | (label_batch < 0))[0]

    daftar_anchor_aktor_idx: list[int] = []
    daftar_pos_aktor_idx: list[int] = []
    daftar_neg_aktor_idx: list[int] = []

    daftar_anchor_rand_idx: list[int] = []
    daftar_pos_rand_idx: list[int] = []
    daftar_neg_rand_idx: list[int] = []

    daftar_anchor_id_rand_idx: list[int] = []
    daftar_pos_id_rand_idx: list[int] = []
    daftar_neg_id_rand_idx: list[int] = []

    jumlah_anchor_valid = 0
    jumlah_anchor_ketat_benar = 0
    akumulasi_d_pos = 0.0
    akumulasi_d_neg_aktor = 0.0
    akumulasi_d_neg_random = 0.0

    for idx_a_tensor in indeks_aktor:
        idx_a = int(idx_a_tensor.item())
        label_a = int(label_batch[idx_a].item())

        masker_pos = label_batch == label_a
        masker_pos[idx_a] = False
        kandidat_pos = torch.where(masker_pos)[0]
        if kandidat_pos.numel() == 0:
            continue

        jarak_ke_pos = matriks_jarak[idx_a, kandidat_pos]
        urutan_pos = torch.argsort(jarak_ke_pos, descending=True)
        idx_p_utama = int(kandidat_pos[int(urutan_pos[0].item())].item())
        nilai_d_pos_utama = float(jarak_ke_pos[int(urutan_pos[0].item())].item())

        idx_p_kedua = int(kandidat_pos[int(urutan_pos[min(1, len(urutan_pos) - 1)].item())].item())
        nilai_d_pos_kedua = float(jarak_ke_pos[int(urutan_pos[min(1, len(urutan_pos) - 1)].item())].item())

        # JALUR 1: Negatif Antar-Aktor (Semi-Hard & Moderately-Hard dari 6 aktor lainnya)
        masker_neg_aktor = (label_batch >= 0) & (label_batch < 1000) & (label_batch != label_a)
        kandidat_neg_aktor = torch.where(masker_neg_aktor)[0]
        nilai_d_neg_aktor_terdekat = float("inf")

        if kandidat_neg_aktor.numel() > 0:
            jarak_ke_neg_aktor = matriks_jarak[idx_a, kandidat_neg_aktor]
            nilai_d_neg_aktor_terdekat = float(torch.min(jarak_ke_neg_aktor).item())
            idx_n_aktor_1, idx_n_aktor_2 = _pilih_dua_indeks_negatif_semihard_dan_moderat(
                jarak_ke_neg_aktor,
                kandidat_neg_aktor,
                nilai_d_pos_utama,
                nilai_d_pos_kedua,
                batas_margin_aktor,
            )
            daftar_anchor_aktor_idx.extend([idx_a, idx_a])
            daftar_pos_aktor_idx.extend([idx_p_utama, idx_p_kedua])
            daftar_neg_aktor_idx.extend([idx_n_aktor_1, idx_n_aktor_2])

        # JALUR 2: Negatif Open-Set Random (Semi-Hard & Moderately-Hard dari sampel orang_random)
        nilai_d_neg_rand_terdekat = float("inf")
        if indeks_random.numel() > 0:
            jarak_ke_random = matriks_jarak[idx_a, indeks_random]
            nilai_d_neg_rand_terdekat = float(torch.min(jarak_ke_random).item())
            idx_n_rand_1, idx_n_rand_2 = _pilih_dua_indeks_negatif_semihard_dan_moderat(
                jarak_ke_random,
                indeks_random,
                nilai_d_pos_utama,
                nilai_d_pos_kedua,
                batas_margin_random,
            )
            daftar_anchor_rand_idx.extend([idx_a, idx_a])
            daftar_pos_rand_idx.extend([idx_p_utama, idx_p_kedua])
            daftar_neg_rand_idx.extend([idx_n_rand_1, idx_n_rand_2])

        if kandidat_neg_aktor.numel() > 0 or indeks_random.numel() > 0:
            jumlah_anchor_valid += 1
            akumulasi_d_pos += nilai_d_pos_utama
            d_neg_efektif = min(nilai_d_neg_aktor_terdekat, nilai_d_neg_rand_terdekat)
            akumulasi_d_neg_aktor += (
                nilai_d_neg_aktor_terdekat if nilai_d_neg_aktor_terdekat != float("inf") else d_neg_efektif
            )
            akumulasi_d_neg_random += (
                nilai_d_neg_rand_terdekat if nilai_d_neg_rand_terdekat != float("inf") else d_neg_efektif
            )
            if nilai_d_pos_utama < d_neg_efektif:
                jumlah_anchor_ketat_benar += 1

    # JALUR 3: Pasangan Positif Multi-Identitas dari Orang Random (hanya bila tiap random punya >= 2 view berbeda)
    for idx_r_tensor in indeks_random:
        idx_r = int(idx_r_tensor.item())
        label_r = int(label_batch[idx_r].item())
        if label_r < 1000:
            continue
        masker_pos_r = label_batch == label_r
        masker_pos_r[idx_r] = False
        kandidat_pos_r = torch.where(masker_pos_r)[0]
        if kandidat_pos_r.numel() == 0:
            continue

        jarak_pos_r = matriks_jarak[idx_r, kandidat_pos_r]
        idx_pos_r = int(kandidat_pos_r[int(torch.argmax(jarak_pos_r).item())].item())
        d_pos_r = float(torch.max(jarak_pos_r).item())

        kandidat_neg_r = torch.where(label_batch != label_r)[0]
        if kandidat_neg_r.numel() == 0:
            continue
        jarak_neg_r = matriks_jarak[idx_r, kandidat_neg_r]
        idx_neg_r_1, _ = _pilih_dua_indeks_negatif_semihard_dan_moderat(
            jarak_neg_r,
            kandidat_neg_r,
            d_pos_r,
            d_pos_r,
            batas_margin_identitas_random,
        )
        daftar_anchor_id_rand_idx.append(idx_r)
        daftar_pos_id_rand_idx.append(idx_pos_r)
        daftar_neg_id_rand_idx.append(idx_neg_r_1)

    nol_tensor = vektor_batch.new_tensor(0.0)
    if not daftar_anchor_aktor_idx and not daftar_anchor_rand_idx and not daftar_anchor_id_rand_idx:
        return nol_tensor, nol_tensor, {
            "rata_jarak_positif": 0.0,
            "rata_jarak_negatif": 0.0,
            "rata_jarak_random": 0.0,
            "persentase_jarak_benar": 0.0,
            "jumlah_triplet": 0,
            "jumlah_triplet_aktor": 0,
            "jumlah_triplet_random": 0,
            "jumlah_triplet_identitas_random": 0,
            "loss_identitas_random_tensor": nol_tensor,
        }

    if daftar_anchor_aktor_idx:
        loss_triplet_aktor, stat_aktor = fungsi_loss_triplet_aktor(
            vektor_batch[daftar_anchor_aktor_idx],
            vektor_batch[daftar_pos_aktor_idx],
            vektor_batch[daftar_neg_aktor_idx],
        )
    else:
        loss_triplet_aktor = nol_tensor
        stat_aktor = {"rata_jarak_negatif": 0.0, "persentase_jarak_benar": 0.0}

    if daftar_anchor_rand_idx:
        loss_triplet_random, _ = fungsi_loss_triplet_random(
            vektor_batch[daftar_anchor_rand_idx],
            vektor_batch[daftar_pos_rand_idx],
            vektor_batch[daftar_neg_rand_idx],
        )
        rata_jarak_random = round(akumulasi_d_neg_random / max(1, jumlah_anchor_valid), 4)
    else:
        loss_triplet_random = nol_tensor
        rata_jarak_random = round(akumulasi_d_neg_aktor / max(1, jumlah_anchor_valid), 4)

    if daftar_anchor_id_rand_idx:
        fn_id_rand = fungsi_loss_triplet_identitas_random or FungsiTripletMarginLoss(
            batas_margin=batas_margin_identitas_random
        )
        loss_identitas_random, _ = fn_id_rand(
            vektor_batch[daftar_anchor_id_rand_idx],
            vektor_batch[daftar_pos_id_rand_idx],
            vektor_batch[daftar_neg_id_rand_idx],
        )
    else:
        loss_identitas_random = nol_tensor

    akurasi_triplet = (
        round((jumlah_anchor_ketat_benar / float(jumlah_anchor_valid)) * 100.0, 2)
        if jumlah_anchor_valid > 0
        else float(stat_aktor["persentase_jarak_benar"])
    )

    statistik_gabungan = {
        "rata_jarak_positif": round(akumulasi_d_pos / max(1, jumlah_anchor_valid), 4),
        "rata_jarak_negatif": round(akumulasi_d_neg_aktor / max(1, jumlah_anchor_valid), 4),
        "rata_jarak_random": rata_jarak_random,
        "persentase_jarak_benar": akurasi_triplet,
        "jumlah_triplet": len(daftar_anchor_aktor_idx) + len(daftar_anchor_rand_idx) + len(daftar_anchor_id_rand_idx),
        "jumlah_triplet_aktor": len(daftar_anchor_aktor_idx),
        "jumlah_triplet_random": len(daftar_anchor_rand_idx),
        "jumlah_triplet_identitas_random": len(daftar_anchor_id_rand_idx),
        "loss_identitas_random_tensor": loss_identitas_random,
    }
    return loss_triplet_aktor, loss_triplet_random, statistik_gabungan


# Menyediakan alias kompatibilitas pemanggilan modul
tambang_triplet_online_semihard_dan_unknown = tambang_triplet_online_dua_jalur


def hitung_regularisasi_anti_kolaps_dimensi(
    vektor_batch: torch.Tensor,
    target_dimensi_efektif: float = konfig.TARGET_DIMENSI_EFEKTIF_BATCH_FACENET,
) -> torch.Tensor:
    """
    Menghitung penalti anti-kolaps dimensi yang terdiferensiasi berbasis Participation Ratio pada
    matriks Gram terpusat (Z @ Z^T):
        rasio_kolaps = ||Z Z^T||_F^2 / (trace(Z Z^T))^2 = 1 / dimensi_efektif_PR
    Penalti ReLU(rasio_kolaps - 1 / target_dimensi_efektif) bernilai 0 saat embedding tersebar sehat
    di >= target_dimensi_efektif sumbu ortogonal, dan aktif mencegah kolaps ruang 512-D ke 7-9 dimensi.
    """
    if vektor_batch.ndim != 2 or vektor_batch.shape[0] < 4:
        return vektor_batch.new_tensor(0.0)

    vektor_terpusat = vektor_batch - vektor_batch.mean(dim=0, keepdim=True)
    matriks_gram = torch.matmul(vektor_terpusat, vektor_terpusat.transpose(0, 1))
    total_variansi = torch.trace(matriks_gram).clamp_min(1e-6)
    norm_frobenius_kuadrat = torch.sum(matriks_gram * matriks_gram)
    rasio_kolaps = norm_frobenius_kuadrat / (total_variansi * total_variansi)

    batas_target_rasio = 1.0 / max(2.0, float(target_dimensi_efektif))
    return torch.relu(rasio_kolaps - batas_target_rasio)


def pisahkan_tensor_aktor_train_dan_val(
    manifest_preprocessing: dict,
    rasio_train: float = konfig.RASIO_SPLIT_TRAIN_FACENET,
    seed_acak: int = konfig.NILAI_SEED_ACAK,
) -> tuple[
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, list[str]]],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    """
    Membaca pembagian split ('train' 80% dan 'val' 20%) berdasarkan metadata eksplisit image_id
    pada manifest_preprocessing_wajah.json (tanpa memotong string nama file .npy).
    Memastikan:
    1. Tidak ada image_id yang menyeberang antara train dan val.
    2. Kelompok val 100% hanya menggunakan sampel_asli (bebas dari sampel_augmentasi).
    3. Kelompok train mengelompokkan variasi berdasarkan image_id agar 1 batch selalu mengambil foto sumber berbeda.
    """
    generator_acak = random.Random(seed_acak)
    peta_train_aktor: dict[str, dict[str, list[str]]] = {}
    peta_val_aktor: dict[str, dict[str, list[str]]] = {}

    data_aktor_manifest = manifest_preprocessing.get("aktor", {})
    for slug_aktor, info_aktor in sorted(data_aktor_manifest.items()):
        asli_per_id: dict[str, list[str]] = {}
        split_tersimpan_per_id: dict[str, str] = {}

        for item_asli in info_aktor.get("sampel_asli", []):
            path_npy = item_asli.get("path_tensor_npy")
            if not path_npy or not Path(path_npy).exists():
                continue
            id_gambar = str(item_asli.get("image_id", "")).strip()
            if not id_gambar:
                continue
            asli_per_id.setdefault(id_gambar, []).append(path_npy)
            nilai_split = item_asli.get("split")
            if nilai_split in {"train", "val"}:
                split_tersimpan_per_id[id_gambar] = nilai_split

        daftar_id_unik = sorted(asli_per_id.keys())
        if not daftar_id_unik:
            continue

        if len(split_tersimpan_per_id) == len(daftar_id_unik) and "train" in split_tersimpan_per_id.values():
            set_id_train = {k for k, v in split_tersimpan_per_id.items() if v == "train"}
            set_id_val = {k for k, v in split_tersimpan_per_id.items() if v == "val"}
            if not set_id_val and len(daftar_id_unik) > 2:
                set_id_val = {daftar_id_unik[-1]}
                set_id_train.discard(daftar_id_unik[-1])
        else:
            daftar_acak = list(daftar_id_unik)
            generator_acak.shuffle(daftar_acak)
            if len(daftar_acak) <= 2:
                set_id_train = set(daftar_acak)
                set_id_val = set(daftar_acak)
            else:
                batas_train = max(2, int(round(len(daftar_acak) * float(rasio_train))))
                if batas_train >= len(daftar_acak) - 1:
                    batas_train = max(1, len(daftar_acak) - 2)
                set_id_train = set(daftar_acak[:batas_train])
                set_id_val = set(daftar_acak[batas_train:])

        kelompok_train_slug: dict[str, list[str]] = {
            id_g: list(asli_per_id[id_g]) for id_g in sorted(set_id_train) if id_g in asli_per_id
        }
        kelompok_val_slug: dict[str, list[str]] = {
            id_g: list(asli_per_id[id_g]) for id_g in sorted(set_id_val) if id_g in asli_per_id
        }

        for item_aug in info_aktor.get("sampel_augmentasi", []):
            path_npy_aug = item_aug.get("path_tensor_npy")
            if not path_npy_aug or not Path(path_npy_aug).exists():
                continue
            id_gambar_aug = str(item_aug.get("image_id", "")).strip()
            if id_gambar_aug in kelompok_train_slug and id_gambar_aug not in set_id_val:
                kelompok_train_slug[id_gambar_aug].append(path_npy_aug)

        peta_train_aktor[slug_aktor] = kelompok_train_slug
        peta_val_aktor[slug_aktor] = kelompok_val_slug

    peta_random_train: dict[str, list[str]] = {}
    peta_random_val: dict[str, list[str]] = {}
    semua_item_random: list[tuple[str, str, str | None]] = []

    for item_rand in manifest_preprocessing.get("orang_random", []):
        path_npy_rand = item_rand.get("path_tensor_npy")
        if not path_npy_rand or not Path(path_npy_rand).exists():
            continue
        id_orang = str(item_rand.get("id_orang") or f"tunggal_{Path(path_npy_rand).stem}")
        split_rand = item_rand.get("split") if item_rand.get("split") in {"train", "val"} else None
        semua_item_random.append((id_orang, path_npy_rand, split_rand))

    if semua_item_random and all(item[2] in {"train", "val"} for item in semua_item_random):
        for id_orang, path_npy_rand, split_rand in semua_item_random:
            if split_rand == "train":
                peta_random_train.setdefault(id_orang, []).append(path_npy_rand)
            else:
                peta_random_val.setdefault(id_orang, []).append(path_npy_rand)
    else:
        kelompok_random_per_orang: dict[str, list[str]] = {}
        for id_orang, path_npy_rand, _ in semua_item_random:
            kelompok_random_per_orang.setdefault(id_orang, []).append(path_npy_rand)
        daftar_id_orang = sorted(kelompok_random_per_orang.keys())
        generator_acak.shuffle(daftar_id_orang)
        if len(daftar_id_orang) >= 2:
            batas_rand = max(1, int(round(len(daftar_id_orang) * float(rasio_train))))
            if batas_rand >= len(daftar_id_orang):
                batas_rand = len(daftar_id_orang) - 1
            for key_r in daftar_id_orang[:batas_rand]:
                peta_random_train[key_r] = kelompok_random_per_orang[key_r]
            for key_r in daftar_id_orang[batas_rand:]:
                peta_random_val[key_r] = kelompok_random_per_orang[key_r]
        else:
            peta_random_train = dict(kelompok_random_per_orang)
            peta_random_val = dict(kelompok_random_per_orang)

    return peta_train_aktor, peta_val_aktor, peta_random_train, peta_random_val


class AntreanShuffleBatchPK:
    """
    Mengelola antrean pengacakan tanpa pengembalian per siklus (epoch-level shuffle queue)
    untuk setiap aktor dan sampel orang random agar:
    1. Foto aktor diambil merata sebelum diulang kembali pada siklus berikutnya.
    2. Di dalam satu batch yang sama tidak pernah ada duplikasi image_id (baik saat train maupun val).
    """

    def __init__(
        self,
        peta_sampel_aktor: dict[str, dict[str, list[str]] | list[str]],
        daftar_random: dict[str, list[str]] | list[str],
        kunci_random_prioritas: set[str] | list[str] | None = None,
        rasio_random_prioritas: float = 0.50,
    ):
        self.kelompok_per_aktor: dict[str, dict[str, list[str]]] = {}
        for slug, isi in peta_sampel_aktor.items():
            if isinstance(isi, dict):
                self.kelompok_per_aktor[slug] = {k: list(v) for k, v in isi.items() if v}
            else:
                self.kelompok_per_aktor[slug] = {Path(p).stem: [p] for p in isi}

        if isinstance(daftar_random, dict):
            self.peta_orang_random: dict[str, list[str]] = {k: list(v) for k, v in daftar_random.items() if v}
        else:
            self.peta_orang_random = {f"tunggal_{i}": [p] for i, p in enumerate(daftar_random)}

        set_prio_input = set(kunci_random_prioritas or [])
        self.kunci_random_prioritas: list[str] = sorted(
            [k for k in self.peta_orang_random.keys() if k in set_prio_input]
        )
        self.kunci_random_umum: list[str] = sorted(
            [k for k in self.peta_orang_random.keys() if k not in set_prio_input]
        )
        self.rasio_random_prioritas = float(rasio_random_prioritas)

        self.antrean_kunci_aktor: dict[str, list[str]] = {}
        self.antrean_kunci_random: list[str] = []
        self.antrean_kunci_random_prioritas: list[str] = []
        self.antrean_kunci_random_umum: list[str] = []

    def perbarui_kunci_random_prioritas(
        self,
        kunci_baru: set[str] | list[str],
        rasio_prioritas: float | None = None,
    ):
        """
        Memperbarui daftar kunci sampel orang_random prioritas (hard negative khusus subset train)
        secara dinamis antar-epoch. Hanya menerima kunci yang terdaftar di peta_orang_random (train-only).
        """
        set_prio_valid = {k for k in (kunci_baru or []) if k in self.peta_orang_random}
        self.kunci_random_prioritas = sorted(set_prio_valid)
        self.kunci_random_umum = sorted(
            [k for k in self.peta_orang_random.keys() if k not in set_prio_valid]
        )
        if rasio_prioritas is not None:
            self.rasio_random_prioritas = float(rasio_prioritas)
        self.antrean_kunci_random_prioritas.clear()
        self.antrean_kunci_random_umum.clear()

    def ambil_k_kunci_unik_aktor(
        self,
        slug_aktor: str,
        jumlah_k: int,
        generator_acak: random.Random,
    ) -> list[str]:
        """
        Mengambil maksimal jumlah_k image_id berbeda untuk satu aktor dari shuffle queue
        tanpa pernah menduplikasi image_id yang sama di dalam satu batch.
        """
        semua_kunci = sorted(self.kelompok_per_aktor.get(slug_aktor, {}).keys())
        if not semua_kunci:
            return []

        target_ambil = min(int(jumlah_k), len(semua_kunci))
        antrean = self.antrean_kunci_aktor.setdefault(slug_aktor, [])

        terpilih: list[str] = []
        set_terpilih: set[str] = set()

        while len(terpilih) < target_ambil:
            if not antrean:
                siklus_baru = [k for k in semua_kunci if k not in set_terpilih]
                if not siklus_baru:
                    break
                generator_acak.shuffle(siklus_baru)
                antrean.extend(siklus_baru)

            kandidat = antrean.pop(0)
            if kandidat not in set_terpilih:
                terpilih.append(kandidat)
                set_terpilih.add(kandidat)

        return terpilih

    def _ambil_dari_subantrean(
        self,
        semua_kunci: list[str],
        antrean_aktif: list[str],
        target_jumlah: int,
        set_sudah_dipilih: set[str],
        generator_acak: random.Random,
    ) -> list[str]:
        terpilih: list[str] = []
        target_aman = min(int(target_jumlah), len([k for k in semua_kunci if k not in set_sudah_dipilih]))
        while len(terpilih) < target_aman:
            if not antrean_aktif:
                siklus_baru = [k for k in semua_kunci if k not in set_sudah_dipilih]
                if not siklus_baru:
                    break
                generator_acak.shuffle(siklus_baru)
                antrean_aktif.extend(siklus_baru)
            kandidat = antrean_aktif.pop(0)
            if kandidat not in set_sudah_dipilih:
                terpilih.append(kandidat)
                set_sudah_dipilih.add(kandidat)
        return terpilih

    def ambil_m_kunci_unik_random(
        self,
        jumlah_m: int,
        generator_acak: random.Random,
    ) -> list[str]:
        """
        Mengambil jumlah_m sampel orang random unik dari shuffle queue.
        Apabila tersedia sampel negatif satu-domain (kunci_random_prioritas), membagi kuota secara
        terstratifikasi (50% satu-domain + 50% umum) agar foto negatif satu-domain tidak tenggelam.
        """
        semua_kunci_rand = sorted(self.peta_orang_random.keys())
        if not semua_kunci_rand or jumlah_m <= 0:
            return []

        target_m = min(int(jumlah_m), len(semua_kunci_rand))
        set_terpilih: set[str] = set()

        if self.kunci_random_prioritas:
            target_prio = min(
                len(self.kunci_random_prioritas),
                max(1, int(round(target_m * self.rasio_random_prioritas))),
            )
            terpilih_prio = self._ambil_dari_subantrean(
                self.kunci_random_prioritas,
                self.antrean_kunci_random_prioritas,
                target_prio,
                set_terpilih,
                generator_acak,
            )
            sisa_umum = target_m - len(terpilih_prio)
            terpilih_umum = self._ambil_dari_subantrean(
                self.kunci_random_umum,
                self.antrean_kunci_random_umum,
                sisa_umum,
                set_terpilih,
                generator_acak,
            )
            gabungan = terpilih_prio + terpilih_umum
            if len(gabungan) < target_m:
                gabungan.extend(
                    self._ambil_dari_subantrean(
                        semua_kunci_rand,
                        self.antrean_kunci_random,
                        target_m - len(gabungan),
                        set_terpilih,
                        generator_acak,
                    )
                )
            return gabungan

        return self._ambil_dari_subantrean(
            semua_kunci_rand,
            self.antrean_kunci_random,
            target_m,
            set_terpilih,
            generator_acak,
        )


def bentuk_satu_batch_pk_dan_random(
    peta_sampel_aktor: dict[str, dict[str, list[str]] | list[str]],
    daftar_slug_terurut: list[str],
    daftar_random: dict[str, list[str]] | list[str],
    jumlah_foto_per_aktor: int,
    jumlah_individu_random: int,
    generator_acak: random.Random,
    antrean_shuffle: AntreanShuffleBatchPK | None = None,
    jumlah_view_per_random: int = 1,
    aktifkan_augmentasi_online: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """
    Menyusun satu batch PK + Random murni dari citra wajah asli (tanpa sampel sintetis Chimera/kacamata):
    - K citra wajah dari K image_id BERBEDA untuk setiap aktor terdaftar (label 0 .. P-1).
      Apabila suatu aktor memiliki foto unik < K, hanya mengambil sejumlah foto unik yang tersedia tanpa duplikasi.
    - M individu orang random unik (label 1000 .. 1000+M-1). Apabila jumlah_view_per_random >= 2 dan
      aktifkan_augmentasi_online=True, setiap orang random dibuatkan view augmentasi berbeda sehingga ikut
      membentuk pasangan (Anchor, Positive) tersendiri untuk mencegah dimensional collapse.
    """
    if antrean_shuffle is None:
        antrean_shuffle = AntreanShuffleBatchPK(peta_sampel_aktor, daftar_random)

    daftar_tensor: list[torch.Tensor] = []
    daftar_label: list[int] = []
    daftar_id_gambar_batch: list[str] = []

    for id_kelas, slug_aktor in enumerate(daftar_slug_terurut):
        kelompok_foto_asli = antrean_shuffle.kelompok_per_aktor.get(slug_aktor, {})
        if not kelompok_foto_asli:
            continue

        kunci_terpilih = antrean_shuffle.ambil_k_kunci_unik_aktor(
            slug_aktor=slug_aktor,
            jumlah_k=jumlah_foto_per_aktor,
            generator_acak=generator_acak,
        )

        for kunci_id in kunci_terpilih:
            # Saat augmentasi online aktif, utamakan path pertama (_asli.npy) agar variasi diambil langsung dari citra sumber
            path_npy = (
                kelompok_foto_asli[kunci_id][0]
                if aktifkan_augmentasi_online
                else generator_acak.choice(kelompok_foto_asli[kunci_id])
            )
            tensor_wajah = muat_sampel_wajah_ke_chw(
                path_npy,
                aktifkan_augmentasi_online=aktifkan_augmentasi_online,
                generator_acak=generator_acak,
            )
            daftar_tensor.append(tensor_wajah)
            daftar_label.append(id_kelas)
            daftar_id_gambar_batch.append(f"{slug_aktor}:{kunci_id}")

    kunci_random_terpilih = antrean_shuffle.ambil_m_kunci_unik_random(
        jumlah_m=jumlah_individu_random,
        generator_acak=generator_acak,
    )
    jumlah_view_rand = max(1, int(jumlah_view_per_random))
    for idx_rand, key_orang in enumerate(kunci_random_terpilih):
        daftar_foto_orang = antrean_shuffle.peta_orang_random[key_orang]
        path_rand = generator_acak.choice(daftar_foto_orang)
        id_identitas_random = 1000 + idx_rand
        for idx_view in range(jumlah_view_rand):
            tensor_rand = muat_sampel_wajah_ke_chw(
                path_rand,
                aktifkan_augmentasi_online=aktifkan_augmentasi_online or (jumlah_view_rand > 1),
                generator_acak=generator_acak,
            )
            daftar_tensor.append(tensor_rand)
            daftar_label.append(id_identitas_random)
            sufiks_view = f":v{idx_view + 1}" if jumlah_view_rand > 1 else ""
            daftar_id_gambar_batch.append(f"random:{key_orang}{sufiks_view}")

    tensor_batch = torch.stack(daftar_tensor, dim=0)
    label_batch = torch.tensor(daftar_label, dtype=torch.long)
    return tensor_batch, label_batch, daftar_id_gambar_batch


def hitung_dimensi_efektif_svd(kumpulan_vektor: list[np.ndarray]) -> dict:
    """
    Menganalisis sebaran varians ruang vektor embedding secara diagnostik menggunakan SVD
    untuk memantau jumlah dimensi efektif (95% varians) tanpa dimasukkan ke dalam backward loss.
    """
    if len(kumpulan_vektor) < 4:
        return {"dimensi_efektif_95_persen": 0, "rasio_variansi_top3": 0.0}

    matriks = np.stack(kumpulan_vektor, axis=0).astype(np.float32)
    matriks_pusat = matriks - np.mean(matriks, axis=0, keepdims=True)
    _, nilai_singular, _ = np.linalg.svd(matriks_pusat, full_matrices=False)
    total_variansi = float(np.sum(nilai_singular ** 2))
    if total_variansi <= 1e-12:
        return {"dimensi_efektif_95_persen": 0, "rasio_variansi_top3": 1.0}

    rasio_variansi = (nilai_singular ** 2) / total_variansi
    kumulatif = np.cumsum(rasio_variansi)
    dimensi_95 = int(np.searchsorted(kumulatif, 0.95) + 1)
    top3 = float(np.sum(rasio_variansi[:3]))
    return {
        "dimensi_efektif_95_persen": dimensi_95,
        "rasio_variansi_top3": round(top3, 4),
    }


def kalibrasi_statistik_batchnorm_bersih(
    model_facenet: JaringanFaceNet,
    daftar_array_hwc_bersih: list[np.ndarray],
    objek_device_gpu: torch.device,
    ukuran_batch_bn: int = 64,
):
    """
    Menyelaraskan statistik running_mean dan running_var seluruh lapisan BatchNorm menggunakan
    citra wajah train bersih (tanpa distorsi augmentasi online) beserta pasangan flip horizontalnya,
    sementara Dropout tetap dimatikan, sehingga mode eval() pada Tahap 03/04 dan kamera live presisi.
    """
    if len(daftar_array_hwc_bersih) < 8:
        return

    daftar_tensor_kalibrasi: list[torch.Tensor] = []
    for arr_hwc in daftar_array_hwc_bersih:
        arr_asli = np.ascontiguousarray(arr_hwc, dtype=np.float32)
        arr_flip = np.ascontiguousarray(arr_asli[:, ::-1, :])
        daftar_tensor_kalibrasi.append(torch.from_numpy(arr_asli).permute(2, 0, 1).float())
        daftar_tensor_kalibrasi.append(torch.from_numpy(arr_flip).permute(2, 0, 1).float())

    indeks_acak = list(range(len(daftar_tensor_kalibrasi)))
    random.Random(konfig.NILAI_SEED_ACAK + 31337).shuffle(indeks_acak)
    tensor_semua = torch.stack([daftar_tensor_kalibrasi[i] for i in indeks_acak], dim=0)

    model_facenet.eval()
    modul_bn: list[nn.modules.batchnorm._BatchNorm] = []
    momentum_asli: list[float | None] = []
    for modul in model_facenet.modules():
        if isinstance(modul, (nn.BatchNorm1d, nn.BatchNorm2d)):
            modul_bn.append(modul)
            momentum_asli.append(modul.momentum)
            modul.reset_running_stats()
            modul.momentum = None
            modul.train(True)

    with torch.no_grad():
        for awal in range(0, len(tensor_semua), ukuran_batch_bn):
            potongan = tensor_semua[awal : awal + ukuran_batch_bn]
            if len(potongan) < 4:
                continue
            _ = model_facenet(potongan.to(objek_device_gpu))

    for modul, mom in zip(modul_bn, momentum_asli):
        modul.momentum = mom
        modul.eval()
    model_facenet.eval()


def _ekstrak_daftar_embedding_bersih(
    daftar_array_hwc: list[np.ndarray],
    model_facenet: JaringanFaceNet,
    ukuran_potongan: int = 64,
) -> list[np.ndarray]:
    hasil: list[np.ndarray] = []
    for awal in range(0, len(daftar_array_hwc), ukuran_potongan):
        bagian = daftar_array_hwc[awal : awal + ukuran_potongan]
        hasil.extend(
            ekstrak_batch_embedding_wajah_tahan_tolehan(
                bagian,
                model_facenet_aktif=model_facenet,
                sudah_ternormalisasi=True,
            )
        )
    return hasil


def pilih_kunci_hard_negative_train_saja(
    model_facenet: JaringanFaceNet,
    peta_gallery_train_hwc: dict[str, list[np.ndarray]],
    peta_random_train_hwc: dict[str, np.ndarray],
    rasio_hard_negative: float = 0.30,
) -> set[str]:
    """
    Menghitung subset hard negative secara eksklusif pada data latih (random_train) terhadap 7 centroid
    aktor latih tanpa pernah membaca atau menyentuh data validasi (bebas data leakage).
    Mengembalikan ~30% kunci random_train yang jarak Euclidean-nya paling dekat ke salah satu centroid aktor.
    """
    if not peta_gallery_train_hwc or not peta_random_train_hwc:
        return set()

    model_facenet.eval()
    daftar_centroid_aktor: list[np.ndarray] = []
    for slug in sorted(peta_gallery_train_hwc.keys()):
        daftar_arr = peta_gallery_train_hwc[slug]
        if not daftar_arr:
            continue
        vektor_slug = _ekstrak_daftar_embedding_bersih(daftar_arr, model_facenet)
        if vektor_slug:
            daftar_centroid_aktor.append(bentuk_centroid_tahan_outlier(vektor_slug))

    if not daftar_centroid_aktor:
        return set()

    matriks_centroid = np.stack(daftar_centroid_aktor, axis=0).astype(np.float32)
    daftar_kunci_rand = sorted(peta_random_train_hwc.keys())
    vektor_rand_train = _ekstrak_daftar_embedding_bersih(
        [peta_random_train_hwc[k] for k in daftar_kunci_rand],
        model_facenet,
    )

    skor_jarak_min: list[tuple[float, str]] = []
    for kunci_r, vec_r in zip(daftar_kunci_rand, vektor_rand_train):
        jarak_ke_semua_centroid = np.linalg.norm(matriks_centroid - vec_r[None, :], axis=1)
        skor_jarak_min.append((float(np.min(jarak_ke_semua_centroid)), kunci_r))

    skor_jarak_min.sort(key=lambda item: item[0])
    jumlah_pilih = max(1, int(round(len(skor_jarak_min) * float(rasio_hard_negative))))
    return {kunci_r for _, kunci_r in skor_jarak_min[:jumlah_pilih]}


def evaluasi_pemisahan_validasi_nyata(
    model_facenet: JaringanFaceNet,
    peta_gallery_train_hwc: dict[str, list[np.ndarray]],
    daftar_probe_aktor_val: list[tuple[str, np.ndarray]],
    daftar_probe_random_val: list[np.ndarray],
) -> dict:
    """
    Mengukur kemampuan generalisasi open-set sebenarnya di akhir setiap epoch:
    mengekstrak Train Gallery (229 foto aktor) dan Validation Probe (58 foto aktor + 26 foto Unknown)
    memakai pipeline inferensi resmi (asli + flip -> Centroid+Top3 Matcher), lalu menghitung Rank-1,
    F1-Score Open-Set, Macro-F1 7 Aktor, dan gap median jarak (Unknown - Aktor) untuk seleksi checkpoint.
    """
    model_facenet.eval()
    kamus_gallery_epoch: dict[str, list[dict]] = {}
    kumpulan_semua_vektor: list[np.ndarray] = []

    for slug, daftar_arr in peta_gallery_train_hwc.items():
        nama_resmi = PETA_SLUG_AKTOR_TARGET_RESMI[slug]
        vektor_list = _ekstrak_daftar_embedding_bersih(daftar_arr, model_facenet)
        kamus_gallery_epoch[slug] = [
            {"file": f"{slug}_{idx}.npy", "embedding": vec, "full_name": nama_resmi}
            for idx, vec in enumerate(vektor_list, start=1)
        ]
        kumpulan_semua_vektor.extend(vektor_list)

    peta_centroid = {
        slug: bentuk_centroid_tahan_outlier([it["embedding"] for it in items])
        for slug, items in kamus_gallery_epoch.items()
        if items
    }

    vektor_aktor_val = _ekstrak_daftar_embedding_bersih(
        [arr for _, arr in daftar_probe_aktor_val],
        model_facenet,
    )
    vektor_random_val = _ekstrak_daftar_embedding_bersih(daftar_probe_random_val, model_facenet)
    kumpulan_semua_vektor.extend(vektor_random_val)

    cache_probe: list[tuple[str, list[dict]]] = []
    skor_aktor_top1: list[float] = []
    skor_unknown_top1: list[float] = []
    benar_rank1 = 0

    for (nama_asli, _), vec_uji in zip(daftar_probe_aktor_val, vektor_aktor_val):
        peringkat = hitung_peringkat_kandidat_aktor(
            vec_uji,
            kamus_gallery_epoch,
            jumlah_topk=JUMLAH_TOPK_MATCHER,
            peta_centroid_pratinjau=peta_centroid,
        )
        cache_probe.append((nama_asli, peringkat))
        if peringkat:
            skor_aktor_top1.append(float(peringkat[0]["match_score"]))
            if peringkat[0]["full_name"] == nama_asli:
                benar_rank1 += 1

    for vec_unk in vektor_random_val:
        peringkat_u = hitung_peringkat_kandidat_aktor(
            vec_unk,
            kamus_gallery_epoch,
            jumlah_topk=JUMLAH_TOPK_MATCHER,
            peta_centroid_pratinjau=peta_centroid,
        )
        cache_probe.append(("Tidak Dikenali", peringkat_u))
        if peringkat_u:
            skor_unknown_top1.append(float(peringkat_u[0]["match_score"]))

    rank1_val = float(benar_rank1 / max(1, len(daftar_probe_aktor_val)))
    median_aktor = float(np.median(skor_aktor_top1)) if skor_aktor_top1 else 1.0
    median_unknown = float(np.median(skor_unknown_top1)) if skor_unknown_top1 else 1.0
    gap_median = median_unknown - median_aktor

    daftar_kelas_8 = list(DAFTAR_AKTOR_TARGET_RESMI) + ["Tidak Dikenali"]
    batas_fa_ketat = max(1, int(math.floor(0.05 * max(1, len(daftar_probe_random_val)))))
    batas_fa_moderat = max(2, int(math.ceil(0.08 * max(1, len(daftar_probe_random_val)))))

    terbaik_ketat: dict | None = None
    terbaik_moderat: dict | None = None
    terbaik_umum: dict | None = None

    for idx_t in range(10, 61):
        ambang = round(idx_t * 0.02, 2)
        asli_l: list[str] = []
        pred_l: list[str] = []
        for label_asli, peringkat_p in cache_probe:
            kep = evaluasi_keputusan_kandidat_aktor(
                peringkat_p,
                batas_ambang_jarak=ambang,
                selisih_margin_terdekat=SELISIH_MARGIN_AMBIGUITAS_DEFAULT,
            )
            asli_l.append(label_asli)
            pred_l.append(kep["actor"] if kep["status"] == "known" else "Tidak Dikenali")

        met = hitung_seluruh_metrik_evaluasi(
            asli_l,
            pred_l,
            label_unknown="Tidak Dikenali",
            daftar_kelas_target=daftar_kelas_8,
        )
        skor_t = (
            (0.45 * float(met["f1_score"]))
            + (0.30 * float(met["macro_f1_aktor"]))
            + (0.25 * float(met["specificity_unknown"]))
        )
        data_t = {
            "threshold": ambang,
            "f1_score": float(met["f1_score"]),
            "macro_f1_aktor": float(met["macro_f1_aktor"]),
            "recall": float(met["recall"]),
            "precision": float(met["precision"]),
            "far": float(met["far"]),
            "false_accept_unknown": int(met["false_accept_unknown"]),
            "skor_t": skor_t,
        }
        if data_t["false_accept_unknown"] <= batas_fa_ketat and data_t["recall"] >= 0.45:
            if terbaik_ketat is None or data_t["skor_t"] > terbaik_ketat["skor_t"]:
                terbaik_ketat = data_t
        if data_t["false_accept_unknown"] <= batas_fa_moderat and data_t["recall"] >= 0.35:
            if terbaik_moderat is None or data_t["skor_t"] > terbaik_moderat["skor_t"]:
                terbaik_moderat = data_t
        if terbaik_umum is None or data_t["skor_t"] > terbaik_umum["skor_t"]:
            terbaik_umum = data_t

    pilihan = terbaik_ketat or terbaik_moderat or terbaik_umum or {
        "threshold": 0.46,
        "f1_score": 0.0,
        "macro_f1_aktor": 0.0,
        "recall": 0.0,
        "precision": 0.0,
        "far": 1.0,
        "false_accept_unknown": len(daftar_probe_random_val),
        "skor_t": 0.0,
    }

    gap_terbatas = min(1.0, max(0.0, gap_median))
    p10_unknown_val = float(np.percentile(skor_unknown_top1, 10)) if skor_unknown_top1 else 1.0
    margin_aman_val = max(0.0, p10_unknown_val - float(pilihan["threshold"]))
    skor_margin_aman = min(1.0, margin_aman_val / 0.15)
    info_svd = hitung_dimensi_efektif_svd(kumpulan_semua_vektor)
    skor_kesehatan_dimensi = min(1.0, float(info_svd["dimensi_efektif_95_persen"]) / 24.0)
    skor_seleksi = round(
        (0.35 * pilihan["f1_score"])
        + (0.20 * pilihan["macro_f1_aktor"])
        + (0.17 * rank1_val)
        + (0.10 * gap_terbatas)
        + (0.10 * skor_kesehatan_dimensi)
        + (0.08 * skor_margin_aman),
        4,
    )

    return {
        "skor_seleksi_validasi": skor_seleksi,
        "rank1_val_persen": round(rank1_val * 100.0, 2),
        "val_open_set_f1_persen": round(pilihan["f1_score"] * 100.0, 2),
        "val_macro_f1_aktor_persen": round(pilihan["macro_f1_aktor"] * 100.0, 2),
        "val_recall_persen": round(pilihan["recall"] * 100.0, 2),
        "val_far_persen": round(pilihan["far"] * 100.0, 2),
        "threshold_kandidat_val": pilihan["threshold"],
        "median_skor_aktor_val": round(median_aktor, 4),
        "median_skor_unknown_val": round(median_unknown, 4),
        "gap_median_val": round(gap_median, 4),
        "margin_aman_val": round(margin_aman_val, 4),
        "info_svd": info_svd,
    }


def latih_model_facenet_triplet_loss(
    jumlah_epoch: int = konfig.JUMLAH_EPOCH_TRAINING_FACENET,
    batas_patience: int = konfig.BATAS_PATIENCE_EARLY_STOPPING_FACENET,
    jumlah_foto_per_aktor_train: int = konfig.JUMLAH_FOTO_PER_AKTOR_TRAIN,
    jumlah_foto_per_aktor_val: int = konfig.JUMLAH_FOTO_PER_AKTOR_VAL,
    jumlah_individu_random_per_batch: int = konfig.JUMLAH_INDIVIDU_RANDOM_PER_BATCH,
    jumlah_view_per_random_train: int = konfig.JUMLAH_VIEW_PER_RANDOM_TRAIN,
    langkah_train_per_epoch: int = konfig.JUMLAH_LANGKAH_TRAIN_PER_EPOCH,
    langkah_val_per_epoch: int = konfig.JUMLAH_LANGKAH_VAL_PER_EPOCH,
    laju_belajar_awal: float = konfig.LAJU_BELAJAR_AWAL_FACENET,
    batas_margin_triplet: float = konfig.BATAS_MARGIN_TRIPLET_LOSS,
    batas_margin_random: float = konfig.BATAS_MARGIN_TRIPLET_RANDOM,
    batas_margin_identitas_random: float = konfig.BATAS_MARGIN_TRIPLET_IDENTITAS_RANDOM,
    bobot_loss_random: float = konfig.BOBOT_LOSS_TRIPLET_RANDOM,
    bobot_loss_identitas_random: float = konfig.BOBOT_LOSS_TRIPLET_IDENTITAS_RANDOM,
    bobot_anti_kolaps_dimensi: float = konfig.BOBOT_REGULARISASI_ANTI_KOLAPS_DIMENSI,
    target_dimensi_efektif_batch: float = konfig.TARGET_DIMENSI_EFEKTIF_BATCH_FACENET,
    dimensi_embedding: int = konfig.DIMENSI_VEKTOR_EMBEDDING_FACENET,
) -> dict:
    """
    Melatih JaringanFaceNet Dual Spatial Pooling dari Epoch 0 di GPU RTX 4060 menggunakan:
    - Augmentasi stokastik on-the-fly sebelum normalisasi CLAHE + Z-score.
    - Pasangan positif multi-identitas (7 aktor + orang random multi-view) berbasis Triplet Margin Loss murni.
    - Semi-Hard & Moderately-Hard Negative Mining sesuai teori FaceNet.
    - Kalibrasi statistik BatchNorm bersih dan pemilihan checkpoint berbasis pemisahan validasi open-set nyata.
    """
    konfig.aktifkan_output_notebook_unlimited()
    konfig.pastikan_semua_folder_tersedia()
    path_manifest_crop = konfig.FOLDER_CROP_WAJAH_160X160 / "manifest_preprocessing_wajah.json"
    if not path_manifest_crop.exists():
        raise FileNotFoundError(
            f"Manifest preprocessing wajah belum ditemukan di: {path_manifest_crop}\n"
            "Jalankan Tahap 01 (ekstrak_dan_preprocess_wajah_dataset) terlebih dahulu."
        )

    _CACHE_CITRA_RGB_ASLI.clear()
    manifest_crop = json.loads(path_manifest_crop.read_text(encoding="utf-8"))
    preprocessing_sig = str(manifest_crop.get("preprocessing_signature") or PREPROCESSING_SIGNATURE_AKTIF)
    _, objek_device_gpu, info_perangkat_gpu = konfig.pilih_perangkat_gpu_rtx_wajib(wajib_cuda=True)

    peta_train_aktor, peta_val_aktor, random_train, random_val = pisahkan_tensor_aktor_train_dan_val(
        manifest_crop
    )
    kunci_random_satu_domain = {
        str(item_r.get("id_orang") or f"tunggal_{Path(item_r['path_tensor_npy']).stem}")
        for item_r in manifest_crop.get("orang_random", [])
        if item_r.get("kelompok_domain_negatif") == "satu_domain" and item_r.get("path_tensor_npy")
    }
    jumlah_satu_domain_train = len([k for k in random_train if k in kunci_random_satu_domain])
    jumlah_satu_domain_val = len([k for k in random_val if k in kunci_random_satu_domain])
    daftar_slug_aktor = sorted(peta_train_aktor.keys())
    if not daftar_slug_aktor:
        raise RuntimeError("Tidak ditemukan tensor wajah aktor untuk dilatih pada manifest preprocessing.")

    # Menyiapkan array HWC bersih (tanpa augmentasi) untuk kalibrasi BatchNorm dan evaluasi validasi nyata tiap epoch
    peta_gallery_train_hwc: dict[str, list[np.ndarray]] = {}
    daftar_probe_aktor_val_hwc: list[tuple[str, np.ndarray]] = []
    daftar_semua_train_bersih_hwc: list[np.ndarray] = []

    for slug in daftar_slug_aktor:
        nama_resmi = PETA_SLUG_AKTOR_TARGET_RESMI[slug]
        koleksi_train_slug: list[np.ndarray] = []
        for id_g in sorted(peta_train_aktor[slug].keys()):
            path_asli = peta_train_aktor[slug][id_g][0]
            arr_t = np.load(str(path_asli)).astype(np.float32)
            koleksi_train_slug.append(arr_t)
            daftar_semua_train_bersih_hwc.append(arr_t)
        peta_gallery_train_hwc[slug] = koleksi_train_slug

        for id_v in sorted(peta_val_aktor.get(slug, {}).keys()):
            path_val = peta_val_aktor[slug][id_v][0]
            daftar_probe_aktor_val_hwc.append((nama_resmi, np.load(str(path_val)).astype(np.float32)))

    peta_random_train_hwc: dict[str, np.ndarray] = {}
    for key_rt in sorted(random_train.keys()):
        arr_rt = np.load(str(random_train[key_rt][0])).astype(np.float32)
        peta_random_train_hwc[key_rt] = arr_rt
        daftar_semua_train_bersih_hwc.append(arr_rt)

    daftar_probe_random_val_hwc: list[np.ndarray] = [
        np.load(str(random_val[key_rv][0])).astype(np.float32) for key_rv in sorted(random_val.keys())
    ]

    jumlah_aktor_p = len(daftar_slug_aktor)
    jumlah_random_train_aktif = min(int(jumlah_individu_random_per_batch), len(random_train)) if random_train else 0
    jumlah_random_val_aktif = min(int(jumlah_individu_random_per_batch), len(random_val)) if random_val else 0
    view_rand_train = max(1, int(jumlah_view_per_random_train))
    ukuran_batch_train_aktual = (jumlah_aktor_p * int(jumlah_foto_per_aktor_train)) + (
        jumlah_random_train_aktif * view_rand_train
    )
    ukuran_batch_val_aktual = (jumlah_aktor_p * int(jumlah_foto_per_aktor_val)) + jumlah_random_val_aktif

    jaringan_facenet = JaringanFaceNet(
        dimensi_embedding=int(dimensi_embedding),
        peluang_dropout=0.25,
    ).to(objek_device_gpu)
    meta_arsitektur = jaringan_facenet.ambil_metadata_arsitektur()

    print("=" * 78)
    print("  TAHAP 02: PELATIHAN FACENET MULTI-IDENTITAS & SEMI-HARD TRIPLET LOSS (RTX 4060)")
    print("=" * 78)
    print(f"[*] Perangkat Komputasi GPU     : {info_perangkat_gpu['nama_gpu']} ({info_perangkat_gpu['vram_gb']} GB VRAM)")
    print(f"[*] Indeks Perangkat            : {info_perangkat_gpu['device_pytorch']} ({info_perangkat_gpu['catatan_task_manager']})")
    print(
        f"[*] Arsitektur & Parameter      : {meta_arsitektur['arsitektur']} (v{meta_arsitektur['checkpoint_version']}) | "
        f"{meta_arsitektur['total_parameter']:,} parameter | Dimensi = {meta_arsitektur['dimensi_embedding']}-D"
    )
    print(
        f"[*] Identitas Latih & Validasi  : {jumlah_aktor_p} aktor + {len(random_train)} identitas non-aktor train "
        f"(Satu-Domain={jumlah_satu_domain_train}) | Probe Val: {len(daftar_probe_aktor_val_hwc)} aktor + {len(daftar_probe_random_val_hwc)} unknown"
    )
    print(f"[*] Target Epoch & Patience     : Maks {jumlah_epoch} Epoch (Early Stopping Patience = {batas_patience}, Warmup = 10)")
    print(
        f"[*] Komposisi Batch PK + Random : Train = ({jumlah_aktor_p}x{jumlah_foto_per_aktor_train}) + "
        f"({jumlah_random_train_aktif}x{view_rand_train} view) = {ukuran_batch_train_aktual} sampel ({langkah_train_per_epoch} langkah/epoch)"
    )
    print(
        f"[*] Rumus Triplet Loss Murni    : L = L_aktor(m={batas_margin_triplet}) + "
        f"{bobot_loss_random}*L_random(m={batas_margin_random}) + "
        f"{bobot_loss_identitas_random}*L_id_random(m={batas_margin_identitas_random}) + "
        f"{bobot_anti_kolaps_dimensi}*L_anti_kolaps(target>={int(target_dimensi_efektif_batch)}D)"
    )

    fungsi_loss_triplet_aktor = FungsiTripletMarginLoss(batas_margin=batas_margin_triplet)
    fungsi_loss_triplet_random = FungsiTripletMarginLoss(batas_margin=batas_margin_random)
    fungsi_loss_triplet_id_random = FungsiTripletMarginLoss(batas_margin=batas_margin_identitas_random)

    daftar_parameter_dilatih = list(jaringan_facenet.parameters())
    optimizer_adamw = torch.optim.AdamW(
        daftar_parameter_dilatih,
        lr=laju_belajar_awal,
        weight_decay=konfig.WEIGHT_DECAY_FACENET,
    )
    penjadwal_lr = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_adamw,
        T_max=max(1, jumlah_epoch),
        eta_min=laju_belajar_awal * 0.05,
    )

    antrean_train = AntreanShuffleBatchPK(
        peta_train_aktor,
        random_train,
        kunci_random_prioritas=kunci_random_satu_domain,
        rasio_random_prioritas=0.50,
    )

    waktu_mulai = time.time()
    riwayat_epoch = []
    skor_seleksi_terbaik = -1.0
    val_loss_terbaik = float("inf")
    akurasi_triplet_terbaik = -1.0
    epoch_terbaik = 0
    hitung_tanpa_perbaikan = 0
    info_dimensi_terbaik = {"dimensi_efektif_95_persen": 0, "rasio_variansi_top3": 0.0}
    ringkasan_val_nyata_terbaik: dict = {}
    kelas_progress_bar = muat_kelas_progress_bar_training()
    ukuran_wajah_input = int(konfig.UKURAN_RESOLUSI_WAJAH_FACENET[0])

    for nomor_epoch in range(1, jumlah_epoch + 1):
        generator_train = random.Random(konfig.NILAI_SEED_ACAK + (nomor_epoch * 1009))
        generator_val = random.Random(konfig.NILAI_SEED_ACAK + 77777)
        antrean_val_tetap = AntreanShuffleBatchPK(
            peta_val_aktor,
            random_val,
            kunci_random_prioritas=kunci_random_satu_domain,
            rasio_random_prioritas=0.50,
        )

        jaringan_facenet.train()

        print(
            f"\n{'Epoch':>11} {'GPU_mem':>10} {'TrainLoss':>10} "
            f"{'TrainAcc':>10} {'Triplets':>10} {'Size':>10}"
        )

        akumulasi_loss_train = 0.0
        akumulasi_benar_train = 0.0
        jumlah_batch_train = 0

        progress_train = kelas_progress_bar(
            range(int(langkah_train_per_epoch)),
            desc=(
                f"{f'{nomor_epoch}/{jumlah_epoch}':>11} {'0.00G':>10} "
                f"{'0.0000':>10} {'0.0%':>10} {0:>10} {ukuran_wajah_input:>10}"
            ),
            total=int(langkah_train_per_epoch),
            file=sys.stdout,
        )

        for _ in progress_train:
            tensor_batch, label_batch, _ = bentuk_satu_batch_pk_dan_random(
                peta_sampel_aktor=peta_train_aktor,
                daftar_slug_terurut=daftar_slug_aktor,
                daftar_random=random_train,
                jumlah_foto_per_aktor=jumlah_foto_per_aktor_train,
                jumlah_individu_random=jumlah_random_train_aktif,
                generator_acak=generator_train,
                antrean_shuffle=antrean_train,
                jumlah_view_per_random=view_rand_train,
                aktifkan_augmentasi_online=True,
            )
            # Mengacak urutan elemen di dalam batch sebelum melewati BatchNorm
            perm_idx = torch.randperm(len(tensor_batch))
            tensor_batch = tensor_batch[perm_idx].to(objek_device_gpu)
            label_batch = label_batch[perm_idx].to(objek_device_gpu)

            optimizer_adamw.zero_grad()
            vektor_batch = jaringan_facenet(tensor_batch)

            loss_triplet_aktor, loss_triplet_random, stat_batch = tambang_triplet_online_dua_jalur(
                vektor_batch=vektor_batch,
                label_batch=label_batch,
                fungsi_loss_triplet_aktor=fungsi_loss_triplet_aktor,
                fungsi_loss_triplet_random=fungsi_loss_triplet_random,
                batas_margin_aktor=batas_margin_triplet,
                batas_margin_random=batas_margin_random,
                fungsi_loss_triplet_identitas_random=fungsi_loss_triplet_id_random,
                batas_margin_identitas_random=batas_margin_identitas_random,
            )
            loss_id_random = stat_batch["loss_identitas_random_tensor"]
            loss_anti_kolaps = hitung_regularisasi_anti_kolaps_dimensi(
                vektor_batch,
                target_dimensi_efektif=target_dimensi_efektif_batch,
            )

            loss_total = (
                loss_triplet_aktor
                + (float(bobot_loss_random) * loss_triplet_random)
                + (float(bobot_loss_identitas_random) * loss_id_random)
                + (float(bobot_anti_kolaps_dimensi) * loss_anti_kolaps)
            )
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(daftar_parameter_dilatih, max_norm=2.0)
            optimizer_adamw.step()

            akumulasi_loss_train += float(loss_total.item())
            akumulasi_benar_train += stat_batch["persentase_jarak_benar"]
            jumlah_batch_train += 1

            memori_gpu_gb = (
                torch.cuda.memory_reserved(objek_device_gpu) / (1024 ** 3)
                if objek_device_gpu.type == "cuda"
                else 0.0
            )
            rata_loss_sementara = akumulasi_loss_train / jumlah_batch_train
            rata_acc_sementara = akumulasi_benar_train / jumlah_batch_train
            progress_train.set_description(
                f"{f'{nomor_epoch}/{jumlah_epoch}':>11} "
                f"{f'{memori_gpu_gb:.2f}G':>10} "
                f"{rata_loss_sementara:>10.4f} "
                f"{f'{rata_acc_sementara:.1f}%':>10} "
                f"{int(stat_batch['jumlah_triplet']):>10} "
                f"{ukuran_wajah_input:>10}"
            )

        penjadwal_lr.step()

        # Menyelaraskan statistik running_mean/running_var BatchNorm ke distribusi citra bersih sebelum evaluasi validasi
        kalibrasi_statistik_batchnorm_bersih(
            jaringan_facenet,
            daftar_semua_train_bersih_hwc,
            objek_device_gpu,
        )
        jaringan_facenet.eval()

        akumulasi_loss_val = 0.0
        akumulasi_jarak_pos_val = 0.0
        akumulasi_jarak_neg_val = 0.0
        akumulasi_jarak_rand_val = 0.0
        akumulasi_benar_val = 0.0
        jumlah_batch_val = 0
        total_sampel_val = 0

        progress_val = kelas_progress_bar(
            range(int(langkah_val_per_epoch)),
            desc=(
                f"{'':>11} {'Split':>10} {'Triplets':>10} "
                f"{'ValLoss':>10} {'Dist(+)':>10} {'Dist(-)':>10} {'ValAcc':>10}"
            ),
            total=int(langkah_val_per_epoch),
            file=sys.stdout,
        )

        with torch.no_grad():
            for _ in progress_val:
                tensor_val, label_val, _ = bentuk_satu_batch_pk_dan_random(
                    peta_sampel_aktor=peta_val_aktor,
                    daftar_slug_terurut=daftar_slug_aktor,
                    daftar_random=random_val,
                    jumlah_foto_per_aktor=jumlah_foto_per_aktor_val,
                    jumlah_individu_random=jumlah_random_val_aktif,
                    generator_acak=generator_val,
                    antrean_shuffle=antrean_val_tetap,
                    jumlah_view_per_random=1,
                    aktifkan_augmentasi_online=False,
                )
                tensor_val = tensor_val.to(objek_device_gpu)
                label_val = label_val.to(objek_device_gpu)

                vektor_val = jaringan_facenet(tensor_val)
                loss_val_aktor, loss_val_random, stat_val = tambang_triplet_online_dua_jalur(
                    vektor_batch=vektor_val,
                    label_batch=label_val,
                    fungsi_loss_triplet_aktor=fungsi_loss_triplet_aktor,
                    fungsi_loss_triplet_random=fungsi_loss_triplet_random,
                    batas_margin_aktor=batas_margin_triplet,
                    batas_margin_random=batas_margin_random,
                )
                loss_val_gabungan = loss_val_aktor + (float(bobot_loss_random) * loss_val_random)

                akumulasi_loss_val += float(loss_val_gabungan.item())
                akumulasi_jarak_pos_val += stat_val["rata_jarak_positif"]
                akumulasi_jarak_neg_val += stat_val["rata_jarak_negatif"]
                akumulasi_jarak_rand_val += stat_val["rata_jarak_random"]
                akumulasi_benar_val += stat_val["persentase_jarak_benar"]
                jumlah_batch_val += 1
                total_sampel_val += int(stat_val["jumlah_triplet"])

            evaluasi_nyata = evaluasi_pemisahan_validasi_nyata(
                model_facenet=jaringan_facenet,
                peta_gallery_train_hwc=peta_gallery_train_hwc,
                daftar_probe_aktor_val=daftar_probe_aktor_val_hwc,
                daftar_probe_random_val=daftar_probe_random_val_hwc,
            )

            # Memperbarui daftar hard negative khusus random_train mulai Epoch 5 (bebas data leakage dari val)
            if nomor_epoch >= 5 and peta_random_train_hwc:
                kunci_hard_neg_train = pilih_kunci_hard_negative_train_saja(
                    model_facenet=jaringan_facenet,
                    peta_gallery_train_hwc=peta_gallery_train_hwc,
                    peta_random_train_hwc=peta_random_train_hwc,
                    rasio_hard_negative=0.30,
                )
                antrean_train.perbarui_kunci_random_prioritas(kunci_hard_neg_train, rasio_prioritas=0.50)

        rata_loss_train = round(akumulasi_loss_train / max(1, jumlah_batch_train), 4)
        rata_benar_train = round(akumulasi_benar_train / max(1, jumlah_batch_train), 2)
        rata_loss_val = round(akumulasi_loss_val / max(1, jumlah_batch_val), 4)
        rata_jarak_pos = round(akumulasi_jarak_pos_val / max(1, jumlah_batch_val), 4)
        rata_jarak_neg = round(akumulasi_jarak_neg_val / max(1, jumlah_batch_val), 4)
        rata_jarak_rand = round(akumulasi_jarak_rand_val / max(1, jumlah_batch_val), 4)
        rata_benar_val = round(akumulasi_benar_val / max(1, jumlah_batch_val), 2)
        info_dimensi_epoch = evaluasi_nyata["info_svd"]
        skor_seleksi_epoch = evaluasi_nyata["skor_seleksi_validasi"]

        data_satu_epoch = {
            "epoch": nomor_epoch,
            "train_total_loss": rata_loss_train,
            "train_triplet_accuracy_persen": rata_benar_train,
            "val_triplet_loss": rata_loss_val,
            "val_jarak_positif": rata_jarak_pos,
            "val_jarak_negatif": rata_jarak_neg,
            "val_jarak_random": rata_jarak_rand,
            "val_triplet_accuracy_persen": rata_benar_val,
            "val_rank1_persen": evaluasi_nyata["rank1_val_persen"],
            "val_open_set_f1_persen": evaluasi_nyata["val_open_set_f1_persen"],
            "val_macro_f1_aktor_persen": evaluasi_nyata["val_macro_f1_aktor_persen"],
            "val_gap_median": evaluasi_nyata["gap_median_val"],
            "skor_seleksi_validasi": skor_seleksi_epoch,
            "dimensi_efektif_95_persen": info_dimensi_epoch["dimensi_efektif_95_persen"],
            "rasio_variansi_top3": info_dimensi_epoch["rasio_variansi_top3"],
            "learning_rate": round(float(optimizer_adamw.param_groups[0]["lr"]), 6),
        }
        riwayat_epoch.append(data_satu_epoch)

        print(
            f"{'':>11} {'val':>10} {total_sampel_val:>10} "
            f"{rata_loss_val:>10.4f} {rata_jarak_pos:>10.3f} "
            f"{rata_jarak_neg:>10.3f} {f'{rata_benar_val:.1f}%':>10} | "
            f"Rank1={evaluasi_nyata['rank1_val_persen']:.1f}% ValF1={evaluasi_nyata['val_open_set_f1_persen']:.1f}% "
            f"Gap={evaluasi_nyata['gap_median_val']:+.3f} SVD95={info_dimensi_epoch['dimensi_efektif_95_persen']}"
        )

        membaik = (skor_seleksi_epoch > skor_seleksi_terbaik + 1e-4) or (
            abs(skor_seleksi_epoch - skor_seleksi_terbaik) <= 1e-4 and rata_loss_val < val_loss_terbaik - 1e-4
        )
        if membaik:
            skor_seleksi_terbaik = skor_seleksi_epoch
            val_loss_terbaik = rata_loss_val
            akurasi_triplet_terbaik = rata_benar_val
            epoch_terbaik = nomor_epoch
            hitung_tanpa_perbaikan = 0
            info_dimensi_terbaik = dict(info_dimensi_epoch)
            ringkasan_val_nyata_terbaik = {k: v for k, v in evaluasi_nyata.items() if k != "info_svd"}

            konfig.FILE_BOBOT_HASIL_TRAINING_FACENET.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arsitektur": meta_arsitektur["arsitektur"],
                    "checkpoint_version": meta_arsitektur["checkpoint_version"],
                    "pretrained_digunakan": False,
                    "dimensi_embedding": meta_arsitektur["dimensi_embedding"],
                    "total_parameter": meta_arsitektur["total_parameter"],
                    "preprocessing_signature": preprocessing_sig,
                    "resolusi_input": list(konfig.UKURAN_RESOLUSI_WAJAH_FACENET),
                    "margin_triplet_aktor": float(batas_margin_triplet),
                    "margin_triplet_random": float(batas_margin_random),
                    "margin_triplet_identitas_random": float(batas_margin_identitas_random),
                    "bobot_loss_random": float(bobot_loss_random),
                    "bobot_loss_identitas_random": float(bobot_loss_identitas_random),
                    "epoch_terbaik": epoch_terbaik,
                    "skor_seleksi_validasi_terbaik": skor_seleksi_terbaik,
                    "val_triplet_loss_terbaik": val_loss_terbaik,
                    "val_triplet_accuracy_persen": akurasi_triplet_terbaik,
                    "dimensi_efektif_95_persen": info_dimensi_terbaik["dimensi_efektif_95_persen"],
                    "rasio_variansi_top3": info_dimensi_terbaik["rasio_variansi_top3"],
                    "state_dict_model": jaringan_facenet.state_dict(),
                },
                str(konfig.FILE_BOBOT_HASIL_TRAINING_FACENET),
            )
        else:
            if nomor_epoch > 10:
                hitung_tanpa_perbaikan += 1
            if hitung_tanpa_perbaikan >= batas_patience:
                print(
                    f"\n[Early Stopping] Skor seleksi validasi nyata sudah stabil selama {batas_patience} epoch berturut-turut. "
                    f"Pelatihan dihentikan pada Epoch {nomor_epoch} (Epoch terbaik: {epoch_terbaik})."
                )
                break

    if konfig.FILE_BOBOT_HASIL_TRAINING_FACENET.exists():
        checkpoint_terbaik = torch.load(
            str(konfig.FILE_BOBOT_HASIL_TRAINING_FACENET),
            map_location=objek_device_gpu,
            weights_only=False,
        )
        jaringan_facenet.load_state_dict(checkpoint_terbaik["state_dict_model"])
        print(
            f"\n[OK] Model terbaik dari Epoch {epoch_terbaik} dipertahankan berdasarkan pemisahan validasi open-set nyata "
            "(tanpa konsolidasi 100% data untuk mencegah overfitting & data leakage)."
        )

    model_sig = hitung_model_signature_file(konfig.FILE_BOBOT_HASIL_TRAINING_FACENET)
    durasi_detik = round(time.time() - waktu_mulai, 2)
    data_hasil_training_facenet = {
        "status_training": "berhasil",
        "pretrained_digunakan": False,
        "arsitektur_model": meta_arsitektur["arsitektur"],
        "checkpoint_version": meta_arsitektur["checkpoint_version"],
        "dimensi_embedding": meta_arsitektur["dimensi_embedding"],
        "total_parameter": meta_arsitektur["total_parameter"],
        "model_signature": model_sig,
        "preprocessing_signature": preprocessing_sig,
        "info_perangkat_gpu": info_perangkat_gpu,
        "path_bobot_hasil_training_facenet": str(konfig.FILE_BOBOT_HASIL_TRAINING_FACENET),
        "komposisi_batch_pk": {
            "jumlah_aktor_p": jumlah_aktor_p,
            "jumlah_foto_per_aktor_train_k": int(jumlah_foto_per_aktor_train),
            "jumlah_foto_per_aktor_val_k": int(jumlah_foto_per_aktor_val),
            "jumlah_random_per_batch_m": int(jumlah_individu_random_per_batch),
            "jumlah_view_per_random_train": view_rand_train,
            "ukuran_batch_train_aktual": ukuran_batch_train_aktual,
            "ukuran_batch_val_aktual": ukuran_batch_val_aktual,
            "langkah_train_per_epoch": int(langkah_train_per_epoch),
            "langkah_val_per_epoch": int(langkah_val_per_epoch),
        },
        "konfigurasi_triplet_loss": {
            "margin_triplet_aktor": float(batas_margin_triplet),
            "margin_triplet_random": float(batas_margin_random),
            "margin_triplet_identitas_random": float(batas_margin_identitas_random),
            "bobot_loss_random": float(bobot_loss_random),
            "bobot_loss_identitas_random": float(bobot_loss_identitas_random),
            "bobot_anti_kolaps_dimensi": float(bobot_anti_kolaps_dimensi),
            "target_dimensi_efektif_batch": float(target_dimensi_efektif_batch),
            "peluang_augmentasi_kacamata_sintetis": float(konfig.PELUANG_AUGMENTASI_KACAMATA_SINTETIS),
        },
        "jumlah_epoch_dijalankan": len(riwayat_epoch),
        "epoch_terbaik": epoch_terbaik,
        "skor_seleksi_validasi_terbaik": skor_seleksi_terbaik,
        "ringkasan_validasi_nyata_terbaik": ringkasan_val_nyata_terbaik,
        "val_triplet_loss_terbaik": val_loss_terbaik,
        "val_triplet_accuracy_terbaik_persen": akurasi_triplet_terbaik,
        "kesehatan_dimensi_embedding": info_dimensi_terbaik,
        "durasi_training_detik": durasi_detik,
        "riwayat_epoch": riwayat_epoch,
    }

    path_laporan_facenet = konfig.FOLDER_HASIL_TRAINING_FACENET / "ringkasan_hasil_training_facenet.json"
    path_laporan_facenet.write_text(json.dumps(data_hasil_training_facenet, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("  PELATIHAN FACENET MULTI-IDENTITAS & SEMI-HARD TRIPLET LOSS SELESAI")
    print("=" * 78)
    print(f"[OK] Bobot terbaik disimpan ke : {konfig.FILE_BOBOT_HASIL_TRAINING_FACENET}")
    print(f"[OK] Fingerprint Model (.pth)  : {model_sig}")
    print(
        f"[OK] Epoch terbaik             : Epoch {epoch_terbaik} "
        f"(Rank1 Val = {ringkasan_val_nyata_terbaik.get('rank1_val_persen', 0.0)}%, "
        f"Open-Set F1 = {ringkasan_val_nyata_terbaik.get('val_open_set_f1_persen', 0.0)}%, "
        f"Gap Median = {ringkasan_val_nyata_terbaik.get('gap_median_val', 0.0):+.4f})"
    )
    print(
        f"[OK] Dimensi efektif 95% (SVD) : {info_dimensi_terbaik['dimensi_efektif_95_persen']} dimensi "
        f"(Top-3 var = {info_dimensi_terbaik['rasio_variansi_top3'] * 100:.1f}%)"
    )
    print(f"[OK] Durasi pelatihan          : {durasi_detik} detik")

    return data_hasil_training_facenet


if __name__ == "__main__":
    latih_model_facenet_triplet_loss()
