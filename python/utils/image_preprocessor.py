import cv2
import numpy as np
import torch
from PIL import Image

from config.dataset import UKURAN_RESOLUSI_WAJAH_FACENET


def ubah_ukuran_piksel_wajah(
    gambar_input,
    ukuran_target: tuple[int, int] = UKURAN_RESOLUSI_WAJAH_FACENET,
    wajib_persegi: bool = True,
) -> np.ndarray:
    """
    Mengubah ukuran potongan gambar wajah persegi (1:1 dari gambar sumber) menjadi resolusi standar 160x160 piksel
    tanpa menambahkan padding buatan cv2.BORDER_REPLICATE dan tanpa meregangkan rasio aspek wajah.
    Hasil array dikirimkan ke normalisasi_piksel_standar() sebelum masuk ke jaringan FaceNet.
    """
    if isinstance(gambar_input, Image.Image):
        array_gambar = np.array(gambar_input.convert("RGB"), dtype=np.uint8)
    else:
        array_gambar = np.asarray(gambar_input, dtype=np.uint8)

    if array_gambar.size == 0 or array_gambar.ndim < 2:
        raise ValueError("Input gambar_input kosong atau tidak memiliki dimensi spasial yang valid.")

    tinggi_asal, lebar_asal = array_gambar.shape[:2]
    if tinggi_asal <= 0 or lebar_asal <= 0:
        raise ValueError("Dimensi tinggi dan lebar gambar_input harus lebih besar dari 0.")

    if wajib_persegi and tinggi_asal != lebar_asal:
        raise ValueError(
            f"Kontrak crop persegi dilanggar (ukuran input {lebar_asal}x{tinggi_asal} bukan 1:1). "
            "Gunakan potong_kotak_wajah_dengan_margin() pada gambar sumber tanpa padding BORDER_REPLICATE."
        )

    lebar_target, tinggi_target = int(ukuran_target[0]), int(ukuran_target[1])

    # Menggunakan interpolasi INTER_AREA saat memperkecil gambar dan INTER_LINEAR saat memperbesar gambar
    metode_interpolasi = (
        cv2.INTER_AREA
        if (tinggi_asal > tinggi_target or lebar_asal > lebar_target)
        else cv2.INTER_LINEAR
    )
    gambar_160x160 = cv2.resize(
        array_gambar,
        (lebar_target, tinggi_target),
        interpolation=metode_interpolasi,
    )
    return gambar_160x160


def normalisasi_piksel_standar(gambar_rgb_160x160) -> np.ndarray:
    """
    Menyeimbangkan kontras lokal luminansi dengan CLAHE ringan lalu menghitung rata-rata (mean)
    dan simpangan baku (standard deviation) per kanal RGB (axis=(0, 1)) secara manual menggunakan
    rumus (piksel - mean_kanal) / std_kanal_aman menjadi float32.
    Normalisasi per-kanal ini menghilangkan bias suhu warna layar monitor/kamera HP maupun foto hitam-putih
    sebelum masuk ke jaringan FaceNet.
    """
    if isinstance(gambar_rgb_160x160, Image.Image):
        array_mentah = np.array(gambar_rgb_160x160)
    else:
        array_mentah = np.asarray(gambar_rgb_160x160)

    # Menerapkan penyeimbangan kontras lokal (CLAHE) ringan pada kanal luminansi bila input berupa citra RGB 8-bit
    if array_mentah.ndim == 3 and array_mentah.shape[2] == 3 and array_mentah.dtype == np.uint8:
        citra_lab = cv2.cvtColor(array_mentah, cv2.COLOR_RGB2LAB)
        kanal_l, kanal_a, kanal_b = cv2.split(citra_lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
        kanal_l_clahe = clahe.apply(kanal_l)
        kanal_l_seimbang = cv2.addWeighted(kanal_l, 0.50, kanal_l_clahe, 0.50, 0)
        citra_lab_seimbang = cv2.merge((kanal_l_seimbang, kanal_a, kanal_b))
        array_piksel = cv2.cvtColor(citra_lab_seimbang, cv2.COLOR_LAB2RGB).astype(np.float32)
    else:
        array_piksel = array_mentah.astype(np.float32)

    if array_piksel.ndim == 3:
        nilai_rata_rata = np.mean(array_piksel, axis=(0, 1), keepdims=True)
        nilai_simpangan_baku = np.std(array_piksel, axis=(0, 1), keepdims=True)
        jumlah_piksel_spasial = max(int(array_piksel.shape[0] * array_piksel.shape[1]), 1)
        batas_minimum_std = 1.0 / float(np.sqrt(jumlah_piksel_spasial))
        pembagi_std_aman = np.maximum(nilai_simpangan_baku, batas_minimum_std)
        array_ternormalisasi = (array_piksel - nilai_rata_rata) / pembagi_std_aman
    else:
        nilai_rata_rata = float(np.mean(array_piksel))
        nilai_simpangan_baku = float(np.std(array_piksel))
        batas_minimum_std = 1.0 / float(np.sqrt(max(array_piksel.size, 1)))
        pembagi_std_aman = max(nilai_simpangan_baku, batas_minimum_std)
        array_ternormalisasi = (array_piksel - nilai_rata_rata) / pembagi_std_aman

    return array_ternormalisasi.astype(np.float32)


def buat_augmentasi_citra_wajah(gambar_rgb_160x160: np.ndarray) -> dict[str, np.ndarray]:
    """
    Menghasilkan variasi augmentasi piksel wajah 160x160 khusus subset Train:
    - asli, flip_horizontal, rotasi_kiri (+7 derajat), rotasi_kanan (-7 derajat),
    - gamma_bayangan (kurva gamma non-linear + gradien pencahayaan arah samping yang bertahan setelah Z-Score),
    - degradasi_resolusi (downscale INTER_AREA ke 96x96 lalu upscale INTER_LINEAR ke 160x160 untuk menyamakan
      karakteristik ketajaman antara foto aktor, foto random 128x128, dan tangkapan kamera).
    """
    citra_dasar = np.asarray(gambar_rgb_160x160, dtype=np.uint8)
    tinggi_citra, lebar_citra = citra_dasar.shape[:2]
    titik_pusat = (lebar_citra / 2.0, tinggi_citra / 2.0)

    # Membalik piksel secara horizontal (kiri ke kanan) untuk mensimulasikan cermin horizontal
    citra_flip_horizontal = cv2.flip(citra_dasar, 1)

    # Memutar citra sebesar +7 derajat dan -7 derajat dengan mode pengisian tepi reflektif
    matriks_rotasi_kiri = cv2.getRotationMatrix2D(titik_pusat, 7.0, 1.0)
    citra_rotasi_kiri = cv2.warpAffine(
        citra_dasar,
        matriks_rotasi_kiri,
        (lebar_citra, tinggi_citra),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    matriks_rotasi_kanan = cv2.getRotationMatrix2D(titik_pusat, -7.0, 1.0)
    citra_rotasi_kanan = cv2.warpAffine(
        citra_dasar,
        matriks_rotasi_kanan,
        (lebar_citra, tinggi_citra),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Menerapkan kurva gamma non-linear (gamma=1.22) disertai bayangan pencahayaan samping agar tidak habis dibagi Z-Score
    skala_01 = np.clip(citra_dasar.astype(np.float32) / 255.0, 0.0, 1.0)
    kurva_gamma = np.power(skala_01, 1.22)
    gradien_samping = np.linspace(0.84, 1.14, lebar_citra, dtype=np.float32)[None, :, None]
    citra_gamma_bayangan = np.clip(kurva_gamma * gradien_samping * 255.0, 0.0, 255.0).astype(np.uint8)

    # Menerapkan degradasi resolusi (96x96 -> 160x160) untuk mencegah shortcut ketajaman downscale vs upscale
    citra_kecil_96 = cv2.resize(citra_dasar, (96, 96), interpolation=cv2.INTER_AREA)
    citra_degradasi_resolusi = cv2.resize(
        citra_kecil_96,
        (lebar_citra, tinggi_citra),
        interpolation=cv2.INTER_LINEAR,
    )

    return {
        "asli": citra_dasar,
        "flip_horizontal": citra_flip_horizontal,
        "rotasi_kiri": citra_rotasi_kiri,
        "rotasi_kanan": citra_rotasi_kanan,
        "gamma_bayangan": citra_gamma_bayangan,
        "degradasi_resolusi": citra_degradasi_resolusi,
    }


def ubah_array_ke_tensor_chw(gambar_ternormalisasi) -> torch.Tensor:
    """
    Mengubah susunan dimensi array gambar ternormalisasi dari (Tinggi, Lebar, Kanal) [160, 160, 3]
    menjadi tensor PyTorch (Batch, Kanal, Tinggi, Lebar) [1, 3, 160, 160] untuk dikirim ke jaringan FaceNet.
    """
    array_float = np.asarray(gambar_ternormalisasi, dtype=np.float32)
    if array_float.ndim == 3:
        tensor_chw = torch.from_numpy(array_float).permute(2, 0, 1).float().unsqueeze(0)
    elif array_float.ndim == 4:
        tensor_chw = torch.from_numpy(array_float).float()
    else:
        tensor_chw = torch.from_numpy(array_float).float().unsqueeze(0)
    return tensor_chw


def proses_lengkap_citra_wajah_ke_tensor(
    gambar_rgb_input,
    ukuran_target: tuple[int, int] = UKURAN_RESOLUSI_WAJAH_FACENET,
) -> torch.Tensor:
    """
    Menjalankan alur preprocessing wajah secara berurutan mulai dari penyekalaan piksel 160x160,
    normalisasi standar, hingga konversi ke tensor PyTorch [1, 3, 160, 160].
    """
    wajah_160x160 = ubah_ukuran_piksel_wajah(gambar_rgb_input, ukuran_target=ukuran_target)
    wajah_ternormalisasi = normalisasi_piksel_standar(wajah_160x160)
    return ubah_array_ke_tensor_chw(wajah_ternormalisasi)


def evaluasi_kualitas_potongan_wajah(
    potongan_wajah,
    ambang_blur_laplacian: float = 18.0,
    batas_luminansi_gelap: float = 32.0,
    batas_luminansi_terang: float = 235.0,
) -> tuple[bool, str, dict]:
    """
    Memeriksa kelayakan kualitas citra potongan wajah sebelum dikirim ke jaringan FaceNet:
    1. Menghitung ketajaman (variance of Laplacian) pada citra grayscale 160x160 agar konsisten lintas resolusi.
    2. Menghitung rata-rata luminansi untuk menyaring kondisi terlalu gelap atau washed-out ekstrem.
    Ambang batas disetel konservatif agar adegan film remang-remang tetap lolos dan hanya frame rusak yang ditolak.
    """
    if potongan_wajah is None:
        return False, "low_quality_empty", {"var_laplacian": 0.0, "mean_luminansi": 0.0}

    array_wajah = np.asarray(potongan_wajah)
    if array_wajah.size == 0 or array_wajah.ndim < 2:
        return False, "low_quality_empty", {"var_laplacian": 0.0, "mean_luminansi": 0.0}

    if array_wajah.dtype != np.uint8:
        array_u8 = np.clip(array_wajah, 0, 255).astype(np.uint8)
    else:
        array_u8 = array_wajah

    if array_u8.ndim == 3 and array_u8.shape[2] == 3:
        citra_abu = cv2.cvtColor(array_u8, cv2.COLOR_BGR2GRAY)
    else:
        citra_abu = array_u8

    citra_abu_160 = cv2.resize(
        citra_abu,
        (int(UKURAN_RESOLUSI_WAJAH_FACENET[0]), int(UKURAN_RESOLUSI_WAJAH_FACENET[1])),
        interpolation=cv2.INTER_AREA if min(citra_abu.shape[:2]) > 160 else cv2.INTER_LINEAR,
    )
    var_laplacian = float(cv2.Laplacian(citra_abu_160, cv2.CV_64F).var())
    mean_luminansi = float(np.mean(citra_abu_160))
    info_kualitas = {
        "var_laplacian": round(var_laplacian, 2),
        "mean_luminansi": round(mean_luminansi, 2),
    }

    if var_laplacian < float(ambang_blur_laplacian):
        return False, "low_quality_blur", info_kualitas

    if mean_luminansi < float(batas_luminansi_gelap) or mean_luminansi > float(batas_luminansi_terang):
        return False, "low_quality_exposure", info_kualitas

    return True, "valid", info_kualitas


# Menyediakan alias nama fungsi untuk kompatibilitas pemanggilan lintas modul
resize_image = ubah_ukuran_piksel_wajah
normalize_image = normalisasi_piksel_standar
prepare_tensor = ubah_array_ke_tensor_chw
