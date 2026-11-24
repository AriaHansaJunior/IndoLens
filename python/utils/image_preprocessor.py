import cv2
import numpy as np
import torch
from PIL import Image

from config.dataset import UKURAN_RESOLUSI_WAJAH_FACENET


def ubah_ukuran_piksel_wajah(
    gambar_input,
    ukuran_target: tuple[int, int] = UKURAN_RESOLUSI_WAJAH_FACENET,
) -> np.ndarray:
    """
    Mengubah ukuran potongan gambar wajah menjadi resolusi standar 160x160 piksel sambil menjaga rasio aspek asli
    menggunakan bantalan tepi simetris (letterbox padding) agar wajah miring/profil tidak terdistorsi gepeng.
    Hasil array dikirimkan ke normalisasi_piksel_standar() sebelum masuk ke jaringan FaceNet.
    """
    if isinstance(gambar_input, Image.Image):
        array_gambar = np.array(gambar_input.convert("RGB"), dtype=np.uint8)
    else:
        array_gambar = np.asarray(gambar_input, dtype=np.uint8)

    tinggi_asal, lebar_asal = array_gambar.shape[:2]
    lebar_target, tinggi_target = int(ukuran_target[0]), int(ukuran_target[1])

    # Menambahkan padding tepi agar rasio persegi 1:1 terjaga tanpa memotong fitur wajah ataupun menarik proporsi wajah
    if tinggi_asal != lebar_asal and tinggi_asal > 0 and lebar_asal > 0:
        sisi_maks = max(tinggi_asal, lebar_asal)
        pad_atas = (sisi_maks - tinggi_asal) // 2
        pad_bawah = sisi_maks - tinggi_asal - pad_atas
        pad_kiri = (sisi_maks - lebar_asal) // 2
        pad_kanan = sisi_maks - lebar_asal - pad_kiri
        array_persegi = cv2.copyMakeBorder(
            array_gambar,
            pad_atas,
            pad_bawah,
            pad_kiri,
            pad_kanan,
            borderType=cv2.BORDER_REPLICATE,
        )
    else:
        array_persegi = array_gambar

    tinggi_persegi, lebar_persegi = array_persegi.shape[:2]

    # Menggunakan interpolasi INTER_AREA saat memperkecil gambar dan INTER_LINEAR saat memperbesar gambar
    metode_interpolasi = (
        cv2.INTER_AREA
        if (tinggi_persegi > tinggi_target or lebar_persegi > lebar_target)
        else cv2.INTER_LINEAR
    )
    gambar_160x160 = cv2.resize(
        array_persegi,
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
    Menghasilkan variasi augmentasi piksel wajah 160x160 (cermin horizontal, rotasi kemiringan kepala +-8 derajat,
    dan perubahan pencahayaan terang/redup) untuk memperkaya data latih FaceNet Triplet Loss pada Tahap 03 & Tahap 04
    agar model tetap mengenali wajah aktor ketika agak menoleh atau pencahayaan berubah.
    """
    citra_dasar = np.asarray(gambar_rgb_160x160, dtype=np.uint8)
    tinggi_citra, lebar_citra = citra_dasar.shape[:2]
    titik_pusat = (lebar_citra / 2.0, tinggi_citra / 2.0)

    # Membalik piksel secara horizontal (kiri ke kanan) untuk mensimulasikan arah tolehan berlawanan
    citra_flip_horizontal = cv2.flip(citra_dasar, 1)

    # Memutar citra sebesar +8 derajat dan -8 derajat dengan mode pengisian tepi reflektif
    matriks_rotasi_kiri = cv2.getRotationMatrix2D(titik_pusat, 8.0, 1.0)
    citra_rotasi_kiri = cv2.warpAffine(
        citra_dasar,
        matriks_rotasi_kiri,
        (lebar_citra, tinggi_citra),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    matriks_rotasi_kanan = cv2.getRotationMatrix2D(titik_pusat, -8.0, 1.0)
    citra_rotasi_kanan = cv2.warpAffine(
        citra_dasar,
        matriks_rotasi_kanan,
        (lebar_citra, tinggi_citra),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Mengatur variasi pencahayaan terang (+15%) dan redup (-15%)
    citra_cahaya_terang = np.clip(citra_dasar.astype(np.float32) * 1.15 + 8.0, 0, 255).astype(np.uint8)
    citra_cahaya_redup = np.clip(citra_dasar.astype(np.float32) * 0.85 - 8.0, 0, 255).astype(np.uint8)

    return {
        "asli": citra_dasar,
        "flip_horizontal": citra_flip_horizontal,
        "rotasi_kiri": citra_rotasi_kiri,
        "rotasi_kanan": citra_rotasi_kanan,
        "cahaya_terang": citra_cahaya_terang,
        "cahaya_redup": citra_cahaya_redup,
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


# Menyediakan alias nama fungsi untuk kompatibilitas pemanggilan lintas modul
resize_image = ubah_ukuran_piksel_wajah
normalize_image = normalisasi_piksel_standar
prepare_tensor = ubah_array_ke_tensor_chw
