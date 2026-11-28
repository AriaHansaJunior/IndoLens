import numpy as np

from config.dataset import (
    RASIO_MARGIN_CROP_WAJAH_DEFAULT,
    UKURAN_MINIMUM_BBOX_WAJAH_YOLO,
)


def validasi_ukuran_bbox_yolo(
    koordinat_bbox: list | tuple,
    ukuran_minimum_piksel: int = UKURAN_MINIMUM_BBOX_WAJAH_YOLO,
) -> bool:
    """
    Memeriksa ukuran bounding box asli hasil deteksi YOLOv8 sebelum perluasan margin.
    Wajah hanya dinyatakan memenuhi syarat apabila lebar dan tinggi kotak asli >= ukuran_minimum_piksel (48x48).
    """
    if koordinat_bbox is None or len(koordinat_bbox) != 4:
        return False
    x1_asli, y1_asli, x2_asli, y2_asli = [float(nilai) for nilai in koordinat_bbox]
    lebar_asli = int(round(x2_asli)) - int(round(x1_asli))
    tinggi_asli = int(round(y2_asli)) - int(round(y1_asli))
    return lebar_asli >= int(ukuran_minimum_piksel) and tinggi_asli >= int(ukuran_minimum_piksel)


def potong_kotak_wajah_dengan_margin(
    frame_gambar: np.ndarray,
    koordinat_bbox: list | tuple,
    rasio_margin: float = RASIO_MARGIN_CROP_WAJAH_DEFAULT,
    wajib_persegi: bool = True,
) -> np.ndarray:
    """
    Memotong area wajah dari array piksel frame_gambar berdasarkan koordinat_bbox [x1, y1, x2, y2]
    dengan tambahan ruang tepi (rasio_margin 8%) lalu memperluas sisi yang lebih pendek pada gambar sumber asli
    hingga membentuk potongan persegi 1:1 murni tanpa padding buatan dan tanpa peregangan aspek.
    Apabila gambar sumber tidak cukup memuat jendela persegi S x S (wajah terlalu mepet tepi pada frame sempit),
    mengembalikan array kosong sebagai tanda skipped_invalid_crop.
    """
    if frame_gambar is None or not isinstance(frame_gambar, np.ndarray):
        raise ValueError("Input frame_gambar tidak valid: harus berupa numpy.ndarray")

    if frame_gambar.size == 0 or frame_gambar.ndim < 2:
        return np.empty((0, 0, 3), dtype=np.uint8)

    x1_asli, y1_asli, x2_asli, y2_asli = [float(nilai) for nilai in koordinat_bbox]
    tinggi_frame, lebar_frame = frame_gambar.shape[:2]

    lebar_kotak = x2_asli - x1_asli
    tinggi_kotak = y2_asli - y1_asli
    if lebar_kotak <= 0.0 or tinggi_kotak <= 0.0:
        return np.empty((0, 0, 3), dtype=frame_gambar.dtype)

    tambahan_horizontal = lebar_kotak * max(0.0, float(rasio_margin))
    tambahan_vertikal = tinggi_kotak * max(0.0, float(rasio_margin))

    x1_margin = max(0, min(int(round(x1_asli - tambahan_horizontal)), lebar_frame))
    y1_margin = max(0, min(int(round(y1_asli - tambahan_vertikal)), tinggi_frame))
    x2_margin = max(0, min(int(round(x2_asli + tambahan_horizontal)), lebar_frame))
    y2_margin = max(0, min(int(round(y2_asli + tambahan_vertikal)), tinggi_frame))

    if x2_margin <= x1_margin or y2_margin <= y1_margin:
        return np.empty((0, 0, 3), dtype=frame_gambar.dtype)

    if not wajib_persegi:
        potongan_piksel = frame_gambar[y1_margin:y2_margin, x1_margin:x2_margin]
        return konversi_ke_array_numpy(potongan_piksel)

    lebar_margin = x2_margin - x1_margin
    tinggi_margin = y2_margin - y1_margin
    sisi_persegi = max(lebar_margin, tinggi_margin)

    # Menolak potongan sebagai skipped_invalid_crop bila jendela persegi S x S melebihi dimensi gambar sumber asli
    if sisi_persegi > lebar_frame or sisi_persegi > tinggi_frame:
        return np.empty((0, 0, 3), dtype=frame_gambar.dtype)

    pusat_x = (x1_margin + x2_margin) / 2.0
    pusat_y = (y1_margin + y2_margin) / 2.0

    x1_persegi = int(round(pusat_x - (sisi_persegi / 2.0)))
    y1_persegi = int(round(pusat_y - (sisi_persegi / 2.0)))

    # Menggeser jendela persegi agar tetap berada penuh di dalam batas piksel asli gambar sumber [0, W] x [0, H]
    x1_persegi = max(0, min(x1_persegi, lebar_frame - sisi_persegi))
    y1_persegi = max(0, min(y1_persegi, tinggi_frame - sisi_persegi))
    x2_persegi = x1_persegi + sisi_persegi
    y2_persegi = y1_persegi + sisi_persegi

    if (x2_persegi - x1_persegi) != sisi_persegi or (y2_persegi - y1_persegi) != sisi_persegi:
        return np.empty((0, 0, 3), dtype=frame_gambar.dtype)

    potongan_piksel_wajah = frame_gambar[y1_persegi:y2_persegi, x1_persegi:x2_persegi]
    return konversi_ke_array_numpy(potongan_piksel_wajah)


def validasi_potongan_wajah(
    array_potongan_wajah: np.ndarray,
    ukuran_minimum_piksel: int = UKURAN_MINIMUM_BBOX_WAJAH_YOLO,
    wajib_persegi: bool = True,
) -> bool:
    """
    Memeriksa apakah hasil potongan piksel wajah memiliki dimensi tinggi dan lebar persegi yang valid
    sebelum diteruskan ke tahap normalisasi piksel 160x160.
    """
    if array_potongan_wajah is None or not isinstance(array_potongan_wajah, np.ndarray):
        return False

    if array_potongan_wajah.size == 0 or array_potongan_wajah.ndim < 2:
        return False

    tinggi_potongan, lebar_potongan = array_potongan_wajah.shape[:2]
    if wajib_persegi and tinggi_potongan != lebar_potongan:
        return False

    return tinggi_potongan >= int(ukuran_minimum_piksel) and lebar_potongan >= int(ukuran_minimum_piksel)


def konversi_ke_array_numpy(objek_gambar) -> np.ndarray:
    """
    Mengubah objek gambar potongan wajah menjadi numpy.ndarray yang salinannya terpisah di memori.
    """
    if isinstance(objek_gambar, np.ndarray):
        return objek_gambar.copy()
    return np.asarray(objek_gambar)


# Menyediakan alias nama fungsi untuk menjaga kompatibilitas pemanggilan lintas modul di folder python/yolo
crop_face = potong_kotak_wajah_dengan_margin
validate_crop = validasi_potongan_wajah
validate_bbox_size = validasi_ukuran_bbox_yolo
convert_numpy = konversi_ke_array_numpy
