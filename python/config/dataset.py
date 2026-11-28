from pathlib import Path

# Menentukan direktori dasar modul python dan lokasi penyimpanan dataset serta embedding referensi
BASE_DIR = Path(__file__).resolve().parent.parent
FOLDER_DATASET_UTAMA = BASE_DIR / "datasets"
FOLDER_DATASET_YOLO_WAJAH = FOLDER_DATASET_UTAMA / "dataset_yolo_wajah"
FOLDER_DATASET_FACENET_AKTOR = FOLDER_DATASET_UTAMA / "dataset_facenet_aktor"
DATASET_PATH = FOLDER_DATASET_FACENET_AKTOR / "wajah_aktor_target"
EMBEDDING_PATH = BASE_DIR / "embeddings"

# Mendefinisikan ekstensi file gambar yang didukung oleh pipeline pemrosesan
SUPPORTED_EXTENSION = ["jpg", "jpeg", "png", "webp", "avif"]

# Menetapkan ukuran resolusi input wajah menjadi 160x160 piksel dengan 3 alasan teknis:
# 1. Geometri area kotak wajah manusia (dahi ke dagu, telinga kiri ke kanan) mendekati rasio persegi 1:1.
# 2. Pada jaringan CNN FaceNet dengan 5 tahap reduksi spasial (stride 2 / pooling):
#    160x160 -> 80x80 -> 40x40 -> 20x20 -> 10x10 -> 5x5.
#    Ukuran peta fitur akhir 5x5 pas untuk menjaga tata letak spasial mata, hidung, dan mulut sebelum masuk ke Global Average Pooling.
# 3. Menjaga titik keseimbangan antara ketajaman detail biometrik wajah (tidak pecah seperti 64x64)
#    dan kecepatan inferensi kamera real-time (tidak membebani GPU seperti ukuran 224x224 atau 512x512).
UKURAN_RESOLUSI_WAJAH_FACENET = (160, 160)
IMAGE_SIZE = UKURAN_RESOLUSI_WAJAH_FACENET
MINIMUM_IMAGES = 1
RASIO_MARGIN_CROP_WAJAH_DEFAULT = 0.08
UKURAN_MINIMUM_BBOX_WAJAH_YOLO = 48
RASIO_SPLIT_TRAIN_FACENET = 0.80

# Menetapkan parameter baku preprocessing untuk pembentukan preprocessing_signature deterministik
KONFIGURASI_PREPROCESSING_BAKU = {
    "resolusi_wajah": [160, 160],
    "rasio_margin_crop": 0.08,
    "ukuran_minimum_bbox_yolo": 48,
    "mode_crop_persegi": "strict_source_square_no_pad",
    "clahe_clip_limit": 1.8,
    "clahe_tile_grid": [4, 4],
    "clahe_blend_weight": 0.50,
    "normalisasi_piksel": "per_channel_zscore",
    "ensemble_flip_inferensi": "post_normalization_horizontal_flip",
}


def hitung_preprocessing_signature() -> str:
    """Menghitung hash SHA-256 lengkap (64 karakter heksadesimal) dari konfigurasi preprocessing untuk validasi konsistensi."""
    import hashlib
    import json

    teks_konfig = json.dumps(KONFIGURASI_PREPROCESSING_BAKU, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(teks_konfig.encode("utf-8")).hexdigest()


PREPROCESSING_SIGNATURE_AKTIF = hitung_preprocessing_signature()

# Menetapkan dimensi vektor embedding 512-D dan batas ambang jarak Euclidean (threshold) terkalibrasi
DIMENSI_EMBEDDING_FACENET = 512
FACENET_EMBEDDING_DIM = DIMENSI_EMBEDDING_FACENET
BATAS_AMBANG_JARAK_EUCLIDEAN = 0.46
FACE_DISTANCE_THRESHOLD = BATAS_AMBANG_JARAK_EUCLIDEAN

# Menetapkan daftar resmi 7 identitas aktor target aktif IndoLens (mengacu ketat pada actors.full_name tanpa alias)
DAFTAR_AKTOR_TARGET_RESMI = (
    "Bayu Eko Moektito",
    "Brandon Salim",
    "Iko Uwais",
    "Joshua Suherman",
    "Reza Rahadian",
    "Tutus Thomson",
    "Yudha Keling",
)

PETA_SLUG_AKTOR_TARGET_RESMI = {
    "bayu_eko_moektito": "Bayu Eko Moektito",
    "brandon_salim": "Brandon Salim",
    "iko_uwais": "Iko Uwais",
    "joshua_suherman": "Joshua Suherman",
    "reza_rahadian": "Reza Rahadian",
    "tutus_thomson": "Tutus Thomson",
    "yudha_keling": "Yudha Keling",
}

PETA_ID_AKTOR_TARGET_RESMI = {
    "bayu_eko_moektito": 1,
    "brandon_salim": 2,
    "iko_uwais": 3,
    "joshua_suherman": 4,
    "reza_rahadian": 5,
    "tutus_thomson": 6,
    "yudha_keling": 7,
}


def normalisasi_slug_identitas_aktor(teks_identitas: str) -> str:
    """Mengubah nama atau slug folder aktor menjadi format snake_case bersih tanpa awalan angka ID."""
    import re

    teks_bersih = re.sub(r"^\d+[-_]+", "", str(teks_identitas or "").strip())
    return re.sub(r"[^a-zA-Z0-9]+", "_", teks_bersih).lower().strip("_")


def ambil_nama_resmi_aktor_target(nama_atau_slug: str) -> str | None:
    """
    Mengembalikan actors.full_name resmi apabila input cocok persis dengan salah satu dari 7 aktor target aktif.
    Menolak seluruh alias/nama panggung maupun aktor non-target lama.
    """
    if not nama_atau_slug:
        return None
    teks_strip = str(nama_atau_slug).strip()
    for nama_resmi in DAFTAR_AKTOR_TARGET_RESMI:
        if teks_strip.lower() == nama_resmi.lower():
            return nama_resmi
    slug_uji = normalisasi_slug_identitas_aktor(teks_strip)
    return PETA_SLUG_AKTOR_TARGET_RESMI.get(slug_uji)


def apakah_aktor_target_resmi(nama_atau_slug: str) -> bool:
    """Memeriksa apakah nama atau slug termasuk dalam allowlist 7 aktor target aktif."""
    return ambil_nama_resmi_aktor_target(nama_atau_slug) is not None
