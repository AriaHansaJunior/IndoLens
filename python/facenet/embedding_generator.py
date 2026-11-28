"""Modul ekstraksi vektor embedding menggunakan JaringanFaceNet Dual Spatial Pooling."""

import hashlib
from pathlib import Path
import numpy as np
import torch

from config.config import FILE_BOBOT_HASIL_TRAINING_FACENET
from config.dataset import (
    EMBEDDING_PATH,
    DIMENSI_EMBEDDING_FACENET,
    BATAS_AMBANG_JARAK_EUCLIDEAN,
    UKURAN_RESOLUSI_WAJAH_FACENET,
    PREPROCESSING_SIGNATURE_AKTIF,
)
from facenet.arsitektur_facenet_manual import JaringanFaceNet
from utils.image_loader import baca_file_gambar_ke_array, ubah_format_bgr_ke_rgb
from utils.image_preprocessor import (
    ubah_ukuran_piksel_wajah,
    normalisasi_piksel_standar,
    ubah_array_ke_tensor_chw,
)

# Menyimpan instance model FaceNet hasil training beserta metadata fingerprint file .pth yang termuat di memori
_MODEL_FACENET_TERLATIH: JaringanFaceNet | None = None
_PERANGKAT_KOMPUTASI_FACENET: torch.device | None = None
_PATH_BOBOT_TERMUAT: str = ""
_MTIME_BOBOT_TERMUAT: float = 0.0
_METADATA_CHECKPOINT_TERMUAT: dict = {}


def hitung_signature_file_bobot(path_file_bobot: Path | str) -> str:
    """
    Menghitung fingerprint SHA-256 lengkap (64 karakter heksadesimal) dari file .pth final di disk.
    Nilai hash ini tidak pernah ditulis kembali ke dalam file .pth agar tidak terjadi perubahan hash sirkular.
    """
    path_obj = Path(path_file_bobot)
    if not path_obj.exists() or not path_obj.is_file():
        return ""
    penghitung_sha = hashlib.sha256()
    with open(path_obj, "rb") as file_baca:
        for potongan in iter(lambda: file_baca.read(65536), b""):
            penghitung_sha.update(potongan)
    return penghitung_sha.hexdigest()


def pilih_perangkat_komputasi_facenet() -> torch.device:
    """
    Memilih perangkat GPU NVIDIA GeForce RTX 4060 Laptop GPU (indeks cuda:0 di PyTorch / GPU 1 di Task Manager)
    agar ekstraksi vektor embedding berjalan di atas akselerasi CUDA.
    """
    global _PERANGKAT_KOMPUTASI_FACENET
    if _PERANGKAT_KOMPUTASI_FACENET is not None:
        return _PERANGKAT_KOMPUTASI_FACENET

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        indeks_gpu = 0
        for indeks_uji in range(torch.cuda.device_count()):
            nama_gpu = torch.cuda.get_device_name(indeks_uji).upper()
            if "RTX" in nama_gpu or "NVIDIA" in nama_gpu:
                indeks_gpu = indeks_uji
                break
        _PERANGKAT_KOMPUTASI_FACENET = torch.device(f"cuda:{indeks_gpu}")
    else:
        _PERANGKAT_KOMPUTASI_FACENET = torch.device("cpu")

    return _PERANGKAT_KOMPUTASI_FACENET


def muat_model_hasil_training_facenet(
    path_bobot_facenet: Path | str | None = None,
) -> JaringanFaceNet:
    """
    Memuat bobot hasil_training_facenet_aktor.pth ke dalam JaringanFaceNet (torch.nn.Module)
    dengan membaca dimensi_embedding dan identitas arsitektur langsung dari checkpoint,
     serta memperbarui cache otomatis apabila path atau waktu modifikasi (mtime) file .pth berubah.
    """
    global _MODEL_FACENET_TERLATIH, _PATH_BOBOT_TERMUAT, _MTIME_BOBOT_TERMUAT, _METADATA_CHECKPOINT_TERMUAT

    path_target = (
        Path(path_bobot_facenet).resolve()
        if path_bobot_facenet is not None
        else Path(FILE_BOBOT_HASIL_TRAINING_FACENET).resolve()
    )
    if not path_target.exists():
        raise FileNotFoundError(
            f"Bobot hasil training FaceNet belum ditemukan di: {path_target}\n"
            "Jalankan Notebook_02_Training_Dataset_Wajah_Aktor.ipynb pada folder "
            "training_python/02_training_dataset_wajah_aktor terlebih dahulu."
        )

    mtime_sekarang = float(path_target.stat().st_mtime)
    if (
        _MODEL_FACENET_TERLATIH is not None
        and _PATH_BOBOT_TERMUAT == str(path_target)
        and abs(mtime_sekarang - _MTIME_BOBOT_TERMUAT) <= 1e-6
    ):
        return _MODEL_FACENET_TERLATIH

    perangkat_aktif = pilih_perangkat_komputasi_facenet()
    data_checkpoint = torch.load(str(path_target), map_location=perangkat_aktif, weights_only=False)

    if isinstance(data_checkpoint, dict) and (
        "state_dict_model" in data_checkpoint or "model_state_dict" in data_checkpoint
    ):
        if bool(data_checkpoint.get("pretrained_digunakan", False)):
            raise ValueError("Pelanggaran Zero Pre-Trained Policy: checkpoint menandai pretrained_digunakan=True.")

        dimensi_ckpt = int(data_checkpoint.get("dimensi_embedding", DIMENSI_EMBEDDING_FACENET))
        arsitektur_ckpt = str(data_checkpoint.get("arsitektur", JaringanFaceNet.NAMA_ARSITEKTUR))
        versi_ckpt = str(data_checkpoint.get("checkpoint_version", JaringanFaceNet.VERSI_CHECKPOINT))
        preproc_ckpt = str(data_checkpoint.get("preprocessing_signature", PREPROCESSING_SIGNATURE_AKTIF))
        state_dict_target = (
            data_checkpoint["state_dict_model"]
            if "state_dict_model" in data_checkpoint
            else data_checkpoint["model_state_dict"]
        )
    else:
        dimensi_ckpt = int(DIMENSI_EMBEDDING_FACENET)
        arsitektur_ckpt = JaringanFaceNet.NAMA_ARSITEKTUR
        versi_ckpt = JaringanFaceNet.VERSI_CHECKPOINT
        preproc_ckpt = PREPROCESSING_SIGNATURE_AKTIF
        state_dict_target = data_checkpoint

    jaringan_facenet = JaringanFaceNet(dimensi_embedding=dimensi_ckpt)
    try:
        jaringan_facenet.load_state_dict(state_dict_target, strict=True)
    except RuntimeError as galat_dimensi:
        raise RuntimeError(
            f"Checkpoint {path_target.name} (arsitektur={arsitektur_ckpt}, dim={dimensi_ckpt}) tidak kompatibel "
            f"dengan definisi {JaringanFaceNet.NAMA_ARSITEKTUR} saat ini. "
            "Jalankan ulang Tahap 01 s/d Tahap 04 pada Notebook_02_Training_Dataset_Wajah_Aktor.ipynb. "
            f"Detail: {galat_dimensi}"
        ) from galat_dimensi

    jaringan_facenet.to(perangkat_aktif)
    jaringan_facenet.eval()

    signature_file = hitung_signature_file_bobot(path_target)
    _MODEL_FACENET_TERLATIH = jaringan_facenet
    _PATH_BOBOT_TERMUAT = str(path_target)
    _MTIME_BOBOT_TERMUAT = mtime_sekarang
    _METADATA_CHECKPOINT_TERMUAT = {
        "model_signature": signature_file,
        "arsitektur": JaringanFaceNet.NAMA_ARSITEKTUR,
        "checkpoint_arsitektur_tersimpan": arsitektur_ckpt,
        "checkpoint_version": versi_ckpt,
        "dimensi_embedding": dimensi_ckpt,
        "preprocessing_signature": preproc_ckpt,
        "path_bobot": str(path_target),
        "mtime_bobot": mtime_sekarang,
    }
    return _MODEL_FACENET_TERLATIH


def ambil_metadata_model_facenet_aktif(
    path_bobot_facenet: Path | str | None = None,
) -> dict:
    """
    Mengembalikan metadata lengkap dari checkpoint FaceNet yang sedang aktif
    (model_signature SHA-256 file .pth final, arsitektur, checkpoint_version, dimensi_embedding, preprocessing_signature).
    """
    muat_model_hasil_training_facenet(path_bobot_facenet)
    return dict(_METADATA_CHECKPOINT_TERMUAT)


def validasi_vektor_keluaran_model(
    vektor_keluaran: np.ndarray,
    dimensi_diharapkan: int,
) -> np.ndarray:
    """
    Memvalidasi dimensi dan nilai numerik vektor embedding tanpa pemotongan (slice) dan tanpa penambalan nol (np.pad).
    Melempar ValueError eksplisit apabila dimensi tidak cocok atau mengandung NaN/Inf.
    """
    vektor_flat = np.asarray(vektor_keluaran, dtype=np.float32).flatten()
    if len(vektor_flat) != int(dimensi_diharapkan):
        raise ValueError(
            f"Dimensi vektor embedding ({len(vektor_flat)}-D) tidak cocok dengan dimensi model ({dimensi_diharapkan}-D). "
            "Dilarang melakukan pemotongan atau penambalan nol (np.pad) secara diam-diam."
        )
    if np.isnan(vektor_flat).any() or np.isinf(vektor_flat).any():
        raise ValueError("Vektor embedding mengandung nilai NaN atau Inf yang tidak valid.")

    panjang_norm_l2 = float(np.linalg.norm(vektor_flat))
    if panjang_norm_l2 <= 0.0:
        raise ValueError("Vektor embedding memiliki norma L2 bernilai nol.")
    return (vektor_flat / panjang_norm_l2).astype(np.float32)


def ekstrak_vektor_embedding_wajah(
    input_citra_wajah,
    model_facenet_aktif: JaringanFaceNet | None = None,
    sudah_ternormalisasi: bool = False,
) -> np.ndarray:
    """
    Mengubah potongan gambar wajah persegi (file path, array BGR/RGB, atau tensor 160x160 ternormalisasi)
    menjadi vektor embedding ternormalisasi L2 (float32) menggunakan 1x forward pass JaringanFaceNet di GPU RTX 4060.
    """
    model_aktif = model_facenet_aktif or muat_model_hasil_training_facenet()
    perangkat_aktif = next(model_aktif.parameters()).device
    dimensi_target = int(getattr(model_aktif, "dimensi_embedding", DIMENSI_EMBEDDING_FACENET))

    if sudah_ternormalisasi and isinstance(input_citra_wajah, np.ndarray):
        array_ternormalisasi = input_citra_wajah.astype(np.float32)
    else:
        if isinstance(input_citra_wajah, (str, Path)):
            citra_bgr = baca_file_gambar_ke_array(input_citra_wajah)
            citra_rgb = ubah_format_bgr_ke_rgb(citra_bgr)
        else:
            citra_rgb = ubah_format_bgr_ke_rgb(input_citra_wajah)

        citra_160x160 = ubah_ukuran_piksel_wajah(
            citra_rgb,
            ukuran_target=UKURAN_RESOLUSI_WAJAH_FACENET,
        )
        array_ternormalisasi = normalisasi_piksel_standar(citra_160x160)

    tensor_masukan = ubah_array_ke_tensor_chw(array_ternormalisasi).to(perangkat_aktif)

    with torch.no_grad():
        vektor_keluaran = model_aktif(tensor_masukan).detach().cpu().numpy().flatten()

    return validasi_vektor_keluaran_model(vektor_keluaran, dimensi_target)


def ekstrak_embedding_wajah_tahan_tolehan(
    input_citra_wajah,
    model_facenet_aktif: JaringanFaceNet | None = None,
    sudah_ternormalisasi: bool = False,
) -> np.ndarray:
    """
    Mengekstrak vektor embedding gabungan antara pandangan asli dan cermin horizontal (flip setelah normalisasi)
    dalam satu batch GPU berukuran 2 agar hasil ekstraksi invarian terhadap orientasi cermin horizontal
    dan konsisten 100% antara database referensi (.npy), evaluasi validasi, serta kamera real-time.
    """
    model_aktif = model_facenet_aktif or muat_model_hasil_training_facenet()
    perangkat_aktif = next(model_aktif.parameters()).device
    dimensi_target = int(getattr(model_aktif, "dimensi_embedding", DIMENSI_EMBEDDING_FACENET))

    if sudah_ternormalisasi and isinstance(input_citra_wajah, np.ndarray):
        array_asli = input_citra_wajah.astype(np.float32)
    else:
        if isinstance(input_citra_wajah, (str, Path)):
            citra_bgr = baca_file_gambar_ke_array(input_citra_wajah)
            citra_rgb = ubah_format_bgr_ke_rgb(citra_bgr)
        else:
            citra_rgb = ubah_format_bgr_ke_rgb(input_citra_wajah)

        citra_160x160 = ubah_ukuran_piksel_wajah(
            citra_rgb,
            ukuran_target=UKURAN_RESOLUSI_WAJAH_FACENET,
        )
        array_asli = normalisasi_piksel_standar(citra_160x160)

    # Membalik array yang sudah dinormalisasi pada sumbu horizontal agar CLAHE cukup dijalankan satu kali
    array_cermin = np.ascontiguousarray(array_asli[:, ::-1, :]) if array_asli.ndim == 3 else array_asli

    tensor_asli = ubah_array_ke_tensor_chw(array_asli)
    tensor_cermin = ubah_array_ke_tensor_chw(array_cermin)
    tensor_batch = torch.cat([tensor_asli, tensor_cermin], dim=0).to(perangkat_aktif)

    with torch.no_grad():
        keluaran_batch = model_aktif(tensor_batch).detach().cpu().numpy()

    vektor_asli = validasi_vektor_keluaran_model(keluaran_batch[0], dimensi_target)
    vektor_cermin = validasi_vektor_keluaran_model(keluaran_batch[1], dimensi_target)
    vektor_gabungan = vektor_asli + vektor_cermin
    return validasi_vektor_keluaran_model(vektor_gabungan, dimensi_target)


def simpan_vektor_embedding_ke_npy(
    vektor_embedding: np.ndarray,
    path_file_output: str | Path,
) -> str:
    """
    Menyimpan array vektor embedding ke dalam file biner .npy pada folder python/embeddings/.
    """
    path_tujuan = Path(path_file_output)
    path_tujuan.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path_tujuan), np.asarray(vektor_embedding, dtype=np.float32))
    return str(path_tujuan)


def muat_daftar_embedding_aktor(
    nama_slug_aktor: str,
    folder_dasar_embedding: str | Path = EMBEDDING_PATH,
) -> list[dict]:
    """
    Mendelegasikan pemuatan daftar embedding satu aktor ke implementasi resmi di recognition/embedding_matcher.py.
    """
    from recognition.embedding_matcher import muat_embedding_satu_aktor

    return muat_embedding_satu_aktor(
        nama_slug_aktor=nama_slug_aktor,
        folder_dasar_embedding=folder_dasar_embedding,
    )


def hitung_jarak_euclidean_vektor(vektor_pertama, vektor_kedua) -> float:
    """
    Mendelegasikan perhitungan jarak Euclidean ke implementasi resmi di recognition/euclidean_distance.py.
    """
    from recognition.euclidean_distance import hitung_jarak_euclidean

    return hitung_jarak_euclidean(vektor_pertama, vektor_kedua)


def cari_kecocokan_aktor_terdekat(
    vektor_wajah_input: np.ndarray,
    kamus_semua_embedding_aktor: dict,
    batas_ambang_jarak: float = BATAS_AMBANG_JARAK_EUCLIDEAN,
) -> dict:
    """
    Mendelegasikan pencocokan aktor terdekat ke satu-satunya implementasi resmi di recognition/embedding_matcher.py.
    """
    from recognition.embedding_matcher import cari_kecocokan_aktor_terdekat as _cari_kecocokan_resmi

    return _cari_kecocokan_resmi(
        vektor_wajah_input=vektor_wajah_input,
        kamus_semua_embedding_aktor=kamus_semua_embedding_aktor,
        batas_ambang_jarak=batas_ambang_jarak,
    )


# Menyediakan alias fungsi untuk menjaga kompatibilitas pemanggilan lintas modul di folder python/
load_facenet_model = muat_model_hasil_training_facenet
generate_embedding = ekstrak_vektor_embedding_wajah
generate_pose_tolerant_embedding = ekstrak_embedding_wajah_tahan_tolehan
save_embedding = simpan_vektor_embedding_ke_npy
load_actor_embeddings = muat_daftar_embedding_aktor
calculate_euclidean_distance = hitung_jarak_euclidean_vektor
find_best_match = cari_kecocokan_aktor_terdekat
