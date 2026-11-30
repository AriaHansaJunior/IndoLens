"""Tahap 02 (Dataset Aktor): Pelatihan JaringanFaceNet Dual Spatial Pooling dari Epoch 0 dengan Triplet Margin Loss 2-Jalur (Antar-Aktor & Open-Set Random) dan PK Shuffle Queue di GPU RTX 4060."""

import hashlib
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch

# Menambahkan root proyek, folder training_python, dan folder python ke sys.path untuk eksekusi Jupyter Notebook
FOLDER_SUBMODUL_INI = Path(__file__).resolve().parent
FOLDER_TRAINING_PYTHON = FOLDER_SUBMODUL_INI.parent
FOLDER_ROOT = FOLDER_TRAINING_PYTHON.parent
for path_tambahan in [FOLDER_ROOT, FOLDER_TRAINING_PYTHON, FOLDER_SUBMODUL_INI, FOLDER_ROOT / "python"]:
    if str(path_tambahan) not in sys.path:
        sys.path.insert(0, str(path_tambahan))

import konfigurasi_training as konfig
from config.dataset import PREPROCESSING_SIGNATURE_AKTIF
from facenet.arsitektur_facenet_manual import (
    JaringanFaceNet,
    FungsiTripletMarginLoss,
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


def tambang_triplet_online_dua_jalur(
    vektor_batch: torch.Tensor,
    label_batch: torch.Tensor,
    fungsi_loss_triplet_aktor: FungsiTripletMarginLoss,
    fungsi_loss_triplet_random: FungsiTripletMarginLoss,
    batas_margin_aktor: float = konfig.BATAS_MARGIN_TRIPLET_LOSS,
    batas_margin_random: float = konfig.BATAS_MARGIN_TRIPLET_RANDOM,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Menjalankan Online Cross-Photo Triplet Mining dengan 2 jalur negatif yang terpisah secara tegas:
    1. Jalur Antar-Aktor (0 <= label < 1000):
       - Anchor = Aktor A, Positive = Aktor A (foto asli berbeda), Negative = 6 Aktor Target Lainnya.
       - Memilih pasangan Moderately-Hard dan Semi-Hard agar ke-7 klaster identitas aktor terpisah tegas.
    2. Jalur Open-Set Random (label >= 1000):
       - Anchor = Aktor A, Positive = Aktor A (foto asli berbeda), Negative = Wajah Orang Random.
       - Memilih pasangan Semi-Hard dan Moderately-Hard (tidak hanya bergantung pada 1 outlier argmin tunggal)
         agar wajah orang asing ditolak keluar dari wilayah klaster ketujuh aktor.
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

    jumlah_anchor_valid = 0
    jumlah_anchor_ketat_benar = 0
    akumulasi_d_pos = 0.0
    akumulasi_d_neg_aktor = 0.0
    akumulasi_d_neg_random = 0.0

    for idx_a_tensor in indeks_aktor:
        idx_a = int(idx_a_tensor.item())
        label_a = int(label_batch[idx_a].item())

        # Mencari seluruh kandidat positif milik aktor yang sama (diambil dari image_id berbeda dalam batch)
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

        # JALUR 1: Negatif Antar-Aktor (murni dari 6 aktor target lainnya, tidak mencampur sampel random)
        masker_neg_aktor = (label_batch >= 0) & (label_batch < 1000) & (label_batch != label_a)
        kandidat_neg_aktor = torch.where(masker_neg_aktor)[0]
        nilai_d_neg_aktor_terdekat = float("inf")

        if kandidat_neg_aktor.numel() > 0:
            jarak_ke_neg_aktor = matriks_jarak[idx_a, kandidat_neg_aktor]
            urutan_neg_aktor = torch.argsort(jarak_ke_neg_aktor, descending=False)
            idx_n_aktor_1 = int(kandidat_neg_aktor[int(urutan_neg_aktor[0].item())].item())
            nilai_d_neg_aktor_terdekat = float(jarak_ke_neg_aktor[int(urutan_neg_aktor[0].item())].item())

            # Pasangan Antar-Aktor 1 (Batch-Hard Antar-Aktor)
            daftar_anchor_aktor_idx.append(idx_a)
            daftar_pos_aktor_idx.append(idx_p_utama)
            daftar_neg_aktor_idx.append(idx_n_aktor_1)

            # Pasangan Antar-Aktor 2 (Semi-Hard / Moderately-Hard Antar-Aktor)
            masker_sh_aktor = (jarak_ke_neg_aktor > nilai_d_pos_kedua) & (
                jarak_ke_neg_aktor < (nilai_d_pos_kedua + float(batas_margin_aktor))
            )
            if masker_sh_aktor.any():
                kandidat_sh_a = kandidat_neg_aktor[masker_sh_aktor]
                jarak_sh_a = jarak_ke_neg_aktor[masker_sh_aktor]
                idx_n_aktor_2 = int(kandidat_sh_a[int(torch.argmin(jarak_sh_a).item())].item())
            else:
                idx_urut_2 = min(1, len(urutan_neg_aktor) - 1)
                idx_n_aktor_2 = int(kandidat_neg_aktor[int(urutan_neg_aktor[idx_urut_2].item())].item())

            daftar_anchor_aktor_idx.append(idx_a)
            daftar_pos_aktor_idx.append(idx_p_kedua)
            daftar_neg_aktor_idx.append(idx_n_aktor_2)

        # JALUR 2: Negatif Open-Set Random (murni dari sampel wajah_orang_random dalam batch)
        nilai_d_neg_rand_terdekat = float("inf")
        if indeks_random.numel() > 0:
            jarak_ke_random = matriks_jarak[idx_a, indeks_random]
            urutan_neg_rand = torch.argsort(jarak_ke_random, descending=False)
            nilai_d_neg_rand_terdekat = float(jarak_ke_random[int(urutan_neg_rand[0].item())].item())

            # Fokus mendorong 2 negatif random paling dekat (hardest & 2nd-hardest) agar wajah satu-domain benar-benar menjauh dari aktor
            idx_n_rand_1 = int(indeks_random[int(urutan_neg_rand[0].item())].item())
            idx_urut_rand_2 = min(1, len(urutan_neg_rand) - 1)
            idx_n_rand_2 = int(indeks_random[int(urutan_neg_rand[idx_urut_rand_2].item())].item())

            daftar_anchor_rand_idx.append(idx_a)
            daftar_pos_rand_idx.append(idx_p_utama)
            daftar_neg_rand_idx.append(idx_n_rand_1)

            daftar_anchor_rand_idx.append(idx_a)
            daftar_pos_rand_idx.append(idx_p_kedua)
            daftar_neg_rand_idx.append(idx_n_rand_2)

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

    if not daftar_anchor_aktor_idx and not daftar_anchor_rand_idx:
        nol_tensor = vektor_batch.new_tensor(0.0)
        return nol_tensor, nol_tensor, {
            "rata_jarak_positif": 0.0,
            "rata_jarak_negatif": 0.0,
            "rata_jarak_random": 0.0,
            "persentase_jarak_benar": 0.0,
            "jumlah_triplet": 0,
            "jumlah_triplet_aktor": 0,
            "jumlah_triplet_random": 0,
        }

    if daftar_anchor_aktor_idx:
        loss_triplet_aktor, stat_aktor = fungsi_loss_triplet_aktor(
            vektor_batch[daftar_anchor_aktor_idx],
            vektor_batch[daftar_pos_aktor_idx],
            vektor_batch[daftar_neg_aktor_idx],
        )
    else:
        loss_triplet_aktor = vektor_batch.new_tensor(0.0)
        stat_aktor = {"rata_jarak_negatif": 0.0, "persentase_jarak_benar": 0.0}

    if daftar_anchor_rand_idx:
        loss_triplet_random, stat_random = fungsi_loss_triplet_random(
            vektor_batch[daftar_anchor_rand_idx],
            vektor_batch[daftar_pos_rand_idx],
            vektor_batch[daftar_neg_rand_idx],
        )
        rata_jarak_random = round(akumulasi_d_neg_random / max(1, jumlah_anchor_valid), 4)
    else:
        loss_triplet_random = vektor_batch.new_tensor(0.0)
        rata_jarak_random = round(akumulasi_d_neg_aktor / max(1, jumlah_anchor_valid), 4)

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
        "jumlah_triplet": len(daftar_anchor_aktor_idx) + len(daftar_anchor_rand_idx),
        "jumlah_triplet_aktor": len(daftar_anchor_aktor_idx),
        "jumlah_triplet_random": len(daftar_anchor_rand_idx),
    }
    return loss_triplet_aktor, loss_triplet_random, statistik_gabungan


def hitung_loss_kekompakan_aktor(
    vektor_batch: torch.Tensor,
    label_batch: torch.Tensor,
) -> torch.Tensor:
    """Mengurangi jarak pasangan lintas-foto aktor yang sama tanpa memasukkan wajah random ke klaster aktor."""
    daftar_loss_pasangan: list[torch.Tensor] = []
    for label_aktor in torch.unique(label_batch):
        if int(label_aktor.item()) < 0 or int(label_aktor.item()) >= 1000:
            continue
        vektor_satu_aktor = vektor_batch[label_batch == label_aktor]
        if len(vektor_satu_aktor) < 2:
            continue
        jarak_pasangan = torch.pdist(vektor_satu_aktor, p=2.0)
        if jarak_pasangan.numel() > 0:
            daftar_loss_pasangan.append(torch.mean(jarak_pasangan.pow(2)))
    if not daftar_loss_pasangan:
        return vektor_batch.new_tensor(0.0)
    return torch.mean(torch.stack(daftar_loss_pasangan))


# Menyediakan alias kompatibilitas pemanggilan modul
tambang_triplet_online_semihard_dan_unknown = tambang_triplet_online_dua_jalur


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

        # Menggunakan split persisten dari Tahap 01 bila tersedia; fallback deterministik jika membaca manifest format lama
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
        # Validation murni hanya menggunakan sampel_asli tanpa sampel_augmentasi
        kelompok_val_slug: dict[str, list[str]] = {
            id_g: list(asli_per_id[id_g]) for id_g in sorted(set_id_val) if id_g in asli_per_id
        }

        # Menambahkan variasi sampel_augmentasi HANYA ke kelompok train berdasarkan image_id eksplisit
        for item_aug in info_aktor.get("sampel_augmentasi", []):
            path_npy_aug = item_aug.get("path_tensor_npy")
            if not path_npy_aug or not Path(path_npy_aug).exists():
                continue
            id_gambar_aug = str(item_aug.get("image_id", "")).strip()
            if id_gambar_aug in kelompok_train_slug and id_gambar_aug not in set_id_val:
                kelompok_train_slug[id_gambar_aug].append(path_npy_aug)

        peta_train_aktor[slug_aktor] = kelompok_train_slug
        peta_val_aktor[slug_aktor] = kelompok_val_slug

    # Memisahkan sampel orang_random ke dalam kelompok train (80%) dan val (20%)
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

    if semua_item_random and all( item[2] in {"train", "val"} for item in semua_item_random ):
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

        # Jika total image_id unik aktor < jumlah_k, kembalikan seluruh image_id unik tanpa duplikasi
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
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """
    Menyusun satu batch PK + Random murni dari citra wajah asli (tanpa sampel sintetis Chimera/kacamata):
    - K citra wajah dari K image_id BERBEDA untuk setiap aktor terdaftar (label 0 .. P-1).
      Apabila suatu aktor memiliki foto unik < K, hanya mengambil sejumlah foto unik yang tersedia tanpa duplikasi.
    - M individu orang random masing-masing 1 foto unik (label 1000 .. 1000+M-1) murni sebagai sampel Negative.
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
            path_npy = generator_acak.choice(kelompok_foto_asli[kunci_id])
            tensor_wajah = muat_tensor_npy_ke_chw(path_npy)
            daftar_tensor.append(tensor_wajah)
            daftar_label.append(id_kelas)
            daftar_id_gambar_batch.append(f"{slug_aktor}:{kunci_id}")

    kunci_random_terpilih = antrean_shuffle.ambil_m_kunci_unik_random(
        jumlah_m=jumlah_individu_random,
        generator_acak=generator_acak,
    )
    for idx_rand, key_orang in enumerate(kunci_random_terpilih):
        daftar_foto_orang = antrean_shuffle.peta_orang_random[key_orang]
        path_rand = generator_acak.choice(daftar_foto_orang)
        tensor_rand = muat_tensor_npy_ke_chw(path_rand)
        id_identitas_random = 1000 + idx_rand
        daftar_tensor.append(tensor_rand)
        daftar_label.append(id_identitas_random)
        daftar_id_gambar_batch.append(f"random:{key_orang}")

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


def latih_model_facenet_triplet_loss(
    jumlah_epoch: int = konfig.JUMLAH_EPOCH_TRAINING_FACENET,
    batas_patience: int = konfig.BATAS_PATIENCE_EARLY_STOPPING_FACENET,
    jumlah_foto_per_aktor_train: int = konfig.JUMLAH_FOTO_PER_AKTOR_TRAIN,
    jumlah_foto_per_aktor_val: int = konfig.JUMLAH_FOTO_PER_AKTOR_VAL,
    jumlah_individu_random_per_batch: int = konfig.JUMLAH_INDIVIDU_RANDOM_PER_BATCH,
    langkah_train_per_epoch: int = konfig.JUMLAH_LANGKAH_TRAIN_PER_EPOCH,
    langkah_val_per_epoch: int = konfig.JUMLAH_LANGKAH_VAL_PER_EPOCH,
    laju_belajar_awal: float = konfig.LAJU_BELAJAR_AWAL_FACENET,
    batas_margin_triplet: float = konfig.BATAS_MARGIN_TRIPLET_LOSS,
    batas_margin_random: float = konfig.BATAS_MARGIN_TRIPLET_RANDOM,
    bobot_loss_random: float = konfig.BOBOT_LOSS_TRIPLET_RANDOM,
    bobot_loss_kekompakan_aktor: float = konfig.BOBOT_LOSS_KEKOMPAKAN_AKTOR,
    dimensi_embedding: int = konfig.DIMENSI_VEKTOR_EMBEDDING_FACENET,
) -> dict:
    """
    Mengambil tensor wajah 160x160 dari manifest_preprocessing_wajah.json (hasil Tahap 01),
    menginisialisasi JaringanFaceNet Dual Spatial Pooling dari Epoch 0,
    dan melatihnya murni dengan Triplet Margin Loss 2-Jalur (Antar-Aktor + Open-Set Random)
    menggunakan PK Shuffle Queue serta evaluasi validasi deterministik di GPU RTX 4060.
    Menyimpan bobot terbaik ke storage/app/ai/weights/hasil_training_facenet_aktor.pth.
    """
    konfig.aktifkan_output_notebook_unlimited()
    konfig.pastikan_semua_folder_tersedia()
    path_manifest_crop = konfig.FOLDER_CROP_WAJAH_160X160 / "manifest_preprocessing_wajah.json"
    if not path_manifest_crop.exists():
        raise FileNotFoundError(
            f"Manifest preprocessing wajah belum ditemukan di: {path_manifest_crop}\n"
            "Jalankan Tahap 01 (ekstrak_dan_preprocess_wajah_dataset) terlebih dahulu."
        )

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

    jumlah_aktor_p = len(daftar_slug_aktor)
    jumlah_random_train_aktif = min(int(jumlah_individu_random_per_batch), len(random_train)) if random_train else 0
    jumlah_random_val_aktif = min(int(jumlah_individu_random_per_batch), len(random_val)) if random_val else 0
    ukuran_batch_train_aktual = (jumlah_aktor_p * int(jumlah_foto_per_aktor_train)) + jumlah_random_train_aktif
    ukuran_batch_val_aktual = (jumlah_aktor_p * int(jumlah_foto_per_aktor_val)) + jumlah_random_val_aktif

    jaringan_facenet = JaringanFaceNet(
        dimensi_embedding=int(dimensi_embedding),
        peluang_dropout=0.20,
    ).to(objek_device_gpu)
    meta_arsitektur = jaringan_facenet.ambil_metadata_arsitektur()

    print("=" * 78)
    print("  TAHAP 02: PELATIHAN FACENET DUAL SPATIAL POOLING & TRIPLET LOSS 2-JALUR (RTX 4060)")
    print("=" * 78)
    print(f"[*] Perangkat Komputasi GPU     : {info_perangkat_gpu['nama_gpu']} ({info_perangkat_gpu['vram_gb']} GB VRAM)")
    print(f"[*] Indeks Perangkat            : {info_perangkat_gpu['device_pytorch']} ({info_perangkat_gpu['catatan_task_manager']})")
    print(
        f"[*] Arsitektur & Parameter      : {meta_arsitektur['arsitektur']} (v{meta_arsitektur['checkpoint_version']}) | "
        f"{meta_arsitektur['total_parameter']:,} parameter | Dimensi = {meta_arsitektur['dimensi_embedding']}-D"
    )
    print(
        f"[*] Jumlah Aktor & Orang Random : {jumlah_aktor_p} aktor | Train Random={len(random_train)} "
        f"(Satu-Domain={jumlah_satu_domain_train}), Val Random={len(random_val)} (Satu-Domain={jumlah_satu_domain_val})"
    )
    print(f"[*] Target Epoch & Patience     : Maks {jumlah_epoch} Epoch (Early Stopping Patience = {batas_patience})")
    print(
        f"[*] Komposisi Batch PK + Random : Train = ({jumlah_aktor_p}x{jumlah_foto_per_aktor_train}) + {jumlah_random_train_aktif} = {ukuran_batch_train_aktual} sampel "
        f"({langkah_train_per_epoch} langkah/epoch) | Val = ({jumlah_aktor_p}x{jumlah_foto_per_aktor_val}) + {jumlah_random_val_aktif} = {ukuran_batch_val_aktual} sampel"
    )
    print(
        f"[*] Rumus Fungsi Loss Murni     : L_total = L_triplet_aktor(m={batas_margin_triplet}) + "
        f"{bobot_loss_random} * L_triplet_random(m={batas_margin_random}) + "
        f"{bobot_loss_kekompakan_aktor} * L_kekompakan_aktor"
    )

    fungsi_loss_triplet_aktor = FungsiTripletMarginLoss(batas_margin=batas_margin_triplet)
    fungsi_loss_triplet_random = FungsiTripletMarginLoss(batas_margin=batas_margin_random)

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
    val_loss_terbaik = float("inf")
    akurasi_triplet_terbaik = -1.0
    epoch_terbaik = 0
    hitung_tanpa_perbaikan = 0
    info_dimensi_terbaik = {"dimensi_efektif_95_persen": 0, "rasio_variansi_top3": 0.0}
    kelas_progress_bar = muat_kelas_progress_bar_training()
    ukuran_wajah_input = int(konfig.UKURAN_RESOLUSI_WAJAH_FACENET[0])

    for nomor_epoch in range(1, jumlah_epoch + 1):
        generator_train = random.Random(konfig.NILAI_SEED_ACAK + (nomor_epoch * 1009))
        # Seed validasi dikunci tetap di setiap epoch agar perbandingan ValLoss dari Epoch 1 s/d 60 deterministik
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
        akumulasi_loss_kekompakan_train = 0.0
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
            )
            tensor_batch = tensor_batch.to(objek_device_gpu)
            label_batch = label_batch.to(objek_device_gpu)

            optimizer_adamw.zero_grad()
            vektor_batch = jaringan_facenet(tensor_batch)

            loss_triplet_aktor, loss_triplet_random, stat_batch = tambang_triplet_online_dua_jalur(
                vektor_batch=vektor_batch,
                label_batch=label_batch,
                fungsi_loss_triplet_aktor=fungsi_loss_triplet_aktor,
                fungsi_loss_triplet_random=fungsi_loss_triplet_random,
                batas_margin_aktor=batas_margin_triplet,
                batas_margin_random=batas_margin_random,
            )

            loss_kekompakan_aktor = hitung_loss_kekompakan_aktor(vektor_batch, label_batch)
            loss_total = (
                loss_triplet_aktor
                + (float(bobot_loss_random) * loss_triplet_random)
                + (float(bobot_loss_kekompakan_aktor) * loss_kekompakan_aktor)
            )
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(daftar_parameter_dilatih, max_norm=2.0)
            optimizer_adamw.step()

            akumulasi_loss_train += float(loss_total.item())
            akumulasi_loss_kekompakan_train += float(loss_kekompakan_aktor.item())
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

        # Mengevaluasi performa pemisahan jarak positif lintas-foto vs negatif & random pada split validasi deterministik
        jaringan_facenet.eval()

        akumulasi_loss_val = 0.0
        akumulasi_loss_kekompakan_val = 0.0
        akumulasi_jarak_pos_val = 0.0
        akumulasi_jarak_neg_val = 0.0
        akumulasi_jarak_rand_val = 0.0
        akumulasi_benar_val = 0.0
        jumlah_batch_val = 0
        total_sampel_val = 0
        kumpulan_vektor_val_epoch: list[np.ndarray] = []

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
                loss_kekompakan_val = hitung_loss_kekompakan_aktor(vektor_val, label_val)
                loss_val_gabungan = (
                    loss_val_aktor
                    + (float(bobot_loss_random) * loss_val_random)
                    + (float(bobot_loss_kekompakan_aktor) * loss_kekompakan_val)
                )

                akumulasi_loss_val += float(loss_val_gabungan.item())
                akumulasi_loss_kekompakan_val += float(loss_kekompakan_val.item())
                akumulasi_jarak_pos_val += stat_val["rata_jarak_positif"]
                akumulasi_jarak_neg_val += stat_val["rata_jarak_negatif"]
                akumulasi_jarak_rand_val += stat_val["rata_jarak_random"]
                akumulasi_benar_val += stat_val["persentase_jarak_benar"]
                jumlah_batch_val += 1
                total_sampel_val += int(stat_val["jumlah_triplet"])

                if len(kumpulan_vektor_val_epoch) < 400:
                    for baris_v in vektor_val.detach().cpu().numpy():
                        kumpulan_vektor_val_epoch.append(baris_v)

        rata_loss_train = round(akumulasi_loss_train / max(1, jumlah_batch_train), 4)
        rata_loss_kekompakan_train = round(akumulasi_loss_kekompakan_train / max(1, jumlah_batch_train), 4)
        rata_benar_train = round(akumulasi_benar_train / max(1, jumlah_batch_train), 2)
        rata_loss_val = round(akumulasi_loss_val / max(1, jumlah_batch_val), 4)
        rata_loss_kekompakan_val = round(akumulasi_loss_kekompakan_val / max(1, jumlah_batch_val), 4)
        rata_jarak_pos = round(akumulasi_jarak_pos_val / max(1, jumlah_batch_val), 4)
        rata_jarak_neg = round(akumulasi_jarak_neg_val / max(1, jumlah_batch_val), 4)
        rata_jarak_rand = round(akumulasi_jarak_rand_val / max(1, jumlah_batch_val), 4)
        rata_benar_val = round(akumulasi_benar_val / max(1, jumlah_batch_val), 2)
        info_dimensi_epoch = hitung_dimensi_efektif_svd(kumpulan_vektor_val_epoch)

        data_satu_epoch = {
            "epoch": nomor_epoch,
            "train_total_loss": rata_loss_train,
            "train_loss_kekompakan_aktor": rata_loss_kekompakan_train,
            "train_triplet_accuracy_persen": rata_benar_train,
            "val_triplet_loss": rata_loss_val,
            "val_loss_kekompakan_aktor": rata_loss_kekompakan_val,
            "val_jarak_positif": rata_jarak_pos,
            "val_jarak_negatif": rata_jarak_neg,
            "val_jarak_random": rata_jarak_rand,
            "val_triplet_accuracy_persen": rata_benar_val,
            "dimensi_efektif_95_persen": info_dimensi_epoch["dimensi_efektif_95_persen"],
            "rasio_variansi_top3": info_dimensi_epoch["rasio_variansi_top3"],
            "learning_rate": round(float(optimizer_adamw.param_groups[0]["lr"]), 6),
        }
        riwayat_epoch.append(data_satu_epoch)

        print(
            f"{'':>11} {'val':>10} {total_sampel_val:>10} "
            f"{rata_loss_val:>10.4f} {rata_jarak_pos:>10.3f} "
            f"{rata_jarak_neg:>10.3f} {f'{rata_benar_val:.1f}%':>10}"
        )

        membaik = (rata_loss_val < val_loss_terbaik - 1e-4) or (
            abs(rata_loss_val - val_loss_terbaik) <= 1e-4 and rata_benar_val > akurasi_triplet_terbaik
        )
        if membaik:
            val_loss_terbaik = rata_loss_val
            akurasi_triplet_terbaik = rata_benar_val
            epoch_terbaik = nomor_epoch
            hitung_tanpa_perbaikan = 0
            # Menyimpan metrik SVD dari epoch_terbaik agar selaras 1:1 dengan checkpoint terbaik
            info_dimensi_terbaik = dict(info_dimensi_epoch)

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
                    "bobot_loss_random": float(bobot_loss_random),
                    "bobot_loss_kekompakan_aktor": float(bobot_loss_kekompakan_aktor),
                    "epoch_terbaik": epoch_terbaik,
                    "val_triplet_loss_terbaik": val_loss_terbaik,
                    "val_triplet_accuracy_persen": akurasi_triplet_terbaik,
                    "dimensi_efektif_95_persen": info_dimensi_terbaik["dimensi_efektif_95_persen"],
                    "rasio_variansi_top3": info_dimensi_terbaik["rasio_variansi_top3"],
                    "state_dict_model": jaringan_facenet.state_dict(),
                },
                str(konfig.FILE_BOBOT_HASIL_TRAINING_FACENET),
            )
        else:
            hitung_tanpa_perbaikan += 1
            if hitung_tanpa_perbaikan >= batas_patience:
                print(
                    f"\n[Early Stopping] Val loss sudah stabil selama {batas_patience} epoch berturut-turut. "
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
            f"\n[OK] Model terbaik dari Epoch {epoch_terbaik} dipertahankan murni dari validasi 80/20 "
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
            "ukuran_batch_train_aktual": ukuran_batch_train_aktual,
            "ukuran_batch_val_aktual": ukuran_batch_val_aktual,
            "langkah_train_per_epoch": int(langkah_train_per_epoch),
            "langkah_val_per_epoch": int(langkah_val_per_epoch),
        },
        "konfigurasi_triplet_loss": {
            "margin_triplet_aktor": float(batas_margin_triplet),
            "margin_triplet_random": float(batas_margin_random),
            "bobot_loss_random": float(bobot_loss_random),
            "bobot_loss_kekompakan_aktor": float(bobot_loss_kekompakan_aktor),
        },
        "jumlah_epoch_dijalankan": len(riwayat_epoch),
        "epoch_terbaik": epoch_terbaik,
        "val_triplet_loss_terbaik": val_loss_terbaik,
        "val_triplet_accuracy_terbaik_persen": akurasi_triplet_terbaik,
        "kesehatan_dimensi_embedding": info_dimensi_terbaik,
        "durasi_training_detik": durasi_detik,
        "riwayat_epoch": riwayat_epoch,
    }

    path_laporan_facenet = konfig.FOLDER_HASIL_TRAINING_FACENET / "ringkasan_hasil_training_facenet.json"
    path_laporan_facenet.write_text(json.dumps(data_hasil_training_facenet, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("  PELATIHAN FACENET TRIPLET LOSS 2-JALUR SELESAI")
    print("=" * 78)
    print(f"[OK] Bobot terbaik disimpan ke : {konfig.FILE_BOBOT_HASIL_TRAINING_FACENET}")
    print(f"[OK] Fingerprint Model (.pth)  : {model_sig} (Preprocessing Sig: {preprocessing_sig})")
    print(f"[OK] Epoch terbaik             : Epoch {epoch_terbaik} (Val Loss = {val_loss_terbaik}, Acc = {akurasi_triplet_terbaik}%)")
    print(
        f"[OK] Dimensi efektif 95% (SVD) : {info_dimensi_terbaik['dimensi_efektif_95_persen']} dimensi "
        f"(Top-3 var = {info_dimensi_terbaik['rasio_variansi_top3'] * 100:.1f}%)"
    )
    print(f"[OK] Durasi pelatihan          : {durasi_detik} detik")

    return data_hasil_training_facenet


if __name__ == "__main__":
    latih_model_facenet_triplet_loss()
