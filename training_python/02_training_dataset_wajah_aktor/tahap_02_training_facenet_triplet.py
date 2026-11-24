"""Tahap 02 (Dataset Aktor): Pelatihan JaringanFaceNet dari Epoch 0 dengan Online Hard-Triplet, Diskriminasi Instance Unknown, Negatif Kacamata/Struktur, dan Dekorasi Dimensi di GPU RTX 4060."""

import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Menambahkan root proyek, folder training_python, dan folder python ke sys.path untuk eksekusi Jupyter Notebook
FOLDER_SUBMODUL_INI = Path(__file__).resolve().parent
FOLDER_TRAINING_PYTHON = FOLDER_SUBMODUL_INI.parent
FOLDER_ROOT = FOLDER_TRAINING_PYTHON.parent
for path_tambahan in [FOLDER_ROOT, FOLDER_TRAINING_PYTHON, FOLDER_SUBMODUL_INI, FOLDER_ROOT / "python"]:
    if str(path_tambahan) not in sys.path:
        sys.path.insert(0, str(path_tambahan))

import konfigurasi_training as konfig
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
    dan mengubah dimensinya menjadi tensor PyTorch [3, 160, 160].
    """
    array_hwc = np.load(str(path_file_npy)).astype(np.float32)
    if array_hwc.ndim == 3 and array_hwc.shape[2] == 3:
        return torch.from_numpy(array_hwc).permute(2, 0, 1).float()
    return torch.from_numpy(array_hwc).float()


def buat_sampel_negatif_sintetis(tensor_anchor_chw: torch.Tensor, generator_acak: random.Random) -> torch.Tensor:
    """
    Membentuk tensor negatif pembanding secara matematis (rotasi 180 derajat, inversi kontras, dan pengacakan blok)
    hanya apabila di dalam folder dataset baru tersedia 1 aktor dan folder wajah_orang_random masih kosong.
    """
    tensor_neg = torch.flip(tensor_anchor_chw, dims=[1, 2]).clone()
    tensor_neg = -tensor_neg
    shift_piksel = generator_acak.randint(25, 80)
    tensor_neg = torch.roll(tensor_neg, shifts=(shift_piksel, shift_piksel), dims=(1, 2))
    return tensor_neg


def buat_negatif_kacamata_dan_struktur_sintetis(
    tensor_wajah_1: torch.Tensor,
    tensor_wajah_2: torch.Tensor,
    generator_acak: random.Random,
) -> torch.Tensor:
    """
    Membentuk sampel Hard Negative biometrik dengan menggabungkan area mata/kacamata dan area rahang/mulut
    yang berbeda serta menambahkan bingkai kacamata sintetis pada citra wajah.
    Mencegah jaringan menyamakan dua orang berbeda hanya karena kemiripan warna kulit atau bentuk rahang.
    """
    negatif_baru = tensor_wajah_1.clone()
    _, tinggi, lebar = negatif_baru.shape

    # Menukar bagian atas (mata/alis) atau bagian bawah (hidung/mulut/dagu) dengan wajah identitas lain
    batas_potong_y = generator_acak.randint(int(tinggi * 0.42), int(tinggi * 0.56))
    if generator_acak.random() < 0.50:
        negatif_baru[:, :batas_potong_y, :] = tensor_wajah_2[:, :batas_potong_y, :]
    else:
        negatif_baru[:, batas_potong_y:, :] = tensor_wajah_2[:, batas_potong_y:, :]

    # Menggambar bingkai kacamata sintetis beserta jembatan hidung dan pantulan lensa
    y_atas = generator_acak.randint(int(tinggi * 0.28), int(tinggi * 0.34))
    y_bawah = min(tinggi - 4, y_atas + generator_acak.randint(26, 36))
    x_kiri_1, x_kanan_1 = int(lebar * 0.12), int(lebar * 0.44)
    x_kiri_2, x_kanan_2 = int(lebar * 0.56), int(lebar * 0.88)
    tebal_bingkai = generator_acak.randint(2, 4)
    nilai_bingkai = float(generator_acak.choice([-1.8, -1.4, 1.5, 1.9]))

    for x_a, x_b in [(x_kiri_1, x_kanan_1), (x_kiri_2, x_kanan_2)]:
        negatif_baru[:, y_atas : y_atas + tebal_bingkai, x_a:x_b] = nilai_bingkai
        negatif_baru[:, y_bawah - tebal_bingkai : y_bawah, x_a:x_b] = nilai_bingkai
        negatif_baru[:, y_atas:y_bawah, x_a : x_a + tebal_bingkai] = nilai_bingkai
        negatif_baru[:, y_atas:y_bawah, x_b - tebal_bingkai : x_b] = nilai_bingkai
        # Menambahkan efek bias pantulan lensa kacamata
        negatif_baru[:, y_atas + tebal_bingkai : y_bawah - tebal_bingkai, x_a + tebal_bingkai : x_b - tebal_bingkai] *= 0.82
        negatif_baru[:, y_atas + tebal_bingkai + 3 : y_atas + tebal_bingkai + 7, x_a + 6 : x_b - 8] += 0.95

    # Menggambar jembatan penghubung kacamata di atas pangkal hidung
    y_jembatan = (y_atas + y_bawah) // 2
    negatif_baru[:, y_jembatan - 1 : y_jembatan + 2, x_kanan_1:x_kiri_2] = nilai_bingkai
    return negatif_baru


class LapisanKlasifikasiCosine(nn.Module):
    """
    Menyediakan prototipe pusat kelas aktor berbasis CosFace serta fungsi penolakan open-set
    agar seluruh sampel Unknown dan Hard Negative berada jauh dari seluruh 12 prototipe aktor.
    """

    def __init__(
        self,
        dimensi_embedding: int,
        jumlah_kelas_aktor: int,
        skala_logit: float = 10.0,
        margin_kosine: float = 0.10,
    ):
        super().__init__()
        self.skala_logit = float(skala_logit)
        self.margin_kosine = float(margin_kosine)
        self.bobot_kelas = nn.Parameter(torch.empty(jumlah_kelas_aktor, dimensi_embedding))
        nn.init.xavier_uniform_(self.bobot_kelas)

    def forward(self, vektor_embedding_l2: torch.Tensor, label_kelas: torch.Tensor) -> torch.Tensor:
        bobot_ternormalisasi = F.normalize(self.bobot_kelas, p=2, dim=1)
        kosine_mentah = F.linear(vektor_embedding_l2, bobot_ternormalisasi).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        masker_one_hot = F.one_hot(label_kelas, num_classes=self.bobot_kelas.size(0)).float()
        kosine_bermargin = kosine_mentah - (masker_one_hot * self.margin_kosine)
        return kosine_bermargin * self.skala_logit

    def hitung_loss_tarik_prototipe(
        self,
        vektor_aktor_l2: torch.Tensor,
        label_kelas: torch.Tensor,
        batas_jarak_target: float = 0.28,
    ) -> torch.Tensor:
        """
        Menarik seluruh foto berbeda milik aktor yang sama agar berkumpul rapat di sekitar
        satu vektor prototipe pusat kelas aktor (jarak Euclidean <= batas_jarak_target).
        """
        if vektor_aktor_l2.numel() == 0:
            return vektor_aktor_l2.new_tensor(0.0)
        bobot_ternormalisasi = F.normalize(self.bobot_kelas, p=2, dim=1)
        prototipe_target = bobot_ternormalisasi[label_kelas]
        jarak_ke_pusat = torch.norm(vektor_aktor_l2 - prototipe_target, p=2, dim=1)
        return (jarak_ke_pusat.pow(2).mean() * 1.5) + (F.relu(jarak_ke_pusat - float(batas_jarak_target)).pow(2).mean() * 4.0)

    def hitung_penalti_tolak_unknown(
        self,
        vektor_unknown_l2: torch.Tensor,
        batas_kosine_maksimum: float = 0.12,
    ) -> torch.Tensor:
        """
        Menghukum sampel Unknown atau Hard Negative apabila kemiripan kosinus terhadap salah satu
        prototipe aktor melebihi batas_kosine_maksimum (mendorong jarak Euclidean >= 1.32).
        """
        if vektor_unknown_l2.numel() == 0:
            return vektor_unknown_l2.new_tensor(0.0)
        bobot_ternormalisasi = F.normalize(self.bobot_kelas, p=2, dim=1)
        matriks_kosine = F.linear(vektor_unknown_l2, bobot_ternormalisasi)
        kosine_terdekat, _ = torch.max(matriks_kosine, dim=1)
        pelanggaran_batas = F.relu(kosine_terdekat - float(batas_kosine_maksimum))
        return (pelanggaran_batas.pow(2).mean()) * 14.0


def hitung_penalti_dekorasi_dimensi(vektor_batch: torch.Tensor) -> torch.Tensor:
    """
    Menghitung penalti korelasi antar-dimensi (berbasis matriks korelasi ternormalisasi agar bebas skala)
    serta penalti lantai variansi per dimensi untuk mencegah embedding 512-D kolaps menjadi subruang sempit.
    """
    jumlah_sampel, dimensi_fitur = vektor_batch.shape
    if jumlah_sampel <= 2:
        return vektor_batch.new_tensor(0.0)

    vektor_terpusat = vektor_batch - vektor_batch.mean(dim=0, keepdim=True)
    variansi_per_dimensi = (vektor_terpusat.pow(2).sum(dim=0)) / float(jumlah_sampel - 1)
    std_per_dimensi = torch.sqrt(variansi_per_dimensi.clamp(min=1e-7))

    # Menghitung matriks korelasi Pearson antar-512 dimensi supaya penalti off-diagonal efektif di skala [-1, 1]
    kolom_standar = vektor_terpusat / std_per_dimensi.unsqueeze(0)
    matriks_korelasi = (kolom_standar.T @ kolom_standar) / float(jumlah_sampel - 1)
    diagonal_korelasi = torch.diag(torch.diag(matriks_korelasi))
    korelasi_off_diagonal = matriks_korelasi - diagonal_korelasi
    penalti_korelasi = korelasi_off_diagonal.pow(2).mean()

    target_std_minimum = 1.0 / float(np.sqrt(dimensi_fitur))
    penalti_variansi_lantai = F.relu(target_std_minimum - std_per_dimensi).pow(2).mean() * float(dimensi_fitur)
    penalti_dominasi_puncak = F.relu(std_per_dimensi.max() - (3.5 * target_std_minimum))

    return (penalti_korelasi * 12.0) + (penalti_variansi_lantai * 1.5) + (penalti_dominasi_puncak * 1.0)


def hitung_loss_uniformitas_hypersphere(
    vektor_batch: torch.Tensor,
    label_batch: torch.Tensor,
) -> torch.Tensor:
    """
    Menjaga seluruh identitas unik dalam batch tersebar merata pada permukaan hypersphere 512-D
    (Wang-Isola hyperspherical uniformity loss) sehingga vektor wajah baru tidak menumpuk pada satu arah aktor saja.
    """
    label_unik = torch.unique(label_batch)
    perwakilan_identitas = []
    for nilai_label in label_unik:
        masker_id = label_batch == nilai_label
        pusat_id = F.normalize(vektor_batch[masker_id].mean(dim=0, keepdim=True), p=2, dim=1)
        perwakilan_identitas.append(pusat_id)

    if len(perwakilan_identitas) < 3:
        return vektor_batch.new_tensor(0.0)

    matriks_pusat = torch.cat(perwakilan_identitas, dim=0)
    jarak_kuadrat = torch.cdist(matriks_pusat, matriks_pusat, p=2.0).pow(2)
    masker_bukan_diagonal = ~torch.eye(
        matriks_pusat.size(0),
        dtype=torch.bool,
        device=vektor_batch.device,
    )
    jarak_pasangan = jarak_kuadrat[masker_bukan_diagonal]
    return torch.log(torch.mean(torch.exp(-2.0 * jarak_pasangan)) + 1e-6)


def augmentasi_tensor_wajah_realtime(tensor_batch_chw: torch.Tensor) -> torch.Tensor:
    """
    Menerapkan augmentasi realistis langsung di GPU (flip horizontal, geser tone warna RGB ringan,
    variasi kontras/cahaya/kompresi highlight mirip pantulan layar laptop, rotasi affine +-7 derajat,
    skala crop 88-100%, variasi resolusi 44-128px mirip kamera HP, serta normalisasi ulang statistik piksel).
    """
    hasil_aug = tensor_batch_chw.clone()
    jumlah_batch, jumlah_kanal, tinggi_gbr, lebar_gbr = hasil_aug.shape
    perangkat = hasil_aug.device

    masker_flip = torch.rand(jumlah_batch, device=perangkat) < 0.50
    if masker_flip.any():
        hasil_aug[masker_flip] = torch.flip(hasil_aug[masker_flip], dims=[3])

    # Memvariasikan kontras, kecerahan, dan suhu warna per kanal RGB (simulasi pencahayaan ruangan vs layar)
    skala_kontras = torch.empty((jumlah_batch, 1, 1, 1), device=perangkat).uniform_(0.74, 1.26)
    skala_kanal_rgb = torch.empty((jumlah_batch, jumlah_kanal, 1, 1), device=perangkat).uniform_(0.90, 1.10)
    geser_cahaya = torch.empty((jumlah_batch, 1, 1, 1), device=perangkat).uniform_(-0.18, 0.20)
    hasil_aug = (hasil_aug * skala_kontras * skala_kanal_rgb) + geser_cahaya

    # Mensimulasikan layar hitam-putih / desaturasi warna (25% peluang) agar jaringan fokus pada geometri wajah, bukan bias warna kulit/monitor
    masker_desaturasi = torch.rand(jumlah_batch, 1, 1, 1, device=perangkat) < 0.25
    luminansi_rata = hasil_aug.mean(dim=1, keepdim=True).expand_as(hasil_aug)
    hasil_aug = torch.where(masker_desaturasi, luminansi_rata, hasil_aug)

    # Mensimulasikan pantulan/overexposure lembut ketika kamera merekam layar laptop terang
    masker_glare = torch.rand(jumlah_batch, 1, 1, 1, device=perangkat) < 0.30
    area_terang = torch.where(hasil_aug > 0.45, 0.45 + ((hasil_aug - 0.45) * 0.50), hasil_aug) + 0.14
    hasil_aug = torch.where(masker_glare, area_terang, hasil_aug)

    hasil_aug = hasil_aug + (torch.randn_like(hasil_aug) * 0.04)

    for indeks_item in range(jumlah_batch):
        if torch.rand(1, device=perangkat).item() < 0.45:
            sudut_rad = float(torch.empty(1, device=perangkat).uniform_(-0.12, 0.12).item())
            skala_affine = float(torch.empty(1, device=perangkat).uniform_(0.92, 1.04).item())
            cos_a = float(np.cos(sudut_rad)) / skala_affine
            sin_a = float(np.sin(sudut_rad)) / skala_affine
            matriks_theta = torch.tensor(
                [[[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]]],
                dtype=hasil_aug.dtype,
                device=perangkat,
            )
            grid_affine = F.affine_grid(matriks_theta, size=(1, jumlah_kanal, tinggi_gbr, lebar_gbr), align_corners=False)
            hasil_aug[indeks_item : indeks_item + 1] = F.grid_sample(
                hasil_aug[indeks_item : indeks_item + 1],
                grid_affine,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )

        if torch.rand(1, device=perangkat).item() < 0.50:
            rasio_crop = float(torch.empty(1, device=perangkat).uniform_(0.86, 1.00).item())
            ukuran_potong = max(120, int(round(tinggi_gbr * rasio_crop)))
            maks_geser = max(1, tinggi_gbr - ukuran_potong + 1)
            geser_y = int(torch.randint(0, maks_geser, (1,), device=perangkat).item())
            geser_x = int(torch.randint(0, maks_geser, (1,), device=perangkat).item())
            potongan = hasil_aug[
                indeks_item : indeks_item + 1,
                :,
                geser_y : geser_y + ukuran_potong,
                geser_x : geser_x + ukuran_potong,
            ]
            hasil_aug[indeks_item : indeks_item + 1] = F.interpolate(
                potongan, size=(tinggi_gbr, lebar_gbr), mode="bilinear", align_corners=False
            )

        if torch.rand(1, device=perangkat).item() < 0.55:
            resolusi_turun = int(torch.randint(40, 120, (1,), device=perangkat).item())
            kecil = F.interpolate(
                hasil_aug[indeks_item : indeks_item + 1],
                size=(resolusi_turun, resolusi_turun),
                mode="bilinear",
                align_corners=False,
            )
            hasil_aug[indeks_item : indeks_item + 1] = F.interpolate(
                kecil, size=(tinggi_gbr, lebar_gbr), mode="bilinear", align_corners=False
            )

        if torch.rand(1, device=perangkat).item() < 0.20:
            ukuran_kotak = int(torch.randint(12, 26, (1,), device=perangkat).item())
            posisi_y = int(torch.randint(0, max(1, tinggi_gbr - ukuran_kotak), (1,), device=perangkat).item())
            posisi_x = int(torch.randint(0, max(1, lebar_gbr - ukuran_kotak), (1,), device=perangkat).item())
            hasil_aug[indeks_item, :, posisi_y : posisi_y + ukuran_kotak, posisi_x : posisi_x + ukuran_kotak] = 0.0

    # Menormalisasi ulang setiap kanal RGB per sampel (dim=(2, 3)) ke mean=0, std=1 agar selaras 1:1 dengan normalisasi_piksel_standar()
    rata_per_kanal = hasil_aug.mean(dim=(2, 3), keepdim=True)
    std_per_kanal = hasil_aug.std(dim=(2, 3), unbiased=False, keepdim=True).clamp(min=1e-4)
    return (hasil_aug - rata_per_kanal) / std_per_kanal


def tambang_triplet_online_semihard_dan_unknown(
    vektor_batch: torch.Tensor,
    label_batch: torch.Tensor,
    fungsi_loss_triplet_aktor: FungsiTripletMarginLoss,
    fungsi_loss_triplet_unknown: FungsiTripletMarginLoss,
    batas_margin_aktor: float,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Menjalankan Online Cross-Photo Batch-Hard & Semi-Hard Triplet Mining khusus untuk anchor aktor (0 <= label < 1000):
    - Setiap anchor aktor menarik foto BERBEDA milik aktor yang sama (lintas foto asli, bukan foto yang sama)
      dan mendorong negatif terberat (Batch-Hard) maupun Semi-Hard dari aktor lain serta orang random.
    - Tidak pernah membentuk pasangan positif palsu (Photo X vs Flip Photo X) pada sampel orang random
      agar jaringan tidak mengambil jalan pintas menghafal kemiripan latar/pencahayaan foto tunggal.
    """
    matriks_jarak = torch.cdist(vektor_batch, vektor_batch, p=2.0)
    indeks_aktor = torch.where((label_batch >= 0) & (label_batch < 1000))[0]
    indeks_non_aktor = torch.where((label_batch >= 1000) | (label_batch < 0))[0]

    daftar_anchor_idx: list[int] = []
    daftar_pos_idx: list[int] = []
    daftar_neg_idx: list[int] = []

    daftar_anchor_unk_idx: list[int] = []
    daftar_pos_unk_idx: list[int] = []
    daftar_neg_unk_idx: list[int] = []

    jumlah_anchor_valid = 0
    jumlah_anchor_ketat_benar = 0
    akumulasi_d_pos_hard = 0.0
    akumulasi_d_neg_hard = 0.0

    for idx_a_tensor in indeks_aktor:
        idx_a = int(idx_a_tensor.item())
        label_a = int(label_batch[idx_a].item())

        masker_pos = (label_batch == label_a)
        masker_pos[idx_a] = False
        kandidat_pos = torch.where(masker_pos)[0]
        if kandidat_pos.numel() == 0:
            continue

        jarak_ke_pos = matriks_jarak[idx_a, kandidat_pos]
        urutan_pos = torch.argsort(jarak_ke_pos, descending=True)
        idx_p_hard = int(kandidat_pos[int(urutan_pos[0].item())].item())
        nilai_d_pos_hard = float(jarak_ke_pos[int(urutan_pos[0].item())].item())

        masker_neg = (label_batch != label_a)
        kandidat_neg = torch.where(masker_neg)[0]
        if kandidat_neg.numel() == 0:
            continue

        jarak_ke_neg = matriks_jarak[idx_a, kandidat_neg]
        urutan_neg = torch.argsort(jarak_ke_neg, descending=False)
        idx_n_hard = int(kandidat_neg[int(urutan_neg[0].item())].item())
        nilai_d_neg_hard = float(jarak_ke_neg[int(urutan_neg[0].item())].item())

        jumlah_anchor_valid += 1
        akumulasi_d_pos_hard += nilai_d_pos_hard
        akumulasi_d_neg_hard += nilai_d_neg_hard
        if nilai_d_pos_hard < nilai_d_neg_hard:
            jumlah_anchor_ketat_benar += 1

        # Triplet 1 (Batch-Hard): positif lintas-foto terjauh vs negatif terdekat mutlak (wajib didorong!)
        daftar_anchor_idx.append(idx_a)
        daftar_pos_idx.append(idx_p_hard)
        daftar_neg_idx.append(idx_n_hard)

        # Triplet 2 (Moderately-Hard / Semi-Hard): positif kedua vs negatif semi-hard atau negatif terberat kedua
        idx_p_kedua = int(kandidat_pos[int(urutan_pos[min(1, len(urutan_pos) - 1)].item())].item())
        nilai_d_pos_kedua = float(jarak_ke_pos[int(urutan_pos[min(1, len(urutan_pos) - 1)].item())].item())
        masker_semihard = (jarak_ke_neg > nilai_d_pos_kedua) & (jarak_ke_neg < (nilai_d_pos_kedua + batas_margin_aktor))
        if masker_semihard.any():
            kandidat_sh = kandidat_neg[masker_semihard]
            jarak_sh = jarak_ke_neg[masker_semihard]
            idx_n_kedua = int(kandidat_sh[int(torch.argmin(jarak_sh).item())].item())
        else:
            idx_n_kedua = int(kandidat_neg[int(urutan_neg[min(1, len(urutan_neg) - 1)].item())].item())

        daftar_anchor_idx.append(idx_a)
        daftar_pos_idx.append(idx_p_kedua)
        daftar_neg_idx.append(idx_n_kedua)

        # Triplet 3 (Open-Set Unknown Repulsion): positif terberat vs sampel non-aktor (random/kacamata) terdekat
        if indeks_non_aktor.numel() > 0:
            jarak_ke_non_aktor = matriks_jarak[idx_a, indeks_non_aktor]
            idx_non_aktor_terdekat = int(indeks_non_aktor[int(torch.argmin(jarak_ke_non_aktor).item())].item())
            daftar_anchor_unk_idx.append(idx_a)
            daftar_pos_unk_idx.append(idx_p_hard)
            daftar_neg_unk_idx.append(idx_non_aktor_terdekat)

    if not daftar_anchor_idx:
        nol_tensor = vektor_batch.new_tensor(0.0)
        return nol_tensor, nol_tensor, {
            "rata_jarak_positif": 0.0,
            "rata_jarak_negatif": 0.0,
            "rata_jarak_random": 0.0,
            "persentase_jarak_benar": 0.0,
            "jumlah_triplet": 0,
        }

    loss_triplet_utama, stat_utama = fungsi_loss_triplet_aktor(
        vektor_batch[daftar_anchor_idx],
        vektor_batch[daftar_pos_idx],
        vektor_batch[daftar_neg_idx],
    )

    if daftar_anchor_unk_idx:
        loss_triplet_unknown, stat_unknown = fungsi_loss_triplet_unknown(
            vektor_batch[daftar_anchor_unk_idx],
            vektor_batch[daftar_pos_unk_idx],
            vektor_batch[daftar_neg_unk_idx],
        )
        rata_jarak_random = float(stat_unknown["rata_jarak_negatif"])
    else:
        loss_triplet_unknown = vektor_batch.new_tensor(0.0)
        rata_jarak_random = float(stat_utama["rata_jarak_negatif"])

    akurasi_batch_hard = (
        round((jumlah_anchor_ketat_benar / float(jumlah_anchor_valid)) * 100.0, 2)
        if jumlah_anchor_valid > 0
        else float(stat_utama["persentase_jarak_benar"])
    )

    statistik_gabungan = {
        "rata_jarak_positif": round(akumulasi_d_pos_hard / max(1, jumlah_anchor_valid), 4),
        "rata_jarak_negatif": round(akumulasi_d_neg_hard / max(1, jumlah_anchor_valid), 4),
        "rata_jarak_random": rata_jarak_random,
        "persentase_jarak_benar": akurasi_batch_hard,
        "jumlah_triplet": len(daftar_anchor_idx),
    }
    return loss_triplet_utama, loss_triplet_unknown, statistik_gabungan


def ekstrak_kunci_foto_asli_dari_path_npy(path_npy: str) -> str:
    """
    Mengekstrak kunci unik foto sumber (image_id) dari nama file tensor .npy
    agar pengambilan sampel positif selalu berasal dari foto asli yang BERBEDA.
    """
    nama = Path(path_npy).stem
    for akhiran in (
        "_asli",
        "_flip_horizontal",
        "_rotasi_kiri",
        "_rotasi_kanan",
        "_cahaya_terang",
        "_cahaya_redup",
    ):
        if nama.endswith(akhiran):
            return nama[: -len(akhiran)]
    return nama


def pisahkan_tensor_aktor_train_dan_val(
    manifest_preprocessing: dict,
    rasio_train: float = 0.80,
    seed_acak: int = konfig.NILAI_SEED_ACAK,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    """
    Membagi daftar file tensor .npy 160x160 milik setiap aktor dan orang random ke dalam kelompok
    train (80%) dan val (20%) berdasarkan image_id agar evaluasi validasi selalu menguji generalisasi lintas-foto.
    """
    generator_acak = random.Random(seed_acak)
    peta_train_aktor: dict[str, list[str]] = {}
    peta_val_aktor: dict[str, list[str]] = {}

    data_aktor_manifest = manifest_preprocessing.get("aktor", {})
    for slug_aktor, info_aktor in sorted(data_aktor_manifest.items()):
        kelompok_per_id_gambar: dict[str, list[str]] = {}
        for item_rekaman in info_aktor.get("sampel_asli", []) + info_aktor.get("sampel_augmentasi", []):
            path_npy = item_rekaman.get("path_tensor_npy")
            if not path_npy or not Path(path_npy).exists():
                continue
            id_gambar = str(item_rekaman.get("image_id", "0"))
            kelompok_per_id_gambar.setdefault(id_gambar, []).append(path_npy)

        daftar_id_unik = sorted(kelompok_per_id_gambar.keys())
        generator_acak.shuffle(daftar_id_unik)

        if len(daftar_id_unik) <= 2:
            id_train = daftar_id_unik
            id_val = daftar_id_unik
        else:
            batas_train = max(2, int(round(len(daftar_id_unik) * rasio_train)))
            if batas_train >= len(daftar_id_unik) - 1:
                batas_train = max(1, len(daftar_id_unik) - 2)
            id_train = daftar_id_unik[:batas_train]
            id_val = daftar_id_unik[batas_train:]

        peta_train_aktor[slug_aktor] = [p for id_g in id_train for p in kelompok_per_id_gambar[id_g]]
        peta_val_aktor[slug_aktor] = [p for id_g in id_val for p in kelompok_per_id_gambar[id_g]]

    kelompok_random_per_orang: dict[str, list[str]] = {}
    for item in manifest_preprocessing.get("orang_random", []):
        path_npy_rand = item.get("path_tensor_npy")
        if not path_npy_rand or not Path(path_npy_rand).exists():
            continue
        id_orang = str(item.get("id_orang") or f"tunggal_{Path(path_npy_rand).stem}")
        kelompok_random_per_orang.setdefault(id_orang, []).append(path_npy_rand)

    daftar_id_orang = sorted(kelompok_random_per_orang.keys())
    generator_acak.shuffle(daftar_id_orang)

    peta_random_train: dict[str, list[str]] = {}
    peta_random_val: dict[str, list[str]] = {}
    if len(daftar_id_orang) >= 2:
        batas_rand = max(1, int(round(len(daftar_id_orang) * rasio_train)))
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


def bentuk_satu_batch_pk_dan_random(
    peta_sampel_aktor: dict[str, list[str]],
    daftar_slug_terurut: list[str],
    daftar_random: dict[str, list[str]] | list[str],
    jumlah_foto_per_aktor: int,
    jumlah_individu_random: int,
    generator_acak: random.Random,
    sertakan_negatif_kacamata: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Menyusun satu batch seimbang berisi:
    - K citra wajah dari K FOTO ASLI BERBEDA (image_id berbeda) untuk setiap aktor terdaftar (label 0 .. C-1)
      sehingga pasangan (Anchor, Positive) selalu membandingkan dua foto berbeda dari aktor yang sama.
    - M individu orang random masing-masing 1 foto unik (label 1000 .. 1000+M-1) murni sebagai sampel Negative.
    - Sampel Hard Negative kacamata & chimera struktur wajah (label 2000+).
    """
    daftar_tensor: list[torch.Tensor] = []
    daftar_label: list[int] = []
    tensor_aktor_contoh: list[torch.Tensor] = []

    for id_kelas, slug_aktor in enumerate(daftar_slug_terurut):
        koleksi_aktor = peta_sampel_aktor.get(slug_aktor, [])
        if not koleksi_aktor:
            continue

        # Mengelompokkan path tensor berdasarkan foto asli (image_id) agar tidak memilih 2 variasi dari foto yang sama
        kelompok_foto_asli: dict[str, list[str]] = {}
        for path_item in koleksi_aktor:
            kunci_foto = ekstrak_kunci_foto_asli_dari_path_npy(path_item)
            kelompok_foto_asli.setdefault(kunci_foto, []).append(path_item)

        daftar_kunci_foto = list(kelompok_foto_asli.keys())
        if len(daftar_kunci_foto) >= jumlah_foto_per_aktor:
            kunci_terpilih = generator_acak.sample(daftar_kunci_foto, jumlah_foto_per_aktor)
        else:
            kunci_terpilih = list(daftar_kunci_foto)
            while len(kunci_terpilih) < jumlah_foto_per_aktor:
                kunci_terpilih.append(generator_acak.choice(daftar_kunci_foto))

        terpilih = [generator_acak.choice(kelompok_foto_asli[k]) for k in kunci_terpilih]

        for indeks_lokal, path_npy in enumerate(terpilih):
            tensor_wajah = muat_tensor_npy_ke_chw(path_npy)
            daftar_tensor.append(tensor_wajah)
            daftar_label.append(id_kelas)
            if indeks_lokal == 0:
                tensor_aktor_contoh.append(tensor_wajah)

    if isinstance(daftar_random, dict):
        peta_orang_random = daftar_random
    else:
        peta_orang_random = {f"tunggal_{i}": [p] for i, p in enumerate(daftar_random)}

    if peta_orang_random:
        kunci_semua_orang = list(peta_orang_random.keys())
        jumlah_ambil = min(jumlah_individu_random, len(kunci_semua_orang))
        terpilih_orang = (
            generator_acak.sample(kunci_semua_orang, jumlah_ambil)
            if len(kunci_semua_orang) >= jumlah_ambil
            else [generator_acak.choice(kunci_semua_orang) for _ in range(jumlah_ambil)]
        )

        for idx_rand, key_orang in enumerate(terpilih_orang):
            daftar_foto_orang = peta_orang_random[key_orang]
            path_rand = generator_acak.choice(daftar_foto_orang)
            tensor_rand = muat_tensor_npy_ke_chw(path_rand)
            # Setiap orang random diberi label unik tunggal (1 sampel per label) agar murni menjadi Negative
            id_identitas_random = 1000 + idx_rand
            daftar_tensor.append(tensor_rand)
            daftar_label.append(id_identitas_random)
    elif len(daftar_slug_terurut) < 2 and daftar_tensor:
        for indeks_sintetis in range(min(4, len(daftar_tensor))):
            daftar_tensor.append(buat_sampel_negatif_sintetis(daftar_tensor[indeks_sintetis], generator_acak))
            daftar_label.append(2000 + indeks_sintetis)

    # Menambahkan Hard Negative kacamata & chimera struktur wajah (4 sampel) agar jaringan memeriksa fitur wajah lengkap
    if sertakan_negatif_kacamata and len(tensor_aktor_contoh) >= 2:
        jumlah_chimera = min(4, len(tensor_aktor_contoh))
        for idx_chimera in range(jumlah_chimera):
            wajah_1, wajah_2 = generator_acak.sample(tensor_aktor_contoh, 2)
            tensor_chimera = buat_negatif_kacamata_dan_struktur_sintetis(wajah_1, wajah_2, generator_acak)
            daftar_tensor.append(tensor_chimera)
            daftar_label.append(2000 + idx_chimera)

    tensor_batch = torch.stack(daftar_tensor, dim=0)
    label_batch = torch.tensor(daftar_label, dtype=torch.long)
    return tensor_batch, label_batch


def hitung_dimensi_efektif_svd(kumpulan_vektor: list[np.ndarray]) -> dict:
    """
    Menganalisis sebaran varians ruang vektor 512-D menggunakan SVD untuk memastikan
    embedding tersebar pada banyak dimensi biometrik.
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
    ukuran_batch: int = konfig.UKURAN_BATCH_TRIPLET_FACENET,
    laju_belajar_awal: float = konfig.LAJU_BELAJAR_AWAL_FACENET,
    batas_margin_triplet: float = konfig.BATAS_MARGIN_TRIPLET_LOSS,
) -> dict:
    """
    Mengambil tensor wajah 160x160 dari manifest_preprocessing_wajah.json (hasil Tahap 01),
    menginisialisasi JaringanFaceNet (Regional Landmark 3x3 + GDConv 5x5) dari Epoch 0,
    dan melatihnya dengan Online Hard-Triplet + Diskriminasi Instance Unknown + Penolakan Kacamata/Open-Set di GPU RTX 4060.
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
    _, objek_device_gpu, info_perangkat_gpu = konfig.pilih_perangkat_gpu_rtx_wajib(wajib_cuda=True)

    peta_train_aktor, peta_val_aktor, random_train, random_val = pisahkan_tensor_aktor_train_dan_val(
        manifest_crop
    )
    daftar_slug_aktor = sorted(peta_train_aktor.keys())
    if not daftar_slug_aktor:
        raise RuntimeError("Tidak ditemukan tensor wajah aktor untuk dilatih pada manifest preprocessing.")

    peta_semua_aktor: dict[str, list[str]] = {
        slug_a: list(dict.fromkeys(peta_train_aktor.get(slug_a, []) + peta_val_aktor.get(slug_a, [])))
        for slug_a in daftar_slug_aktor
    }
    peta_semua_random: dict[str, list[str]] = {**random_train, **random_val}

    jumlah_foto_per_aktor = 4
    jumlah_individu_random_per_batch = 24 if random_train else 0
    jumlah_langkah_train_per_epoch = max(24, min(40, int(round(640 / max(1, ukuran_batch)))))
    jumlah_langkah_val_per_epoch = 10

    print("=" * 78)
    print("  TAHAP 02: PELATIHAN FACENET LANDMARK 3x3 + GDCONV 5x5 & OPEN-SET TRIPLET (RTX 4060)")
    print("=" * 78)
    print(f"[*] Perangkat Komputasi GPU     : {info_perangkat_gpu['nama_gpu']} ({info_perangkat_gpu['vram_gb']} GB VRAM)")
    print(f"[*] Indeks Perangkat            : {info_perangkat_gpu['device_pytorch']} ({info_perangkat_gpu['catatan_task_manager']})")
    print(f"[*] Jumlah Aktor & Orang Random : {len(daftar_slug_aktor)} aktor | {len(random_train) + len(random_val)} identitas orang random")
    print(f"[*] Target Epoch & Patience     : Maks {jumlah_epoch} Epoch (Early Stopping Patience = {batas_patience})")
    print(f"[*] Komposisi Batch PK + Random : {len(daftar_slug_aktor)}x{jumlah_foto_per_aktor} foto asli berbeda + {jumlah_individu_random_per_batch} random negatif + 4 hard-neg")
    print(f"[*] Dimensi Vektor & Margin     : {konfig.DIMENSI_VEKTOR_EMBEDDING_FACENET}-D | Margin Aktor={batas_margin_triplet}, Unknown={round(batas_margin_triplet + 0.25, 2)}")

    jaringan_facenet = JaringanFaceNet(
        dimensi_embedding=konfig.DIMENSI_VEKTOR_EMBEDDING_FACENET,
        peluang_dropout=0.25,
    ).to(objek_device_gpu)

    kepala_klasifikasi = (
        LapisanKlasifikasiCosine(
            dimensi_embedding=konfig.DIMENSI_VEKTOR_EMBEDDING_FACENET,
            jumlah_kelas_aktor=len(daftar_slug_aktor),
            skala_logit=16.0,
            margin_kosine=0.20,
        ).to(objek_device_gpu)
        if len(daftar_slug_aktor) >= 2
        else None
    )

    fungsi_loss_triplet_aktor = FungsiTripletMarginLoss(batas_margin=batas_margin_triplet)
    fungsi_loss_triplet_unknown = FungsiTripletMarginLoss(batas_margin=batas_margin_triplet + 0.25)
    fungsi_loss_klasifikasi = nn.CrossEntropyLoss(label_smoothing=0.05)

    daftar_parameter_dilatih = list(jaringan_facenet.parameters())
    if kepala_klasifikasi is not None:
        daftar_parameter_dilatih += list(kepala_klasifikasi.parameters())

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

    waktu_mulai = time.time()
    riwayat_epoch = []
    val_loss_terbaik = float("inf")
    akurasi_triplet_terbaik = -1.0
    epoch_terbaik = 0
    hitung_tanpa_perbaikan = 0
    state_kepala_terbaik = None
    kelas_progress_bar = muat_kelas_progress_bar_training()
    ukuran_wajah_input = int(konfig.UKURAN_RESOLUSI_WAJAH_FACENET[0])
    info_dimensi_akhir = {"dimensi_efektif_95_persen": 0, "rasio_variansi_top3": 0.0}

    for nomor_epoch in range(1, jumlah_epoch + 1):
        generator_train = random.Random(konfig.NILAI_SEED_ACAK + (nomor_epoch * 1009))
        generator_val = random.Random(konfig.NILAI_SEED_ACAK + 77777 + (nomor_epoch * 31))

        jaringan_facenet.train()
        if kepala_klasifikasi is not None:
            kepala_klasifikasi.train()

        print(
            f"\n{'Epoch':>11} {'GPU_mem':>10} {'TrainLoss':>10} "
            f"{'TrainAcc':>10} {'Triplets':>10} {'Size':>10}"
        )

        akumulasi_loss_train = 0.0
        akumulasi_benar_train = 0.0
        jumlah_batch_train = 0

        progress_train = kelas_progress_bar(
            range(jumlah_langkah_train_per_epoch),
            desc=(
                f"{f'{nomor_epoch}/{jumlah_epoch}':>11} {'0.00G':>10} "
                f"{'0.0000':>10} {'0.0%':>10} {0:>10} {ukuran_wajah_input:>10}"
            ),
            total=jumlah_langkah_train_per_epoch,
            file=sys.stdout,
        )

        for _ in progress_train:
            tensor_batch, label_batch = bentuk_satu_batch_pk_dan_random(
                peta_sampel_aktor=peta_train_aktor,
                daftar_slug_terurut=daftar_slug_aktor,
                daftar_random=random_train,
                jumlah_foto_per_aktor=jumlah_foto_per_aktor,
                jumlah_individu_random=jumlah_individu_random_per_batch,
                generator_acak=generator_train,
                sertakan_negatif_kacamata=True,
            )
            tensor_batch = augmentasi_tensor_wajah_realtime(tensor_batch.to(objek_device_gpu))
            label_batch = label_batch.to(objek_device_gpu)

            optimizer_adamw.zero_grad()
            vektor_batch = jaringan_facenet(tensor_batch)

            loss_triplet_utama, loss_triplet_unknown, stat_batch = tambang_triplet_online_semihard_dan_unknown(
                vektor_batch=vektor_batch,
                label_batch=label_batch,
                fungsi_loss_triplet_aktor=fungsi_loss_triplet_aktor,
                fungsi_loss_triplet_unknown=fungsi_loss_triplet_unknown,
                batas_margin_aktor=batas_margin_triplet,
            )
            loss_dekorasi = hitung_penalti_dekorasi_dimensi(vektor_batch)
            loss_uniformitas = hitung_loss_uniformitas_hypersphere(vektor_batch, label_batch)

            loss_klasifikasi = vektor_batch.new_tensor(0.0)
            loss_tarik_prototipe = vektor_batch.new_tensor(0.0)
            loss_tolak_prototipe = vektor_batch.new_tensor(0.0)
            if kepala_klasifikasi is not None:
                masker_aktor_batch = (label_batch >= 0) & (label_batch < 1000)
                if masker_aktor_batch.any():
                    logit_aktor = kepala_klasifikasi(
                        vektor_batch[masker_aktor_batch],
                        label_batch[masker_aktor_batch],
                    )
                    loss_klasifikasi = fungsi_loss_klasifikasi(logit_aktor, label_batch[masker_aktor_batch])
                    loss_tarik_prototipe = kepala_klasifikasi.hitung_loss_tarik_prototipe(
                        vektor_batch[masker_aktor_batch],
                        label_batch[masker_aktor_batch],
                        batas_jarak_target=0.28,
                    )

                masker_non_aktor = (label_batch >= 1000) | (label_batch < 0)
                if masker_non_aktor.any():
                    loss_tolak_prototipe = kepala_klasifikasi.hitung_penalti_tolak_unknown(
                        vektor_batch[masker_non_aktor],
                        batas_kosine_maksimum=0.12,
                    )

            loss_total = (
                loss_triplet_utama
                + (0.85 * loss_triplet_unknown)
                + (0.80 * loss_klasifikasi)
                + (0.65 * loss_tarik_prototipe)
                + (0.35 * loss_tolak_prototipe)
                + (0.45 * loss_dekorasi)
                + (0.25 * loss_uniformitas)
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

        # Mengevaluasi performa pemisahan jarak positif lintas-foto vs negatif & random pada split validasi
        jaringan_facenet.eval()
        if kepala_klasifikasi is not None:
            kepala_klasifikasi.eval()

        akumulasi_loss_val = 0.0
        akumulasi_jarak_pos_val = 0.0
        akumulasi_jarak_neg_val = 0.0
        akumulasi_jarak_rand_val = 0.0
        akumulasi_benar_val = 0.0
        jumlah_batch_val = 0
        total_sampel_val = 0
        kumpulan_vektor_val_epoch: list[np.ndarray] = []

        progress_val = kelas_progress_bar(
            range(jumlah_langkah_val_per_epoch),
            desc=(
                f"{'':>11} {'Split':>10} {'Triplets':>10} "
                f"{'ValLoss':>10} {'Dist(+)':>10} {'Dist(-)':>10} {'ValAcc':>10}"
            ),
            total=jumlah_langkah_val_per_epoch,
            file=sys.stdout,
        )

        with torch.no_grad():
            for _ in progress_val:
                tensor_val, label_val = bentuk_satu_batch_pk_dan_random(
                    peta_sampel_aktor=peta_val_aktor,
                    daftar_slug_terurut=daftar_slug_aktor,
                    daftar_random=random_val,
                    jumlah_foto_per_aktor=2,
                    jumlah_individu_random=min(24, len(random_val)) if random_val else 0,
                    generator_acak=generator_val,
                    sertakan_negatif_kacamata=True,
                )
                tensor_val = tensor_val.to(objek_device_gpu)
                label_val = label_val.to(objek_device_gpu)

                vektor_val = jaringan_facenet(tensor_val)
                loss_val_utama, loss_val_unk, stat_val = tambang_triplet_online_semihard_dan_unknown(
                    vektor_batch=vektor_val,
                    label_batch=label_val,
                    fungsi_loss_triplet_aktor=fungsi_loss_triplet_aktor,
                    fungsi_loss_triplet_unknown=fungsi_loss_triplet_unknown,
                    batas_margin_aktor=batas_margin_triplet,
                )
                loss_val_gabungan = loss_val_utama + (0.75 * loss_val_unk)

                akumulasi_loss_val += float(loss_val_gabungan.item())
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
        rata_benar_train = round(akumulasi_benar_train / max(1, jumlah_batch_train), 2)
        rata_loss_val = round(akumulasi_loss_val / max(1, jumlah_batch_val), 4)
        rata_jarak_pos = round(akumulasi_jarak_pos_val / max(1, jumlah_batch_val), 4)
        rata_jarak_neg = round(akumulasi_jarak_neg_val / max(1, jumlah_batch_val), 4)
        rata_jarak_rand = round(akumulasi_jarak_rand_val / max(1, jumlah_batch_val), 4)
        rata_benar_val = round(akumulasi_benar_val / max(1, jumlah_batch_val), 2)
        info_dimensi_akhir = hitung_dimensi_efektif_svd(kumpulan_vektor_val_epoch)

        data_satu_epoch = {
            "epoch": nomor_epoch,
            "train_total_loss": rata_loss_train,
            "train_triplet_accuracy_persen": rata_benar_train,
            "val_triplet_loss": rata_loss_val,
            "val_jarak_positif": rata_jarak_pos,
            "val_jarak_negatif": rata_jarak_neg,
            "val_jarak_random": rata_jarak_rand,
            "val_triplet_accuracy_persen": rata_benar_val,
            "dimensi_efektif_95_persen": info_dimensi_akhir["dimensi_efektif_95_persen"],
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
            if kepala_klasifikasi is not None:
                state_kepala_terbaik = {k: v.detach().cpu().clone() for k, v in kepala_klasifikasi.state_dict().items()}

            konfig.FILE_BOBOT_HASIL_TRAINING_FACENET.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arsitektur": "JaringanFaceNet",
                    "pretrained_digunakan": False,
                    "dimensi_embedding": konfig.DIMENSI_VEKTOR_EMBEDDING_FACENET,
                    "resolusi_input": list(konfig.UKURAN_RESOLUSI_WAJAH_FACENET),
                    "epoch_terbaik": epoch_terbaik,
                    "val_triplet_loss_terbaik": val_loss_terbaik,
                    "val_triplet_accuracy_persen": akurasi_triplet_terbaik,
                    "dimensi_efektif_95_persen": info_dimensi_akhir["dimensi_efektif_95_persen"],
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

    # Tahap Konsolidasi Lintas-Foto 100% Dataset Referensi (8 Epoch Laju Belajar Rendah)
    # Memastikan 20% foto referensi yang sebelumnya berada di split validasi ikut ditarik rapat ke prototipe kelas aktornya
    if konfig.FILE_BOBOT_HASIL_TRAINING_FACENET.exists() and jumlah_epoch >= 5:
        checkpoint_terbaik = torch.load(str(konfig.FILE_BOBOT_HASIL_TRAINING_FACENET), map_location=objek_device_gpu, weights_only=False)
        jaringan_facenet.load_state_dict(checkpoint_terbaik["state_dict_model"])
        if kepala_klasifikasi is not None and state_kepala_terbaik is not None:
            kepala_klasifikasi.load_state_dict({k: v.to(objek_device_gpu) for k, v in state_kepala_terbaik.items()})

        epoch_konsolidasi = min(8, max(3, jumlah_epoch // 6))
        print(f"\n[*] Menjalankan Konsolidasi Lintas-Foto ({epoch_konsolidasi} Epoch) pada 100% foto referensi aktor...")
        optimizer_konsolidasi = torch.optim.AdamW(
            daftar_parameter_dilatih,
            lr=laju_belajar_awal * 0.25,
            weight_decay=konfig.WEIGHT_DECAY_FACENET,
        )
        penjadwal_konsolidasi = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_konsolidasi,
            T_max=epoch_konsolidasi,
            eta_min=laju_belajar_awal * 0.04,
        )
        jaringan_facenet.train()
        if kepala_klasifikasi is not None:
            kepala_klasifikasi.train()

        for ep_k in range(1, epoch_konsolidasi + 1):
            gen_k = random.Random(konfig.NILAI_SEED_ACAK + 90001 + (ep_k * 131))
            for _ in range(jumlah_langkah_train_per_epoch):
                tb_k, lb_k = bentuk_satu_batch_pk_dan_random(
                    peta_sampel_aktor=peta_semua_aktor,
                    daftar_slug_terurut=daftar_slug_aktor,
                    daftar_random=peta_semua_random,
                    jumlah_foto_per_aktor=jumlah_foto_per_aktor,
                    jumlah_individu_random=jumlah_individu_random_per_batch,
                    generator_acak=gen_k,
                    sertakan_negatif_kacamata=True,
                )
                tb_k = augmentasi_tensor_wajah_realtime(tb_k.to(objek_device_gpu))
                lb_k = lb_k.to(objek_device_gpu)

                optimizer_konsolidasi.zero_grad()
                vb_k = jaringan_facenet(tb_k)
                l_trip_k, l_unk_k, _ = tambang_triplet_online_semihard_dan_unknown(
                    vektor_batch=vb_k,
                    label_batch=lb_k,
                    fungsi_loss_triplet_aktor=fungsi_loss_triplet_aktor,
                    fungsi_loss_triplet_unknown=fungsi_loss_triplet_unknown,
                    batas_margin_aktor=batas_margin_triplet,
                )
                l_dek_k = hitung_penalti_dekorasi_dimensi(vb_k)
                l_uni_k = hitung_loss_uniformitas_hypersphere(vb_k, lb_k)
                l_klas_k = vb_k.new_tensor(0.0)
                l_tarik_k = vb_k.new_tensor(0.0)
                l_tolak_k = vb_k.new_tensor(0.0)
                if kepala_klasifikasi is not None:
                    m_akt = (lb_k >= 0) & (lb_k < 1000)
                    if m_akt.any():
                        logit_k = kepala_klasifikasi(vb_k[m_akt], lb_k[m_akt])
                        l_klas_k = fungsi_loss_klasifikasi(logit_k, lb_k[m_akt])
                        l_tarik_k = kepala_klasifikasi.hitung_loss_tarik_prototipe(vb_k[m_akt], lb_k[m_akt], batas_jarak_target=0.26)
                    m_non = (lb_k >= 1000) | (lb_k < 0)
                    if m_non.any():
                        l_tolak_k = kepala_klasifikasi.hitung_penalti_tolak_unknown(vb_k[m_non], batas_kosine_maksimum=0.12)

                l_tot_k = (
                    l_trip_k
                    + (0.85 * l_unk_k)
                    + (0.85 * l_klas_k)
                    + (0.75 * l_tarik_k)
                    + (0.35 * l_tolak_k)
                    + (0.45 * l_dek_k)
                    + (0.25 * l_uni_k)
                )
                l_tot_k.backward()
                torch.nn.utils.clip_grad_norm_(daftar_parameter_dilatih, max_norm=2.0)
                optimizer_konsolidasi.step()
            penjadwal_konsolidasi.step()

        torch.save(
            {
                "arsitektur": "JaringanFaceNet",
                "pretrained_digunakan": False,
                "dimensi_embedding": konfig.DIMENSI_VEKTOR_EMBEDDING_FACENET,
                "resolusi_input": list(konfig.UKURAN_RESOLUSI_WAJAH_FACENET),
                "epoch_terbaik": epoch_terbaik,
                "val_triplet_loss_terbaik": val_loss_terbaik,
                "val_triplet_accuracy_persen": akurasi_triplet_terbaik,
                "dimensi_efektif_95_persen": info_dimensi_akhir["dimensi_efektif_95_persen"],
                "state_dict_model": jaringan_facenet.state_dict(),
            },
            str(konfig.FILE_BOBOT_HASIL_TRAINING_FACENET),
        )
        print("[OK] Konsolidasi 100% foto referensi aktor selesai & bobot final diperbarui.")

    durasi_detik = round(time.time() - waktu_mulai, 2)
    data_hasil_training_facenet = {
        "status_training": "berhasil",
        "pretrained_digunakan": False,
        "arsitektur_model": "JaringanFaceNet (Regional Landmark 3x3 + GDConv 5x5 + Open-Set Instance Triplet)",
        "info_perangkat_gpu": info_perangkat_gpu,
        "path_bobot_hasil_training_facenet": str(konfig.FILE_BOBOT_HASIL_TRAINING_FACENET),
        "jumlah_epoch_dijalankan": len(riwayat_epoch),
        "epoch_terbaik": epoch_terbaik,
        "val_triplet_loss_terbaik": val_loss_terbaik,
        "val_triplet_accuracy_terbaik_persen": akurasi_triplet_terbaik,
        "kesehatan_dimensi_embedding": info_dimensi_akhir,
        "durasi_training_detik": durasi_detik,
        "riwayat_epoch": riwayat_epoch,
    }

    path_laporan_facenet = konfig.FOLDER_HASIL_TRAINING_FACENET / "ringkasan_hasil_training_facenet.json"
    path_laporan_facenet.write_text(json.dumps(data_hasil_training_facenet, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("  PELATIHAN FACENET TRIPLET LOSS SELESAI")
    print("=" * 78)
    print(f"[OK] Bobot terbaik disimpan ke : {konfig.FILE_BOBOT_HASIL_TRAINING_FACENET}")
    print(f"[OK] Epoch terbaik             : Epoch {epoch_terbaik} (Val Loss = {val_loss_terbaik}, Acc = {akurasi_triplet_terbaik}%)")
    print(f"[OK] Dimensi efektif 95% (SVD) : {info_dimensi_akhir['dimensi_efektif_95_persen']} dimensi (Top-3 var = {info_dimensi_akhir['rasio_variansi_top3'] * 100:.1f}%)")
    print(f"[OK] Durasi pelatihan          : {durasi_detik} detik")

    return data_hasil_training_facenet


if __name__ == "__main__":
    latih_model_facenet_triplet_loss()
