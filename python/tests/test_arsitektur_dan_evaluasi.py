"""Unit test otomatis untuk memverifikasi arsitektur YOLOv8, FaceNet, Triplet Loss, dan evaluasi F1-Score."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

FOLDER_TESTS = Path(__file__).resolve().parent
FOLDER_PYTHON = FOLDER_TESTS.parent
FOLDER_ROOT = FOLDER_PYTHON.parent
FOLDER_TRAINING = FOLDER_ROOT / "training_python"

for path_item in [FOLDER_ROOT, FOLDER_PYTHON, FOLDER_TRAINING]:
    if str(path_item) not in sys.path:
        sys.path.insert(0, str(path_item))

import konfigurasi_training as konfig
from training_python import muat_arsitektur_yolov8_polos
from yolo.face_cropper import potong_kotak_wajah_dengan_margin, validasi_potongan_wajah
from utils.image_preprocessor import (
    ubah_ukuran_piksel_wajah,
    normalisasi_piksel_standar,
    buat_augmentasi_citra_wajah,
    proses_lengkap_citra_wajah_ke_tensor,
)
from facenet.arsitektur_facenet_manual import (
    JaringanFaceNet,
    FungsiTripletMarginLoss,
)
from facenet.embedding_generator import (
    ekstrak_vektor_embedding_wajah,
    ekstrak_batch_embedding_wajah_tahan_tolehan,
    ekstrak_embedding_wajah_tahan_tolehan,
    simpan_vektor_embedding_ke_npy,
)
from recognition.euclidean_distance import hitung_jarak_euclidean
from recognition.embedding_matcher import (
    muat_semua_database_embedding_aktor,
    hitung_jarak_gabungan_per_aktor,
    cari_kecocokan_aktor_terdekat,
    evaluasi_keputusan_kandidat_aktor,
)
from evaluation.confusion_matrix import bangun_matriks_konfusi
from evaluation.metrics import hitung_seluruh_metrik_evaluasi


class UjiArsitekturDanPipeline(unittest.TestCase):
    """Menguji arsitektur YOLOv8, preprocessing 160x160, JaringanFaceNet, Triplet Loss, dan evaluasi F1."""

    def setUp(self):
        self.folder_sementara = Path(tempfile.mkdtemp(prefix="indolens_uji_"))

    def tearDown(self):
        if self.folder_sementara.exists():
            shutil.rmtree(self.folder_sementara, ignore_errors=True)

    def test_01_penguncian_gpu_rtx_dan_arsitektur_yolov8_polos(self):
        """Memastikan arsitektur_yolov8_wajah.yaml memiliki 1 kelas (face) dan menolak file .pt pre-trained."""
        indeks_cuda, objek_device, info_gpu = konfig.pilih_perangkat_gpu_rtx_wajib(wajib_cuda=False)
        self.assertIn("nama_gpu", info_gpu)

        model_yolo = muat_arsitektur_yolov8_polos(konfig.FILE_ARSITEKTUR_YOLOV8_YAML)
        self.assertEqual(model_yolo.model.yaml["nc"], 1)
        self.assertEqual(model_yolo.model.model[-1].nc, 1)

        with self.assertRaises(ValueError):
            muat_arsitektur_yolov8_polos(Path("yolov8n.pt"))

    def test_02_potong_wajah_margin_dan_preprocessing_160x160(self):
        """Memastikan pemotongan persegi margin 8%, validasi bbox >=48x48, tanpa BORDER_REPLICATE, dan 6 variasi augmentasi."""
        from yolo.face_cropper import validasi_ukuran_bbox_yolo

        frame_dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        self.assertTrue(validasi_ukuran_bbox_yolo([200, 100, 300, 200]))
        self.assertFalse(validasi_ukuran_bbox_yolo([200, 100, 235, 140]))

        potongan_wajah = potong_kotak_wajah_dengan_margin(frame_dummy, [200, 100, 300, 200])
        self.assertTrue(validasi_potongan_wajah(potongan_wajah))
        self.assertEqual(potongan_wajah.shape, (116, 116, 3))

        # Memastikan bbox persegi panjang diperluas menjadi potongan persegi 1:1 murni dari piksel sumber asli
        potongan_persegi_dari_sumber = potong_kotak_wajah_dengan_margin(frame_dummy, [200, 100, 280, 220])
        self.assertTrue(validasi_potongan_wajah(potongan_persegi_dari_sumber))
        self.assertEqual(potongan_persegi_dari_sumber.shape[0], potongan_persegi_dari_sumber.shape[1])

        # Memastikan wajah terlalu besar/mepet tepi pada frame sempit (S > tinggi_frame) ditolak sebagai skipped_invalid_crop
        frame_sempit = np.random.randint(0, 255, (225, 400, 3), dtype=np.uint8)
        potongan_invalid = potong_kotak_wajah_dengan_margin(frame_sempit, [102, 0, 301, 207])
        self.assertEqual(potongan_invalid.size, 0)
        self.assertFalse(validasi_potongan_wajah(potongan_invalid))

        wajah_160 = ubah_ukuran_piksel_wajah(potongan_wajah)
        self.assertEqual(wajah_160.shape, (160, 160, 3))

        # Memastikan ubah_ukuran_piksel_wajah menolak input non-persegi tanpa memakai BORDER_REPLICATE
        with self.assertRaises(ValueError):
            ubah_ukuran_piksel_wajah(np.zeros((100, 60, 3), dtype=np.uint8))

        wajah_norm = normalisasi_piksel_standar(wajah_160)
        self.assertEqual(wajah_norm.dtype, np.float32)
        self.assertAlmostEqual(float(np.mean(wajah_norm)), 0.0, places=3)

        variasi_aug = buat_augmentasi_citra_wajah(wajah_160)
        self.assertEqual(len(variasi_aug), 6)
        self.assertIn("gamma_bayangan", variasi_aug)
        self.assertIn("degradasi_resolusi", variasi_aug)

        tensor_chw = proses_lengkap_citra_wajah_ke_tensor(wajah_160)
        self.assertEqual(tuple(tensor_chw.shape), (1, 3, 160, 160))

    def test_03_jaringan_facenet_dan_triplet_loss(self):
        """Memastikan JaringanFaceNet Dual Spatial Pooling (512-D & 128-D) menghasilkan vektor L2-normalized dan Triplet Loss dapat di-backward."""
        jaringan = JaringanFaceNet(dimensi_embedding=512)
        total_param_512 = sum(p.numel() for p in jaringan.parameters())
        self.assertEqual(total_param_512, 2559808)

        # Memastikan matriks proyeksi acak statis, cabang landmark 3x3, hidden layer MLP, dan Dropout2d sebelum Tahap 5 telah dihapus
        self.assertFalse(hasattr(jaringan, "_proyeksi_spasial_per_sel"))
        self.assertFalse(hasattr(jaringan, "pool_landmark_3x3"))
        self.assertFalse(hasattr(jaringan, "proyeksi_fitur_gabungan"))
        self.assertFalse(hasattr(jaringan, "dropout_spasial_2d"))
        self.assertTrue(all(not isinstance(m, torch.nn.ReLU) for m in jaringan.konvolusi_spasial_5x5.modules()))

        # Memastikan skala_residual pada BlokInceptionResidual Tahap 2 s/d Tahap 5 adalah 0.30, 0.25, 0.20, dan 0.20
        from facenet.arsitektur_facenet_manual import BlokInceptionResidual
        skala_per_tahap = [
            [m.skala_residual for m in tahap.modules() if isinstance(m, BlokInceptionResidual)]
            for tahap in [
                jaringan.tahap_2_fitur_40x40,
                jaringan.tahap_3_fitur_20x20,
                jaringan.tahap_4_fitur_10x10,
                jaringan.tahap_5_fitur_5x5,
            ]
        ]
        self.assertEqual(skala_per_tahap, [[0.30, 0.30], [0.25, 0.25, 0.25], [0.20, 0.20, 0.20], [0.20, 0.20]])

        meta = jaringan.ambil_metadata_arsitektur()
        self.assertEqual(meta["arsitektur"], "JaringanFaceNet_DualSpatial_768")
        self.assertEqual(meta["dimensi_embedding"], 512)
        self.assertEqual(meta["total_parameter"], 2559808)

        # Memastikan fleksibilitas dimensi embedding 128-D (2.264.128 parameter)
        jaringan_128 = JaringanFaceNet(dimensi_embedding=128)
        self.assertEqual(sum(p.numel() for p in jaringan_128.parameters()), 2264128)
        keluaran_128 = jaringan_128(torch.randn(2, 3, 160, 160))
        self.assertEqual(tuple(keluaran_128.shape), (2, 128))

        tensor_a = torch.randn(4, 3, 160, 160)
        tensor_p = torch.randn(4, 3, 160, 160)
        tensor_n = torch.randn(4, 3, 160, 160)

        vektor_a = jaringan(tensor_a)
        vektor_p = jaringan(tensor_p)
        vektor_n = jaringan(tensor_n)

        self.assertEqual(tuple(vektor_a.shape), (4, 512))
        norma_l2 = torch.norm(vektor_a, p=2, dim=1).detach().numpy()
        for nilai_norm in norma_l2:
            self.assertAlmostEqual(float(nilai_norm), 1.0, places=4)

        fungsi_loss = FungsiTripletMarginLoss(batas_margin=0.50)
        nilai_loss, statistik = fungsi_loss(vektor_a, vektor_p, vektor_n)
        nilai_loss.backward()

        self.assertGreaterEqual(float(nilai_loss.item()), 0.0)
        self.assertIn("persentase_jarak_benar", statistik)

        citra_uji = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
        jaringan.eval()
        vektor_tunggal = ekstrak_vektor_embedding_wajah(citra_uji, model_facenet_aktif=jaringan)
        self.assertEqual(vektor_tunggal.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(vektor_tunggal)), 1.0, places=4)

        citra_uji_kedua = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
        vektor_tahan_tolehan_pertama = ekstrak_embedding_wajah_tahan_tolehan(
            citra_uji,
            model_facenet_aktif=jaringan,
        )
        vektor_tahan_tolehan_kedua = ekstrak_embedding_wajah_tahan_tolehan(
            citra_uji_kedua,
            model_facenet_aktif=jaringan,
        )
        daftar_embedding_batch = ekstrak_batch_embedding_wajah_tahan_tolehan(
            [citra_uji, citra_uji_kedua],
            model_facenet_aktif=jaringan,
        )
        self.assertEqual(len(daftar_embedding_batch), 2)
        self.assertTrue(np.allclose(daftar_embedding_batch[0], vektor_tahan_tolehan_pertama, atol=1e-5))
        self.assertTrue(np.allclose(daftar_embedding_batch[1], vektor_tahan_tolehan_kedua, atol=1e-5))
        self.assertAlmostEqual(float(np.linalg.norm(daftar_embedding_batch[0])), 1.0, places=4)

        # Memastikan Sesi 4: tidak ada np.pad/slice diam-diam ketika dimensi keluaran model berbeda
        import facenet.embedding_generator as modul_emb_gen
        from facenet.embedding_generator import (
            validasi_vektor_keluaran_model,
            muat_model_hasil_training_facenet,
            ambil_metadata_model_facenet_aktif,
        )
        with self.assertRaises(ValueError):
            validasi_vektor_keluaran_model(np.ones(128, dtype=np.float32), dimensi_diharapkan=512)

        # Memastikan fungsi pencocokan/jarak redundan telah dihapus dari facenet/embedding_generator.py
        for nama_redundan in (
            "cari_kecocokan_aktor_terdekat",
            "muat_daftar_embedding_aktor",
            "hitung_jarak_euclidean_vektor",
            "find_best_match",
            "load_actor_embeddings",
            "calculate_euclidean_distance",
        ):
            self.assertFalse(hasattr(modul_emb_gen, nama_redundan))

        # Memastikan checkpoint 128-D dimuat sesuai dimensinya tanpa np.pad ke 512-D dan model_signature dihitung dari file .pth final
        path_ckpt_128 = self.folder_sementara / "uji_model_128.pth"
        jaringan_128.eval()
        torch.save(
            {
                "arsitektur": jaringan_128.NAMA_ARSITEKTUR,
                "checkpoint_version": jaringan_128.VERSI_CHECKPOINT,
                "pretrained_digunakan": False,
                "dimensi_embedding": 128,
                "state_dict_model": jaringan_128.state_dict(),
            },
            str(path_ckpt_128),
        )
        model_termuat_128 = muat_model_hasil_training_facenet(path_ckpt_128)
        meta_termuat_128 = ambil_metadata_model_facenet_aktif(path_ckpt_128)
        self.assertEqual(model_termuat_128.dimensi_embedding, 128)
        self.assertEqual(meta_termuat_128["dimensi_embedding"], 128)
        self.assertEqual(len(meta_termuat_128["model_signature"]), 64)
        import hashlib
        sha_aktual_128 = hashlib.sha256(path_ckpt_128.read_bytes()).hexdigest()
        self.assertEqual(meta_termuat_128["model_signature"], sha_aktual_128)
        vektor_128 = ekstrak_embedding_wajah_tahan_tolehan(citra_uji, model_facenet_aktif=model_termuat_128)
        self.assertEqual(vektor_128.shape, (128,))

    def test_04_pencocokan_euclidean_dan_evaluasi_matrix_f1(self):
        """Memastikan presisi penuh internal matcher tanpa penalti palsu, Recall salah tebak antar-aktor, Macro-F1, FAR, FRR-Reject, dan Confusion Matrix 8x8 akurat."""
        vektor_bayu = np.ones(512, dtype=np.float32)
        vektor_bayu /= np.linalg.norm(vektor_bayu)

        vektor_asing = -vektor_bayu
        jarak_sama = hitung_jarak_euclidean(vektor_bayu, vektor_bayu)
        jarak_beda = hitung_jarak_euclidean(vektor_bayu, vektor_asing)

        self.assertAlmostEqual(jarak_sama, 0.0, places=5)
        self.assertAlmostEqual(jarak_beda, 2.0, places=4)

        path_npy = self.folder_sementara / "bayu_eko_moektito" / "1.npy"
        simpan_vektor_embedding_ke_npy(vektor_bayu, path_npy)

        kamus_db = muat_semua_database_embedding_aktor(self.folder_sementara)
        hasil_known = cari_kecocokan_aktor_terdekat(vektor_bayu, kamus_db, batas_ambang_jarak=0.85)
        hasil_unknown = cari_kecocokan_aktor_terdekat(vektor_asing, kamus_db, batas_ambang_jarak=0.85)

        self.assertEqual(hasil_known["status"], "known")
        self.assertEqual(hasil_known["actor"], "Bayu Eko Moektito")
        self.assertIsNone(hasil_known["rejection_reason"])
        self.assertEqual(hasil_unknown["status"], "unknown")
        self.assertEqual(hasil_unknown["rejection_reason"], "above_threshold")

        # Memastikan formula skor gabungan matcher tetap 0.35 * d_centroid + 0.65 * d_top3 dan selisih_margin_terdekat = 0.04
        from recognition.embedding_matcher import (
            BOBOT_CENTROID_MATCHER,
            BOBOT_TOPK_MATCHER,
            JUMLAH_TOPK_MATCHER,
            SELISIH_MARGIN_AMBIGUITAS_DEFAULT,
            bentuk_centroid_tahan_outlier,
        )
        self.assertAlmostEqual(BOBOT_CENTROID_MATCHER, 0.35, places=4)
        self.assertAlmostEqual(BOBOT_TOPK_MATCHER, 0.65, places=4)
        self.assertEqual(JUMLAH_TOPK_MATCHER, 3)
        self.assertAlmostEqual(SELISIH_MARGIN_AMBIGUITAS_DEFAULT, 0.04, places=4)

        v1 = vektor_bayu.copy()
        v2 = vektor_bayu.copy()
        v2[1] += 0.15
        v2 /= np.linalg.norm(v2)
        v3 = vektor_bayu.copy()
        v3[2] += 0.30
        v3 /= np.linalg.norm(v3)
        v4 = vektor_bayu.copy()
        v4[3] += 0.50
        v4 /= np.linalg.norm(v4)
        koleksi_uji = [{"file": f"{idx}.npy", "embedding": vec} for idx, vec in enumerate([v1, v2, v3, v4], start=1)]
        centroid_uji = bentuk_centroid_tahan_outlier([v1, v2, v3, v4])
        d_centroid_manual = hitung_jarak_euclidean(vektor_bayu, centroid_uji)
        d_ind_manual = sorted([hitung_jarak_euclidean(vektor_bayu, vec) for vec in [v1, v2, v3, v4]])
        d_top3_manual = float(np.mean(d_ind_manual[:3]))
        skor_manual = (0.35 * d_centroid_manual) + (0.65 * d_top3_manual)
        skor_matcher = hitung_jarak_gabungan_per_aktor(vektor_bayu, koleksi_uji, jumlah_topk=3)
        self.assertAlmostEqual(skor_matcher, skor_manual, places=6)

        # Memastikan penolakan ambiguity_margin TIDAK memanipulasi/menambah penalti palsu pada nilai distance/match_score
        vektor_joshua = vektor_bayu.copy()
        vektor_joshua[0] += 0.01
        vektor_joshua /= np.linalg.norm(vektor_joshua)
        simpan_vektor_embedding_ke_npy(vektor_joshua, self.folder_sementara / "joshua_suherman" / "1.npy")
        kamus_dua_aktor = muat_semua_database_embedding_aktor(self.folder_sementara)

        hasil_ambigu = cari_kecocokan_aktor_terdekat(
            vektor_bayu,
            kamus_dua_aktor,
            batas_ambang_jarak=0.85,
            selisih_margin_terdekat=0.04,
        )
        self.assertEqual(hasil_ambigu["status"], "unknown")
        self.assertEqual(hasil_ambigu["rejection_reason"], "ambiguous_margin")
        self.assertAlmostEqual(hasil_ambigu["match_score"], 0.0, places=4)
        self.assertAlmostEqual(hasil_ambigu["distance"], 0.0, places=4)
        self.assertIsNotNone(hasil_ambigu["second_score"])
        self.assertLess(hasil_ambigu["margin_diff"], 0.04)

        # Memastikan gallery unknown luar-scope telah dihapus dari recognition/embedding_matcher.py
        import recognition.embedding_matcher as modul_matcher_resmi
        for nama_unknown_dihapus in (
            "muat_database_embedding_unknown",
            "hitung_jarak_unknown_terdekat",
            "SELISIH_MARGIN_UNKNOWN_DEFAULT",
        ):
            self.assertFalse(hasattr(modul_matcher_resmi, nama_unknown_dihapus))

        # Memastikan kalibrasi threshold Tahap 04 tahan terhadap 1 outlier Unknown tunggal (tidak membanting threshold ke 0.144)
        import importlib.util
        folder_tahap2_t4 = FOLDER_TRAINING / "02_training_dataset_wajah_aktor"
        if str(folder_tahap2_t4) not in sys.path:
            sys.path.insert(0, str(folder_tahap2_t4))
        spec_t4 = importlib.util.spec_from_file_location(
            "tahap_04_uji",
            folder_tahap2_t4 / "tahap_04_evaluasi_euclidean_dan_f1.py",
        )
        modul_t4 = importlib.util.module_from_spec(spec_t4)
        spec_t4.loader.exec_module(modul_t4)

        tabel_simulasi_outlier = [
            {
                "batas_ambang_jarak": 0.144,
                "recall": 0.069,
                "f1_score": 0.129,
                "macro_f1_aktor": 0.071,
                "far": 0.0,
                "false_accept_unknown": 0,
                "specificity_unknown": 1.0,
                "skor_seimbang": 0.376,
            },
            {
                "batas_ambang_jarak": 0.38,
                "recall": 0.724,
                "f1_score": 0.808,
                "macro_f1_aktor": 0.780,
                "far": round(1 / 26, 4),
                "false_accept_unknown": 1,
                "specificity_unknown": round(25 / 26, 4),
                "skor_seimbang": 0.847,
            },
            {
                "batas_ambang_jarak": 0.60,
                "recall": 0.880,
                "f1_score": 0.700,
                "macro_f1_aktor": 0.680,
                "far": round(8 / 26, 4),
                "false_accept_unknown": 8,
                "specificity_unknown": round(18 / 26, 4),
                "skor_seimbang": 0.693,
            },
        ]
        baris_opt, info_kebijakan = modul_t4.pilih_threshold_optimal_tahan_outlier(
            tabel_simulasi_outlier,
            batas_atas_threshold_validasi=0.55,
            jumlah_probe_unknown_val=26,
        )
        self.assertIsNotNone(baris_opt)
        self.assertAlmostEqual(baris_opt["batas_ambang_jarak"], 0.38, places=4)
        self.assertEqual(info_kebijakan["operating_point_aktif"], "tier_1_ketat_tahan_outlier")

        # Memastikan rangkum_distribusi_skor_validasi menjaga batas atas aman di bawah p10 dan ekor ke-2 Unknown (A1)
        ringkasan_val_uji = modul_t4.rangkum_distribusi_skor_validasi(
            [0.35, 0.45, 0.55, 0.65, 0.72, 0.90],
            [0.74, 0.79, 0.85, 0.90, 0.95, 0.99, 1.02, 1.10, 1.15, 1.20],
        )
        self.assertAlmostEqual(ringkasan_val_uji["skor_unknown_terkecil_ke_2"], 0.79, places=4)
        self.assertLessEqual(
            ringkasan_val_uji["batas_atas_threshold_validasi"],
            ringkasan_val_uji["skor_unknown_terkecil_ke_2"] - 0.019,
        )

        # Memastikan evaluasi biner dasar (tanpa salah tebak antar-aktor)
        label_asli = ["Bayu Eko Moektito", "Bayu Eko Moektito", "Tidak Dikenali", "Tidak Dikenali"]
        label_pred = ["Bayu Eko Moektito", "Tidak Dikenali", "Tidak Dikenali", "Tidak Dikenali"]

        matriks_cm, daftar_label = bangun_matriks_konfusi(label_asli, label_pred)
        metrik = hitung_seluruh_metrik_evaluasi(label_asli, label_pred, label_unknown="Tidak Dikenali")

        self.assertEqual(matriks_cm.shape, (2, 2))
        self.assertEqual(metrik["true_positives"], 1)
        self.assertEqual(metrik["true_negatives"], 2)
        self.assertEqual(metrik["false_positives"], 0)
        self.assertEqual(metrik["false_negatives"], 1)
        self.assertAlmostEqual(metrik["accuracy"], 0.75, places=4)
        self.assertAlmostEqual(metrik["precision"], 1.0, places=4)
        self.assertAlmostEqual(metrik["recall"], 0.5, places=4)
        self.assertAlmostEqual(metrik["f1_score"], 0.6667, places=4)

        # Memastikan salah tebak antar-aktor (Bayu -> Joshua) dihitung sebagai FN bagi Bayu (Recall tidak menjadi 100% palsu!)
        asli_multi = ["Bayu Eko Moektito", "Bayu Eko Moektito", "Joshua Suherman", "Tidak Dikenali"]
        pred_multi = ["Bayu Eko Moektito", "Joshua Suherman", "Tidak Dikenali", "Brandon Salim"]
        metrik_multi = hitung_seluruh_metrik_evaluasi(asli_multi, pred_multi, label_unknown="Tidak Dikenali")
        # Dari 3 sampel aktor asli: 1 TP (Bayu->Bayu), 1 Misidentified (Bayu->Joshua), 1 FalseReject (Joshua->Tidak Dikenali)
        self.assertEqual(metrik_multi["true_positives"], 1)
        self.assertEqual(metrik_multi["misidentified_actor"], 1)
        self.assertEqual(metrik_multi["false_reject_actor"], 1)
        self.assertEqual(metrik_multi["false_negatives"], 2)
        self.assertEqual(metrik_multi["false_accept_unknown"], 1)
        self.assertEqual(metrik_multi["false_positives"], 2)
        self.assertAlmostEqual(metrik_multi["recall"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(metrik_multi["frr_reject"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(metrik_multi["misidentification_rate"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(metrik_multi["identification_failure_rate"], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(metrik_multi["far"], 1.0, places=4)
        self.assertAlmostEqual(metrik_multi["specificity_unknown"], 0.0, places=4)

    def test_05_letterbox_rasio_tahan_tolehan_dan_outlier_centroid(self):
        """Memastikan crop persegi 1:1 dari gambar sumber, embedding tahan-tolehan 512-D, dan penyaring outlier bekerja konsisten."""
        # Membuat frame sumber (200x200) dengan bbox persegi panjang vertikal (60x100) lalu memotong persegi 1:1 dari piksel sumber
        frame_sumber = np.full((200, 200, 3), 200, dtype=np.uint8)
        frame_sumber[50:150, 70:130] = [90, 60, 40]
        crop_persegi = potong_kotak_wajah_dengan_margin(frame_sumber, [70, 50, 130, 150])
        self.assertEqual(crop_persegi.shape[0], crop_persegi.shape[1])
        wajah_letterbox = ubah_ukuran_piksel_wajah(crop_persegi)
        self.assertEqual(wajah_letterbox.shape, (160, 160, 3))

        jaringan = JaringanFaceNet(dimensi_embedding=512)
        jaringan.eval()
        vektor_tahan_tolehan = ekstrak_embedding_wajah_tahan_tolehan(wajah_letterbox, model_facenet_aktif=jaringan)
        self.assertEqual(vektor_tahan_tolehan.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(vektor_tahan_tolehan)), 1.0, places=4)

        # Memastikan satu outlier ekstrem di daftar referensi tidak menggeser centroid aktor secara berlebihan
        vektor_normal = np.zeros(512, dtype=np.float32)
        vektor_normal[0] = 1.0
        vektor_outlier = np.zeros(512, dtype=np.float32)
        vektor_outlier[1] = 1.0
        daftar_ref = [{"file": f"{i}.npy", "embedding": vektor_normal.copy()} for i in range(6)]
        daftar_ref.append({"file": "outlier.npy", "embedding": vektor_outlier})

        skor_dekat = hitung_jarak_gabungan_per_aktor(vektor_normal, daftar_ref, jumlah_topk=3)
        self.assertIsNotNone(skor_dekat)
        self.assertLess(skor_dekat, 0.05)

    def test_06_dedup_visual_isolasi_split_dan_triplet_dua_jalur(self):
        """Memastikan deduplikasi visual, isolasi split train/val, shuffle queue K=3 bebas duplikasi, dan Triplet Loss 2-Jalur valid."""
        import importlib.util

        folder_tahap2 = FOLDER_TRAINING / "02_training_dataset_wajah_aktor"
        if str(folder_tahap2) not in sys.path:
            sys.path.insert(0, str(folder_tahap2))

        spec_t1 = importlib.util.spec_from_file_location(
            "tahap_01_uji",
            folder_tahap2 / "tahap_01_crop_dan_preprocess_wajah.py",
        )
        modul_t1 = importlib.util.module_from_spec(spec_t1)
        spec_t1.loader.exec_module(modul_t1)

        spec_t2 = importlib.util.spec_from_file_location(
            "tahap_02_uji",
            folder_tahap2 / "tahap_02_training_facenet_triplet.py",
        )
        modul_t2 = importlib.util.module_from_spec(spec_t2)
        spec_t2.loader.exec_module(modul_t2)

        rng = np.random.default_rng(7)
        gambar_satu = rng.integers(30, 220, (160, 160, 3), dtype=np.uint8)
        gambar_mirip = np.clip(gambar_satu.astype(np.int16) + 3, 0, 255).astype(np.uint8)
        gambar_beda = rng.integers(0, 255, (160, 160, 3), dtype=np.uint8)

        sidik_1 = modul_t1.hitung_sidik_visual_wajah(gambar_satu)
        sidik_mirip = modul_t1.hitung_sidik_visual_wajah(gambar_mirip)
        sidik_beda = modul_t1.hitung_sidik_visual_wajah(gambar_beda)

        self.assertTrue(modul_t1.apakah_duplikat_visual(sidik_mirip, [sidik_1]))
        self.assertFalse(modul_t1.apakah_duplikat_visual(sidik_beda, [sidik_1]))

        # Memastikan fungsi Chimera, LapisanKlasifikasiCosine, loss_dekorasi, loss_uniformitas, loss_kekompakan, dan augmentasi_realtime lama telah dihapus
        for nama_dihapus in [
            "buat_negatif_kacamata_dan_struktur_sintetis",
            "LapisanKlasifikasiCosine",
            "hitung_penalti_dekorasi_dimensi",
            "hitung_loss_uniformitas_hypersphere",
            "hitung_loss_kekompakan_aktor",
            "augmentasi_tensor_wajah_realtime",
        ]:
            self.assertFalse(hasattr(modul_t2, nama_dihapus))

        # Memastikan isolasi split train/val (image_id tidak menyeberang dan val bebas dari sampel_augmentasi)
        tensor_dummy = np.zeros((160, 160, 3), dtype=np.float32)
        manifest_uji = {"aktor": {}, "orang_random": []}
        for idx_aktor, slug in enumerate(["bayu_eko_moektito", "tutus_thomson"]):
            sampel_asli = []
            sampel_aug = []
            for idx_gbr in range(1, 6):
                split_gbr = "train" if idx_gbr <= 3 else "val"
                p_asli = self.folder_sementara / f"{slug}_{idx_gbr}_asli.npy"
                p_aug = self.folder_sementara / f"{slug}_{idx_gbr}_aug.npy"
                np.save(str(p_asli), tensor_dummy + (idx_aktor * 0.1) + (idx_gbr * 0.01))
                np.save(str(p_aug), tensor_dummy + (idx_aktor * 0.1) + (idx_gbr * 0.01) + 0.001)
                sampel_asli.append({"image_id": f"id_{idx_gbr}", "split": split_gbr, "path_tensor_npy": str(p_asli)})
                # Bahkan bila ada item augmentasi nyasar berlabel id_4 (val), pisahkan_tensor_aktor_train_dan_val wajib menolaknya dari val
                sampel_aug.append({"image_id": f"id_{idx_gbr}", "split": split_gbr, "path_tensor_npy": str(p_aug)})
            manifest_uji["aktor"][slug] = {"sampel_asli": sampel_asli, "sampel_augmentasi": sampel_aug}

        for idx_r in range(1, 7):
            p_rand = self.folder_sementara / f"rand_{idx_r}.npy"
            np.save(str(p_rand), tensor_dummy - (idx_r * 0.02))
            manifest_uji["orang_random"].append(
                {
                    "id_orang": f"tunggal_{idx_r}",
                    "split": "train" if idx_r <= 4 else "val",
                    "path_tensor_npy": str(p_rand),
                }
            )

        peta_tr, peta_vl, rand_tr, rand_vl = modul_t2.pisahkan_tensor_aktor_train_dan_val(manifest_uji)
        for slug in ["bayu_eko_moektito", "tutus_thomson"]:
            self.assertTrue(set(peta_tr[slug].keys()).isdisjoint(set(peta_vl[slug].keys())))
            for id_val, daftar_path_val in peta_vl[slug].items():
                self.assertEqual(len(daftar_path_val), 1)
                self.assertTrue(daftar_path_val[0].endswith("_asli.npy"))

        # Memastikan AntreanShuffleBatchPK dan bentuk_satu_batch_pk_dan_random tidak menduplikasi image_id meski diminta K=4 pada val (2 foto)
        import random
        gen_uji = random.Random(42)
        antrean_val = modul_t2.AntreanShuffleBatchPK(peta_vl, rand_vl)
        batch_t, batch_l, daftar_id_batch = modul_t2.bentuk_satu_batch_pk_dan_random(
            peta_sampel_aktor=peta_vl,
            daftar_slug_terurut=["bayu_eko_moektito", "tutus_thomson"],
            daftar_random=rand_vl,
            jumlah_foto_per_aktor=4,
            jumlah_individu_random=2,
            generator_acak=gen_uji,
            antrean_shuffle=antrean_val,
        )
        self.assertEqual(len(daftar_id_batch), len(set(daftar_id_batch)))
        self.assertEqual(tuple(batch_t.shape), (6, 3, 160, 160))

        # Memastikan AntreanShuffleBatchPK memprioritaskan 50% sampel negatif satu-domain agar tidak tenggelam oleh thumbnail umum
        rand_campuran = {f"satu_dom_{i}": [str(self.folder_sementara / "rand_1.npy")] for i in range(1, 5)}
        for i in range(1, 21):
            rand_campuran[f"umum_{i}"] = [str(self.folder_sementara / "rand_1.npy")]
        kunci_prio_uji = {f"satu_dom_{i}" for i in range(1, 5)}
        antrean_strat = modul_t2.AntreanShuffleBatchPK(
            peta_tr,
            rand_campuran,
            kunci_random_prioritas=kunci_prio_uji,
            rasio_random_prioritas=0.50,
        )
        hasil_m_strat = antrean_strat.ambil_m_kunci_unik_random(jumlah_m=8, generator_acak=random.Random(11))
        self.assertEqual(len(hasil_m_strat), 8)
        self.assertEqual(len(hasil_m_strat), len(set(hasil_m_strat)))
        jumlah_prio_terambil = sum(1 for k in hasil_m_strat if k in kunci_prio_uji)
        self.assertEqual(jumlah_prio_terambil, 4)

        # Memastikan tambang_triplet_online_dua_jalur memisahkan negatif antar-aktor dan negatif random serta dapat di-backward
        batch_vektor = torch.nn.functional.normalize(torch.randn(10, 512, requires_grad=True), p=2, dim=1)
        batch_label = torch.tensor([0, 0, 0, 1, 1, 1, 1000, 1001, 1002, 1003], dtype=torch.long)
        fn_loss_aktor = FungsiTripletMarginLoss(batas_margin=0.38)
        fn_loss_rand = FungsiTripletMarginLoss(batas_margin=0.48)
        loss_aktor, loss_rand, stat_dua = modul_t2.tambang_triplet_online_dua_jalur(
            batch_vektor,
            batch_label,
            fn_loss_aktor,
            fn_loss_rand,
            batas_margin_aktor=0.38,
            batas_margin_random=0.48,
        )
        loss_total = loss_aktor + (0.85 * loss_rand)
        loss_total.backward()
        self.assertTrue(torch.isfinite(loss_total).item())
        self.assertEqual(stat_dua["jumlah_triplet_aktor"], 12)
        self.assertEqual(stat_dua["jumlah_triplet_random"], 12)
        self.assertEqual(stat_dua["jumlah_triplet_identitas_random"], 0)

        # Memastikan augmentasi stokastik on-the-fly RGB valid dan mode multi-view random (2 view/orang) menambang triplet identitas non-aktor
        citra_aug_uji = modul_t2.terapkan_augmentasi_stokastik_rgb_sebelum_normalisasi(
            gambar_satu,
            random.Random(123),
        )
        self.assertEqual(citra_aug_uji.shape, (160, 160, 3))
        self.assertEqual(citra_aug_uji.dtype, np.uint8)

        antrean_mv = modul_t2.AntreanShuffleBatchPK(peta_tr, rand_tr)
        batch_mv_t, batch_mv_l, _ = modul_t2.bentuk_satu_batch_pk_dan_random(
            peta_sampel_aktor=peta_tr,
            daftar_slug_terurut=["bayu_eko_moektito", "tutus_thomson"],
            daftar_random=rand_tr,
            jumlah_foto_per_aktor=3,
            jumlah_individu_random=3,
            generator_acak=random.Random(99),
            antrean_shuffle=antrean_mv,
            jumlah_view_per_random=2,
            aktifkan_augmentasi_online=True,
        )
        # 2 aktor * 3 foto + 3 orang random * 2 view = 12 sampel
        self.assertEqual(tuple(batch_mv_t.shape), (12, 3, 160, 160))
        vektor_mv = torch.nn.functional.normalize(torch.randn(12, 512, requires_grad=True), p=2, dim=1)
        l_akt_mv, l_rnd_mv, stat_mv = modul_t2.tambang_triplet_online_dua_jalur(
            vektor_mv,
            batch_mv_l,
            fn_loss_aktor,
            fn_loss_rand,
            batas_margin_aktor=0.38,
            batas_margin_random=0.50,
            batas_margin_identitas_random=0.35,
        )
        self.assertEqual(stat_mv["jumlah_triplet_identitas_random"], 6)
        loss_anti_kolaps_mv = modul_t2.hitung_regularisasi_anti_kolaps_dimensi(
            vektor_mv,
            target_dimensi_efektif=32.0,
        )
        loss_gabungan_mv = (
            l_akt_mv
            + (0.90 * l_rnd_mv)
            + (1.20 * stat_mv["loss_identitas_random_tensor"])
            + (2.00 * loss_anti_kolaps_mv)
        )
        loss_gabungan_mv.backward()
        self.assertTrue(torch.isfinite(loss_gabungan_mv).item())

        # Memastikan augmentasi kacamata sintetis mengubah area mata secara valid (uint8 160x160x3)
        citra_polos = np.full((160, 160, 3), 180, dtype=np.uint8)
        citra_berkacamata = modul_t2.terapkan_kacamata_sintetis_pada_rgb(
            citra_polos,
            random.Random(7),
            peluang=1.0,
        )
        self.assertEqual(citra_berkacamata.shape, (160, 160, 3))
        self.assertEqual(citra_berkacamata.dtype, np.uint8)
        self.assertGreater(float(np.abs(citra_berkacamata.astype(np.int16) - citra_polos.astype(np.int16)).mean()), 0.2)

        # Memastikan regularisasi anti-kolaps aktif pada embedding kolaps (rank-2) dan nol pada embedding tersebar
        vektor_kolaps = torch.zeros(40, 512)
        sudut_k = torch.linspace(0.0, 2.0 * 3.14159, 40)
        vektor_kolaps[:, 0] = torch.cos(sudut_k)
        vektor_kolaps[:, 1] = torch.sin(sudut_k)
        loss_kolaps = modul_t2.hitung_regularisasi_anti_kolaps_dimensi(vektor_kolaps, target_dimensi_efektif=32.0)
        self.assertGreater(float(loss_kolaps.item()), 0.40)

        torch.manual_seed(123)
        vektor_tersebar = torch.nn.functional.normalize(torch.randn(64, 512), p=2, dim=1)
        loss_tersebar = modul_t2.hitung_regularisasi_anti_kolaps_dimensi(vektor_tersebar, target_dimensi_efektif=32.0)
        self.assertLess(float(loss_tersebar.item()), 0.01)

        # Memastikan A3: gerbang kualitas wajah menolak citra sangat buram/gelap dan meloloskan citra tajam bertekstur
        from utils.image_preprocessor import evaluasi_kualitas_potongan_wajah

        citra_buram = np.full((160, 160, 3), 120, dtype=np.uint8)
        lolos_b, alasan_b, _ = evaluasi_kualitas_potongan_wajah(citra_buram)
        self.assertFalse(lolos_b)
        self.assertEqual(alasan_b, "low_quality_blur")

        citra_gelap = rng.integers(0, 20, (160, 160, 3), dtype=np.uint8)
        lolos_g, alasan_g, _ = evaluasi_kualitas_potongan_wajah(citra_gelap)
        self.assertFalse(lolos_g)
        self.assertIn(alasan_g, {"low_quality_blur", "low_quality_exposure"})

        citra_tajam = rng.integers(55, 205, (160, 160, 3), dtype=np.uint8)
        lolos_t, alasan_t, _ = evaluasi_kualitas_potongan_wajah(citra_tajam)
        self.assertTrue(lolos_t)
        self.assertEqual(alasan_t, "valid")

        # Memastikan A4: pemilihan hard negative berjalan eksklusif pada random_train dan dapat memperbarui antrean
        jaringan_hn = JaringanFaceNet(dimensi_embedding=512)
        peta_gal_hn = {
            "bayu_eko_moektito": [np.random.uniform(-1, 1, (160, 160, 3)).astype(np.float32) for _ in range(3)],
            "tutus_thomson": [np.random.uniform(-1, 1, (160, 160, 3)).astype(np.float32) for _ in range(3)],
        }
        peta_rand_tr_hn = {
            f"r_{i}": np.random.uniform(-1, 1, (160, 160, 3)).astype(np.float32) for i in range(10)
        }
        kunci_hn = modul_t2.pilih_kunci_hard_negative_train_saja(
            jaringan_hn, peta_gal_hn, peta_rand_tr_hn, rasio_hard_negative=0.30
        )
        self.assertEqual(len(kunci_hn), 3)
        self.assertTrue(kunci_hn.issubset(set(peta_rand_tr_hn.keys())))
        antrean_mv.perbarui_kunci_random_prioritas(kunci_hn, rasio_prioritas=0.50)

        # Memastikan B3: group-aware split menjaga seluruh frame satu video (_vidNN_fNNN) dalam satu split
        # sekaligus mempertahankan split foto lama yang sudah tersimpan
        kunci_grup_uji = [
            "brandon_salim_01",
            "brandon_salim_02",
            "brandon_salim_03",
            "brandon_salim_vid01_f001_w01",
            "brandon_salim_vid01_f002_w01",
            "brandon_salim_vid01_f003_w01",
            "brandon_salim_vid02_f001_w01",
            "brandon_salim_vid02_f002_w01",
        ]
        split_lama_uji = {
            "brandon_salim_01": "train",
            "brandon_salim_02": "train",
            "brandon_salim_03": "val",
        }
        hasil_split_grup = modul_t1.tetapkan_split_train_val_persisten(kunci_grup_uji, split_lama_uji)
        self.assertEqual(hasil_split_grup["brandon_salim_01"], "train")
        self.assertEqual(hasil_split_grup["brandon_salim_02"], "train")
        self.assertEqual(hasil_split_grup["brandon_salim_03"], "val")
        # Seluruh frame vid01 wajib berada pada split yang sama (tidak boleh terbelah antara train dan val)
        self.assertEqual(
            len({hasil_split_grup[k] for k in kunci_grup_uji if "_vid01_" in k}),
            1,
        )
        self.assertEqual(
            len({hasil_split_grup[k] for k in kunci_grup_uji if "_vid02_" in k}),
            1,
        )

    def test_07_allowlist_7_aktor_target_dan_penolakan_identitas_lama(self):
        """Memastikan sistem aktif hanya menerima 7 aktor target resmi dan menolak alias maupun aktor non-target lama."""
        from config.dataset import (
            DAFTAR_AKTOR_TARGET_RESMI,
            PETA_SLUG_AKTOR_TARGET_RESMI,
            ambil_nama_resmi_aktor_target,
            apakah_aktor_target_resmi,
            EMBEDDING_PATH,
        )

        self.assertEqual(len(DAFTAR_AKTOR_TARGET_RESMI), 7)
        self.assertEqual(len(PETA_SLUG_AKTOR_TARGET_RESMI), 7)

        for slug_resmi, nama_resmi in PETA_SLUG_AKTOR_TARGET_RESMI.items():
            self.assertTrue(apakah_aktor_target_resmi(nama_resmi))
            self.assertTrue(apakah_aktor_target_resmi(slug_resmi))
            self.assertEqual(ambil_nama_resmi_aktor_target(slug_resmi), nama_resmi)

        # Menolak nama alias/panggung maupun identitas non-target di luar allowlist 7 aktor
        daftar_identitas_ditolak = [
            "Bayu " + "Sk" + "ak",
            "bayu_" + "sk" + "ak",
            "Jef" + "ri Nic" + "hol",
            "Kev" + "in Jul" + "io",
            "Iqb" + "aal Ramad" + "han",
            "J" + "oe Tas" + "lim",
            "Aktor Tidak Terdaftar",
        ]
        for id_tolak in daftar_identitas_ditolak:
            self.assertFalse(apakah_aktor_target_resmi(id_tolak))
            self.assertIsNone(ambil_nama_resmi_aktor_target(id_tolak))

        # Memastikan folder non-target diabaikan oleh loader embedding runtime
        vektor_dummy = np.ones(512, dtype=np.float32)
        vektor_dummy /= np.linalg.norm(vektor_dummy)
        simpan_vektor_embedding_ke_npy(vektor_dummy, self.folder_sementara / "aktor_lama_non_target" / "1.npy")
        simpan_vektor_embedding_ke_npy(vektor_dummy, self.folder_sementara / "bayu_eko_moektito" / "1.npy")

        kamus_runtime = muat_semua_database_embedding_aktor(self.folder_sementara)
        self.assertIn("bayu_eko_moektito", kamus_runtime)
        self.assertNotIn("aktor_lama_non_target", kamus_runtime)

        # Memastikan database embedding produksi aktif memuat tepat 7 aktor target resmi
        kamus_produksi = muat_semua_database_embedding_aktor(EMBEDDING_PATH)
        self.assertEqual(set(kamus_produksi.keys()), set(PETA_SLUG_AKTOR_TARGET_RESMI.keys()))

        # Memastikan yolo_service mengisolasi aktor ke-8 (status skipped) tanpa menghapus 287 embedding penelitian
        import asyncio
        import yolo_service

        class DummyRequest:
            def __init__(self, payload):
                self._payload = payload

            async def json(self):
                return self._payload

        res_skip = asyncio.run(
            yolo_service.sinkronkan_embedding_aktor_endpoint(
                DummyRequest(
                    {
                        "actor_id": 8,
                        "full_name": "Aktor Kedelapan Dinamis",
                        "images": [{"image_id": 999, "image_path": "dummy.jpg"}],
                    }
                )
            )
        )
        self.assertEqual(res_skip["status"], "skipped")
        self.assertFalse(res_skip["in_active_experiment"])
        self.assertFalse((EMBEDDING_PATH / "aktor_kedelapan_dinamis").exists())

        res_protect = asyncio.run(
            yolo_service.hapus_seluruh_aktor_endpoint(
                DummyRequest({"actor_id": 1, "full_name": "Bayu Eko Moektito"})
            )
        )
        self.assertEqual(res_protect["status"], "protected")
        self.assertTrue((EMBEDDING_PATH / "bayu_eko_moektito").exists())

        # Memastikan Sesi 6.1: sinkronkan_manifest_dan_prune_camp_aktor hanya menghapus file CAMP, TIDAK menghapus file penelitian
        folder_uji_camp = self.folder_sementara / "uji_camp_bayu"
        folder_uji_camp.mkdir(parents=True, exist_ok=True)
        np.save(str(folder_uji_camp / "bayu_eko_moektito_11.npy"), vektor_dummy)
        np.save(str(folder_uji_camp / "camp_lama_101.npy"), vektor_dummy)
        np.save(str(folder_uji_camp / "camp_aktif_102.npy"), vektor_dummy)

        manifest_camp_uji = {
            "model_signature": "a" * 64,
            "preprocessing_signature": "b" * 64,
            "arsitektur": "JaringanFaceNet_DualSpatial_768",
            "checkpoint_version": "2.0",
            "embedding_dim": 512,
            "actors": {
                "bayu_eko_moektito": {
                    "actor_id": 1,
                    "full_name": "Bayu Eko Moektito",
                    "slug": "bayu_eko_moektito",
                    "files": ["bayu_eko_moektito_11.npy", "camp_lama_101.npy"],
                    "train_files": ["bayu_eko_moektito_11.npy"],
                    "val_files": [],
                    "research_files": ["bayu_eko_moektito_11.npy"],
                    "camp_files": ["camp_lama_101.npy"],
                }
            },
        }
        terhapus_camp = yolo_service.sinkronkan_manifest_dan_prune_camp_aktor(
            slug_aktor="bayu_eko_moektito",
            nama_lengkap="Bayu Eko Moektito",
            id_aktor_resmi=1,
            folder_aktor=folder_uji_camp,
            set_nama_file_camp_aktif={"camp_aktif_102.npy"},
            hapus_file_tidak_terdaftar=True,
            data_manifest=manifest_camp_uji,
        )
        self.assertEqual(terhapus_camp, ["camp_lama_101.npy"])
        self.assertTrue((folder_uji_camp / "bayu_eko_moektito_11.npy").exists())
        self.assertTrue((folder_uji_camp / "camp_aktif_102.npy").exists())
        self.assertFalse((folder_uji_camp / "camp_lama_101.npy").exists())
        self.assertEqual(
            manifest_camp_uji["actors"]["bayu_eko_moektito"]["research_files"],
            ["bayu_eko_moektito_11.npy"],
        )
        self.assertEqual(
            manifest_camp_uji["actors"]["bayu_eko_moektito"]["camp_files"],
            ["camp_aktif_102.npy"],
        )
        self.assertEqual(
            manifest_camp_uji["actors"]["bayu_eko_moektito"]["train_files"],
            ["bayu_eko_moektito_11.npy"],
        )
        # Memastikan metadata tingkat root (model_signature, preprocessing_signature, arsitektur, checkpoint_version, embedding_dim) tetap utuh setelah CAMP Sync
        self.assertEqual(manifest_camp_uji["model_signature"], "a" * 64)
        self.assertEqual(manifest_camp_uji["preprocessing_signature"], "b" * 64)
        self.assertEqual(manifest_camp_uji["arsitektur"], "JaringanFaceNet_DualSpatial_768")
        self.assertEqual(manifest_camp_uji["checkpoint_version"], "2.0")
        self.assertEqual(manifest_camp_uji["embedding_dim"], 512)

        # Memastikan bersihkan_embedding_yatim_berbasis_kepemilikan (/prune-orphaned-actors) membersihkan camp_files milik aktor yang dihapus dari MySQL tanpa menghapus research_files
        folder_root_orphan = self.folder_sementara / "uji_orphan_root"
        folder_bayu_orphan = folder_root_orphan / "bayu_eko_moektito"
        folder_asing_orphan = folder_root_orphan / "aktor_luar_scope"
        folder_bayu_orphan.mkdir(parents=True, exist_ok=True)
        folder_asing_orphan.mkdir(parents=True, exist_ok=True)
        np.save(str(folder_bayu_orphan / "bayu_eko_moektito_11.npy"), vektor_dummy)
        np.save(str(folder_bayu_orphan / "camp_orphan_201.npy"), vektor_dummy)
        np.save(str(folder_asing_orphan / "asing_1.npy"), vektor_dummy)

        manifest_orphan_uji = {
            "model_signature": "a" * 64,
            "preprocessing_signature": "b" * 64,
            "arsitektur": "JaringanFaceNet_DualSpatial_768",
            "checkpoint_version": "2.0",
            "embedding_dim": 512,
            "actors": {
                "bayu_eko_moektito": {
                    "actor_id": 1,
                    "full_name": "Bayu Eko Moektito",
                    "slug": "bayu_eko_moektito",
                    "files": ["bayu_eko_moektito_11.npy", "camp_orphan_201.npy"],
                    "train_files": ["bayu_eko_moektito_11.npy"],
                    "val_files": [],
                    "research_files": ["bayu_eko_moektito_11.npy"],
                    "camp_files": ["camp_orphan_201.npy"],
                },
                "aktor_luar_scope": {
                    "actor_id": 99,
                    "full_name": "Aktor Luar Scope",
                    "slug": "aktor_luar_scope",
                    "files": ["asing_1.npy"],
                },
            },
        }
        hasil_orphan = yolo_service.bersihkan_embedding_yatim_berbasis_kepemilikan(
            daftar_aktor_aktif=[],
            folder_embedding=folder_root_orphan,
            data_manifest=manifest_orphan_uji,
        )
        self.assertEqual(hasil_orphan["pruned_orphans"], ["aktor_luar_scope"])
        self.assertEqual(
            hasil_orphan["pruned_camp_files"],
            {"bayu_eko_moektito": ["camp_orphan_201.npy"]},
        )
        self.assertTrue((folder_bayu_orphan / "bayu_eko_moektito_11.npy").exists())
        self.assertFalse((folder_bayu_orphan / "camp_orphan_201.npy").exists())
        self.assertFalse(folder_asing_orphan.exists())
        self.assertEqual(
            manifest_orphan_uji["actors"]["bayu_eko_moektito"]["research_files"],
            ["bayu_eko_moektito_11.npy"],
        )
        self.assertEqual(
            manifest_orphan_uji["actors"]["bayu_eko_moektito"]["camp_files"],
            [],
        )
        self.assertEqual(manifest_orphan_uji["model_signature"], "a" * 64)

        # Memastikan Sesi 6.2: validasi_sinkronisasi_manifest_dan_model memeriksa SHA-256 64 karakter model_signature dan preprocessing_signature
        import json
        from config.dataset import PREPROCESSING_SIGNATURE_AKTIF
        from recognition.embedding_matcher import validasi_sinkronisasi_manifest_dan_model
        from facenet.embedding_generator import ambil_metadata_model_facenet_aktif

        path_ckpt_uji = self.folder_sementara / "bobot_uji_sinkron.pth"
        jaringan_uji = JaringanFaceNet(dimensi_embedding=512)
        jaringan_uji.eval()
        torch.save(
            {
                "arsitektur": jaringan_uji.NAMA_ARSITEKTUR,
                "checkpoint_version": jaringan_uji.VERSI_CHECKPOINT,
                "pretrained_digunakan": False,
                "dimensi_embedding": 512,
                "preprocessing_signature": PREPROCESSING_SIGNATURE_AKTIF,
                "state_dict_model": jaringan_uji.state_dict(),
            },
            str(path_ckpt_uji),
        )
        meta_ckpt_uji = ambil_metadata_model_facenet_aktif(path_ckpt_uji)
        folder_emb_sinkron = self.folder_sementara / "emb_sinkron"
        folder_emb_sinkron.mkdir(parents=True, exist_ok=True)

        # Kasus 1: model_signature tidak cocok -> harus ditolak
        (folder_emb_sinkron / "manifest.json").write_text(
            json.dumps(
                {
                    "actors": {},
                    "embedding_dim": 512,
                    "arsitektur": jaringan_uji.NAMA_ARSITEKTUR,
                    "checkpoint_version": jaringan_uji.VERSI_CHECKPOINT,
                    "model_signature": "0" * 64,
                    "preprocessing_signature": PREPROCESSING_SIGNATURE_AKTIF,
                }
            ),
            encoding="utf-8",
        )
        ok_salah, pesan_salah, _ = validasi_sinkronisasi_manifest_dan_model(folder_emb_sinkron, path_ckpt_uji)
        self.assertFalse(ok_salah)
        self.assertIn("model_signature", pesan_salah)

        # Kasus 2: model_signature dan preprocessing_signature 64-karakter cocok -> harus diterima
        (folder_emb_sinkron / "manifest.json").write_text(
            json.dumps(
                {
                    "actors": {},
                    "embedding_dim": 512,
                    "arsitektur": jaringan_uji.NAMA_ARSITEKTUR,
                    "checkpoint_version": jaringan_uji.VERSI_CHECKPOINT,
                    "model_signature": meta_ckpt_uji["model_signature"],
                    "preprocessing_signature": PREPROCESSING_SIGNATURE_AKTIF,
                }
            ),
            encoding="utf-8",
        )
        ok_benar, _, _ = validasi_sinkronisasi_manifest_dan_model(folder_emb_sinkron, path_ckpt_uji)
        self.assertTrue(ok_benar)

        # Memastikan Sesi 6.3-6.5: Smoke test end-to-end /detect (face_too_small, skipped_invalid_crop, dan telemetri 4 desimal) serta konfigurasi camera.js
        from unittest.mock import patch
        import cv2

        frame_uji = np.full((240, 320, 3), 128, dtype=np.uint8)
        ok_jpg, buf_jpg = cv2.imencode(".jpg", frame_uji)
        self.assertTrue(ok_jpg)
        bytes_jpg = buf_jpg.tobytes()

        class DummyFrameRequest:
            def __init__(self, body_bytes):
                self._body = body_bytes

            async def body(self):
                return self._body

        rng_uji = np.random.default_rng(2026)
        crop_valid_160 = rng_uji.integers(55, 205, (160, 160, 3), dtype=np.uint8)
        crop_buram_160 = np.full((160, 160, 3), 120, dtype=np.uint8)
        deteksi_palsu = [
            {
                "bbox": [10, 10, 42, 42],
                "confidence": 0.8812,
                "crop": None,
                "crop_status": "face_too_small",
            },
            {
                "bbox": [0, 0, 230, 238],
                "confidence": 0.7934,
                "crop": None,
                "crop_status": "skipped_invalid_crop",
            },
            {
                "bbox": [20, 20, 110, 110],
                "confidence": 0.9100,
                "crop": crop_buram_160,
                "crop_status": "valid",
            },
            {
                "bbox": [80, 50, 180, 150],
                "confidence": 0.9645,
                "crop": crop_valid_160,
                "crop_status": "valid",
            },
        ]

        kamus_gallery_uji = {
            "bayu_eko_moektito": [
                {"file": "1.npy", "embedding": vektor_dummy.copy(), "full_name": "Bayu Eko Moektito"}
            ],
            "joshua_suherman": [
                {"file": "1.npy", "embedding": (-vektor_dummy).copy(), "full_name": "Joshua Suherman"}
            ],
        }

        with (
            patch.object(yolo_service, "pastikan_model_hasil_training_siap", return_value=(True, "OK")),
            patch.object(yolo_service, "GALLERY_EMBEDDING_SINKRON", True),
            patch.object(yolo_service, "MODEL_FACENET_AKTIF", jaringan_uji),
            patch.object(yolo_service, "KAMUS_EMBEDDING_AKTOR_AKTIF", kamus_gallery_uji),
            patch.object(yolo_service, "prediksi_wajah_pada_frame", return_value=deteksi_palsu),
            patch.object(
                yolo_service,
                "ekstrak_batch_embedding_wajah_tahan_tolehan",
                return_value=[vektor_dummy.copy()],
            ),
        ):
            respons_detect = asyncio.run(
                yolo_service.deteksi_dan_kenali_wajah_endpoint(DummyFrameRequest(bytes_jpg))
            )

        self.assertEqual(respons_detect["status"], "success")
        self.assertTrue(respons_detect["models_trained"])
        self.assertTrue(respons_detect["gallery_synchronized"])
        self.assertEqual(respons_detect["faces_count"], 4)
        self.assertEqual(respons_detect["facenet_processed_count"], 1)
        self.assertEqual(respons_detect["known_faces_count"], 1)
        self.assertEqual(respons_detect["unknown_faces_count"], 3)

        wajah_kecil, wajah_tepi, wajah_buram, wajah_valid = respons_detect["faces"]
        self.assertEqual(wajah_buram["status"], "unknown")
        self.assertEqual(wajah_buram["facenet_status"], "low_quality")
        self.assertEqual(wajah_buram["rejection_reason"], "low_quality_blur")
        self.assertIsNone(wajah_buram["distance"])
        self.assertEqual(wajah_kecil["status"], "unknown")
        self.assertEqual(wajah_kecil["facenet_status"], "face_too_small")
        self.assertEqual(wajah_kecil["rejection_reason"], "face_too_small")
        self.assertIsNone(wajah_kecil["distance"])

        self.assertEqual(wajah_tepi["status"], "unknown")
        self.assertEqual(wajah_tepi["facenet_status"], "skipped_invalid_crop")
        self.assertEqual(wajah_tepi["rejection_reason"], "skipped_invalid_crop")
        self.assertIsNone(wajah_tepi["distance"])

        self.assertEqual(wajah_valid["status"], "known")
        self.assertEqual(wajah_valid["facenet_status"], "success")
        self.assertEqual(wajah_valid["actor"], "Bayu Eko Moektito")
        self.assertIsNone(wajah_valid["rejection_reason"])
        self.assertAlmostEqual(wajah_valid["distance"], 0.0, places=4)
        self.assertAlmostEqual(wajah_valid["match_score"], 0.0, places=4)
        self.assertEqual(wajah_valid["second_actor"], "Joshua Suherman")
        self.assertAlmostEqual(wajah_valid["second_score"], 2.0, places=4)
        self.assertAlmostEqual(wajah_valid["margin_diff"], 2.0, places=4)

        # Memastikan konfigurasi resolusi desktop 720 px untuk latensi real-time dan mobile 480 px di resources/js/camera.js
        path_camera_js = FOLDER_ROOT / "resources" / "js" / "camera.js"
        teks_camera_js = path_camera_js.read_text(encoding="utf-8")
        self.assertIn("pipelineTargetFps: 20", teks_camera_js)
        self.assertIn("YOLO_SEND_MAX_EDGE: 720", teks_camera_js)
        self.assertIn("DESKTOP_JPEG_QUALITY: 0.85", teks_camera_js)
        self.assertIn("MOBILE_SEND_MAX_EDGE: 480", teks_camera_js)
        self.assertIn("MOBILE_JPEG_QUALITY: 0.70", teks_camera_js)
        self.assertIn("face.facenet_status === 'face_too_small'", teks_camera_js)
        self.assertIn("face.facenet_status === 'skipped_invalid_crop'", teks_camera_js)
        self.assertIn("this.resolveKnownActors(this.latestDetections).then", teks_camera_js)
        self.assertIn("face.rejection_reason", teks_camera_js)
        self.assertNotIn("face.candidate_actor", teks_camera_js)

        # Memastikan endpoint /health tidak memiliki NameError sisa atribut unknown
        with patch.object(yolo_service, "pastikan_model_hasil_training_siap", return_value=(False, "Uji health")):
            res_health = yolo_service.periksa_kesehatan_service()
        self.assertIn("distance_threshold", res_health)
        self.assertNotIn("unknown_embeddings_loaded", res_health)
        self.assertNotIn("unknown_margin", res_health)


if __name__ == "__main__":
    unittest.main()
