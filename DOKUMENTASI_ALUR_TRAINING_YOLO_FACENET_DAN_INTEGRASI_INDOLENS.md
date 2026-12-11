# Dokumentasi Teknis Menyeluruh: Alur Training YOLOv8, Training FaceNet, dan Integrasi Hasil Training ke Website IndoLens

Dokumen ini disusun berdasarkan hasil investigasi langsung terhadap kode sumber, konfigurasi, *checkpoint* bobot aktual, dan artefak evaluasi di repositori **IndoLens** per **11 Desember 2026**. Seluruh path file, nama fungsi/kelas/variabel, dan nomor baris mengacu langsung pada implementasi aktual di repositori.

> **Catatan Status Aktual Penting:**
> - **Model YOLOv8 (`hasil_training_yolov8_wajah.pt`)** sudah dilatih secara aktual (`80` epoch selesai, epoch terbaik `70`) dan digunakan oleh runtime maupun ekstraksi dataset.
> - **Model FaceNet (`hasil_training_facenet_aktor.pth`), `287` embedding `.npy`, `manifest.json`, dan `laporan_evaluasi_matrix_dan_f1.json`** yang tersimpan di disk saat ini berasal dari eksekusi aktual **9 Desember 2026 (`06:49:25`)**.
> - **Revisi kode terbaru (`11 Desember 2026`)** — yaitu pengamanan threshold ekor kedua Unknown (A1), gerbang kualitas wajah di runtime (A3), *Train-Only Hard Negative Weighting* (A4), skrip ekstraksi frame video `tahap_00_ekstraksi_frame_video.py` (B2), *group-aware split* (B3), serta penambahan `101` potongan wajah kurasi dari cuplikan *Yowis Ben* ke `wajah_aktor_target/` — **sudah diimplementasikan dan lulus unit test (`7/7 OK`), tetapi belum dijalankan ulang pada Notebook 02** sampai seluruh video selesai dikumpulkan.

---

# BAGIAN 1 — TRAINING YOLOv8

## 1.1. Lokasi dan Struktur Kode

Seluruh kode pelatihan deteksi wajah YOLOv8 tersimpan terpisah dari FaceNet di dalam `training_python/01_training_model_yolo/` dengan arsitektur mandiri di `python/config/`:

| Komponen | Path File Relatif | Baris | Fungsi / Variabel Penting | Tanggung Jawab |
|---|---|---|---|---|
| **Arsitektur YOLOv8** | `python/config/arsitektur_yolov8_wajah.yaml` | `6–48` | `nc: 1`, `names: {0: face}`, `depth_multiple: 0.33`, `width_multiple: 0.50`, `max_channels: 1024`, `backbone` (Layer `0–9`), `head` (Layer `10–22`) | Mendefinisikan struktur jaringan YOLOv8 polosan (tanpa bobot *pre-trained*) khusus 1 kelas deteksi wajah manusia (`face`) dengan total `11.135.987` parameter. |
| **Hyperparameter Terpusat** | `training_python/konfigurasi_training.py` | `29–40`, `61–125` | `FILE_ARSITEKTUR_YOLOV8_YAML`, `FILE_BOBOT_HASIL_TRAINING_YOLO`, `RASIO_SPLIT_TRAIN_YOLO` (`0.80`), `RASIO_SPLIT_VAL_YOLO` (`0.10`), `RASIO_SPLIT_TEST_YOLO` (`0.10`), `JUMLAH_EPOCH_TRAINING_YOLO` (`80`), `BATAS_PATIENCE_EARLY_STOPPING_YOLO` (`15`), `UKURAN_GAMBAR_INPUT_YOLO` (`640`), `UKURAN_BATCH_TRAINING_YOLO` (`8`), `NAMA_OPTIMIZER_YOLO` (`"AdamW"`), `LAJU_BELAJAR_AWAL_YOLO` (`0.001`), `BOBOT_LOSS_*` | Menyimpan seluruh path absolut, rasio split, optimizer, *Cosine LR*, bobot loss (`box=7.5`, `cls=0.5`, `dfl=1.5`), parameter augmentasi YOLO, serta fungsi penguncian GPU RTX 4060 (`pilih_perangkat_gpu_rtx_wajib()`, baris `167–203`). |
| **Persiapan & Split Dataset + Label** | `training_python/01_training_model_yolo/persiapan_dataset_yolo.py` | `21–54` | `validasi_dan_normalisasi_label_yolo()` | Memvalidasi baris anotasi TXT YOLO (`class x_center y_center width height` dalam rentang `[0, 1]`) dan menyeragamkan indeks kelas menjadi `0`. |
| | `training_python/01_training_model_yolo/persiapan_dataset_yolo.py` | `57–142` | `kumpulkan_pasangan_data_wajah_positif()`, `kumpulkan_data_negatif_bukan_wajah()` | Mengumpulkan foto wajah + `.txt` dari `raw_wajah_manusia/` dan foto non-wajah berlabel `.txt` kosong dari `raw_negatif_bukan_wajah/`. |
| | `training_python/01_training_model_yolo/persiapan_dataset_yolo.py` | `172–270`, `273–346` | `bagi_daftar_sampel_ke_train_val_test()`, `salin_sampel_ke_folder_split()`, `tulis_file_konfigurasi_data_yolo_yaml()`, `siapkan_dan_split_dataset_yolo()` | Membagi dataset secara deterministik (`seed=42`) menjadi `80% train / 10% val / 10% test` ke `python/datasets/dataset_yolo_wajah/split_yolo/` dan menulis `data_yolo_wajah.yaml`. |
| **Training, Tuning, Evaluasi, & Simpan Bobot** | `training_python/01_training_model_yolo/training_dan_tuning_model_yolo.py` | `22–40` | `muat_arsitektur_yolov8_polos()` | Memuat `.yaml` polosan ke `ultralytics.YOLO` dan melempar `ValueError` jika diberi file `.pt`/`.pth` (menegakkan *Zero Pre-Trained Policy*). |
| | `training_python/01_training_model_yolo/training_dan_tuning_model_yolo.py` | `43–113` | `ekstrak_ringkasan_metrik_training_yolo()`, `validasi_kelengkapan_split_yolo()` | Memastikan kelengkapan pasangan gambar-label sebelum training dan mengekstrak metrik `results.csv` (`precision`, `recall`, `mAP50`, `mAP50-95`, `box_loss`). |
| | `training_python/01_training_model_yolo/training_dan_tuning_model_yolo.py` | `116–275` | `latih_model_yolov8_dari_nol()` | Menjalankan `model_yolo_polos.train(..., pretrained=False, amp=False)` di GPU RTX 4060, menyalin `best.pt` ke `storage/app/ai/weights/hasil_training_yolov8_wajah.pt`, dan menulis `ringkasan_hasil_training_yolo.json`. |
| | `training_python/01_training_model_yolo/training_dan_tuning_model_yolo.py` | `278–370` | `jalankan_tuning_hyperparameter_yolo()`, `evaluasi_model_yolo_pada_split_test()` | Membandingkan kandidat skenario tuning (AdamW vs SGD) serta mengevaluasi bobot final pada split `test` (`model.val(split="test")`). |
| **Notebook Eksekusi** | `training_python/01_training_model_yolo/Notebook_01_Training_Model_YOLOv8.ipynb` | Sel `1–4` | Inisialisasi GPU, `siapkan_dan_split_dataset_yolo()`, `latih_model_yolov8_dari_nol()` | Antarmuka eksekusi lokal di Jupyter Notebook yang memanggil skrip Python di atas dan merekam log output training aktual. |

---

## 1.2. YOLOv8 Sebenarnya Dilatih untuk Apa?

1. **Tugas YOLOv8:** YOLOv8 dilatih **murni untuk deteksi keberadaan dan lokasi kotak wajah manusia (*face detection*)**, **bukan** untuk mengenali identitas aktor.
2. **Target Deteksi & Jumlah Kelas:** Hanya **1 kelas (`nc: 1`)**, yaitu kelas `0: face` (`python/config/arsitektur_yolov8_wajah.yaml` baris `6–8`, `persiapan_dataset_yolo.py` baris `50–52` & `264–266`).
3. **Apakah YOLO Mengklasifikasi Identitas Aktor?** **Tidak.** YOLOv8 tidak mengetahui nama Bayu, Brandon, Iko, Joshua, Reza, Tutus, maupun Yudha. Semua wajah manusia diberi label kelas `0`.
4. **Dataset yang Digunakan (Terverifikasi dari Output Aktual `Notebook_01_Training_Model_YOLOv8.ipynb` baris `103–107`):**
   - **Total:** `3.550` citra (`3.000` citra positif wajah manusia dari `python/datasets/dataset_yolo_wajah/raw_wajah_manusia/` + `550` citra negatif non-wajah dari `raw_negatif_bukan_wajah/`).
   - **Pembagian aktual:**
     - `train`: `2.840` citra (`2.400` positif + `440` negatif, total `8.527` kotak wajah)
     - `val`: `355` citra (`300` positif + `55` negatif, total `1.025` kotak wajah)
     - `test`: `355` citra (`300` positif + `55` negatif, total `1.121` kotak wajah)
5. **Format Anotasi Dataset:** Format teks YOLO `.txt` standar (`0 x_center y_center width height` ternormalisasi `[0.0, 1.0]`). Sampel negatif menggunakan file `.txt` kosong (`isi_label_yolo = ""`, `persiapan_dataset_yolo.py` baris `136`).
6. **Bukti Training dari Bobot Awal Acak (Tanpa *Pre-Trained*):**
   - **Di kode:** `muat_arsitektur_yolov8_polos()` (`training_dan_tuning_model_yolo.py` baris `29–39`) menolak ekstensi `.pt`/`.pth` dan hanya memuat `.yaml`; pemanggilan `model_yolo_polos.train()` (baris `177`) secara eksplisit menyetel `pretrained=False`.
   - **Di artefak JSON aktual:** `training_python/artefak_hasil_training/01_hasil_training_yolo_wajah/ringkasan_hasil_training_yolo.json` baris `4` & `12` mencatat `"pretrained_digunakan": false` dan `"path_arsitektur_yaml": "...\\arsitektur_yolov8_wajah.yaml"`.
   - **Di dalam file biner checkpoint aktual (`storage/app/ai/weights/hasil_training_yolov8_wajah.pt`):** Inspeksi `torch.load` langsung pada `train_args` membuktikan `pretrained: False` dan `model: C:\laragon\www\IndoLens\python\config\arsitektur_yolov8_wajah.yaml`.
7. **Konfigurasi Training & Hasil Evaluasi Aktual (`ringkasan_hasil_training_yolo.json` baris `16–43`):**
   - GPU: `NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM)`, durasi `10.345,93` detik (~`2,87` jam).
   - Hyperparameter: `80` epoch (`patience=15`), `imgsz=640`, `batch=8`, optimizer `AdamW`, `cos_lr=True`, `lr0=0.001`, `lrf=0.01`, `box=7.5`, `cls=0.5`, `dfl=1.5`, `mosaic=1.0`, `close_mosaic=10`, `degrees=10.0`, `scale=0.5`, `fliplr=0.5`.
   - Hasil aktual pada validation: selesai `80` epoch, **epoch terbaik: Epoch `70`**, **`mAP@50 = 0.6464`**, **`mAP@50-95 = 0.4229`**, **`Precision akhir = 0.9373`**, **`Recall akhir = 0.6420`**, `train_box_loss akhir = 1.0731`, `val_box_loss akhir = 1.2794`.
   - *Catatan:* Fungsi `jalankan_tuning_hyperparameter_yolo()` (`training_dan_tuning_model_yolo.py` baris `278–329`) sudah diimplementasikan, tetapi file `laporan_tuning_hyperparameter_yolo.json` tidak ditemukan di `artefak_hasil_training/01_hasil_training_yolo_wajah/`, sehingga eksperimen multi-skenario tuning belum dijalankan secara aktual (run aktual menggunakan skenario utama `run_yolov8_wajah`).

---

## 1.3. Hasil Training YOLO

1. **Format File:** File PyTorch/Ultralytics `.pt`.
2. **Perbedaan `best.pt` dan `last.pt`:** Keduanya tersedia di `training_python/artefak_hasil_training/01_hasil_training_yolo_wajah/run_yolov8_wajah/weights/` (masing-masing berukuran `22.499.178` bytes):
   - `best.pt` menyimpan bobot pada epoch dengan *fitness* validasi terbaik (Epoch `70`).
   - `last.pt` menyimpan bobot pada epoch terakhir (Epoch `80`).
   - Di `training_dan_tuning_model_yolo.py` baris `215–224`, sistem memilih `best.pt` terlebih dahulu (`file_bobot_best if file_bobot_best.exists() else file_bobot_last`) lalu menyalinnya via `shutil.copy2` ke bobot produksi utama.
3. **Lokasi Penyimpanan Bobot Produksi Aktual:** `storage/app/ai/weights/hasil_training_yolov8_wajah.pt` (`22.499.178` bytes).
4. **Isi Checkpoint `.pt` (Hasil Inspeksi `torch.load`):** Memuat 15 kunci: `date`, `version`, `license`, `docs`, `epoch`, `best_fitness`, `model` (objek arsitektur + bobot terlatih), `ema`, `updates`, `optimizer`, `scaler`, `train_args`, `train_metrics`, `train_results`, dan `git`.
5. **Cara Pemanggilan Kembali oleh IndoLens:**
   - **Runtime Kamera & CAMP:** `python/yolo/detector.py` → `muat_model_hasil_training_yolo()` (baris `52–69`) memuat `hasil_training_yolov8_wajah.pt` ke cache global `_MODEL_YOLO_TERLATIH`, dipanggil oleh `python/yolo_service.py` (`pastikan_model_hasil_training_siap()`, baris `136–137`).
   - **Pipeline Dataset FaceNet:** Dipanggil oleh `tahap_00_ekstraksi_frame_video.py` (baris `60`) dan `tahap_01_crop_dan_preprocess_wajah.py` (`pilih_potongan_wajah_utama_dari_gambar()`, baris `226`) untuk memotong wajah aktor & non-aktor sebelum masuk ke FaceNet.

---

# BAGIAN 2 — TRAINING FACENET

## 2.1. Arsitektur FaceNet

Definisi arsitektur FaceNet dan fungsi *Triplet Margin Loss* berada seluruhnya di `python/facenet/arsitektur_facenet_manual.py`:

| Komponen | Nomor Baris | Deskripsi Implementasi Aktual |
|---|---|---|
| `BlokKonvolusiDasar` | `8–37` | `Conv2d(bias=False)` → `BatchNorm2d(eps=0.001, momentum=0.1)` → `ReLU(inplace=True)`. |
| `BlokInceptionResidual` | `40–95` | 3 cabang paralel (`1×1`, `1×1 → 3×3`, `1×1 → 3×3 → 3×3`) → `torch.cat` → proyeksi `1×1` + `BatchNorm2d` → penjumlahan residual `x + proyeksi * skala_residual` → `ReLU`. |
| `BlokReduksiSpasial` | `98–130` | Mereduksi resolusi spasial setengahnya (`stride=2`) melalui gabungan cabang `Conv 3×3 (stride=2)` dan cabang `MaxPool2d(3, stride=2) → Conv 1×1`. |
| **Backbone 5 Tahap (`JaringanFaceNet`)** | `133–194` | - **Tahap 1 (`tahap_1_stem_awal`, baris `161–164`):** `160×160×3 → 80×80×64`.<br>- **Tahap 2 (`tahap_2_fitur_40x40`, baris `167–171`):** `80×80×64 → 40×40×128` + `2× BlokInceptionResidual(mid=24)`.<br>- **Tahap 3 (`tahap_3_fitur_20x20`, baris `174–179`):** `40×40×128 → 20×20×192` + `3× BlokInceptionResidual(mid=36)`.<br>- **Tahap 4 (`tahap_4_fitur_10x10`, baris `182–187`):** `20×20×192 → 10×10×256` + `3× BlokInceptionResidual(mid=48)`.<br>- **Tahap 5 (`tahap_5_fitur_5x5`, baris `190–194`):** `10×10×256 → 5×5×384` + `2× BlokInceptionResidual(mid=64)`. |
| **Projection Head (*Dual Spatial Pooling*)** | `196–209`, `250–264` | Menggabungkan 2 cabang dari peta `5×5×384`: (1) *Linear Global Depthwise Convolution* `Conv2d(384, 384, kernel_size=5, groups=384)` → `384-D` + (2) `AdaptiveAvgPool2d(1,1)` → `384-D` = **`768-D`** → `BatchNorm1d(768)` → `Dropout(p)` → `Linear(768 → 512, bias=False)` → `BatchNorm1d(512)`. |
| **Dimensi Embedding & Parameter** | `148–157`, `226–236` | Nama arsitektur: `JaringanFaceNet_DualSpatial_768` (`checkpoint_version = "2.0"`), dimensi embedding: **`512-D`**, total parameter terverifikasi: **`2.559.808`**. |
| **Inisialisasi Bobot** | `210–224` | `inisialisasi_bobot_kaiming()`: `Conv2d` memakai `kaiming_normal_(mode="fan_out", nonlinearity="relu")`, `BatchNorm` (`weight=1, bias=0`), `Linear` (`normal(mean=0, std=0.01)`). |
| **Normalisasi L2** | `263–264` | `F.normalize(vektor_mentah, p=2, dim=1)` menghasilkan vektor unit (`||v||₂ = 1.0`). |
| **Triplet Margin Loss** | `267–322` | `hitung_triplet_margin_loss()` & `FungsiTripletMarginLoss`: $\text{Loss} = \text{mean}(\max(0, \|A - P\|_2 - \|A - N\|_2 + m))$. |

**Bukti Pelatihan dari Epoch 0 Tanpa *Pre-Trained*:**
- Seluruh lapisan `JaringanFaceNet` didefinisikan manual menggunakan `torch.nn.Module` tanpa impor model dari `facenet_pytorch` atau `torchvision.models`, lalu diinisialisasi acak dengan `inisialisasi_bobot_kaiming()` (`arsitektur_facenet_manual.py` baris `210`).
- Checkpoint aktual `storage/app/ai/weights/hasil_training_facenet_aktor.pth` menyimpan `"pretrained_digunakan": False` (diverifikasi ulang saat pemuatan di `python/facenet/embedding_generator.py` baris `106–107` yang melempar `ValueError` jika bernilai `True`).

---

## 2.2. Persiapan Dataset

Diimplementasikan di `training_python/02_training_dataset_wajah_aktor/tahap_01_crop_dan_preprocess_wajah.py` (dibantu `tahap_00_ekstraksi_frame_video.py` untuk ekstraksi opsional dari video):

1. **Lokasi Dataset Mentah:**
   - **Foto Aktor Target:** `python/datasets/dataset_facenet_aktor/wajah_aktor_target/<slug_aktor>/` (`konfigurasi_training.py` baris `44`). Per 11 Desember 2026 (setelah penambahan `101` potongan wajah kurasi dari cuplikan *Yowis Ben*), total mentah di folder ini berjumlah `395` file across 7 aktor (`bayu_eko_moektito`: `101`, `brandon_salim`: `34`, `iko_uwais`: `54`, `joshua_suherman`: `66`, `reza_rahadian`: `74`, `tutus_thomson`: `25`, `yudha_keling`: `41`). *(Catatan: manifest crop terakhir di disk masih mencerminkan `287` aktor + `131` random dari sebelum penambahan `101` frame video tersebut.)*
   - **Foto Non-Aktor (`Unknown`):** `python/datasets/dataset_facenet_aktor/wajah_orang_random/` (`konfigurasi_training.py` baris `45`), berisi `132` foto wajah random Indonesia (`131` lolos deteksi YOLO).
2. **Ekstraksi Video Opsional (`Tahap 00`):** `tahap_00_ekstraksi_frame_video.py` (baris `41–187`) mengekstrak potongan wajah dari rekaman film menggunakan `hasil_training_yolov8_wajah.pt` (`conf >= 0.60`, bbox `>= 64×64`, `var_laplacian >= 35.0`, luminansi `38–230`, deduplikasi visual) ke `kandidat_frame_video/` untuk kurasi manual sebelum dipindah ke `wajah_aktor_target/`.
3. **Deteksi & Crop Wajah Menggunakan YOLO (`tahap_01_crop_dan_preprocess_wajah.py` baris `210–265`):**
   - `pilih_potongan_wajah_utama_dari_gambar()` menjalankan `deteksi_kotak_wajah_pada_frame()`, memilih 1 wajah utama dengan skor `confidence × luas_kotak` tertinggi.
   - Memvalidasi ukuran bbox asli `>= 48×48` piksel (`validasi_ukuran_bbox_yolo()`, `python/yolo/face_cropper.py` baris `9–22`).
   - Memotong persegi `1:1` murni dengan margin **`8%`** langsung dari piksel sumber tanpa *padding* `BORDER_REPLICATE` (`potong_kotak_wajah_dengan_margin()`, `face_cropper.py` baris `25–91`).
4. **Resize `160×160`, CLAHE, & Normalisasi (`python/utils/image_preprocessor.py` baris `9–92`):**
   - `ubah_ukuran_piksel_wajah()` mengubah crop persegi ke `160×160` RGB (`INTER_AREA` / `INTER_LINEAR`).
   - `normalisasi_piksel_standar()` mengonversi RGB → LAB, menerapkan CLAHE ringan pada kanal `L` (`clipLimit=1.8`, `tileGridSize=(4,4)`), mencampur 50:50 dengan `L` asli, kembali ke RGB, lalu menerapkan *Per-Channel Z-Score* `(piksel - mean_kanal) / max(std_kanal, 1/sqrt(25600))` menjadi array `float32 (160, 160, 3)` (`.npy`).
5. **Augmentasi Offline (`python/utils/image_preprocessor.py` baris `95–150`):**
   - Khusus subset **`train`** aktor, `buat_augmentasi_citra_wajah()` menghasilkan 5 variasi tambahan per foto asli: `flip_horizontal`, `rotasi_kiri (+7°)`, `rotasi_kanan (-7°)`, `gamma_bayangan` (`gamma=1.22` + gradien `0.84–1.14`), dan `degradasi_resolusi` (`96×96 → 160×160`). Subset `val` memiliki `0` augmentasi untuk mencegah kebocoran data.
6. **Deduplikasi Foto:**
   - **MD5 Hash:** `hitung_hash_md5_file()` (`tahap_01_crop_dan_preprocess_wajah.py` baris `178–181`) membuang file identik biner.
   - **Sidik Visual:** `hitung_sidik_visual_wajah()` & `apakah_duplikat_visual()` membuang crop wajah hampir identik sebelum disimpan.
7. **Pembagian Train/Validation (*Group-Aware Split*):**
   - `ekstrak_kunci_grup_sampel()` & `tetapkan_split_train_val_persisten()` (`tahap_01_crop_dan_preprocess_wajah.py` baris `306–395`) membagi `80% train / 20% val` secara deterministik (`seed=42`). Split foto lama dipertahankan dari manifest sebelumnya, sedangkan frame klip video (`_vidNN_fNNN`) dikelompokkan per grup video agar 100% masuk ke `train` atau 100% ke `val`.
8. **Penyimpanan Manifest Dataset:**
   - Hasil preprocessing disimpan ke `python/datasets/dataset_facenet_aktor/crop_wajah_160x160/manifest_preprocessing_wajah.json` (dan salinan artefaknya ke `training_python/artefak_hasil_training/02_hasil_preprocessing_wajah/manifest_preprocessing_wajah.json`), memuat `preprocessing_signature` (SHA-256 64 karakter), `image_id`, `split`, path preview `.jpg`, dan path tensor `.npy`.

---

## 2.3. Proses Training FaceNet

Diimplementasikan di `training_python/02_training_dataset_wajah_aktor/tahap_02_training_facenet_triplet.py` dengan hyperparameter di `training_python/konfigurasi_training.py` (baris `126–149`):

| Mekanisme | Lokasi Kode (Baris) | Implementasi & Proses Matematis |
|---|---|---|
| **Augmentasi Stokastik *On-the-Fly*** | `tahap_02` baris `120–346` | Saat training, `muat_sampel_wajah_ke_chw()` mengambil preview RGB `160×160` asli, menerapkan flip (`50%`), **kacamata sintetis acak (`38%`)** (`terapkan_kacamata_sintetis_pada_rgb()`), *affine jitter* (`±10°`, skala `0.90–1.08`, translasi `±6%`), variasi gamma + gradien cahaya + RGB gain, downscale-upscale, blur, noise, JPEG, lalu normalisasi CLAHE+Z-score dan *Random Erasing* (`30%`). |
| **Sampling PK-Batch + Random** | `tahap_02` baris `800–960` | `AntreanShuffleBatchPK` + `bentuk_satu_batch_pk_dan_random()`: tiap batch latih berisi **`(7 aktor × 4 foto berbeda) + (24 non-aktor × 2 view augmentasi) = 76 sampel`**, `28` langkah/epoch. Tidak ada duplikasi `image_id` aktor dalam 1 batch. |
| **Train-Only Hard Negative Weighting** | `tahap_02` baris `1070–1112`, `1625–1635` | Mulai Epoch `5`, `pilih_kunci_hard_negative_train_saja()` menghitung jarak sampel `random_train` (hanya subset train, tanpa menyentuh `random_val`) ke 7 centroid aktor train, lalu memperbarui 30% sampel terdekat ke `antrean_train.perbarui_kunci_random_prioritas()` (`rasio_prioritas=0.50`). |
| **Online Triplet Mining 3-Jalur** | `tahap_02` baris `390–645` | `tambang_triplet_online_dua_jalur()` memakai `_pilih_dua_indeks_negatif_semihard_dan_moderat()` (*Semi-Hard*: $d(A,P) < d(A,N) < d(A,P) + m$, fallback *moderately-hard*):<br>1. **Jalur Antar-Aktor (`m=0.38`, bobot `1.0`):** Anchor & Positive dari aktor sama, Negative dari 6 aktor lain.<br>2. **Jalur *Open-Set* Random (`m=0.52`, bobot `0.90`):** Anchor & Positive aktor, Negative dari wajah `orang_random`.<br>3. **Jalur Multi-Identitas Random (`m=0.40`, bobot `1.20`):** Anchor & Positive 2 view berbeda milik individu random yang sama, Negative identitas lain. |
| **Regularisasi Anti-Kolaps Dimensi** | `tahap_02` baris `655–678` | `hitung_regularisasi_anti_kolaps_dimensi()` (bobot `2.00`, target `>= 32D`): menghitung rasio kolaps $r = \|Z Z^T\|_F^2 / (\text{trace}(Z Z^T))^2$ dan menerapkan $\text{ReLU}(r - 1/32)$ agar ruang `512-D` tidak menyusut ke 6–9 dimensi. |
| **Optimizer, LR, Weight Decay, Scheduler** | `tahap_02` baris `1430–1445` | `AdamW` (`lr = 0.00035`, `weight_decay = 0.0005`), `CosineAnnealingLR(T_max=80, eta_min=5% × lr)`, `Dropout = 0.25`. |
| **Gradient Clipping** | `tahap_02` baris `1536` | `torch.nn.utils.clip_grad_norm_(daftar_parameter_dilatih, max_norm=2.0)`. |
| **Kalibrasi *BatchNorm* (`PreciseBN`)** | `tahap_02` baris `1005–1055` | `kalibrasi_statistik_batchnorm_bersih()` menyelaraskan `running_mean` & `running_var` lapisan BatchNorm pada citra train bersih (+ flip) sebelum evaluasi setiap epoch. |
| **Epoch, Early Stopping, & Seleksi Checkpoint** | `tahap_02` baris `1115–1285`, `1660–1720` | Maks `80` epoch, `patience = 20` (mulai dihitung setelah *warmup* `nomor_epoch > 10`). Di tiap akhir epoch, `evaluasi_pemisahan_validasi_nyata()` menguji `Train Gallery` vs `Val Probe` dan menghitung `skor_seleksi_validasi` (`0.35·F1 + 0.20·MacroF1 + 0.17·Rank1 + 0.10·Gap + 0.10·SVD95 + 0.08·MarginAman`). Epoch dengan skor tertinggi langsung disimpan ke `storage/app/ai/weights/hasil_training_facenet_aktor.pth`. |

---

## 2.4. Notebook Training (`Notebook_02_Training_Dataset_Wajah_Aktor.ipynb`)

Notebook berfungsi sebagai **orkestrator eksekusi lokal di GPU RTX 4060 dan pencatat log visual**, sedangkan seluruh logika pemrosesan berada di modul `.py` terpisah agar mudah diuji oleh unit test dan dipakai ulang oleh runtime:

| Urutan Sel | Tahap di Notebook 02 | Modul & Fungsi Python yang Dipanggil | Fungsi Utama |
|---|---|---|---|
| **Sel 1** | Inisialisasi & Verifikasi GPU | `konfigurasi_training.py` (`pilih_perangkat_gpu_rtx_wajib`, `aktifkan_output_notebook_unlimited`), `JaringanFaceNet` | Mengatur `sys.path`, memverifikasi GPU RTX 4060 (`cuda:0`), mengecek keberadaan bobot YOLOv8, dan menghitung jumlah parameter FaceNet (`2.559.808`). |
| **Sel 2 (Opsional)** | **Tahap 00** — Ekstraksi Frame Video | `tahap_00_ekstraksi_frame_video.py` → `ekstrak_semua_video_sumber_dataset()` | Mengekstrak kandidat potongan wajah dari `video_sumber/` ke `kandidat_frame_video/` untuk kurasi manual. |
| **Sel 3** | **Tahap 01** — Crop & Preprocessing | `tahap_01_crop_dan_preprocess_wajah.py` → `ekstrak_dan_preprocess_wajah_dataset()` | Memotong wajah dengan YOLOv8, menetapkan split `train`/`val` (80/20 *group-aware*), membuat 5 augmentasi offline untuk `train`, menyimpan `.npy` + `manifest_preprocessing_wajah.json`. |
| **Sel 4** | **Tahap 02** — Training FaceNet | `tahap_02_training_facenet_triplet.py` → `latih_model_facenet_triplet_loss()` | Melatih `JaringanFaceNet` dari Epoch 0 dengan *Triplet Margin Loss* 3-jalur + anti-kolaps, menyimpan bobot terbaik ke `hasil_training_facenet_aktor.pth` & `ringkasan_hasil_training_facenet.json`. |
| **Sel 5** | **Tahap 03** — Ekstraksi Gallery `.npy` | `tahap_03_ekstraksi_embedding_aktor.py` → `buat_database_embedding_referensi()` | Mengekstrak vektor `512-D` untuk setiap foto asli aktor ke `python/embeddings/<slug>/<image_id>.npy`, menulis `manifest.json`, dan mengirim sinyal `/reload-embeddings` ke `yolo_service.py`. |
| **Sel 6** | **Tahap 04** — Evaluasi & Kalibrasi Threshold | `tahap_04_evaluasi_euclidean_dan_f1.py` → `kalibrasi_threshold_dan_evaluasi_matrix_f1()` | Mengevaluasi `Train Gallery` vs `Val Probe`, melakukan *sweep* threshold `0.00–2.00`, menghasilkan `laporan_evaluasi_matrix_dan_f1.json`, `tabel_perbandingan_threshold.csv`, dan `confusion_matrix_pengenalan_aktor.png`. |

---

# BAGIAN 3 — HASIL TRAINING DAN FORMAT COMPILE

## 3.1. Rincian Artefak Aktual yang Dihasilkan

| Artefak | Lokasi Aktual & Ukuran | Isi & Fungsi dalam Pipeline |
|---|---|---|
| **YOLO `.pt`** | `storage/app/ai/weights/hasil_training_yolov8_wajah.pt` (`22,5 MB`; salinan dari `run_yolov8_wajah/weights/best.pt`) | Bobot detektor wajah YOLOv8 (1 kelas `face`), arsitektur, dan `train_args`. Dipakai oleh `detector.py` untuk mendeteksi kotak wajah di kamera live, CAMP, dan Tahap 00/01. |
| **FaceNet `.pth`** | `storage/app/ai/weights/hasil_training_facenet_aktor.pth` (`10,5 MB`) | Dictionary PyTorch berisi `state_dict_model` (bobot `2.559.808` parameter) dan metadata (`arsitektur`, `checkpoint_version`, `pretrained_digunakan: False`, `dimensi_embedding: 512`, `preprocessing_signature`, `epoch_terbaik`, `dimensi_efektif_95_persen`). Dimuat oleh `embedding_generator.py`. |
| **Embedding `.npy`** | `python/embeddings/<slug_aktor>/<image_id>.npy` (saat ini `287` file) | Array NumPy `float32` 1 dimensi sepanjang `512` (`||v||₂ = 1.0`) hasil ekstraksi *ensemble* asli + flip dari setiap foto referensi aktor. Dipakai oleh `embedding_matcher.py` sebagai basis perbandingan jarak Euclidean. |
| **`manifest.json`** | `python/embeddings/manifest.json` | Indeks metadata seluruh gallery: daftar `files`, `train_files`, `val_files`, `research_files`, `camp_files` per aktor, plus `model_signature` (SHA-256 64 karakter file `.pth`), `preprocessing_signature`, `embedding_dim: 512`, dan `arsitektur`. |
| **JSON Evaluasi** | `training_python/artefak_hasil_training/04_hasil_evaluasi_dan_matrix_score/laporan_evaluasi_matrix_dan_f1.json` | Menyimpan `batas_ambang_jarak_optimal` (dibaca langsung oleh `yolo_service.py` saat runtime; nilai aktual run `09-12`: `0.840`), `kebijakan_pemilihan_threshold`, distribusi skor validasi, 5 outlier Unknown terdekat, `metrik_utama_skripsi`, dan matriks konfusi `8×8`. |
| **Artefak Lainnya** | `01_hasil_training_yolo_wajah/ringkasan_hasil_training_yolo.json`, `results.csv`, `args.yaml`; `02_hasil_preprocessing_wajah/manifest_preprocessing_wajah.json`; `03_hasil_training_facenet_triplet/ringkasan_hasil_training_facenet.json`; `04_hasil_evaluasi_dan_matrix_score/confusion_matrix_pengenalan_aktor.png` & `tabel_perbandingan_threshold.csv` | Dokumentasi metrik pelatihan tiap epoch, gambar visualisasi *Confusion Matrix* `8×8`, serta tabel lengkap uji sweep threshold `0.00–2.00`. |

## 3.2. Jawaban atas 6 Pertanyaan Khusus Format & Kompilasi

1. **Apakah hasil FaceNet dikompilasi menjadi satu file `.pth`?** **Ya.** Seluruh bobot jaringan `JaringanFaceNet` beserta metadata arsitektur disimpan dalam 1 file checkpoint PyTorch `storage/app/ai/weights/hasil_training_facenet_aktor.pth` (`tahap_02_training_facenet_triplet.py` baris `1677–1700`).
2. **Apakah `.npy` merupakan hasil training atau hasil ekstraksi?** **Hasil ekstraksi embedding** (`Tahap 03`), bukan output langsung dari loop training. Model `.pth` yang sudah selesai dilatih dijalankan dalam mode inferensi (`eval()`) pada setiap foto asli aktor untuk menghasilkan file `.npy` (`tahap_03_ekstraksi_embedding_aktor.py` baris `138–156`).
3. **Apakah file `.pth` sudah berisi data identitas aktor?** **Tidak.** File `.pth` hanya berisi bobot jaringan saraf pemeta citra wajah `160×160` → vektor `512-D`. Identitas aktor (nama, slug, daftar foto referensi) berada di folder `python/embeddings/`, `manifest.json`, dan database MySQL (`actors`).
4. **Bagaimana hubungan `.pth`, gallery `.npy`, dan `manifest.json`?**
   - `.pth` adalah **ekstraktor fitur** (mengubah wajah baru dari kamera menjadi vektor `512-D`).
   - `.npy` adalah **bank referensi** vektor `512-D` milik 7 aktor yang diekstrak memakai `.pth` yang sama.
   - `manifest.json` adalah **pengikat sinkronisasi** antara keduanya melalui `model_signature` (hash SHA-256 file `.pth`) dan `preprocessing_signature`.
5. **Apakah ada proses export ke ONNX, TorchScript, atau format lain?** **Tidak ada.** Berdasarkan pemeriksaan seluruh repositori, baik YOLOv8 maupun FaceNet dijalankan langsung dalam format PyTorch asli (`.pt` Ultralytics dan `.pth` PyTorch `state_dict`).
6. **Apa yang harus diperbarui ketika FaceNet selesai dilatih ulang?** Wajib menjalankan berurutan **Tahap 02** (memperbarui `.pth`) → **Tahap 03** (memperbarui seluruh `.npy` dan `model_signature` di `manifest.json`) → **Tahap 04** (memperbarui `batas_ambang_jarak_optimal` di `laporan_evaluasi_matrix_dan_f1.json`), lalu memuat ulang / me-restart `yolo_service.py`.

## 3.3. Struktur Folder Hasil Akhir Aktual Proyek

```text
IndoLens/
├── storage/app/ai/weights/
│   ├── hasil_training_yolov8_wajah.pt          # Bobot final YOLOv8 (22.5 MB)
│   └── hasil_training_facenet_aktor.pth        # Bobot final FaceNet (10.5 MB)
├── python/embeddings/
│   ├── bayu_eko_moektito/*.npy
│   ├── brandon_salim/*.npy
│   ├── iko_uwais/*.npy
│   ├── joshua_suherman/*.npy
│   ├── reza_rahadian/*.npy
│   ├── tutus_thomson/*.npy
│   ├── yudha_keling/*.npy
│   └── manifest.json                           # Indeks gallery + model_signature
└── training_python/artefak_hasil_training/
    ├── 01_hasil_training_yolo_wajah/
    │   ├── ringkasan_hasil_training_yolo.json
    │   └── run_yolov8_wajah/weights/{best.pt, last.pt}
    ├── 02_hasil_preprocessing_wajah/
    │   └── manifest_preprocessing_wajah.json
    ├── 03_hasil_training_facenet_triplet/
    │   └── ringkasan_hasil_training_facenet.json
    └── 04_hasil_evaluasi_dan_matrix_score/
        ├── laporan_evaluasi_matrix_dan_f1.json # Sumber threshold aktif runtime
        ├── tabel_perbandingan_threshold.csv
        └── confusion_matrix_pengenalan_aktor.png
```

---

# BAGIAN 4 — BAGAIMANA INDOLENS MENERIMA DAN MENGGUNAKAN HASIL TRAINING?

## 4.1. Perpindahan dan Penyimpanan Hasil Training

- **Apakah langsung tersimpan di direktori proyek?** **Ya.** Seluruh path diatur absolut dari root proyek di `training_python/konfigurasi_training.py` (baris `9`, `29–32`, `55–56`).
- **Pemindahan file:**
  - **YOLOv8:** Training menulis `best.pt` di `artefak_hasil_training/01_hasil_training_yolo_wajah/run_yolov8_wajah/weights/best.pt`, lalu `latih_model_yolov8_dari_nol()` menyalinnya otomatis via `shutil.copy2` ke `storage/app/ai/weights/hasil_training_yolov8_wajah.pt` (`training_dan_tuning_model_yolo.py` baris `221–224`).
  - **FaceNet `.pth`:** Ditulis langsung ke `storage/app/ai/weights/hasil_training_facenet_aktor.pth` setiap kali epoch terbaik ditemukan (`tahap_02_training_facenet_triplet.py` baris `1677–1700`).
  - **Gallery `.npy` & `manifest.json`:** Ditulis langsung ke `python/embeddings/` (`tahap_03_ekstraksi_embedding_aktor.py` baris `101–208`).
- **Pemeriksaan Kecocokan via `model_signature` dan `preprocessing_signature`:**
  - `hitung_signature_file_bobot()` (`python/facenet/embedding_generator.py` baris `32–44`) menghitung SHA-256 (64 karakter) file `.pth` final di disk.
  - `hitung_preprocessing_signature()` (`python/config/dataset.py` baris `42–51`) menghitung SHA-256 dari `KONFIGURASI_PREPROCESSING_BAKU` (resolusi `160×160`, margin `0.08`, CLAHE, Z-score, flip).
  - `validasi_sinkronisasi_manifest_dan_model()` (`python/recognition/embedding_matcher.py` baris `147–213`) membandingkan kedua hash tersebut, arsitektur, dan dimensi `512-D` antara `.pth` aktif dengan `python/embeddings/manifest.json`.

## 4.2. Pemuatan Model ke Runtime

1. **Pemuatan Checkpoint `.pth` (`python/facenet/embedding_generator.py` baris `70–153`):**
   - `muat_model_hasil_training_facenet()` memeriksa cache singleton global (`_MODEL_FACENET_TERLATIH`, `_PATH_BOBOT_TERMUAT`, `_MTIME_BOBOT_TERMUAT`, baris `25–29`, `92–98`).
   - Memilih perangkat via `pilih_perangkat_komputasi_facenet()` (baris `47–67`): memindai GPU CUDA dengan nama mengandung `"RTX"` / `"NVIDIA"` → `cuda:0`, fallback ke `cpu` jika CUDA tidak tersedia.
   - Memuat file via `torch.load(..., map_location=perangkat_aktif, weights_only=False)` (baris `101`), memverifikasi `pretrained_digunakan == False` (baris `106–107`), menginstansiasi `JaringanFaceNet(dimensi_embedding=dimensi_ckpt)`, memanggil `load_state_dict(..., strict=True)`, memindahkan ke perangkat (`.to(perangkat_aktif)`), dan menyetel `.eval()` (baris `125–137`).
2. **Pemeriksaan Kesiapan & Auto-Reload di `python/yolo_service.py` (baris `107–170`):**
   - `pastikan_model_hasil_training_siap(wajib_sinkron_manifest=True)` mengecek keberadaan `.pt` dan `.pth`.
   - Membandingkan *modification time* (`mtime`) file `.pth` terhadap `_MTIME_BOBOT_FACENET` (baris `139–144`) dan `mtime` `manifest.json` terhadap `_MTIME_MANIFEST_EMBEDDING` (baris `153–161`). Jika salah satu berubah di disk, model dan/atau `KAMUS_EMBEDDING_AKTOR_AKTIF` otomatis dimuat ulang.
   - Endpoint `POST /reload-embeddings` juga tersedia agar Tahap 03 dapat memicu *reload* langsung bila server sedang berjalan (`tahap_03_ekstraksi_embedding_aktor.py` baris `33–56`).
3. **Apa yang Terjadi Jika `.pth` Baru Tersedia Tetapi `.npy` Masih dari Model Lama?**
   - `validasi_sinkronisasi_manifest_dan_model()` (`embedding_matcher.py` baris `178–184`) mendeteksi ketidakcocokan `model_signature` dan mengembalikan `(False, "Fingerprint model_signature tidak cocok...")`.
   - Akibatnya, `pastikan_model_hasil_training_siap(wajib_sinkron_manifest=True)` mengembalikan `siap = False`, `/health` melaporkan `"status": "not_ready", "gallery_synchronized": False` (`yolo_service.py` baris `235–246`), dan `/detect` menolak menjalankan pengenalan (`"models_trained": False, "faces": []`, baris `852–869`) sampai Tahap 03 dijalankan ulang.

## 4.3. Integrasi FastAPI, Laravel, dan JavaScript (Alur Kamera Browser)

| No | Komponen & File | Nomor Baris | Proses & Format Data yang Berpindah |
|---|---|---|---|
| 1 | **Ambil Frame Kamera** (`resources/js/camera.js`) | `404–470` | `startPipeline()` menjalankan `setInterval` (`20 FPS` desktop / `8 FPS` mobile) memanggil `acquireFrame()` yang membaca `<video id="cameraVideo">` dan mengecek selisih frame (*running / paused / scene-cut*). |
| 2 | **Buat Payload JPEG** (`resources/js/camera.js`) | `679–726` | `triggerYoloDetection()` (penjaga `isDetectionInFlight`) menyalin video ke `yoloCanvas` (maks `720 px` desktop / `480 px` mobile) lalu mengompres menjadi `Blob` biner `image/jpeg` (kualitas `0.85` / `0.70`). |
| 3 | **Kirim ke Laravel** (`resources/js/camera.js`) | `729–736` | Browser mengirim `fetch('/api/yolo/detect', { method: 'POST', headers: {'Content-Type': 'image/jpeg'}, body: blob })` dengan timeout `6000 ms`. |
| 4 | **Proxy Laravel → FastAPI** (`routes/web.php`) | `46–62` | Laravel menerima body JPEG mentah (`$request->getContent()`) dan meneruskannya lewat `Http::timeout(15)->withBody(..., 'image/jpeg')->post('http://127.0.0.1:8002/detect')`. |
| 5 | **Deteksi Wajah YOLOv8** (`python/yolo_service.py`, `python/yolo/detector.py`, `python/yolo/face_cropper.py`) | `yolo_service.py`: `871–900`; `detector.py`: `72–145`; `face_cropper.py`: `9–91` | FastAPI mendekode JPEG → array `BGR` (`cv2.imdecode`), menjalankan `prediksi_wajah_pada_frame()` (`conf=0.45`, `iou=0.45`, `imgsz=480`, GPU `cuda:0`), memvalidasi bbox `>= 48×48`, dan memotong persegi `1:1` margin `8%`. |
| 6 | **Gerbang Kualitas & Embedding FaceNet** (`python/yolo_service.py`, `python/utils/image_preprocessor.py`, `python/facenet/embedding_generator.py`) | `yolo_service.py`: `902–950`; `image_preprocessor.py`: `181–228`; `embedding_generator.py`: `246–308` | Setiap crop valid dicek `evaluasi_kualitas_potongan_wajah()` (`var_laplacian >= 18.0`, luminansi `32–235`). Crop yang lolos diproses batch oleh `ekstrak_batch_embedding_wajah_tahan_tolehan()` (resize `160×160` + CLAHE + Z-score + pasang asli & flip → GPU `JaringanFaceNet` → rata-rata + normalisasi L2) menghasilkan vektor `float32` `512-D`. |
| 7 | **Bandingkan dengan Gallery `.npy`** (`python/recognition/embedding_matcher.py`) | `223–370` | `hitung_peringkat_kandidat_aktor()` menghitung jarak Euclidean ke `287` `.npy` (7 aktor) dengan rumus `0.35 × d_centroid_tahan_outlier + 0.65 × rata_Top3`, lalu mengurutkan dari terkecil. |
| 8 | **Keputusan `KNOWN` / `UNKNOWN`** (`python/recognition/embedding_matcher.py`, `python/recognition/threshold.py`) | `embedding_matcher.py`: `372–426`; `threshold.py`: `13–116` | `evaluasi_keputusan_kandidat_aktor()` mengecek 2 syarat presisi penuh: `skor_1 <= threshold` (dibaca dari JSON evaluasi oleh `ambil_batas_ambang_jarak_aktif()`, `yolo_service.py` baris `96–104`) **dan** `skor_2 - skor_1 >= 0.04` (*ambiguity margin*). |
| 9 | **Respons JSON FastAPI** (`python/yolo_service.py`) | `955–1048` | Mengembalikan JSON berisi `status`, `faces_count`, `known_faces_count`, `unknown_faces_count`, `inference_time_ms`, `facenet_time_ms`, serta array `faces` (`bbox`, `confidence`, `actor`, `candidate_actor`, `distance`, `threshold`, `status`, `rejection_reason`). |
| 10 | **Laravel Teruskan ke Browser** (`routes/web.php`) | `54–55` | Mengembalikan body JSON dan HTTP status asli dari FastAPI dengan header `Content-Type: application/json`. |
| 11 | **Render UI & Sinkronisasi MySQL** (`resources/js/camera.js`, `app/Http/Controllers/ActiveActorController.php`) | `camera.js`: `765–803`, `971–1104`; `ActiveActorController.php`: `16–66` | `camera.js` memeriksa `sceneCutEpoch`, menggambar kotak hijau (`KNOWN`) / oranye (`UNKNOWN`) di `<canvas>`, merender kartu wajah di panel kanan, memanggil `resolveKnownActors()` untuk mengambil `uuid` profil, dan mengirim `POST /api/actors/active` agar MySQL memperbarui `actors.is_detected`. |

## 4.4. Peran MySQL dan CAMP

1. **Di Mana Identitas Aktor Disimpan?**
   - **Bukan di `.pth`.** Data profil aktor (ID, `uuid`, `full_name`, biografi, filmografi, foto profil, foto wajah, `actor_roles`) disimpan di **MySQL** (`actors`, `actor_images`, `movies`, `characters`, `actor_roles`).
   - Pemetaan ke vektor `512-D` dilakukan lewat nama folder slug + `manifest.json` di `python/embeddings/` yang terkunci pada *allowlist* 7 aktor resmi (`PETA_SLUG_AKTOR_TARGET_RESMI` & `PETA_ID_AKTOR_TARGET_RESMI`, `python/config/dataset.py` baris `60–88`).
2. **Bagaimana Nama Aktor Diperoleh Saat Mengenali Wajah?**
   - `embedding_matcher.py` mencocokkan vektor ke key slug di `KAMUS_EMBEDDING_AKTOR_AKTIF`, mengembalikan `full_name` resmi (misal `"Joshua Suherman"`), lalu `camera.js` (`resolveKnownActors()`) mencocokkan nama tersebut ke database MySQL untuk memperoleh `uuid` guna tautan `/actors/{uuid}`.
3. **Hubungan ID MySQL, Slug, dan File Embedding:**
   - Di Laravel (`CampController.php` baris `577–595`), media aktor disimpan di `storage/app/public/actor-images/{id}-{slug}/`, sedangkan `buildActorEmbeddingPayload()` mengirim `actor_id`, `full_name`, dan daftar `{image_id, image_path}` ke `POST /sync-actor-embedding` (`CampController.php` baris `602–617`).
   - Di Python (`yolo_service.py` baris `587–612`), `full_name` dinormalisasi ke `slug_aktor` (snake_case tanpa ID, misal `bayu_eko_moektito`) dan foto dari CAMP disimpan sebagai `<image_id>.npy` (atau `camp_<image_id>.npy` jika bentrok nama dengan file penelitian).
4. **Perbedaan Gallery Penelitian vs Embedding CAMP & Proteksi Penghapusan:**
   - Di `manifest.json` (`tahap_03` baris `180–189`, `yolo_service.py` baris `372–470`), setiap aktor memisahkan daftar **`research_files`** (hasil Tahap 03 dari `train_files` + `val_files`) dan **`camp_files`** (foto tambahan yang diunggah dari halaman web CAMP).
   - Fungsi `apakah_file_embedding_penelitian()` dan `sinkronkan_manifest_dan_prune_camp_aktor()` (`yolo_service.py` baris `372–420`) serta `hapus_satu_embedding_aktor_endpoint()` (baris `717–730`) dan `bersihkan_embedding_yatim_berbasis_kepemilikan()` (baris `423–541`) **secara eksplisit melindungi 100% `research_files`** agar operasi edit/hapus/prune di CAMP hanya boleh menghapus `camp_files`.
5. **Apakah Aktor Baru di CAMP Otomatis Dikenali oleh Model 7 Aktor?**
   - **Tidak.** Di `yolo_service.py` baris `563–577`, jika `ambil_nama_resmi_aktor_target(nama_input)` mengembalikan `None` (di luar *allowlist* 7 aktor target di `python/config/dataset.py` baris `60–88`), endpoint `/sync-actor-embedding` mengembalikan `"status": "skipped", "in_active_experiment": False`. Aktor baru tetap tersimpan di MySQL aplikasi, tetapi untuk dikenali kamera memerlukan penambahan ke dataset + *allowlist*, training ulang FaceNet (Tahap 01–02), ekstraksi embedding (Tahap 03), dan kalibrasi threshold (Tahap 04).

---

# BAGIAN 5 — DIAGRAM ALUR END-TO-END

```mermaid
flowchart TB
    subgraph S1["JALUR 1: TRAINING / OFFLINE (Jupyter Notebook Lokal - GPU RTX 4060)"]
        Y0["raw_wajah_manusia + raw_negatif_bukan_wajah"] --> Y1["persiapan_dataset_yolo.py<br/>Split 80/10/10 + data_yolo_wajah.yaml"]
        Y1 --> Y2["training_dan_tuning_model_yolo.py<br/>arsitektur_yolov8_wajah.yaml (pretrained=False)"]
        Y2 --> YPT["storage/app/ai/weights/<br/>hasil_training_yolov8_wajah.pt"]

        V0["video_sumber/ (Opsional)"] --> V1["tahap_00_ekstraksi_frame_video.py<br/>Deteksi YOLO + Filter + Kurasi Manual"]
        V1 --> F0["wajah_aktor_target/ + wajah_orang_random/"]
        YPT --> V1
        YPT --> F1["tahap_01_crop_dan_preprocess_wajah.py<br/>Crop 1:1 Margin 8% + CLAHE/Z-Score + Group Split"]
        F0 --> F1
        F1 --> F2["tahap_02_training_facenet_triplet.py<br/>JaringanFaceNet (Epoch 0) + Triplet 3-Jalur + Hard Neg"]
        F2 --> FPTH["storage/app/ai/weights/<br/>hasil_training_facenet_aktor.pth"]
    end

    subgraph S2["JALUR 2: EKSTRAKSI EMBEDDING & KALIBRASI THRESHOLD"]
        FPTH --> E1["tahap_03_ekstraksi_embedding_aktor.py<br/>Ensemble Asli+Flip -> 512-D L2"]
        E1 --> NPY["python/embeddings/<slug>/*.npy<br/>+ manifest.json (model_signature)"]
        FPTH --> E2["tahap_04_evaluasi_euclidean_dan_f1.py<br/>Sweep Threshold + Confusion Matrix 8x8"]
        NPY --> E2
        E2 --> EVAL["laporan_evaluasi_matrix_dan_f1.json<br/>(batas_ambang_jarak_optimal)"]
    end

    subgraph S3["JALUR 3: RUNTIME / LIVE CAMERA"]
        BR["Browser /camera<br/>resources/js/camera.js<br/>JPEG <=720px"] -->|POST /api/yolo/detect| LR["Laravel Proxy<br/>routes/web.php"]
        LR -->|POST :8002/detect| FA["FastAPI<br/>python/yolo_service.py"]
        YPT --> FA
        FPTH --> FA
        NPY --> FA
        EVAL --> FA
        FA --> RT1["detector.py + face_cropper.py<br/>YOLOv8 + BBox>=48 + Crop 8%"]
        RT1 --> RT2["image_preprocessor.py<br/>Gerbang Kualitas (Blur & Luminansi)"]
        RT2 --> RT3["embedding_generator.py<br/>Batch FaceNet 512-D (Asli+Flip)"]
        RT3 --> RT4["embedding_matcher.py + threshold.py<br/>0.35*Centroid + 0.65*Top3 + Margin 0.04"]
        RT4 -->|JSON faces| LR
        LR -->|JSON| BR
        BR -->|POST /api/actors/active| DB["ActiveActorController.php<br/>MySQL actors.is_detected"]
    end

    subgraph S4["JALUR 4: SINKRONISASI CAMP (Laravel <-> FastAPI)"]
        CAMP["Halaman CAMP<br/>CampController.php"] -->|POST /sync-actor-embedding<br/>DELETE /delete-actor-embedding| FA
        CAMP --> MYSQL["MySQL actors & actor_images<br/>storage/app/public/actor-images/"]
        FA -->|Tulis/Prune camp_files saja<br/>Lindungi research_files| NPY
    end
```

---

# BAGIAN 6 — RINGKASAN TEKNIS DAN STATUS IMPLEMENTASI

## 6.1. Tabel Ringkasan End-to-End

| Tahap | File Utama | Input | Proses | Output | Digunakan Oleh | Status |
|---|---|---|---|---|---|---|
| **Persiapan Dataset YOLO** | `training_python/01_training_model_yolo/persiapan_dataset_yolo.py` | `raw_wajah_manusia/`, `raw_negatif_bukan_wajah/` | Validasi label TXT, split deterministik 80/10/10, tulis YAML | `split_yolo/`, `data_yolo_wajah.yaml` | `training_dan_tuning_model_yolo.py` | **Sudah diimplementasikan & sudah dijalankan secara aktual** (`3.550` citra) |
| **Training YOLOv8 (Epoch 0)** | `training_python/01_training_model_yolo/training_dan_tuning_model_yolo.py` | `arsitektur_yolov8_wajah.yaml`, `data_yolo_wajah.yaml` | Training `pretrained=False` 80 epoch (`AdamW`, GPU RTX 4060) | `hasil_training_yolov8_wajah.pt`, `ringkasan_hasil_training_yolo.json` | `detector.py`, `tahap_00`, `tahap_01` | **Sudah diimplementasikan, diuji unit test, & dijalankan secara aktual** (`mAP50=0.6464`, Epoch 70) |
| **Tuning Multi-Skenario YOLO** | `training_dan_tuning_model_yolo.py` (`jalankan_tuning_hyperparameter_yolo`) | `DAFTAR_KANDIDAT_TUNING_YOLO` | Bandingkan AdamW vs SGD | `laporan_tuning_hyperparameter_yolo.json` | Opsional | **Sudah diimplementasikan, belum dijalankan secara aktual** |
| **Ekstraksi Video (B2)** | `training_python/02_training_dataset_wajah_aktor/tahap_00_ekstraksi_frame_video.py` | Rekaman video MP4, `hasil_training_yolov8_wajah.pt` | Sampling interval, deteksi YOLO, filter blur/cahaya, dedup visual | Potongan kandidat di `kandidat_frame_video/` | Kurasi manual → `wajah_aktor_target/` | **Sudah diimplementasikan & dijalankan pada 1 video contoh** (`109` kandidat → `101` dipindah ke 5 aktor) |
| **Crop, Preprocessing, & Group Split (B3)** | `training_python/02_training_dataset_wajah_aktor/tahap_01_crop_dan_preprocess_wajah.py` | `wajah_aktor_target/`, `wajah_orang_random/`, bobot YOLO | Crop 1:1 margin 8%, CLAHE+Z-score, 5 augmentasi train, *group-aware split* | `crop_wajah_160x160/`, `manifest_preprocessing_wajah.json` | `tahap_02`, `tahap_03`, `tahap_04` | **Sudah diimplementasikan & diuji unit test**; run aktual terakhir sebelum penambahan `101` frame video (`287` aktor + `131` random); **perlu dijalankan ulang** untuk memasukkan 101 frame baru |
| **Training FaceNet + Hard Negative (A4)** | `training_python/02_training_dataset_wajah_aktor/tahap_02_training_facenet_triplet.py` | `manifest_preprocessing_wajah.json`, tensor `.npy` & preview `.jpg` | PK-Batch 76, augmentasi *on-the-fly* + kacamata sintetis, Triplet 3-jalur, anti-kolaps, *Train-Only Hard Negative*, `PreciseBN` | `hasil_training_facenet_aktor.pth`, `ringkasan_hasil_training_facenet.json` | `tahap_03`, `tahap_04`, `embedding_generator.py` | **Sudah diimplementasikan & diuji unit test**; bobot aktual di disk berasal dari run `09-12` (sebelum A4 & 101 frame baru); **belum dijalankan ulang** |
| **Ekstraksi Gallery `.npy`** | `training_python/02_training_dataset_wajah_aktor/tahap_03_ekstraksi_embedding_aktor.py` | `hasil_training_facenet_aktor.pth`, `manifest_preprocessing_wajah.json` | Ekstraksi 512-D (asli+flip), simpan `.npy`, tulis `manifest.json`, trigger `/reload-embeddings` | `python/embeddings/<slug>/*.npy`, `manifest.json` | `embedding_matcher.py`, `yolo_service.py` | **Sudah diimplementasikan & dijalankan secara aktual (`09-12`)**; wajib dijalankan ulang pasca Tahap 02 baru |
| **Kalibrasi Threshold & Evaluasi (A1)** | `training_python/02_training_dataset_wajah_aktor/tahap_04_evaluasi_euclidean_dan_f1.py` | `.pth`, `.npy` train gallery, probe val aktor & Unknown | Sweep threshold `0.00–2.00`, batas aman ekor ke-2 Unknown, Confusion Matrix `8×8` & F1 | `laporan_evaluasi_matrix_dan_f1.json`, `.csv`, `.png` | `yolo_service.py` (threshold aktif), Bab 5 Skripsi | **Sudah diimplementasikan & diuji unit test**; laporan aktual di disk berasal dari run `09-12` (`thr=0.840`, `F1=58.43%`, sebelum A1); **belum dijalankan ulang** |
| **Runtime FastAPI + Gerbang Kualitas (A3)** | `python/yolo_service.py`, `detector.py`, `image_preprocessor.py`, `embedding_generator.py`, `embedding_matcher.py` | Frame JPEG dari Laravel, `.pt`, `.pth`, `.npy`, JSON evaluasi | Validasi signature, deteksi YOLO, filter blur/luminansi, ekstraksi batch 512-D, matching `0.35*Cent + 0.65*Top3` | Respons JSON deteksi & pengenalan | `routes/web.php` → `camera.js` | **Sudah diimplementasikan & diuji unit test (`7/7 OK`)** |
| **Frontend Kamera & Sinkronisasi MySQL/CAMP** | `resources/js/camera.js`, `routes/web.php`, `ActiveActorController.php`, `CampController.php` | Stream webcam, respons JSON FastAPI, form CAMP | Kirim JPEG, render bbox & kartu, sinkronisasi `is_detected` & `camp_files` | Overlay kamera live & pembaruan tabel MySQL | Pengguna di `/camera`, `/actors`, `/camp` | **Sudah diimplementasikan & berjalan secara aktual** |
| **Temporal Voting 3/5 Frame (A2)** | — | — | Stabilisasi keputusan antar-frame | — | — | **Ditunda / belum diimplementasikan** (sesuai keputusan pengerjaan) |

---

## 6.2. Ringkasan Alur Saat Melatih Ulang FaceNet

> **"Ketika saya melatih ulang FaceNet, file apa yang dihasilkan, ke mana file tersebut disimpan, bagaimana website IndoLens memuatnya, dan bagaimana hasilnya digunakan untuk mengenali aktor melalui kamera?"**

1. **File yang dihasilkan dan lokasinya:**
   - **Tahap 02** menghasilkan bobot jaringan baru **`storage/app/ai/weights/hasil_training_facenet_aktor.pth`** serta log `training_python/artefak_hasil_training/03_hasil_training_facenet_triplet/ringkasan_hasil_training_facenet.json`.
   - **Tahap 03** menggunakan `.pth` baru tersebut untuk mengekstrak ulang seluruh file vektor referensi **`python/embeddings/<slug_aktor>/<image_id>.npy`** dan memperbarui **`python/embeddings/manifest.json`** (termasuk `model_signature` SHA-256 baru).
   - **Tahap 04** menghasilkan nilai *threshold* optimal baru di **`training_python/artefak_hasil_training/04_hasil_evaluasi_dan_matrix_score/laporan_evaluasi_matrix_dan_f1.json`** (beserta tabel CSV dan gambar *Confusion Matrix* `8×8`).
2. **Cara website IndoLens memuatnya:**
   - Saat server `python/yolo_service.py` dinyalakan (atau ketika `mtime` file `.pth` / `manifest.json` berubah atau menerima `POST /reload-embeddings`), `pastikan_model_hasil_training_siap()` memuat `.pth` ke GPU RTX 4060 lewat `embedding_generator.py`, memverifikasi kecocokan `model_signature` & `preprocessing_signature` terhadap `manifest.json`, memuat seluruh `.npy` ke memori (`KAMUS_EMBEDDING_AKTOR_AKTIF`), dan membaca `batas_ambang_jarak_optimal` terbaru dari JSON evaluasi.
3. **Cara hasilnya digunakan mengenali aktor melalui kamera:**
   - Browser (`/camera`, `camera.js`) mengirim frame JPEG ke Laravel (`POST /api/yolo/detect`) yang meneruskannya ke FastAPI (`:8002/detect`).
   - YOLOv8 (`.pt`) mendeteksi dan memotong wajah persegi `1:1` margin `8%`; gerbang kualitas menyaring frame yang terlalu blur atau gelap/terang ekstrem.
   - FaceNet (`.pth`) mengekstrak vektor `512-D` (*ensemble* asli + flip); `embedding_matcher.py` menghitung skor gabungan `0.35 × jarak centroid + 0.65 × rata-rata Top-3` terhadap gallery `.npy`.
   - Jika skor terendah `<= threshold` dan selisihnya dengan kandidat kedua `>= 0.04`, FastAPI mengembalikan `status: "known"` beserta nama aktor (jika tidak, `status: "unknown"`). Browser lalu menggambar kotak hijau/oranye di layar dan menyinkronkan aktor terdeteksi ke tabel `actors` MySQL melalui `POST /api/actors/active`.
