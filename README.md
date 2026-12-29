# TahanKlik

TahanKlik adalah layanan web sederhana untuk membantu masyarakat umum Indonesia memeriksa link mencurigakan dari WhatsApp atau SMS sebelum diklik. Tempel pesan atau linknya di halaman web, lalu lihat tanda bahaya pada alamatnya dan langkah yang sebaiknya dilakukan.

> **Penting:** TahanKlik **hanya membaca teks alamat (URL)**. TahanKlik tidak pernah membuka halaman, tidak mengecek DNS, tidak menyimpan link atau isi pesan Anda, dan tidak memakai layanan pihak ketiga saat memeriksa.

![TahanKlik menampilkan hasil Jangan dibuka pada contoh file undangan .apk](docs/screenshots/tahanklik-tinggi.png)

![TahanKlik menampilkan hasil Tidak ada tanda bahaya yang jelas pada situs resmi Tokopedia](docs/screenshots/tahanklik-rendah.png)

## 1. Apa itu TahanKlik?

Orang awam sering menerima pesan berisi tautan palsu seperti undangan pernikahan berbentuk file `.apk`, pemberitahuan tilang, bantuan sosial, atau halaman tiruan bank dan dompet digital. TahanKlik membantu Anda menahan diri sejenak dan membaca tanda-tanda penipuan dari susunan alamatnya dengan bahasa sehari-hari.

Saat Anda menempel pesan WhatsApp di halaman web:
- Hanya link di dalam pesan yang diambil oleh browser Anda dan dikirim ke server TahanKlik.
- Teks pesan di luar link tidak ikut dikirim.
- Hasil ditampilkan dari yang paling berisiko, lengkap dengan alasan dan saran praktis.

## 2. Cara menjalankan

Kebutuhan: **Python 3.11** (versi `scikit-learn==1.9.1` harus persis sama agar berkas model dapat dimuat dengan benar).

### Windows (PowerShell)

```powershell
git clone https://github.com/shidqisyaffa/TahanKlik.git tahanklik
cd tahanklik
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m api
```

### macOS dan Linux

```bash
git clone https://github.com/shidqisyaffa/TahanKlik.git tahanklik
cd tahanklik
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m api
```

Buka `http://127.0.0.1:8000` di browser Anda.

> **Catatan keamanan:** Selalu jalankan lewat `python -m api`, jangan langsung dengan `uvicorn api.main:app` bawaan, karena peluncur `python -m api` mematikan `proxy_headers`, `access_log`, dan `server_header` secara paksa agar alamat IP/permintaan tidak tercatat dan header proxy palsu tidak dipercaya.

> **Pemeriksaan berkas model (`pickle`/joblib):** Berkas `models/tahanklik_v3.joblib` (`968.424` byte) menggunakan format joblib/pickle yang dapat menjalankan kode bila berkasnya diganti pihak lain. TahanKlik selalu memverifikasi SHA-256 berkas sebelum memuatnya; server akan gagal menyala jika hash tidak cocok. Nilai SHA-256 resmi:
> ```text
> bd5db644b5914b2e25ba03b8201bddf1ff85bb3a8c98f09c179a1980255cab83  models/tahanklik_v3.joblib
> ```
> Cara cek manual: `certutil -hashfile models\tahanklik_v3.joblib SHA256` (Windows) atau `sha256sum models/tahanklik_v3.joblib` (macOS/Linux).

### Menjalankan pengujian (opsional)

```bash
pip install -r requirements-dev.txt
pytest -q
node --test tests/test_extract.mjs
```

(`node --test` membutuhkan Node.js.)

## 3. Cara kerja singkat dan arti setiap tingkat

TahanKlik menggabungkan dua lapis pemeriksaan terhadap teks alamat:
1. **Aturan deteksi Indonesia & global** (`src/rules.py`, `src/brands.json`): memeriksa alamat resmi merek bank/e-wallet/marketplace/kurir/layanan publik Indonesia, penyamaran huruf (`0/o`, `1/l`, `rn/m`, huruf mirip dari alfabet lain), kata pancingan (`verifikasi`, `undian`, `hadiah`, `tilang`, `bansos`, dll.), file `.apk` di luar situs resmi, layanan pemendek link dan konten buatan pengguna, hosting gratis yang sering disalahgunakan, serta situs populer/CrUX.
2. **Model pembelajaran mesin** (`models/tahanklik_v3.joblib`, Logistic Regression n-gram karakter + fitur bentuk alamat kanonis, `logreg_ngram_tld-v3`) dengan ambang per kelompok alamat (`src/hybrid_config_v3_selected.json`).

### Arti tingkat hasil

| Tingkat | Judul di web | Arti |
|---|---|---|
| `tinggi` (merah) | **Jangan dibuka** | Ditemukan tanda kuat penipuan atau susunan alamatnya sangat mirip alamat penipuan yang pernah ditemukan. Jangan buka, jangan pasang aplikasi, dan jangan isi data atau OTP. Bila telanjur mengisi data/transfer, hubungi bank resmi dan lapor melalui `iasc.ojk.go.id` atau OJK `157`. |
| `sedang` (kuning) | **Periksa lagi sebelum dibuka** | Ada tanda yang patut dicermati (misalnya link pendek, layanan konten buatan pengguna, hosting gratis, atau pola alamat mirip penipuan). Bisa saja asli, bisa juga penipuan—pastikan lewat jalur lain. |
| `rendah` (biru) | **Tidak ada tanda bahaya yang jelas** | Belum terlihat tanda penipuan yang jelas dari alamatnya. Warna biru sengaja dipakai (bukan hijau) karena hasil rendah **bukan jaminan** link bebas penipuan. |
| `tidak_dapat_diperiksa` (abu-abu) | **Alamat tidak bisa diperiksa** | Masukan bukan alamat web publik (misalnya kalimat biasa, alamat email, atau alamat jaringan lokal). |

## 4. Seberapa akurat?

Sebelum pengujian akhir dijalankan, aturan, daftar merek, model, dan ambang batas dibekukan. Evaluasi akhir satu kali dijalankan pada sampel acak **5.000 link situs asli** dari `idwiki-latest-externallinks.sql.gz` (Wikipedia Indonesia, seed `20261229`, maksimal 1 link per domain utama, tanpa domain yang pernah muncul di data latih/validasi/uji v3; dicatat dan dikunci di `reports/.phase5_final_eval_done`).

### Hasil evaluasi akhir situs asli (`idwiki`, n = 5.000)

| Kelompok (mesin lengkap) | Jumlah | Rendah (95% IK) | Sedang (95% IK) | Tinggi (95% IK) |
|---|---:|---:|---:|---:|
| **Semua situs asli** | 5.000 | **75,92%** (3.796) [74,72–77,08%] | **17,38%** (869) [16,35–18,46%] | **6,70%** (335) [6,04–7,43%] |
| Khusus `.id` | 307 | 88,60% (272) [84,56–91,69%] | 8,79% (27) [6,11–12,49%] | 2,61% (8) [1,33–5,06%] |
| Halaman depan | 1.469 | 69,37% (1.019) [66,96–71,67%] | 26,28% (386) [24,09–28,59%] | 4,36% (64) [3,43–5,53%] |
| Link dengan path | 3.531 | 78,65% (2.777) [77,26–79,97%] | 13,68% (483) [12,58–14,85%] | 7,67% (271) [6,84–8,60%] |

Sebagai pembanding, jika **model saja tanpa aturan** dijalankan pada 5.000 link yang sama:
- Rendah: **76,04%** (3.802) [74,84–77,20%]
- Sedang: **17,24%** (862) [16,22–18,31%]
- Tinggi: **6,72%** (336) [6,06–7,45%]

**Catatan jujur atas salah tuduh:** Sebanyak **335 dari 5.000 situs asli (6,70%)** salah dicurigai sebagai **Tinggi**, dan **869 (17,38%)** masuk **Sedang**. Angka salah tuduh Tinggi ini **melampaui target awal 5%**. Tidak ada penyetelan ulang yang dilakukan berdasarkan hasil evaluasi akhir ini. Sebagian besar contoh salah tuduh adalah situs lama berawalan `http://` atau alamat dengan path panjang yang jarang ditemui model. Detail lengkap dan 40 contoh alamat yang disamarkan tersimpan di `reports/phase5_final_eval_report.json`.

### Evaluasi akhir link penipuan (belum lengkap)

Pengujian akhir pada feed komunitas **OpenPhish** **belum dijalankan**, karena ketentuan OpenPhish Community Feed melarang penggunaan untuk pengembangan produk/perlindungan pelanggan komersial dan melarang redistribusi feed mentah. Tidak ada sumber pengganti yang diambil tanpa persetujuan pemilik proyek.

Sebagai **gambaran internal sebelum rilis** (bukan pengganti evaluasi akhir independen, karena ambang gabungan dipilih sesudah hasil split uji v3 terlihat), pada pengujian internal v3 (model saja tanpa aturan, `src/hybrid_config_v3_selected.json`):
- **14,20%** link penipuan lolos sebagai **Rendah**.
- **85,80%** terdeteksi sebagai **Sedang atau Tinggi** (**64,82%** Tinggi).

Saat model dilatih pada satu sumber data lalu diuji pada sumber lain yang belum pernah dilihat, **79% sampai 84%** link penipuan terdeteksi sebagai Sedang atau Tinggi. Jadi perkiraan yang wajar: sekitar **2 dari 10 link penipuan baru bisa lolos**. Angka di dunia nyata bisa lebih buruk untuk modus penipuan baru.

## 5. Batasan

- **Hanya membaca teks alamat:** TahanKlik tidak membuka halaman, tidak mengecek sertifikat SSL, tidak memeriksa isi formulir, dan tidak melihat reputasi domain terkini.
- **Hasil rendah bukan jaminan:** Modus penipuan baru, tautan yang menggunakan layanan sah yang diretas, atau tautan yang ditaruh di situs resmi buatan pengguna tetap bisa lolos atau tampak tidak mencurigakan.
- **Salah tuduh tetap terjadi:** Pada evaluasi akhir Wikipedia Indonesia, sekitar 6,7% situs asli dinilai Tinggi dan 17,4% dinilai Sedang.
- **Hanya untuk link web publik:** Tidak memeriksa lampiran file, kode QR, nomor telepon, isi percakapan di luar link, atau alamat jaringan lokal/privat.
- **Bukan pengganti kehati-hatian:** Jika ragu, selalu konfirmasi langsung ke instansi atau pengirim lewat kanal resmi yang Anda cari sendiri.

## 6. Privasi, API, pengaturan, dan struktur folder

### Privasi

- Tanpa basis data, akun pengguna, cookie, `localStorage`, analitik, atau panggilan ke pihak ketiga.
- Permintaan API dan responsnya memakai `Cache-Control: no-store`.
- URL, isi pesan, dan alamat IP pengguna tidak ditulis ke log, pesan galat, atau traceback.
- Halaman web memasang `Content-Security-Policy` ketat tanpa skrip/gaya inline, tanpa CDN/font eksternal, dan merender seluruh teks lewat `textContent`.
- Karakter tersembunyi (seperti zero-width atau pembalik arah teks) ditampilkan dalam bentuk kode terlihat seperti `[U+202E]` pada tampilan lengkap.

### Ringkasan API

- **`POST /api/check`** — menerima JSON `{"url": "https://contoh.com"}` (maksimal body `16 KB`, panjang URL `4.096` karakter). Tidak ada endpoint `GET` yang menerima URL agar link tidak tercatat di log server.
  - Contoh respons:
    ```json
    {
      "tingkat": "rendah",
      "judul": "Tidak ada tanda bahaya yang jelas",
      "ringkasan": "Belum terlihat tanda penipuan yang jelas pada alamat link ini. ...",
      "alasan": [{"kode": "situs_resmi_terdaftar", "kekuatan": "info", "teks": "Alamat ini tercatat sebagai alamat resmi Tokopedia."}],
      "saran": ["Pastikan Anda mengenal pengirim pesan dan memang menunggu link tersebut.", "..."],
      "alamat": {"host": "www.tokopedia.com", "domain_utama": "tokopedia.com", "tampilan_aman": "hxxps://www[.]tokopedia[.]com"},
      "situs_resmi": null,
      "versi_model": "logreg_ngram_tld-v3"
    }
    ```
  - Skor mentah model sengaja **tidak** ditampilkan agar tidak disalahartikan sebagai persentase kepastian.
  - Input tidak valid dibalas `422` tanpa memantulkan kembali input pengguna; batas permintaan dibalas `429` dengan header `Retry-After`.
- **`GET /api/health`** — mengembalikan `200` dan `versi_model` bila model siap dimuat, atau `503` bila belum siap.

### Pengaturan (variabel lingkungan)

| Variabel | Default | Fungsi |
|---|---|---|
| `TAHANKLIK_HOST` | `127.0.0.1` | Alamat host server |
| `TAHANKLIK_PORT` | `8000` | Port server |
| `TAHANKLIK_ENABLE_DOCS` | `false` | Aktifkan dokumentasi OpenAPI (`/docs`) hanya jika disetel `true` |
| `TAHANKLIK_CORS_ORIGINS` | *(kosong/tertutup)* | Daftar origin CORS dipisah koma bila diperlukan |
| `TAHANKLIK_TRUSTED_PROXIES` | *(kosong)* | Daftar IP proxy tepercaya dipisah koma untuk membaca `X-Forwarded-For` |
| `TAHANKLIK_RATE_LIMIT_PER_MINUTE` | `30` | Batas permintaan per IP (IPv6 per `/64`) per menit |
| `TAHANKLIK_RATE_LIMIT_MAX_CLIENTS` | `10000` | Batas entri IP di memori |
| `TAHANKLIK_MAX_BODY_BYTES` | `16384` | Batas ukuran body JSON (byte) |
| `TAHANKLIK_MAX_URL_LENGTH` | `4096` | Batas panjang karakter URL |
| `TAHANKLIK_MODEL_PATH` | *(kosong, pakai v3 default)* | Jalur alternatif berkas model (tetap diverifikasi SHA-256) |

### Struktur folder

```text
api/               Server FastAPI, peluncur `python -m api`, pembatas permintaan, dan teks bahasa Indonesia (`api/texts.py`)
web/               Halaman web statis (HTML/CSS/JS murni, ekstraksi link lokal di `web/extract.js`)
src/               Mesin deteksi (`features.py`, `canonical.py`, `rules.py`, `hybrid.py`, `presentation.py`), daftar merek/situs, konfigurasi v3, dan skrip evaluasi v3/akhir
models/            Model aktif `tahanklik_v3.joblib` (SHA-256 diverifikasi saat startup)
tests/             Pengujian otomatis Python (`pytest`) dan JavaScript (`node --test tests/test_extract.mjs`)
reports/           Laporan metrik v3, laporan evaluasi akhir `idwiki`, dan file kunci evaluasi
docs/screenshots/  Tangkapan layar tampilan web ukuran HP (375px)
data/              Catatan sumber data (`data/README.md`); data mentah diabaikan oleh Git
requirements.txt   Dependensi runtime (Python 3.11)
requirements-dev.txt Dependensi tambahan untuk pengujian
```

## 7. Kredit dan lisensi

Kode TahanKlik dirilis di bawah lisensi **MIT** (`LICENSE`):
- Dikembangkan dari **PhishGuard** karya **Vinviri** (`https://github.com/Vinviri/phishguard`, lisensi MIT).
- Pengembangan lanjutan versi Indonesia (TahanKlik) oleh **SHIDQI AHMAD MUSYAFFA'** (lisensi MIT).

Sumber data dan lisensi masing-masing (data mentah tidak disertakan di repositori):
- **PhiUSIIL Phishing URL Dataset** (UCI ML Repository 967; Prasad & Chandra, 2024) — lisensi **CC BY 4.0**.
- **Google Chrome UX Report (CrUX) Top Lists** — lisensi **CC BY 4.0**.
- **Common Crawl** (`CC-MAIN-2026-51-cluster.idx`) — tunduk pada Terms of Use Common Crawl; hak atas konten tetap milik pemilik situs.
- **Phishing.Database** (`ALL-phishing-links.lst`) — lisensi **MIT** (mengandung link lama/tidak aktif; hanya dipakai secara lokal untuk pelatihan setelah pengambilan ulang berbasis dua karakter awal).
- **Wikipedia Indonesia externallinks** (`idwiki-latest-externallinks.sql.gz`, Wikimedia Dumps) — hanya dipakai secara lokal untuk evaluasi akhir satu kali.
