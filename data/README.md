# Data

TahanKlik tidak menyertakan data mentah atau daftar URL phishing yang dapat diklik di repositori ini.
Folder `data/raw/` diabaikan oleh Git (`.gitignore`).

## Sumber Data Pelatihan Model v3 (`models/tahanklik_v3.joblib`)

1. **PhiUSIIL Phishing URL Dataset** (UCI Machine Learning Repository, dataset 967)
   - Penulis: Prasad, A. & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning.* Computers & Security, 136, 103545.
   - Lisensi: **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
   - Catatan: hanya kolom string URL dan label yang digunakan; TahanKlik tidak membuka halaman web.
   - Arsip awal yang pernah digunakan (SHA-256): `0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a`.

2. **Common Crawl** (`CC-MAIN-2026-51-cluster.idx`) & **Chrome UX Report (CrUX) Top Lists**
   - Common Crawl tunduk pada Terms of Use Common Crawl; hak atas konten tetap milik pemilik situs.
   - Google CrUX dilisensikan di bawah **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
   - Hanya string alamat situs (origin/SURT) yang dipakai; daftar mentah tidak di-commit.

3. **Phishing.Database** (`ALL-phishing-links.lst` dari `phish.co.za`)
   - Lisensi: MIT (repo Phishing.Database).
   - Catatan keterbatasan: berisi gabungan potongan alfabetis yang juga memuat link lama dan tidak aktif; sebelum dipakai pada data v3 dilakukan pengambilan ulang berbasis dua karakter awal agar tidak terjadi bias alfabetis. Daftar mentah tidak di-commit.

## Sumber Data Evaluasi Akhir (Satu Kali, Tidak Dipakai Melatih)

- **Wikipedia Indonesia (`idwiki-latest-externallinks.sql.gz`)**
  - Sumber: `dumps.wikimedia.org/idwiki/latest/idwiki-latest-externallinks.sql.gz`
  - Lisensi: Wikimedia Dump (teks/data artikel berlisensi CC BY-SA 4.0 / GFDL; daftar tautan eksternal hanya digunakan untuk mengambil sampel alamat secara lokal dan tidak didistribusikan ulang).
  - SHA-256 dump: `571329959fb3de1bbc0f8b67a2289f96423cdb76fb0fd3798ffa85df6ad33066` (`314.514.159` byte).
  - Hasil evaluasi dan hash tercatat di `reports/phase5_final_eval_plan.json`, `reports/phase5_final_eval_report.json`, dan file kunci `reports/.phase5_final_eval_done`.

- **OpenPhish Community Feed**
  - Tidak digunakan pada evaluasi akhir karena ketentuan OpenPhish melarang pengembangan produk/perlindungan pelanggan komersial dan redistribusi feed mentah.
