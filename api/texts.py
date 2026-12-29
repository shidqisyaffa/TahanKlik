"""Seluruh teks bahasa Indonesia untuk API TahanKlik.

Ditulis dengan bahasa sehari-hari yang mudah dipahami orang tua yang menerima
link lewat WhatsApp atau SMS:
- Tanpa istilah teknis ("subdomain", "host", "punycode", "query", "domain", "model", "peramban").
- Tidak pernah menyebut suatu link "aman".
- Setiap aturan, catatan, tingkat risiko, alasan penolakan, dan pesan galat
  tersedia di satu file ini agar mudah ditinjau dan diuji kelengkapannya.
"""
from __future__ import annotations

from src import hybrid

# ------------------------------------------------------------------ pemetaan tingkat & kekuatan

TIER_MAP: dict[str, str] = {
    "Low": "rendah",
    "Medium": "sedang",
    "High": "tinggi",
    "Unknown": "tidak_dapat_diperiksa",
}

STRENGTH_MAP: dict[str, str] = {
    "strong": "kuat",
    "weak": "lemah",
    "info": "info",
}

# ------------------------------------------------------------------ judul, ringkasan, dan saran per tingkat

TIER_TEXTS: dict[str, dict[str, object]] = {
    "rendah": {
        "judul": "Tidak ada tanda bahaya yang jelas",
        "ringkasan": (
            "Belum terlihat tanda penipuan yang jelas pada alamat link ini. "
            "Tetap waspada: hasil ini tidak berarti link bebas dari penipuan, "
            "karena modus penipuan baru tetap bisa lolos."
        ),
        "saran": [
            "Pastikan Anda mengenal pengirim pesan dan memang menunggu link tersebut.",
            "Jangan langsung memasukkan kata sandi, PIN, atau kode OTP tanpa memastikan alamatnya.",
            "Untuk urusan bank atau layanan resmi, buka langsung dari aplikasi resmi atau ketik sendiri alamatnya.",
        ],
    },
    "sedang": {
        "judul": "Periksa lagi sebelum dibuka",
        "ringkasan": (
            "Ada beberapa hal pada alamat ini yang patut Anda cermati. "
            "Link seperti ini bisa saja milik layanan asli, tetapi bisa juga mengarah ke penipuan."
        ),
        "saran": [
            "Jangan langsung membuka atau mengisi data pribadi dari link ini.",
            "Tanyakan langsung ke pengirim lewat telepon atau tatap muka, bukan dengan membalas pesan yang sama.",
            "Jika menyebut bank, toko, atau instansi pemerintah, cek langsung melalui aplikasi atau situs resminya.",
        ],
    },
    "tinggi": {
        "judul": "Jangan dibuka",
        "ringkasan": (
            "Ditemukan tanda kuat yang sangat sering dipakai pada penipuan. "
            "Jangan dilanjutkan dan jangan masukkan kata sandi, nomor kartu, atau kode OTP Anda."
        ),
        "saran": [
            "Jangan buka link ini dan jangan pasang aplikasi dari link ini.",
            "Jangan isi data pribadi, kata sandi, PIN, atau kode OTP.",
            "Sudah telanjur mengisi data atau transfer? Segera hubungi bank Anda lewat nomor resminya.",
            "Lapor penipuan hanya lewat iasc.ojk.go.id atau telepon OJK di 157.",
        ],
    },
    "tidak_dapat_diperiksa": {
        "judul": "Alamat tidak bisa diperiksa",
        "ringkasan": (
            "Tulisan yang Anda kirim bukan alamat web yang bisa diperiksa. "
            "Salin lalu tempel alamat web lengkap, misalnya https://www.contoh.com atau contoh.com."
        ),
        "saran": [
            "Salin alamat link saja dari pesan, tanpa teks tambahan di depannya.",
            "Pastikan bukan alamat email, nomor telepon, atau kalimat biasa.",
            "Jika Anda tetap ragu, jangan buka link tersebut dan tanyakan kepada keluarga yang bisa membantu.",
        ],
    },
}

HIGH_PATTERN_ONLY_SUMMARY = (
    "Alamat ini sangat mirip dengan alamat penipuan yang pernah ditemukan. "
    "Sebaiknya jangan dibuka dan jangan isi data apa pun."
)
HIGH_WITH_MEDIUM_PATTERN_TEXT = (
    "Susunan alamat ini juga mirip dengan alamat penipuan yang pernah ditemukan."
)

# ------------------------------------------------------------------ alasan cadangan / berbasis kemiripan alamat

MODEL_ONLY_REASONS: dict[str, dict[str, str]] = {
    "rendah": {
        "kode": "pola_alamat_rendah",
        "kekuatan": "info",
        "teks": (
            "Susunan alamat ini tidak mirip dengan susunan alamat penipuan yang dipelajari sistem. "
            "Meski begitu, penipuan baru yang belum dikenali tetap bisa lolos."
        ),
    },
    "sedang": {
        "kode": "pola_alamat_sedang",
        "kekuatan": "lemah",
        "teks": (
            "Susunan alamat ini punya beberapa kemiripan dengan alamat penipuan yang dipelajari sistem, "
            "jadi sebaiknya diperiksa lagi sebelum dibuka."
        ),
    },
    "tinggi": {
        "kode": "pola_alamat_tinggi",
        "kekuatan": "kuat",
        "teks": (
            "Susunan alamat ini mirip dengan alamat penipuan yang dipelajari sistem."
        ),
    },
}

EXTRA_REASON_TEXTS: dict[str, str] = {
    "layanan_hosting_gratis": (
        "Halaman ini dibuat di layanan gratis ({tujuan}) yang bisa dipakai siapa saja, "
        "dan bank atau instansi resmi hampir tidak pernah memakai alamat seperti ini."
    ),
    "kombinasi_tanda_lemah": (
        "Ada beberapa tanda mencurigakan sekaligus pada alamat ini, "
        "sehingga perlu diperiksa lebih teliti sebelum dibuka."
    ),
}

# ------------------------------------------------------------------ teks alasan untuk setiap aturan di src/rules.py

RULE_TEXTS: dict[str, str] = {
    "ip_host": (
        "Alamat ini memakai deretan angka, bukan nama situs biasa. "
        "Layanan resmi sangat jarang mengirim link seperti ini."
    ),
    "ip_host_disguised": (
        "Alamat ini memakai deretan angka yang disamarkan agar tidak terlihat seperti situs biasa."
    ),
    "at_in_host": (
        "Ada tanda '@' di dalam alamat yang dipakai untuk mengecoh mata. "
        "Bagian di depan tanda '@' akan diabaikan oleh browser, jadi tujuan aslinya adalah situs di belakangnya."
    ),
    "brand_in_userinfo": (
        "Bagian depan sebelum tanda '@' memakai alamat resmi {merek} ({domain_resmi}), "
        "tetapi tujuan aslinya mengarah ke situs lain ({tujuan})."
    ),
    "lookalike_host": (
        "Alamat ini mencampur huruf biasa dengan huruf asing yang tampak mirip. "
        "Cara ini sering dipakai untuk meniru nama layanan terkenal."
    ),
    "official_domain_in_subdomain": (
        "Alamat resmi {merek} ({domain_resmi}) ditempel di bagian depan, "
        "padahal situs aslinya adalah {tujuan}."
    ),
    "hyphenated_official_domain": (
        "Alamat ini meniru tulisan situs resmi {merek} ({domain_resmi}) dengan tanda hubung, "
        "padahal situs aslinya adalah {tujuan}."
    ),
    "brand_spoof_host": (
        "Alamat ini meniru nama {merek} dengan huruf atau angka yang dibuat tampak mirip."
    ),
    "brand_lure_host": (
        "Alamat ini memakai nama {merek} bersama kata pancingan yang sering dipakai penipuan, "
        "padahal bukan situs resmi {merek}."
    ),
    "brand_typo_host": (
        "Alamat ini sangat mirip dengan nama {merek}, seperti sengaja dibuat salah ketik "
        "untuk mengecoh orang yang membaca cepat."
    ),
    "brand_in_subdomain": (
        "Nama {merek} ditaruh di bagian depan alamat, padahal situs aslinya adalah {tujuan} "
        "yang bukan milik {merek}."
    ),
    "brand_in_hosting_subdomain": (
        "Nama {merek} dipakai pada halaman layanan gratis ({tujuan}) yang bisa dibuat siapa saja, "
        "padahal bukan situs resmi {merek}."
    ),
    "embedded_url_in_path": (
        "Di bagian dalam link ini diselipkan alamat web lain ({tujuan}). "
        "Cara ini bisa dipakai untuk menyembunyikan tujuan sebenarnya."
    ),
    "idn_host": (
        "Alamat ini memakai huruf non-Latin atau huruf berkode khusus. "
        "Periksa dengan teliti apakah nama situsnya memang yang Anda tuju."
    ),
    "brand_in_domain": (
        "Nama situs {tujuan} memuat kata {merek}, tetapi bukan alamat resmi milik {merek}."
    ),
    "brand_in_path": (
        "Kata {merek} muncul di bagian belakang link, padahal situsnya adalah {tujuan}. "
        "Hal ini sering juga ada pada situs biasa, jadi tetap cek nama situs utamanya."
    ),
    "url_in_query": (
        "Link ini memuat alamat web lain di bagian tambahan, sehingga halaman tersebut mungkin "
        "akan meneruskan Anda ke situs berbeda."
    ),
    "no_https": (
        "Link ini memakai http biasa tanpa gembok perlindungan sambungan. "
        "Situs penipuan juga banyak yang memakai https, jadi ini hanya tanda tambahan."
    ),
    "keywords": (
        "Alamat ini memuat beberapa kata yang sering dipakai untuk memancing korban, "
        "seperti kata masuk akun, verifikasi, atau hadiah."
    ),
    "long_or_encoded": (
        "Alamat ini sangat panjang atau dipenuhi kode angka dan persen yang sulit dibaca, "
        "sehingga tujuan sebenarnya mudah tersamar."
    ),
    "risky_extension": (
        "Link ini mengarah ke file unduhan yang bisa memasang program di HP atau komputer."
    ),
    "deep_subdomains": (
        "Susunan alamat ini terlalu berbelit, memakai banyak tanda hubung, "
        "atau memakai nomor jalur yang tidak lazim."
    ),
    "shortener": (
        "Ini adalah link pendek. Tujuan aslinya tidak bisa dilihat sebelum dibuka, "
        "dan layanan ini tidak pernah membuka link tersebut."
    ),
    "archived_copy": (
        "Ini adalah salinan arsip dari sebuah halaman lama yang disimpan oleh {tujuan}."
    ),
    "apk_lure_download": (
        "Link ini mengarah ke file aplikasi Android (.apk) dengan kata pancingan di luar situs resmi. "
        "Modus ini sangat sering dipakai untuk mencuri kode OTP dan SMS perbankan."
    ),
    "apk_download": (
        "Link ini mengarah langsung ke file aplikasi Android (.apk) di luar situs resmi. "
        "Jangan memasang aplikasi dari link pesan singkat."
    ),
    "abused_hosting": (
        "Link ini memakai layanan alamat gratis yang sering disalahgunakan untuk membuat "
        "halaman penipuan sementara."
    ),
    "host_lure_no_brand": (
        "Nama alamatnya memuat kata pancingan yang sering muncul pada penipuan, hadiah palsu, "
        "atau konten berbahaya."
    ),
}

# ------------------------------------------------------------------ teks bahasa Indonesia untuk setiap catatan di src/hybrid.py

NOTE_TEXTS: dict[str, str] = {
    hybrid.NOTE_HOSTNAME_ONLY: (
        "Penilaian otomatis sebelumnya hanya melihat bagian nama situsnya saja, "
        "sedangkan bagian belakang link diperiksa oleh aturan."
    ),
    hybrid.NOTE_SUBDOMAIN: (
        "Alamat ini memakai awalan tambahan di depan nama situs utama, "
        "yang pada penilaian lama terkadang dinilai terlalu tinggi."
    ),
    hybrid.NOTE_SHORTENER: (
        "Ini adalah link pendek, sehingga tujuan akhirnya tidak bisa dipastikan tanpa membukanya."
    ),
    hybrid.NOTE_OFFICIAL_BRAND: (
        "Alamat ini tercatat sebagai alamat resmi {merek}."
    ),
    hybrid.NOTE_USER_CONTENT_OFFICIAL: (
        "Layanannya memang resmi, tetapi isi atau tujuan link ini dibuat oleh pengguna lain "
        "atau tidak terlihat dari alamatnya."
    ),
    hybrid.NOTE_USER_CONTENT_GENERIC: (
        "Layanan ini menampung halaman atau file buatan pengguna lain, "
        "sehingga isinya tidak terlihat hanya dari alamatnya."
    ),
    hybrid.NOTE_GROUP_B_HOMEPAGE_LOW: (
        "Ini adalah halaman depan layanan dokumen atau tautan yang populer. "
        "Halaman isi buatan pengguna di dalamnya tetap diperiksa lebih ketat."
    ),
    hybrid.NOTE_SHORTENER_GROUP_B: (
        "Ini adalah link pendek. Tujuan aslinya tidak terlihat dari alamatnya tanpa membukanya, "
        "dan kami tidak pernah membuka link tersebut."
    ),
    hybrid.NOTE_SUBDOMAIN_CAPPED: (
        "Aturan sementara sebelumnya membatasi penilaian otomatis pada awalan tambahan situs biasa."
    ),
    hybrid.NOTE_IP_HOST: (
        "Alamat berbentuk deretan angka tidak dinilai dengan pola nama situs biasa "
        "dan langsung dinaikkan menjadi risiko tinggi oleh aturan."
    ),
    hybrid.NOTE_V2_MODEL: (
        "Sistem membaca pola bentuk alamat secara menyeluruh setelah dirapikan "
        "(huruf kecil, tanpa awalan http/www)."
    ),
    hybrid.NOTE_POPULAR_SITE: (
        "Ini situs yang sudah dikenal luas. Tetap periksa isi halamannya sebelum mengisi data."
    ),
    hybrid.NOTE_CRUX_TOP10K: (
        "Situs ini termasuk situs yang sangat sering dikunjungi di Indonesia dan dunia, "
        "jadi penilaian otomatis dibatasi agar tidak mudah salah tuduh. "
        "Tanda penipuan yang jelas tetap bisa membuatnya berisiko tinggi."
    ),
    hybrid.NOTE_ABUSED_HOSTING: (
        "Alamat ini memakai layanan gratis yang sering dipakai untuk penipuan sementara, "
        "sehingga minimal perlu diperiksa lebih teliti."
    ),
    hybrid.NOTE_HOST_LURE_NO_BRAND: (
        "Nama alamat memuat kata pancingan tanpa menyebut merek tertentu, "
        "sehingga tingkat kewaspadaan dinaikkan."
    ),
    hybrid.NOTE_BRAND_IN_DOMAIN_FLOOR: (
        "Nama situs memuat merek terkenal namun bukan alamat resminya, "
        "sehingga minimal perlu diperiksa lebih teliti."
    ),
    hybrid.NOTE_BRAND_HOSTING_FLOOR: (
        "Nama layanan terkenal dipakai di layanan gratis milik pihak lain, "
        "sehingga minimal perlu diperiksa lebih teliti."
    ),
}

# Catatan dinamis dari src/rules.official_redirect_reason()
REDIRECT_NOTE_TEXTS: dict[str, str] = {
    "amp": (
        "Halaman ini memakai fitur tampilan cepat yang menampilkan isi dari situs lain "
        "yang belum bisa dipastikan."
    ),
    "redirector": (
        "Halaman ini adalah halaman perantara di situs resmi yang dapat meneruskan Anda "
        "ke situs lain yang belum bisa dipastikan."
    ),
    "other_domain": (
        "Link di situs resmi ini mengarahkan Anda ke situs lain yang bukan milik layanan yang sama."
    ),
    "other_address": (
        "Link di situs resmi ini mengarahkan Anda ke alamat lain yang tidak bisa dipastikan "
        "milik layanan yang sama."
    ),
}

# ------------------------------------------------------------------ teks alasan penolakan input (src/features.py)

REJECT_REASON_TEXTS: dict[str, str] = {
    "Input bukan alamat web.": (
        "Tulisan yang dikirim bukan alamat web."
    ),
    "Input kosong. Masukkan alamat web seperti https://example.com.": (
        "Kolom alamat masih kosong. Masukkan alamat web seperti https://www.contoh.com."
    ),
    "Input bukan alamat web yang valid.": (
        "Tulisan ini bukan alamat web yang bisa diperiksa. Pastikan tidak ada spasi atau tanda yang salah."
    ),
    "Skema tautan tidak didukung (hanya http atau https).": (
        "Jenis link ini tidak didukung. Pemeriksa hanya menerima alamat web http atau https."
    ),
    "Ini alamat email, bukan alamat web.": (
        "Ini adalah alamat email, bukan alamat web yang bisa diperiksa."
    ),
    "Port pada alamat web tidak valid.": (
        "Angka jalur di belakang alamat web tidak benar."
    ),
    "Alamat mengarah ke localhost, bukan alamat publik.": (
        "Alamat ini mengarah ke perangkat sendiri, bukan situs umum di internet."
    ),
    "Alamat mengarah ke IP privat atau loopback, bukan alamat publik.": (
        "Alamat ini mengarah ke jaringan pribadi atau perangkat sendiri, bukan situs umum di internet."
    ),
}

# ------------------------------------------------------------------ pesan galat protokol & validasi API

API_ERRORS: dict[str, str] = {
    "bad_json": "Format kiriman tidak bisa dibaca. Kirim data JSON dengan satu isian \"url\".",
    "bad_field": "Kiriman harus berupa objek JSON dengan satu isian teks bernama \"url\" saja.",
    "url_not_string": "Isian \"url\" harus berupa teks.",
    "url_too_long": "Alamat yang ditempel terlalu panjang (maksimal 4.096 huruf).",
    "url_bad_chars": "Alamat mengandung karakter yang tidak sah dan tidak bisa diperiksa.",
    "body_too_large": "Ukuran kiriman terlalu besar (maksimal 16 KB).",
    "rate_limited": "Terlalu banyak permintaan dalam waktu singkat. Tunggu sebentar lalu coba lagi.",
    "internal_error": "Terjadi gangguan pada layanan saat memeriksa alamat. Tidak ada data yang disimpan.",
    "not_found": "Layanan yang diminta tidak tersedia.",
    "method_not_allowed": "Cara pengiriman tidak didukung.",
    "model_not_ready": "Layanan belum siap menerima pemeriksaan.",
}

# ------------------------------------------------------------------ situs resmi pelanggan per merek (satu domain utama)

BRAND_OFFICIAL_DISPLAY: dict[str, dict[str, str]] = {
    "paypal": {"merek": "PayPal", "domain": "paypal.com"},
    "apple": {"merek": "Apple", "domain": "apple.com"},
    "icloud": {"merek": "iCloud", "domain": "icloud.com"},
    "microsoft": {"merek": "Microsoft", "domain": "microsoft.com"},
    "office365": {"merek": "Microsoft 365", "domain": "office.com"},
    "outlook": {"merek": "Outlook", "domain": "outlook.com"},
    "onedrive": {"merek": "OneDrive", "domain": "onedrive.com"},
    "google": {"merek": "Google", "domain": "google.com"},
    "gmail": {"merek": "Gmail", "domain": "gmail.com"},
    "amazon": {"merek": "Amazon", "domain": "amazon.com"},
    "netflix": {"merek": "Netflix", "domain": "netflix.com"},
    "facebook": {"merek": "Facebook", "domain": "facebook.com"},
    "instagram": {"merek": "Instagram", "domain": "instagram.com"},
    "whatsapp": {"merek": "WhatsApp", "domain": "whatsapp.com"},
    "linkedin": {"merek": "LinkedIn", "domain": "linkedin.com"},
    "dropbox": {"merek": "Dropbox", "domain": "dropbox.com"},
    "docusign": {"merek": "DocuSign", "domain": "docusign.com"},
    "adobe": {"merek": "Adobe", "domain": "adobe.com"},
    "chase": {"merek": "Chase", "domain": "chase.com"},
    "wellsfargo": {"merek": "Wells Fargo", "domain": "wellsfargo.com"},
    "bankofamerica": {"merek": "Bank of America", "domain": "bankofamerica.com"},
    "dhl": {"merek": "DHL", "domain": "dhl.com"},
    "fedex": {"merek": "FedEx", "domain": "fedex.com"},
    "usps": {"merek": "USPS", "domain": "usps.com"},
    "ebay": {"merek": "eBay", "domain": "ebay.com"},
    "steam": {"merek": "Steam", "domain": "steampowered.com"},
    "binance": {"merek": "Binance", "domain": "binance.com"},
    "coinbase": {"merek": "Coinbase", "domain": "coinbase.com"},
    "metamask": {"merek": "MetaMask", "domain": "metamask.io"},
    "bca": {"merek": "BCA", "domain": "bca.co.id"},
    "klikbca": {"merek": "KlikBCA", "domain": "klikbca.com"},
    "bri": {"merek": "BRI", "domain": "bri.co.id"},
    "qlola": {"merek": "QLola by BRI", "domain": "qlolabybri.com"},
    "bni": {"merek": "BNI", "domain": "bni.co.id"},
    "mandiri": {"merek": "Bank Mandiri", "domain": "bankmandiri.co.id"},
    "bsi": {"merek": "BSI", "domain": "bankbsi.co.id"},
    "cimbniaga": {"merek": "CIMB Niaga", "domain": "cimbniaga.co.id"},
    "cimb": {"merek": "CIMB Niaga", "domain": "cimbniaga.co.id"},
    "dana": {"merek": "DANA", "domain": "dana.id"},
    "ovo": {"merek": "OVO", "domain": "ovo.id"},
    "gopay": {"merek": "GoPay", "domain": "gopay.co.id"},
    "shopeepay": {"merek": "ShopeePay", "domain": "shopeepay.co.id"},
    "tokopedia": {"merek": "Tokopedia", "domain": "tokopedia.com"},
    "shopee": {"merek": "Shopee", "domain": "shopee.co.id"},
    "lazada": {"merek": "Lazada", "domain": "lazada.co.id"},
    "bukalapak": {"merek": "Bukalapak", "domain": "bukalapak.com"},
    "jne": {"merek": "JNE", "domain": "jne.co.id"},
    "jnt": {"merek": "J&T Express", "domain": "jet.co.id"},
    "jntexpress": {"merek": "J&T Express", "domain": "jet.co.id"},
    "sicepat": {"merek": "SiCepat", "domain": "sicepat.com"},
    "pos": {"merek": "Pos Indonesia", "domain": "posindonesia.co.id"},
    "posindonesia": {"merek": "Pos Indonesia", "domain": "posindonesia.co.id"},
    "pajak": {"merek": "DJP (Pajak)", "domain": "pajak.go.id"},
    "bpjs": {"merek": "BPJS Kesehatan", "domain": "bpjs-kesehatan.go.id"},
    "bpjskesehatan": {"merek": "BPJS Kesehatan", "domain": "bpjs-kesehatan.go.id"},
    "bpjsketenagakerjaan": {"merek": "BPJS Ketenagakerjaan", "domain": "bpjsketenagakerjaan.go.id"},
    "bpjamsostek": {"merek": "BPJS Ketenagakerjaan", "domain": "bpjsketenagakerjaan.go.id"},
    "brimo": {"merek": "BRImo (BRI)", "domain": "bri.co.id"},
    "livin": {"merek": "Livin' by Mandiri", "domain": "bankmandiri.co.id"},
    "mybca": {"merek": "myBCA (BCA)", "domain": "bca.co.id"},
    "wondr": {"merek": "wondr by BNI", "domain": "bni.co.id"},
    "telkomsel": {"merek": "Telkomsel", "domain": "telkomsel.com"},
    "indosat": {"merek": "Indosat Ooredoo Hutchison", "domain": "ioh.co.id"},
    "im3": {"merek": "IM3", "domain": "im3.id"},
    "xl": {"merek": "XL", "domain": "xl.co.id"},
    "axis": {"merek": "AXIS", "domain": "axis.co.id"},
    "tri": {"merek": "Tri", "domain": "tri.co.id"},
    "smartfren": {"merek": "Smartfren", "domain": "smartfren.com"},
    "pertamina": {"merek": "Pertamina", "domain": "pertamina.com"},
    "mypertamina": {"merek": "MyPertamina", "domain": "mypertamina.id"},
    "pln": {"merek": "PLN", "domain": "pln.co.id"},
    "pegadaian": {"merek": "Pegadaian", "domain": "pegadaian.co.id"},
    "ojk": {"merek": "OJK", "domain": "ojk.go.id"},
    "kemensos": {"merek": "Kemensos", "domain": "kemensos.go.id"},
    "polri": {"merek": "Polri", "domain": "polri.go.id"},
    "etle": {"merek": "ETLE Polri", "domain": "konfirmasi-etle.polri.go.id"},
    "coretax": {"merek": "Coretax DJP", "domain": "pajak.go.id"},
    "djp": {"merek": "DJP (Pajak)", "domain": "pajak.go.id"},
    "anteraja": {"merek": "Anteraja", "domain": "anteraja.id"},
    "tiki": {"merek": "TIKI", "domain": "tiki.id"},
    "ninjaxpress": {"merek": "Ninja Xpress", "domain": "ninjaxpress.co"},
    "lionparcel": {"merek": "Lion Parcel", "domain": "lionparcel.com"},
    "spx": {"merek": "SPX Express", "domain": "spx.co.id"},
    "garena": {"merek": "Garena", "domain": "garena.co.id"},
    "freefire": {"merek": "Free Fire (Garena)", "domain": "garena.co.id"},
    "mobilelegends": {"merek": "Mobile Legends", "domain": "mobilelegends.com"},
    "codashop": {"merek": "Codashop", "domain": "codashop.com"},
    "tiktok": {"merek": "TikTok", "domain": "tiktok.com"},
    "telegram": {"merek": "Telegram", "domain": "telegram.org"},
    "gojek": {"merek": "Gojek", "domain": "gojek.com"},
    "grab": {"merek": "Grab", "domain": "grab.com"},
    "traveloka": {"merek": "Traveloka", "domain": "traveloka.com"},
    "tiket": {"merek": "tiket.com", "domain": "tiket.com"},
    "blibli": {"merek": "Blibli", "domain": "blibli.com"},
    "btn": {"merek": "BTN", "domain": "btn.co.id"},
    "permata": {"merek": "PermataBank", "domain": "permatabank.com"},
    "danamon": {"merek": "Danamon", "domain": "danamon.co.id"},
    "ocbc": {"merek": "OCBC", "domain": "ocbc.id"},
    "maybank": {"merek": "Maybank", "domain": "maybank.co.id"},
    "panin": {"merek": "Panin Bank", "domain": "panin.co.id"},
    "bjb": {"merek": "bank bjb", "domain": "bankbjb.co.id"},
    "jago": {"merek": "Bank Jago", "domain": "jago.com"},
    "bankjago": {"merek": "Bank Jago", "domain": "jago.com"},
    "seabank": {"merek": "SeaBank", "domain": "seabank.co.id"},
    "jenius": {"merek": "Jenius", "domain": "jenius.com"},
    "btpn": {"merek": "SMBC Indonesia (BTPN)", "domain": "smbci.com"},
    "smbc": {"merek": "SMBC Indonesia", "domain": "smbci.com"},
    "smbci": {"merek": "SMBC Indonesia", "domain": "smbci.com"},
    "muamalat": {"merek": "Bank Muamalat", "domain": "bankmuamalat.co.id"},
    "mega": {"merek": "Bank Mega", "domain": "bankmega.com"},
    "bankmega": {"merek": "Bank Mega", "domain": "bankmega.com"},
    "blu": {"merek": "blu by BCA Digital", "domain": "blubybcadigital.id"},
    "allo": {"merek": "Allo Bank", "domain": "allobank.com"},
    "allobank": {"merek": "Allo Bank", "domain": "allobank.com"},
    "neo": {"merek": "Bank Neo Commerce", "domain": "bankneocommerce.co.id"},
    "bankneo": {"merek": "Bank Neo Commerce", "domain": "bankneocommerce.co.id"},
    "superbank": {"merek": "Superbank", "domain": "superbank.id"},
    "uob": {"merek": "UOB Indonesia", "domain": "uob.co.id"},
    "linkaja": {"merek": "LinkAja", "domain": "linkaja.id"},
    "kai": {"merek": "KAI", "domain": "kai.id"},
    "jasaraharja": {"merek": "Jasa Raharja", "domain": "jasaraharja.co.id"},
    "indihome": {"merek": "IndiHome (Telkomsel)", "domain": "telkomsel.com"},
    "myrepublic": {"merek": "MyRepublic", "domain": "myrepublic.co.id"},
    "akulaku": {"merek": "Akulaku", "domain": "akulaku.com"},
    "kredivo": {"merek": "Kredivo", "domain": "kredivo.com"},
    "flip": {"merek": "Flip", "domain": "flip.id"},
}

GENERIC_BRAND_LABEL = "layanan terkenal"
GENERIC_SITE_LABEL = "situs lain"
