import test from "node:test";
import assert from "node:assert/strict";
import { extractLinks } from "../web/extract.js";

const CASES = [
  // 1-5: Pesan undangan / APK penipuan
  ["Kak ini undangan pernikahan kami, mohon dibuka ya undangan.apk", []],
  ["Bapak/Ibu mohon cek undangan digital di https://undangan-pernikahan.example/undangan.apk terima kasih", ["https://undangan-pernikahan.example/undangan.apk"]],
  ["Surat tilang Anda terlampir: surat_tilang.pdf dan foto.jpg", []],
  ["Lihat surat tilang elektronik di http://tilang-online.xyz/etilang.apk!", ["http://tilang-online.xyz/etilang.apk"]],
  ["Silakan buka undangan nikah kami di https://contoh-undangan.id/buka.apk?id=123.", ["https://contoh-undangan.id/buka.apk?id=123"]],

  // 6-10: Pesan bank / tarif / CS gaya WhatsApp Indonesia
  ["*PENTING* Perubahan tarif transfer BRI, silakan konfirmasi di *http://bri-perubahantarif2026.xyz/konfirmasi* sekarang!", ["http://bri-perubahantarif2026.xyz/konfirmasi"]],
  ["Nasabah Yth, tarif BCA naik menjadi Rp150.000/bulan. Batalkan lewat _bca-verif.xyz/login_.", ["bca-verif.xyz/login"]],
  ["Halo kak, ini CS resmi ~https://bri-cs.pages.dev~ mohon diisi.", ["https://bri-cs.pages.dev"]],
  ["Segera perbarui data Anda di (https://klikbca-verifikasi.web.app/login) sebelum jam 10.30.", ["https://klikbca-verifikasi.web.app/login"]],
  ["Info layanan: https://layanan-bri.pages.dev, jangan lupa konfirmasi!", ["https://layanan-bri.pages.dev"]],

  // 11-15: Harga, jam, angka, dan teks biasa (bukan link)
  ["Total belanja Ibu Rp1.500.000 ya, transfer sebelum jam 10.30 besok.", []],
  ["Harga beras sekarang Rp15.500 per kg, naik dari Rp14.000.", []],
  ["Rapat RT jam 19.30 di rumah Pak Budi, iuran Rp25.000.", []],
  ["Halo apa kabar Bu? Besok jadi arisan jam 14.00?", []],
  ["Silakan kirim file laporan.zip atau video.mov ke grup nanti sore.", []],

  // 16-20: Email bukan link, tetapi https://paypal.com@evil.xyz tetap link
  ["Kirim CV ke hrd@tokopedia.com atau budi.santoso@gmail.com ya.", []],
  ["Hubungi CS palsu di bantuan.bca@yahoo.co.id untuk klaim hadiah.", []],
  ["Cek akun Anda di https://paypal.com@evil.xyz/login segera!", ["https://paypal.com@evil.xyz/login"]],
  ["Hati-hati link jebakan http://www.klikbca.com@contoh.top/masuk.", ["http://www.klikbca.com@contoh.top/masuk"]],
  ["Ini email biasa nama@example.org dan bukan tautan web.", []],

  // 21-25: Tanda kurung berpasangan & tanda baca ujung
  ["Baca penjelasannya di (https://en.wikipedia.org/wiki/Foo_(bar)).", ["https://en.wikipedia.org/wiki/Foo_(bar)"]],
  ["Artikel terkait: https://id.wikipedia.org/wiki/Phishing_(keamanan_komputer), penting dibaca!", ["https://id.wikipedia.org/wiki/Phishing_(keamanan_komputer)"]],
  ["Cek link ini: [https://www.tokopedia.com/promo]; buruan!", ["https://www.tokopedia.com/promo"]],
  ["Katanya ada info di \"https://www.detik.com/berita\"?!", ["https://www.detik.com/berita"]],
  ["Klik di sini: https://bit.ly/contoh). Jangan lupa!", ["https://bit.ly/contoh"]],

  // 26-30: Domain tanpa skema & www.
  ["Cek paket Anda di bit.ly/abc sekarang ya.", ["bit.ly/abc"]],
  ["Kunjungi www.tokopedia.com untuk belanja.", ["www.tokopedia.com"]],
  ["Promo murah di s.id/diskon-besar, berlaku sampai malam!", ["s.id/diskon-besar"]],
  ["Akses info resmi lewat pajak.go.id atau www.kemkes.go.id.", ["pajak.go.id", "www.kemkes.go.id"]],
  ["Daftar bansos di cek-bansos.xyz/daftar?ref=wa~", ["cek-bansos.xyz/daftar?ref=wa"]],

  // 31-35: Label sebelum link & format WhatsApp
  ["Link:https://www.google.com", ["https://www.google.com"]],
  ["cek:bit.ly/cekresi", ["bit.ly/cekresi"]],
  ["*Promo!* _Gratis ongkir_ di *www.shopee.co.id*!", ["www.shopee.co.id"]],
  ["~Jangan klik~ _https://contoh-aman.example/info_ ya Bu.", ["https://contoh-aman.example/info"]],
  ["Pesan berantai\nBaris dua:\nhttps://tokokuebunda.com/menu", ["https://tokokuebunda.com/menu"]],

  // 36-40: Duplikat, banyak link (>5), dan karakter tersembunyi dipertahankan
  ["Buka https://bit.ly/abc atau https://bit.ly/abc lagi.", ["https://bit.ly/abc"]],
  ["1. https://a.example 2. https://b.example 3. https://c.example 4. https://d.example 5. https://e.example 6. https://f.example", [
    "https://a.example", "https://b.example", "https://c.example",
    "https://d.example", "https://e.example", "https://f.example",
  ]],
  ["Hati-hati file aneh https://contoh.example/\u202egpj.exe jangan dibuka.", ["https://contoh.example/\u202egpj.exe"]],
  ["Ada spasi tak terlihat di https://con\u200btoh.example/login", ["https://con\u200btoh.example/login"]],
  ["Link tersamar dengan soft hyphen https://toko\u00adpedia.example/promo", ["https://toko\u00adpedia.example/promo"]],

  // 41-45: Kasus tambahan (skema berbahaya, refang, IPv4 eksplisit, file zip dengan skema, ekstensi lokal)
  ["Jangan jalankan javascript:alert(1) atau data:text/html,halo atau tel:0812345678.", []],
  ["Contoh terpotong hxxps://paypal[.]com[.]evil[.]example/login jangan diklik.", ["hxxps://paypal[.]com[.]evil[.]example/login"]],
  ["Alamat angka http://203.0.113.45/login mencurigakan.", ["http://203.0.113.45/login"]],
  ["Tautan unduhan eksplisit https://contoh.zip/berkas", ["https://contoh.zip/berkas"]],
  ["Dokumen kantor catatan.docx, tabel.xlsx, dan gambar.png belum dikirim.", []],

  // 46-58: Kasus wajib perbaikan (emoji, menempel, Markdown, elipsis, tanda baca CJK, koma, IP desimal/IPv6/IDN, underscore, kalimat)
  ["👉bit.ly/abc", ["bit.ly/abc"]],
  ["klikhttps://evil.xyz/a", ["https://evil.xyz/a"]],
  ["Promo!!!https://evil.xyz/a", ["https://evil.xyz/a"]],
  ["1.https://evil.xyz/a", ["https://evil.xyz/a"]],
  ["[Klik](https://evil.xyz/a)", ["https://evil.xyz/a"]],
  ["Buka https://evil.xyz…", ["https://evil.xyz"]],
  ["https://evil.xyz/a。", ["https://evil.xyz/a"]],
  ["https://a.xyz/1,https://b.xyz/2", ["https://a.xyz/1", "https://b.xyz/2"]],
  ["http://3232235777/bca", ["http://3232235777/bca"]],
  ["http://[2001:db8::1]/bca", ["http://[2001:db8::1]/bca"]],
  ["https://xn--bca-xyz.xn--p1ai/", ["https://xn--bca-xyz.xn--p1ai/"]],
  ["https://пример.рф/a", ["https://пример.рф/a"]],
  ["toko_kita.blogspot.com/katalog", ["toko_kita.blogspot.com/katalog"]],
  ["Terima kasih.Info lebih lanjut", []],
  ["cek di sini.Link ada di bawah", []],
  ["https://evil.xyz/https://www.bca.co.id/login", ["https://evil.xyz/https://www.bca.co.id/login"]],

  // 59-80: 22 variasi tambahan (emoji, tanda baca menempel, baris baru, link berdempetan, TLD tak dikenal)
  ["🔥🎁https://hadiah-palsu.tldtidakdikenal/klaim🎉", ["https://hadiah-palsu.tldtidakdikenal/klaim"]],
  ["🚨Cek segera👉https://contoh.internal/masuk!!!", ["https://contoh.internal/masuk"]],
  ["Cek:https://a.xyz/1;https://b.xyz/2|https://c.xyz/3", ["https://a.xyz/1", "https://b.xyz/2", "https://c.xyz/3"]],
  ["https://pertama.example/a\nhttps://kedua.example/b\r\nhttps://ketiga.example/c", ["https://pertama.example/a", "https://kedua.example/b", "https://ketiga.example/c"]],
  ["Info lengkap»https://situs.example/promo«", ["https://situs.example/promo"]],
  ["Buka(https://situs.example/wiki_(test))sekarang", ["https://situs.example/wiki_(test)"]],
  ["*bit.ly/a*,_tinyurl.com/b_,~s.id/c~", ["bit.ly/a", "tinyurl.com/b", "s.id/c"]],
  ["Lihat di sini👇\nwww.tokopedia.com/flash-sale\nBuruan!🏃‍♂️", ["www.tokopedia.com/flash-sale"]],
  ["Pengumuman!!https://undangan.abcxyz123/file.apk??", ["https://undangan.abcxyz123/file.apk"]],
  ["【PENTING】https://cek.example/verif）", ["https://cek.example/verif"]],
  ["Pesan dari admin:https://layanan.example/form；segera!", ["https://layanan.example/form"]],
  ["Link pertama:https://satu.example/x, kedua:https://dua.example/y。", ["https://satu.example/x", "https://dua.example/y"]],
  ["Daftar👉bri-cs.pages.dev/daftar✅", ["bri-cs.pages.dev/daftar"]],
  ["Hubungi kami di👉https://wa.me/6281234567890📱", ["https://wa.me/6281234567890"]],
  ["Ada 2 link:\thttps://kiri.example/1\t\thttps://kanan.example/2", ["https://kiri.example/1", "https://kanan.example/2"]],
  ["Cek「https://situs.example/halaman」ya！", ["https://situs.example/halaman"]],
  ["Klik>>https://tujuan.example/a<<jangan ragu", ["https://tujuan.example/a"]],
  ["Mohon dibuka: https://situs.example/r?to=https://lain.example/b", ["https://situs.example/r?to=https://lain.example/b"]],
  ["Gratis!!https://promo-123.zzzunknown/claim😊😊", ["https://promo-123.zzzunknown/claim"]],
  ["Aksesportal:toko_baru.vercel.app/produk?id=7", ["toko_baru.vercel.app/produk?id=7"]],
  ["Mohon maaf.Klik di sini ya.", []],
  ["Silakan transfer Rp2.500.000 paling lambat pukul 08.15.Terima kasih.", []],

  // Langkah 1 Fase 5: singkatan / gelar bukan link, tetap kenali alamat tanpa http
  ["PT.Bank Mandiri Tbk.", []],
  ["CV.Maju", []],
  ["dr.Budi S.Kom M.Si", []],
  ["Cek di bit.ly/abc atau bca-verif.xyz sekarang.", ["bit.ly/abc", "bca-verif.xyz"]],
];

test("extractLinks handles 80+ Indonesian WhatsApp-style messages", () => {
  assert.ok(CASES.length >= 40);
  for (const [msg, expected] of CASES) {
    assert.deepEqual(extractLinks(msg), expected, `Failed on: ${JSON.stringify(msg)}`);
  }
});

test("extractLinks rejects non-string and preserves invisible chars verbatim", () => {
  assert.deepEqual(extractLinks(""), []);
  assert.deepEqual(extractLinks(null), []);
  const res = extractLinks("Cek https://contoh.example/a\u200bb\u202ec");
  assert.equal(res.length, 1);
  assert.ok(res[0].includes("\u200b"));
  assert.ok(res[0].includes("\u202e"));
});

test("extractLinks strips trailing punctuation and never includes surrounding message text", () => {
  const msg = "RAHASIA_NIK_3201234567890001 tolong cek *https://www.tokopedia.com/produk*, terima kasih Bu!";
  const links = extractLinks(msg);
  assert.deepEqual(links, ["https://www.tokopedia.com/produk"]);
  assert.ok(!links[0].includes("RAHASIA_NIK"));
});

test("extractLinks handles 64k repeated inputs under 200ms", () => {
  for (const pat of ["a.", "_"]) {
    const big = pat.repeat(Math.floor(64000 / pat.length));
    const t0 = performance.now();
    const res = extractLinks(big);
    const dt = performance.now() - t0;
    assert.ok(dt < 200, `Pattern ${JSON.stringify(pat)} took ${dt.toFixed(1)}ms`);
    assert.deepEqual(res, []);
  }
});
