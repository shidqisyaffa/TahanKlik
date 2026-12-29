// Ekstraktor link murni di sisi browser (tanpa mengirim isi pesan ke server).
// Aturan utama: setiap http:// atau https:// (atau hxxp:// / hxxps://) di mana pun
// dalam pesan WAJIB diambil dan dikirim ke API, apa pun TLD/host-nya.
// Daftar TLD offline hanya dipakai untuk alamat tanpa http/https.
// Karakter tersembunyi di dalam link tidak pernah dihapus.
// Dirancang O(n) agar aman terhadap pesan sangat panjang (mis. 64.000 karakter berulang).
import { TLDS } from "./tlds.js";

const INVISIBLE_RE = /[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]/g;
const LEADING_WRAP_RE = /^[*_~"'“‘(\[{<»«「『【）]+/u;
const TRAILING_PUNCT_RE = /[.,!?;:*_~'"”’\]}>…、，。！？；：»«›‹』」】）]+$/u;
const TRAILING_EMOJI_RE = /[\p{Extended_Pictographic}\p{Emoji_Presentation}\ufe0f\u200d]+$/u;
const FILE_EXT_COLLISIONS = new Set([
  "apk", "pdf", "exe", "zip", "mov", "rar", "7z", "jpg", "jpeg", "png", "gif",
  "webp", "mp3", "mp4", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "csv",
  "txt", "iso", "dmg",
]);
const BANNED_SCHEMES = new Set([
  "javascript", "data", "file", "ftp", "mailto", "tel", "vbscript", "blob", "about", "sms",
]);
const SCHEME_START_RE = /(?:https?|hxxps?):\/\//gi;
const URL_STOP_CHAR_RE = /[\s<>"“”‘’«»「」『』【】）…、，。！？；：]/;
const NEXT_SCHEME_AFTER_DELIM_RE = /^[,;|]\s*(?:https?|hxxps?):\/\//i;
// Pemisah token linear untuk alamat tanpa skema (tanpa kuantifier bersarang -> tidak ada backtracking).
const BARE_TOKEN_RE = /[^\s<>"“”‘’,;|*~«»「」『』【】）…、，。！？；：\p{Extended_Pictographic}\ufe0f]+/gu;
const BARE_CHAR_CLASS = /^[\p{L}\p{N}\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff._@:-]+$/u;
const BARE_LABEL_RE = /^[\p{L}\p{N}_-]+$/u;

function stripTrailingFromUrl(raw) {
  let s = raw;
  while (s.length > 0) {
    const before = s;
    s = s.replace(TRAILING_EMOJI_RE, "");
    s = s.replace(TRAILING_PUNCT_RE, "");
    if (s.endsWith(")")) {
      let opens = 0;
      let closes = 0;
      for (let i = 0; i < s.length; i += 1) {
        if (s[i] === "(") opens += 1;
        else if (s[i] === ")") closes += 1;
      }
      if (closes > opens) s = s.slice(0, -1);
    }
    if (s === before) break;
  }
  return s;
}

function scanExplicitSchemeUrls(text) {
  const found = [];
  const spans = [];
  SCHEME_START_RE.lastIndex = 0;
  let m;
  while ((m = SCHEME_START_RE.exec(text)) !== null) {
    const start = m.index;
    let i = start + m[0].length;
    let parenDepth = 0;
    while (i < text.length) {
      const ch = text[i];
      if (URL_STOP_CHAR_RE.test(ch)) break;
      if (ch === "(") {
        parenDepth += 1;
      } else if (ch === ")") {
        if (parenDepth === 0) break;
        parenDepth -= 1;
      }
      if ((ch === "," || ch === ";" || ch === "|") && NEXT_SCHEME_AFTER_DELIM_RE.test(text.slice(i))) {
        break;
      }
      i += 1;
    }
    const raw = text.slice(start, i);
    const cleaned = stripTrailingFromUrl(raw);
    if (cleaned.length > m[0].length) {
      const end = start + cleaned.length;
      found.push({ start, url: cleaned });
      spans.push([start, i]);
      SCHEME_START_RE.lastIndex = Math.max(SCHEME_START_RE.lastIndex, end);
    } else {
      SCHEME_START_RE.lastIndex = Math.max(SCHEME_START_RE.lastIndex, i);
    }
  }
  return { found, spans };
}

function overlapsAnySpan(start, end, spans, cursor) {
  // Spans terurut naik -> advancing pointer menjaga kompleksitas O(n).
  let idx = cursor;
  while (idx < spans.length && spans[idx][1] <= start) idx += 1;
  const hit = idx < spans.length && spans[idx][0] < end;
  return { hit, cursor: idx };
}

function peelLeadingNonDomainPrefix(tok) {
  // Kupas emoji/tanda baca menempel di depan (mis. "👉bit.ly/abc" atau "cek:bit.ly/abc").
  let s = tok.replace(LEADING_WRAP_RE, "");
  // Kupas emoji di awal token
  s = s.replace(/^[\p{Extended_Pictographic}\p{Emoji_Presentation}\ufe0f\u200d]+/u, "");
  s = s.replace(LEADING_WRAP_RE, "");
  const colonIdx = s.indexOf(":");
  if (colonIdx > 0 && colonIdx <= 14) {
    const head = s.slice(0, colonIdx);
    const rest = s.slice(colonIdx + 1);
    if (/^[a-z]+$/i.test(head) && rest.includes(".")) {
      if (BANNED_SCHEMES.has(head.toLowerCase())) return { text: "", offset: 0 };
      const peeled = s.length - rest.length;
      return { text: rest, offset: tok.length - s.length + peeled };
    }
  }
  return { text: s, offset: tok.length - s.length };
}

function isValidBareCandidate(candidate, charBefore, charAfter, tldSet) {
  if (charBefore === "@" || charAfter === "@" || candidate.includes("@")) return false;
  if (charBefore === "/" || charBefore === ".") return false;

  const slashIdx = candidate.search(/[/?#]/);
  const auth = slashIdx === -1 ? candidate : candidate.slice(0, slashIdx);
  const hasPath = slashIdx !== -1;

  // Tolak karakter aneh di authority (tetap mengizinkan port numerik).
  if (!BARE_CHAR_CLASS.test(auth)) return false;
  const host = auth.split(":", 1)[0];
  const lowHost = host.toLowerCase();
  if (BANNED_SCHEMES.has(lowHost.split(".", 1)[0]) && auth.includes(":")) return false;

  const hostClean = host.replace(INVISIBLE_RE, "").replace(/\[\.\]/g, ".").replace(/\.+$/, "");
  if (!hostClean || hostClean.length > 253 || hostClean.includes("..")) return false;
  const labels = hostClean.split(".");
  if (labels.length < 2) return false;
  const rawTld = labels[labels.length - 1];
  const tld = rawTld.toLowerCase();
  if (!/^[a-z]{2,24}$/.test(tld)) return false;

  const isWww = labels[0].toLowerCase() === "www";
  // Tolak singkatan/kalimat tanpa path & tanpa www. dengan TLD TitleCase (PT.Bank, CV.Maju, M.Si, kasih.Info, sini.Link).
  if (!hasPath && !isWww && /^[A-Z][a-z]+$/.test(rawTld)) {
    return false;
  }
  if (FILE_EXT_COLLISIONS.has(tld) && !hasPath) return false;
  if (/^rp\d+$/i.test(labels[0]) && labels.slice(1).every((l) => /^\d+$/.test(l))) return false;
  for (let i = 0; i < labels.length; i += 1) {
    const l = labels[i];
    if (!l || l.length > 63 || l.startsWith("-") || l.endsWith("-") || !BARE_LABEL_RE.test(l)) {
      return false;
    }
  }
  return tldSet.has(tld);
}

/**
 * Ambil daftar link unik dari teks pesan (urutan sesuai kemunculan pertama).
 * Setiap http:// dan https:// selalu diambil tanpa filter TLD.
 * Tidak mengubah atau menghapus karakter tersembunyi di dalam link.
 *
 * @param {string} message
 * @param {Set<string>} [tldSet]
 * @returns {string[]}
 */
export function extractLinks(message, tldSet = TLDS) {
  if (typeof message !== "string" || !message) return [];

  const { found, spans } = scanExplicitSchemeUrls(message);

  let spanCursor = 0;
  BARE_TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = BARE_TOKEN_RE.exec(message)) !== null) {
    const raw = m[0];
    const tokStart = m.index;
    const tokEnd = tokStart + raw.length;
    if (!raw.includes(".")) continue;
    const ov = overlapsAnySpan(tokStart, tokEnd, spans, spanCursor);
    spanCursor = ov.cursor;
    if (ov.hit) continue;

    // Kupas prefix emoji/tanda baca/label dan suffix tanda baca/emoji.
    const peeled = peelLeadingNonDomainPrefix(raw);
    if (!peeled.text) continue;
    const cleaned = stripTrailingFromUrl(peeled.text);
    if (!cleaned || !cleaned.includes(".")) continue;

    const start = tokStart + peeled.offset;
    const charBefore = start > 0 ? message[start - 1] : "";
    const charAfter = start + cleaned.length < message.length ? message[start + cleaned.length] : "";
    if (!isValidBareCandidate(cleaned, charBefore, charAfter, tldSet)) continue;

    found.push({ start, url: cleaned });
  }

  found.sort((a, b) => a.start - b.start);
  const seen = new Set();
  const out = [];
  for (const item of found) {
    if (!seen.has(item.url)) {
      seen.add(item.url);
      out.push(item.url);
    }
  }
  return out;
}
