import { extractLinks } from "./extract.js";

const MAX_LINKS_PER_CHECK = 5;
const REQUEST_TIMEOUT_MS = 10_000;
const SEVERITY_ORDER = {
  tinggi: 0,
  sedang: 1,
  tidak_dapat_diperiksa: 2,
  gagal: 2,
  rendah: 3,
};
const LABEL_BY_TIER = {
  tinggi: "Risiko tinggi",
  sedang: "Perlu diperiksa",
  rendah: "Tidak ada tanda bahaya yang jelas",
  tidak_dapat_diperiksa: "Tidak dapat diperiksa",
  gagal: "Gagal diperiksa",
};
const SVG_NS = "http://www.w3.org/2000/svg";

// Ikon SVG dibangun lewat createElementNS (tanpa request jaringan) agar tetap muncul saat offline.
function makeVerdictIcon(tier) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 32 32");
  svg.setAttribute("width", "32");
  svg.setAttribute("height", "32");
  svg.setAttribute("fill", "none");
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("verdict-icon");

  const add = (tag, attrs) => {
    const n = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    svg.append(n);
  };

  if (tier === "tinggi") {
    add("path", { d: "M16 3L3 27h26L16 3Z", fill: "#b91c1c" });
    add("path", { d: "M16 12v7", stroke: "#ffffff", "stroke-width": "2.8", "stroke-linecap": "round" });
    add("circle", { cx: "16", cy: "23", r: "1.6", fill: "#ffffff" });
  } else if (tier === "sedang") {
    add("circle", { cx: "16", cy: "16", r: "13", fill: "#b45309" });
    add("path", { d: "M16 9.5v8", stroke: "#ffffff", "stroke-width": "2.8", "stroke-linecap": "round" });
    add("circle", { cx: "16", cy: "22.5", r: "1.6", fill: "#ffffff" });
  } else if (tier === "rendah") {
    add("circle", { cx: "16", cy: "16", r: "13", fill: "#1d4ed8" });
    add("circle", { cx: "16", cy: "10", r: "1.8", fill: "#ffffff" });
    add("path", { d: "M16 14.5v8.2", stroke: "#ffffff", "stroke-width": "2.8", "stroke-linecap": "round" });
  } else {
    add("circle", { cx: "16", cy: "16", r: "13", fill: "#4b5563" });
    add("path", { d: "M13 12.5a3 3 0 1 1 5.2 2c-.9.9-2.2 1.4-2.2 3", stroke: "#ffffff", "stroke-width": "2.6", "stroke-linecap": "round" });
    add("circle", { cx: "16", cy: "22.5", r: "1.6", fill: "#ffffff" });
  }
  return svg;
}

const form = document.getElementById("check-form");
const input = document.getElementById("message-input");
const inputError = document.getElementById("input-error");
const submitBtn = document.getElementById("submit-btn");
const resultArea = document.getElementById("result-area");
const exampleButtons = document.querySelectorAll("[data-example]");

let isSubmitting = false;
let checkSeq = 0;

function clearResult() {
  resultArea.hidden = true;
  resultArea.replaceChildren();
}

function clearInputError() {
  inputError.hidden = true;
  inputError.textContent = "";
}

function showInputError(msg) {
  inputError.textContent = msg;
  inputError.hidden = false;
  input.focus();
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clearAndShowResult(node, focusHeading = true) {
  resultArea.replaceChildren(node);
  resultArea.hidden = false;
  if (focusHeading) {
    const heading = node.querySelector(".result-heading");
    if (heading) {
      heading.setAttribute("tabindex", "-1");
      heading.focus();
    }
  }
}

function renderSimpleMessage(title, text) {
  const card = el("article", "card card-unknown");
  card.setAttribute("role", "status");

  const row = el("div", "verdict-row");
  row.append(makeVerdictIcon("unknown"), el("h2", "result-heading", title));

  card.append(row, el("p", "summary", text));
  card.append(makeResetButton());
  clearAndShowResult(card);
}

function makeResetButton() {
  const btn = el("button", "btn-secondary", "Periksa link lain");
  btn.type = "button";
  btn.addEventListener("click", () => {
    input.value = "";
    clearInputError();
    clearResult();
    input.focus();
  });
  return btn;
}

function buildAddressElement(alamat, fallbackUrl) {
  const box = el("div", "address-box");
  box.append(el("p", "address-label", "Alamat yang diperiksa"));

  const hostLine = el("p", "address-text");
  const host = alamat && alamat.host ? alamat.host : "";
  const dom = alamat && alamat.domain_utama ? alamat.domain_utama : "";
  if (host && dom && host.toLowerCase().endsWith(dom.toLowerCase())) {
    const prefix = host.slice(0, host.length - dom.length);
    if (prefix) hostLine.append(document.createTextNode(prefix));
    hostLine.append(el("strong", "address-domain", dom));
  } else if (host) {
    hostLine.textContent = host;
  } else {
    hostLine.textContent = fallbackUrl;
  }
  box.append(hostLine);

  const safeText = alamat && alamat.tampilan_aman ? alamat.tampilan_aman : "";
  if (safeText) {
    const details = el("details", "full-address-details");
    details.append(el("summary", "", "Lihat alamat lengkap"));
    details.append(el("span", "safe-url", safeText));
    box.append(details);
  }
  return box;
}

function appendReasons(container, alasanList) {
  if (!Array.isArray(alasanList) || alasanList.length === 0) return;
  container.append(el("h3", "section-title", "Kenapa?"));

  const mainList = el("ul", "plain-list");
  for (const item of alasanList.slice(0, 3)) {
    mainList.append(el("li", "", item.teks));
  }
  container.append(mainList);

  if (alasanList.length > 3) {
    const details = el("details", "extra-reasons");
    details.append(el("summary", "", "Lihat alasan lain"));
    const extraList = el("ul", "plain-list");
    for (const item of alasanList.slice(3)) {
      extraList.append(el("li", "", item.teks));
    }
    details.append(extraList);
    container.append(details);
  }
}

function buildResultCard(entry, extraNotices) {
  const tier = entry.data ? entry.data.tingkat : "gagal";
  const cssTier = ["tinggi", "sedang", "rendah", "tidak_dapat_diperiksa"].includes(tier) ? tier : "unknown";
  const card = el("article", `card card-${cssTier}`);
  card.setAttribute("role", "status");

  const row = el("div", "verdict-row");
  const title = entry.data ? entry.data.judul : entry.errorTitle;
  row.append(makeVerdictIcon(tier), el("h2", "result-heading", title));
  card.append(row);

  const summary = entry.data ? entry.data.ringkasan : entry.errorText;
  card.append(el("p", "summary", summary));

  for (const notice of extraNotices) {
    card.append(el("p", "notice", notice));
  }

  if (entry.data && (entry.data.alamat.host || entry.data.alamat.tampilan_aman)) {
    const addr = buildAddressElement(entry.data.alamat, entry.url);
    if (entry.data.situs_resmi) {
      const sr = entry.data.situs_resmi;
      addr.append(el("p", "official-note", `Situs resmi ${sr.merek}: ${sr.domain}`));
    }
    card.append(addr);
  }

  if (entry.data) {
    appendReasons(card, entry.data.alasan);
    if (Array.isArray(entry.data.saran) && entry.data.saran.length > 0) {
      card.append(el("h3", "section-title", "Yang sebaiknya dilakukan"));
      const adviceList = el("ul", "plain-list");
      for (const line of entry.data.saran) {
        adviceList.append(el("li", "", line));
      }
      card.append(adviceList);
    }
  }

  return card;
}

function buildOtherLinksList(entries) {
  const wrap = el("div", "other-links");
  wrap.append(el("h3", "section-title", "Link lain di pesan ini"));
  for (const entry of entries) {
    const tier = entry.data ? entry.data.tingkat : "gagal";
    const label = LABEL_BY_TIER[tier] || "Gagal diperiksa";
    const shownHost =
      entry.data && entry.data.alamat && entry.data.alamat.host
        ? entry.data.alamat.host
        : entry.url;
    const item = el("details", "other-link-item");
    item.append(el("summary", "", `${label} — ${shownHost}`));

    const body = el("div", "other-link-body");
    body.append(el("p", "", entry.data ? entry.data.ringkasan : entry.errorText));
    if (entry.data && entry.data.situs_resmi) {
      const sr = entry.data.situs_resmi;
      body.append(el("p", "official-note", `Situs resmi ${sr.merek}: ${sr.domain}`));
    }
    if (entry.data && Array.isArray(entry.data.alasan) && entry.data.alasan.length > 0) {
      const ul = el("ul", "plain-list");
      for (const r of entry.data.alasan.slice(0, 3)) {
        ul.append(el("li", "", r.teks));
      }
      body.append(ul);
    }
    item.append(body);
    wrap.append(item);
  }
  return wrap;
}

async function checkSingleLink(url) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const resp = await fetch("/api/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
      signal: controller.signal,
    });
    if (resp.status === 429) {
      const retryRaw = resp.headers.get("Retry-After");
      const retrySec = retryRaw && /^\d+$/.test(retryRaw.trim()) ? retryRaw.trim() : "beberapa";
      return {
        url,
        failed: true,
        errorTitle: "Terlalu banyak pemeriksaan",
        errorText: `Anda memeriksa terlalu cepat. Tunggu sekitar ${retrySec} detik lalu coba lagi.`,
      };
    }
    if (resp.status >= 500) {
      return {
        url,
        failed: true,
        errorTitle: "Layanan sedang bermasalah",
        errorText: "Maaf, layanan sedang mengalami gangguan. Coba lagi beberapa saat lagi. Jangan buka link sebelum yakin.",
      };
    }
    let data = null;
    try {
      data = await resp.json();
    } catch {
      data = null;
    }
    if (!data || typeof data.tingkat !== "string") {
      return {
        url,
        failed: true,
        errorTitle: "Gagal memeriksa link",
        errorText: "Balasan layanan tidak bisa dibaca. Coba lagi beberapa saat lagi.",
      };
    }
    return { url, failed: false, data };
  } catch (err) {
    if (err && err.name === "AbortError") {
      return {
        url,
        failed: true,
        errorTitle: "Waktu pemeriksaan habis",
        errorText: "Pemeriksaan terlalu lama (lebih dari 10 detik). Periksa sambungan internet Anda lalu coba lagi.",
      };
    }
    return {
      url,
      failed: true,
      errorTitle: "Tidak ada sambungan internet",
      errorText: "TahanKlik tidak bisa terhubung ke layanan. Periksa internet Anda lalu coba lagi.",
    };
  } finally {
    clearTimeout(timer);
  }
}

async function handleCheck(rawText) {
  if (isSubmitting) return;
  clearInputError();
  clearResult();

  if (!rawText || !rawText.trim()) {
    showInputError("Tempel pesan atau link dulu.");
    return;
  }

  const allLinks = extractLinks(rawText);
  if (allLinks.length === 0) {
    renderSimpleMessage(
      "Tidak ada link ditemukan",
      "Tidak ada link di pesan ini. Jika pesannya berisi file .apk, jangan dipasang."
    );
    return;
  }

  isSubmitting = true;
  checkSeq += 1;
  const mySeq = checkSeq;
  submitBtn.disabled = true;
  submitBtn.textContent = "Sedang memeriksa…";
  for (const btn of exampleButtons) btn.disabled = true;

  try {
    const toCheck = allLinks.slice(0, MAX_LINKS_PER_CHECK);
    const skippedCount = allLinks.length - toCheck.length;
    const entries = await Promise.all(toCheck.map((u) => checkSingleLink(u)));

    // Bila isi kotak teks berubah selama pemeriksaan berjalan, buang hasil lama.
    if (mySeq !== checkSeq) {
      return;
    }

    entries.sort((a, b) => {
      const ta = a.data ? a.data.tingkat : "gagal";
      const tb = b.data ? b.data.tingkat : "gagal";
      return (SEVERITY_ORDER[ta] ?? 2) - (SEVERITY_ORDER[tb] ?? 2);
    });

    const failedCount = entries.filter((e) => e.failed).length;
    const notices = [];
    if (skippedCount > 0) {
      notices.push(`Hanya 5 link pertama yang diperiksa. Ada ${skippedCount} link lain di pesan ini yang belum diperiksa.`);
    }
    if (failedCount > 0 && failedCount < entries.length) {
      notices.push(`Sebagian link gagal diperiksa (${failedCount} dari ${entries.length}). Coba periksa ulang nanti.`);
    }

    const wrapper = el("div", "");
    const primaryCard = buildResultCard(entries[0], notices);
    if (entries.length > 1) {
      primaryCard.append(buildOtherLinksList(entries.slice(1)));
    }
    primaryCard.append(makeResetButton());
    wrapper.append(primaryCard);
    clearAndShowResult(wrapper);
  } finally {
    isSubmitting = false;
    submitBtn.disabled = false;
    submitBtn.textContent = "Periksa link";
    for (const btn of exampleButtons) btn.disabled = false;
  }
}

input.addEventListener("input", () => {
  checkSeq += 1;
  clearInputError();
  clearResult();
});

form.addEventListener("submit", (ev) => {
  ev.preventDefault();
  handleCheck(input.value);
});

for (const btn of exampleButtons) {
  btn.addEventListener("click", () => {
    const ex = btn.getAttribute("data-example") || "";
    input.value = ex;
    handleCheck(ex);
  });
}
