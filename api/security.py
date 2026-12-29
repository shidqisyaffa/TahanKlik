"""Keamanan API: pembatas laju per IP (IPv6 /64), proxy tepercaya, batas ukuran body, dan header."""
from __future__ import annotations

import ipaddress
import json
import math
import threading
import time
from collections import OrderedDict, deque
from typing import Iterable

from api import texts

IPNet = ipaddress.IPv4Network | ipaddress.IPv6Network
DOCS_PATHS = frozenset({"/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})
WEB_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
API_CSP = "default-src 'none'; frame-ancestors 'none'"


def parse_trusted_proxies(items: Iterable[str]) -> tuple[IPNet, ...]:
    nets: list[IPNet] = []
    for raw in items:
        s = raw.strip()
        if not s:
            continue
        nets.append(ipaddress.ip_network(s, strict=False))
    return tuple(nets)


def _normalize_ip(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_address(raw.strip())
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def ip_bucket_key(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    if ip.version == 6:
        return str(ipaddress.IPv6Network(f"{ip}/64", strict=False))
    return str(ip)


def client_key(
    client_host: str | None,
    x_forwarded_for: str | None,
    trusted_proxies: tuple[IPNet, ...],
) -> str:
    """Resolve rate-limit bucket key; honor X-Forwarded-For ONLY when peer is in trusted_proxies."""
    peer = _normalize_ip(client_host or "")
    if peer is None:
        return "unknown"
    if trusted_proxies and x_forwarded_for and any(peer in net for net in trusted_proxies):
        hops = [h.strip() for h in x_forwarded_for.split(",") if h.strip()]
        # Walk right-to-left: skip trusted proxies to find the first untrusted client IP.
        chosen = peer
        for hop in reversed(hops):
            parsed = _normalize_ip(hop)
            if parsed is None:
                continue
            chosen = parsed
            if not any(parsed in net for net in trusted_proxies):
                break
        return ip_bucket_key(chosen)
    return ip_bucket_key(peer)


class RateLimiter:
    """In-memory bounded sliding-window rate limiter keyed by IP (IPv6 grouped by /64)."""

    def __init__(self, limit: int = 30, window_seconds: float = 60.0, max_clients: int = 10_000) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self._lock = threading.Lock()
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._hits.get(key)
            if q is None:
                while len(self._hits) >= self.max_clients:
                    self._hits.popitem(last=False)
                q = deque()
                self._hits[key] = q
            else:
                self._hits.move_to_end(key)
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.limit:
                retry_after = max(1, int(math.ceil(q[0] + self.window_seconds - ts)))
                return False, retry_after
            q.append(ts)
            return True, 0


class BodyTooLargeError(Exception):
    """Raised before parsing when incoming body exceeds max_body_bytes."""


def security_headers(path: str, enable_docs: bool, web_paths: frozenset[str] = frozenset()) -> list[tuple[bytes, bytes]]:
    if path in web_paths:
        csp = WEB_CSP
    elif enable_docs and path in DOCS_PATHS:
        csp = "default-src 'self' https://cdn.jsdelivr.net; img-src 'self' data: https://fastapi.tiangolo.com; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; frame-ancestors 'none'"
    else:
        csp = API_CSP
    return [
        (b"cache-control", b"no-store"),
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"no-referrer"),
        (b"content-security-policy", csp.encode("ascii")),
    ]


class SecurityASGIMiddleware:
    """Pure ASGI middleware enforcing hard body cap on POST /api/check and response security headers."""

    def __init__(self, app, max_body_bytes: int, enable_docs: bool = False, web_paths: frozenset[str] = frozenset()) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.enable_docs = enable_docs
        self.web_paths = web_paths

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "").upper()
        extra_headers = security_headers(path, self.enable_docs, web_paths=self.web_paths)

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = [
                    (k, v) for k, v in message.get("headers", [])
                    if k.lower() not in (
                        b"cache-control",
                        b"x-content-type-options",
                        b"referrer-policy",
                        b"content-security-policy",
                    )
                ]
                raw_headers.extend(extra_headers)
                message = {**message, "headers": raw_headers}
            await send(message)

        # Reject oversized body early on POST /api/check (both Content-Length and streamed chunks).
        if method == "POST" and path == "/api/check":
            for k, v in scope.get("headers", []):
                if k.lower() == b"content-length":
                    try:
                        cl = int(v.decode("ascii").strip())
                    except ValueError:
                        cl = -1
                    if cl > self.max_body_bytes:
                        await self._send_413(send_with_headers)
                        return

            received = 0
            chunks: list[bytes] = []
            while True:
                msg = await receive()
                if msg["type"] == "http.disconnect":
                    return
                body = msg.get("body", b"")
                received += len(body)
                if received > self.max_body_bytes:
                    await self._send_413(send_with_headers)
                    return
                if body:
                    chunks.append(body)
                if not msg.get("more_body", False):
                    break

            full_body = b"".join(chunks)
            sent_once = False

            async def replay_receive():
                nonlocal sent_once
                if not sent_once:
                    sent_once = True
                    return {"type": "http.request", "body": full_body, "more_body": False}
                return {"type": "http.disconnect"}

            await self.app(scope, replay_receive, send_with_headers)
            return

        await self.app(scope, receive, send_with_headers)

    @staticmethod
    async def _send_413(send) -> None:
        payload = json.dumps(
            {
                "tingkat": "tidak_dapat_diperiksa",
                "judul": texts.TIER_TEXTS["tidak_dapat_diperiksa"]["judul"],
                "ringkasan": texts.API_ERRORS["body_too_large"],
                "alasan": [
                    {
                        "kode": "body_terlalu_besar",
                        "kekuatan": "info",
                        "teks": texts.API_ERRORS["body_too_large"],
                    }
                ],
                "saran": list(texts.TIER_TEXTS["tidak_dapat_diperiksa"]["saran"]),
                "alamat": {"host": "", "domain_utama": "", "tampilan_aman": ""},
                "situs_resmi": None,
                "versi_model": "",
            },
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload, "more_body": False})
