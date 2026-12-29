"""Konfigurasi API TahanKlik dari variabel lingkungan."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "ya", "on")


def _parse_csv(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _parse_pos_int(raw: str | None, default: int) -> int:
    if raw is None or raw.strip() == "":
        return default
    val = int(raw.strip())
    if val <= 0:
        raise ValueError("Nilai konfigurasi harus bilangan bulat positif.")
    return val


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    enable_docs: bool = False
    cors_origins: tuple[str, ...] = ()
    trusted_proxies: tuple[str, ...] = ()
    rate_limit_per_minute: int = 30
    rate_limit_max_clients: int = 10_000
    max_body_bytes: int = 16_384
    max_url_length: int = 4_096
    model_path: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        port = _parse_pos_int(os.getenv("TAHANKLIK_PORT"), 8000)
        if port > 65_535:
            raise ValueError("Nomor port tidak valid.")
        return cls(
            host=(os.getenv("TAHANKLIK_HOST") or "127.0.0.1").strip() or "127.0.0.1",
            port=port,
            enable_docs=_parse_bool(os.getenv("TAHANKLIK_ENABLE_DOCS"), False),
            cors_origins=_parse_csv(os.getenv("TAHANKLIK_CORS_ORIGINS")),
            trusted_proxies=_parse_csv(os.getenv("TAHANKLIK_TRUSTED_PROXIES")),
            rate_limit_per_minute=_parse_pos_int(os.getenv("TAHANKLIK_RATE_LIMIT_PER_MINUTE"), 30),
            rate_limit_max_clients=_parse_pos_int(os.getenv("TAHANKLIK_RATE_LIMIT_MAX_CLIENTS"), 10_000),
            max_body_bytes=_parse_pos_int(os.getenv("TAHANKLIK_MAX_BODY_BYTES"), 16_384),
            max_url_length=_parse_pos_int(os.getenv("TAHANKLIK_MAX_URL_LENGTH"), 4_096),
            model_path=(os.getenv("TAHANKLIK_MODEL_PATH") or "").strip() or None,
        )
