"""Peluncur resmi API TahanKlik: python -m api.

Selalu mematikan proxy_headers, access_log, dan server_header agar:
- X-Forwarded-For tidak pernah dipercaya diam-diam oleh uvicorn,
- alamat IP dan jalur permintaan tidak masuk ke log,
- header identitas server tidak dibocorkan.
"""
from __future__ import annotations

import uvicorn

from api.config import Settings


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        proxy_headers=False,
        access_log=False,
        server_header=False,
    )


if __name__ == "__main__":
    main()
