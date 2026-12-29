"""Aplikasi FastAPI TahanKlik."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import sklearn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import texts
from api.config import ROOT, Settings
from api.security import RateLimiter, SecurityASGIMiddleware, client_key, parse_trusted_proxies
from api.service import check_url, make_error_response, parse_check_payload
from src.hybrid import load_config, load_verified_model

WEB_DIR = ROOT / "web"
ALLOWED_WEB_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/extract.js": ("extract.js", "text/javascript; charset=utf-8"),
    "/tlds.js": ("tlds.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}
WEB_PATHS: frozenset[str] = frozenset(ALLOWED_WEB_FILES.keys())


def _load_startup_bundle(config: dict[str, Any], model_path_override: str | None) -> dict[str, Any]:
    expected_sha256 = config.get("model_sha256")
    if not expected_sha256:
        raise RuntimeError("Konfigurasi model tidak memuat SHA-256 yang wajib diperiksa.")
    rel = model_path_override or config.get("model_path")
    if not rel:
        raise RuntimeError("Lokasi file model belum diatur.")
    model_path = Path(rel)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    bundle = load_verified_model(model_path, expected_sha256=expected_sha256)
    if bundle.get("sklearn") != sklearn.__version__:
        raise RuntimeError("Versi scikit-learn tidak cocok dengan file model.")
    return bundle


def create_app(
    settings: Settings | None = None,
    config: dict[str, Any] | None = None,
    bundle: dict[str, Any] | None = None,
) -> FastAPI:
    cfg_settings = settings or Settings.from_env()
    trusted_proxies = parse_trusted_proxies(cfg_settings.trusted_proxies)
    limiter = RateLimiter(
        limit=cfg_settings.rate_limit_per_minute,
        window_seconds=60.0,
        max_clients=cfg_settings.rate_limit_max_clients,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if bundle is not None:
            app.state.config = config or load_config()
            app.state.bundle = bundle
            app.state.model_version = str(bundle.get("version", ""))
            app.state.ready = True
        else:
            loaded_cfg = config or load_config()
            loaded_bundle = _load_startup_bundle(loaded_cfg, cfg_settings.model_path)
            app.state.config = loaded_cfg
            app.state.bundle = loaded_bundle
            app.state.model_version = str(loaded_bundle.get("version", ""))
            app.state.ready = True
        try:
            yield
        finally:
            app.state.ready = False

    docs_kwargs: dict[str, Any] = (
        {"docs_url": "/docs", "redoc_url": "/redoc", "openapi_url": "/openapi.json"}
        if cfg_settings.enable_docs
        else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    )

    app = FastAPI(title="TahanKlik API", version="1.0.0", lifespan=lifespan, **docs_kwargs)
    app.state.ready = False
    app.state.bundle = None
    app.state.config = None
    app.state.model_version = ""
    app.state.limiter = limiter
    app.state.settings = cfg_settings

    # Security headers & hard body-size cap (outermost ASGI wrapper after CORS if configured).
    if cfg_settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg_settings.cors_origins),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type"],
            allow_credentials=False,
        )
    app.add_middleware(
        SecurityASGIMiddleware,
        max_body_bytes=cfg_settings.max_body_bytes,
        enable_docs=cfg_settings.enable_docs,
        web_paths=WEB_PATHS,
    )

    # Privacy: never echo user input, IP, or traceback on validation/HTTP/unexpected errors.
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError):
        body = make_error_response("format_tidak_valid", texts.API_ERRORS["bad_field"], app.state.model_version)
        return JSONResponse(status_code=422, content=body)

    @app.exception_handler(StarletteHTTPException)
    async def _http_handler(request: Request, exc: StarletteHTTPException):
        if exc.status_code == 404:
            code, msg = "tidak_ditemukan", texts.API_ERRORS["not_found"]
        elif exc.status_code == 405:
            code, msg = "metode_tidak_diizinkan", texts.API_ERRORS["method_not_allowed"]
        else:
            code, msg = "kesalahan_permintaan", texts.API_ERRORS["bad_json"]
        body = make_error_response(code, msg, app.state.model_version)
        return JSONResponse(status_code=exc.status_code, content=body)

    @app.exception_handler(Exception)
    async def _generic_handler(request: Request, exc: Exception):
        body = make_error_response("gangguan_layanan", texts.API_ERRORS["internal_error"], app.state.model_version)
        return JSONResponse(status_code=500, content=body)

    def _register_web_route(route_path: str, filename: str, media_type: str) -> None:
        target = (WEB_DIR / filename).resolve()
        if target.parent != WEB_DIR.resolve():
            raise RuntimeError("Path file web tidak valid.")

        async def _serve_file():
            if not target.is_file():
                body = make_error_response("tidak_ditemukan", texts.API_ERRORS["not_found"], app.state.model_version)
                return JSONResponse(status_code=404, content=body)
            return FileResponse(target, media_type=media_type)

        app.add_api_route(route_path, _serve_file, methods=["GET"], include_in_schema=False)

    for _route, (_fname, _mime) in ALLOWED_WEB_FILES.items():
        _register_web_route(_route, _fname, _mime)

    @app.get("/api/health")
    async def health():
        if not app.state.ready or app.state.bundle is None:
            return JSONResponse(status_code=503, content={"status": "belum_siap", "versi_model": None})
        return JSONResponse(
            status_code=200,
            content={"status": "siap", "versi_model": app.state.model_version},
        )

    @app.post("/api/check")
    async def check(request: Request):
        if not app.state.ready or app.state.bundle is None:
            body = make_error_response("layanan_belum_siap", texts.API_ERRORS["model_not_ready"], "")
            return JSONResponse(status_code=503, content=body)

        peer = request.client.host if request.client else None
        xff_lines = request.headers.getlist("x-forwarded-for")
        xff = ", ".join(xff_lines) if xff_lines else None
        key = client_key(peer, xff, trusted_proxies)
        allowed, retry_after = limiter.allow(key)
        if not allowed:
            body = make_error_response("batas_permintaan", texts.API_ERRORS["rate_limited"], app.state.model_version)
            return JSONResponse(
                status_code=429,
                content=body,
                headers={"Retry-After": str(retry_after)},
            )

        raw = await request.body()
        if len(raw) > cfg_settings.max_body_bytes:
            body = make_error_response("body_terlalu_besar", texts.API_ERRORS["body_too_large"], app.state.model_version)
            return JSONResponse(status_code=413, content=body)

        url, err_code, err_msg = parse_check_payload(raw, max_url_length=cfg_settings.max_url_length)
        if err_code is not None or url is None:
            body = make_error_response(err_code or "bad_json", err_msg or texts.API_ERRORS["bad_json"], app.state.model_version)
            return JSONResponse(status_code=422, content=body)

        try:
            status_code, resp = await anyio.to_thread.run_sync(
                check_url, url, app.state.bundle, app.state.config
            )
        except Exception:
            body = make_error_response("gangguan_layanan", texts.API_ERRORS["internal_error"], app.state.model_version)
            return JSONResponse(status_code=500, content=body)
        return JSONResponse(status_code=status_code, content=resp)

    return app


app = create_app()
