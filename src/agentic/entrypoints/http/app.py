"""FastAPI application factory with security headers, body cap, RFC 9457, and bounded metrics."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.agentic.application.container import AppContainer, build_container
from src.agentic.domain.config import Settings, load_settings
from src.agentic.domain.errors import DomainError
from src.agentic.entrypoints.http.routes import router
from src.agentic.infrastructure.observability.logging import REQUEST_ID_VAR, TENANT_ID_VAR
from src.agentic.infrastructure.observability.metrics import HTTP_REQUEST_DURATION
from src.agentic.infrastructure.redis.rate_limiter import resolve_client_ip

_MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB API limit


def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    template = getattr(route, "path", None)
    if isinstance(template, str) and template:
        return template
    return "unmatched"


def create_app(settings: Settings | None = None, *, container: AppContainer | None = None) -> FastAPI:
    cfg = settings or load_settings()
    app_container = container or build_container(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        app.state.container = app_container
        await app_container.start()
        try:
            yield
        finally:
            await app_container.close()

    app = FastAPI(
        title="AIAgent Platform v2",
        version="2.0.0",
        lifespan=lifespan,
        docs_url=None if cfg.is_strict else "/docs",
        redoc_url=None if cfg.is_strict else "/redoc",
        openapi_url=None if cfg.is_strict else "/openapi.json",
    )
    app.state.container = app_container

    @app.exception_handler(DomainError)
    async def domain_error_handler(request: Request, exc: DomainError) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", ""))
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_problem(instance=str(request.url.path), request_id=req_id or None),
            media_type="application/problem+json",
        )

    @app.middleware("http")
    async def request_context_and_rate_limit(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        req_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        request.state.request_id = req_id
        tok = REQUEST_ID_VAR.set(req_id)
        tenant_tok = TENANT_ID_VAR.set("-")
        started = time.monotonic()
        status_code = 500
        try:
            content_length = request.headers.get("content-length")
            if content_length:
                try:
                    if int(content_length) > _MAX_REQUEST_BODY_BYTES:
                        status_code = 413
                        return JSONResponse(
                            status_code=413,
                            content={
                                "type": "https://agentic-platform.local/problems/payload_too_large",
                                "title": "Payload Too Large",
                                "status": 413,
                                "detail": "Request body exceeds maximum allowed size.",
                                "request_id": req_id,
                            },
                            media_type="application/problem+json",
                        )
                except ValueError:
                    status_code = 400
                    return JSONResponse(
                        status_code=400,
                        content={"status": 400, "detail": "Invalid Content-Length header."},
                        media_type="application/problem+json",
                    )

            if (
                request.url.path not in {"/healthz", "/readyz", "/metrics"}
                and request.method != "OPTIONS"
                and app_container.rate_limiter is not None
            ):
                peer = request.client.host if request.client else "unknown"
                client_ip = resolve_client_ip(
                    peer,
                    request.headers.get("X-Forwarded-For"),
                    app_container.trusted_proxies,
                )
                user_key = client_ip
                auth_header = request.headers.get("Authorization")
                if auth_header and app_container.jwt_verifier is not None:
                    try:
                        principal = await app_container.jwt_verifier.verify_bearer(auth_header)
                        request.state.principal = principal
                        user_key = f"{principal.tenant_id}:{principal.subject}"
                        TENANT_ID_VAR.set(principal.tenant_id)
                    except DomainError as exc:
                        status_code = exc.status_code
                        return JSONResponse(
                            status_code=exc.status_code,
                            content=exc.to_problem(instance=str(request.url.path), request_id=req_id),
                            media_type="application/problem+json",
                        )
                rl = await app_container.rate_limiter.check_request(user_key=user_key, ip_key=client_ip)
                if not rl.allowed:
                    status_code = 429
                    return JSONResponse(
                        status_code=429,
                        headers={"Retry-After": str(int(max(1, rl.retry_after_seconds)))},
                        content={
                            "type": "https://agentic-platform.local/problems/rate_limit_exceeded",
                            "title": "Rate Limit Exceeded",
                            "status": 429,
                            "detail": rl.reason,
                            "request_id": req_id,
                        },
                        media_type="application/problem+json",
                    )

            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-Id"] = req_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
            if cfg.is_strict:
                response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
            return response
        finally:
            HTTP_REQUEST_DURATION.labels(
                method=request.method,
                route=_route_label(request),
                status=str(status_code),
            ).observe(time.monotonic() - started)
            TENANT_ID_VAR.reset(tenant_tok)
            REQUEST_ID_VAR.reset(tok)

    # CORS MUST be outermost so 401/429/503 carry Access-Control-* headers.
    origins = cfg.auth.allowed_origins or (["*"] if not cfg.is_strict else [])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials="*" not in origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


def main() -> None:
    import uvicorn

    cfg = load_settings()
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port)
