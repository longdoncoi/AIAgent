"""FastAPI HTTP microservice entrypoint for Parameter-Efficient Fine-Tuning (PEFT)."""

from __future__ import annotations

import asyncio
import hmac
import json
import re
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from ipaddress import IPv4Address, IPv4Network, IPv6Address, IPv6Network, ip_address, ip_network
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.types import ASGIApp, Message, Receive, Send
from starlette.types import Scope as ASGIScope

from src.agentic.PEFT.config import PEFTServiceSettings, load_settings
from src.agentic.PEFT.errors import (
    PEFTAuthenticationError,
    PEFTAuthorizationError,
    PEFTRateLimitError,
    PEFTServiceError,
)
from src.agentic.PEFT.observability import (
    REQUEST_ID_VAR,
    TENANT_ID_VAR,
    configure_logging,
    maybe_configure_otel,
    maybe_instrument_fastapi,
    shutdown_otel,
)
from src.agentic.PEFT.schemas import (
    AdapterRecord,
    AdapterStage,
    CreateTrainingJobRequest,
    EstimateRequest,
    EstimateResponse,
    ExportMergedModelRequest,
    JobRecord,
    JobStatus,
    MergeAdaptersRequest,
    MethodMetadata,
    PEFTCategory,
    PEFTMethod,
    PromoteAdapterRequest,
    RecommendMethodRequest,
    RecommendMethodResponse,
)
from src.agentic.PEFT.security import (
    PEFTAuthVerifier,
    PEFTPrincipal,
    Scope,
    SlidingWindowRateLimiter,
)
from src.agentic.PEFT.service import PEFTApplicationService

router = APIRouter()
_SAFE_REQUEST_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")
_ASCII_UINT_RE = re.compile(rb"^[0-9]+$")
_BODY_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH"})


def get_service(request: Request) -> PEFTApplicationService:
    svc: PEFTApplicationService = request.app.state.peft_service
    return svc


def get_verifier(request: Request) -> PEFTAuthVerifier:
    verifier: PEFTAuthVerifier = request.app.state.auth_verifier
    return verifier


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    return limiter


def get_pre_auth_limiter(request: Request) -> SlidingWindowRateLimiter:
    limiter: SlidingWindowRateLimiter = request.app.state.pre_auth_limiter
    return limiter


def _compile_trusted_proxies(
    entries: list[str],
) -> tuple[IPv4Network | IPv6Network, ...]:
    return tuple(ip_network(entry, strict=False) for entry in entries)


def _normalize_ip(ip_str: str) -> IPv4Address | IPv6Address | None:
    try:
        parsed = ip_address(ip_str)
    except ValueError:
        return None
    if isinstance(parsed, IPv6Address) and parsed.ipv4_mapped is not None:
        return parsed.ipv4_mapped
    return parsed


def _is_trusted_ip(ip_str: str, trusted_networks: tuple[IPv4Network | IPv6Network, ...]) -> bool:
    if not trusted_networks:
        return False
    parsed = _normalize_ip(ip_str)
    if parsed is None:
        return False
    return any(parsed in net for net in trusted_networks)


def _resolve_client_ip(
    scope: ASGIScope,
    trusted_networks: tuple[IPv4Network | IPv6Network, ...],
    forwarded_for_values: list[bytes],
) -> str:
    client = scope.get("client")
    peer = str(client[0]) if client and client[0] else "unknown"
    if not trusted_networks or not forwarded_for_values or not _is_trusted_ip(peer, trusted_networks):
        return peer
    # Walk X-Forwarded-For from right to left and return the first untrusted hop.
    hops: list[str] = []
    for raw in forwarded_for_values:
        decoded = raw.decode("latin-1")
        hops.extend(part.strip() for part in decoded.split(",") if part.strip())
    first_valid: str | None = None
    for hop in reversed(hops):
        parsed = _normalize_ip(hop)
        if parsed is None:
            continue
        if first_valid is None:
            first_valid = str(parsed)
        if not any(parsed in net for net in trusted_networks):
            return str(parsed)
    return first_valid or peer


def _client_ip(request: Request) -> str:
    resolved = getattr(request.state, "client_ip", None)
    if isinstance(resolved, str) and resolved:
        return resolved
    return request.client.host if request.client is not None and request.client.host else "unknown"


def get_principal(
    request: Request,
    verifier: Annotated[PEFTAuthVerifier, Depends(get_verifier)],
    service: Annotated[PEFTApplicationService, Depends(get_service)],
    limiter: Annotated[SlidingWindowRateLimiter, Depends(get_rate_limiter)],
    pre_auth_limiter: Annotated[SlidingWindowRateLimiter, Depends(get_pre_auth_limiter)],
    authorization: Annotated[str | None, Header()] = None,
) -> PEFTPrincipal:
    # Pre-auth IP rate limit normally runs in _RequestGuardMiddleware before body buffering;
    # keep this fallback for direct dependency invocations outside middleware.
    if not getattr(request.state, "pre_auth_checked", False):
        ip_allowed, ip_retry = pre_auth_limiter.check(f"ip:{_client_ip(request)}")
        if not ip_allowed:
            service.metrics.rate_limit_rejections.inc()
            raise PEFTRateLimitError(
                "Pre-authentication request rate limit exceeded.",
                retry_after_seconds=ip_retry,
            )
    try:
        principal = verifier.verify_bearer(authorization)
    except PEFTAuthenticationError:
        service.metrics.auth_failures.labels(kind="authentication").inc()
        raise
    request.state.tenant_id = principal.tenant_id
    TENANT_ID_VAR.set(principal.tenant_id)
    allowed, retry_after = limiter.check(f"{principal.tenant_id}:{principal.subject}")
    if not allowed:
        service.metrics.rate_limit_rejections.inc()
        raise PEFTRateLimitError(
            "Request rate limit exceeded.",
            retry_after_seconds=retry_after,
        )
    return principal


def _require_scope(scope: Scope) -> Callable[..., PEFTPrincipal]:
    def _dep(
        principal: Annotated[PEFTPrincipal, Depends(get_principal)],
        verifier: Annotated[PEFTAuthVerifier, Depends(get_verifier)],
        service: Annotated[PEFTApplicationService, Depends(get_service)],
    ) -> PEFTPrincipal:
        try:
            verifier.require_scope(principal, scope)
        except PEFTAuthorizationError:
            service.metrics.auth_failures.labels(kind="authorization").inc()
            raise
        return principal

    return _dep


ReadPrincipal = Annotated[PEFTPrincipal, Depends(_require_scope("peft:read"))]
TrainPrincipal = Annotated[PEFTPrincipal, Depends(_require_scope("peft:train"))]
MergePrincipal = Annotated[PEFTPrincipal, Depends(_require_scope("peft:merge"))]
AdminPrincipal = Annotated[PEFTPrincipal, Depends(_require_scope("peft:admin"))]
ServiceDep = Annotated[PEFTApplicationService, Depends(get_service)]


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(response: Response, service: ServiceDep) -> dict[str, object]:
    snap = await service.health_snapshot()
    if snap.get("status") != "ok":
        response.status_code = 503
    return snap


@router.get("/metrics")
async def metrics(
    request: Request,
    service: ServiceDep,
    pre_auth_limiter: Annotated[SlidingWindowRateLimiter, Depends(get_pre_auth_limiter)],
    authorization: Annotated[str | None, Header()] = None,
) -> Response:
    if not getattr(request.state, "pre_auth_checked", False):
        ip_allowed, ip_retry = pre_auth_limiter.check(f"metrics:{_client_ip(request)}")
        if not ip_allowed:
            service.metrics.rate_limit_rejections.inc()
            raise PEFTRateLimitError(
                "Metrics request rate limit exceeded.",
                retry_after_seconds=ip_retry,
            )
    token_secret = service.settings.auth.metrics_auth_token
    if service.settings.is_strict or token_secret is not None:
        if token_secret is None or not token_secret.get_secret_value().strip():
            service.metrics.auth_failures.labels(kind="metrics").inc()
            raise PEFTAuthenticationError("Metrics bearer token is not configured.")
        expected = f"Bearer {token_secret.get_secret_value()}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            service.metrics.auth_failures.labels(kind="metrics").inc()
            raise PEFTAuthenticationError("Invalid metrics bearer token.")
    payload = await asyncio.to_thread(generate_latest, service.metrics.registry)
    return Response(content=payload, media_type=CONTENT_TYPE_LATEST)


@router.get("/api/v1/methods", response_model=list[MethodMetadata])
async def api_list_methods(
    service: ServiceDep,
    _principal: ReadPrincipal,
    category: PEFTCategory | None = None,
) -> list[MethodMetadata]:
    return service.list_methods(category=category)


@router.get("/api/v1/methods/{method}", response_model=MethodMetadata)
async def api_get_method(
    method: PEFTMethod,
    service: ServiceDep,
    _principal: ReadPrincipal,
) -> MethodMetadata:
    return service.get_method(method)


@router.post("/api/v1/methods/recommend", response_model=RecommendMethodResponse)
async def api_recommend_method(
    body: RecommendMethodRequest,
    service: ServiceDep,
    _principal: ReadPrincipal,
) -> RecommendMethodResponse:
    return service.recommend(body)


@router.post("/api/v1/estimate", response_model=EstimateResponse)
async def api_estimate(
    body: EstimateRequest,
    service: ServiceDep,
    _principal: ReadPrincipal,
) -> EstimateResponse:
    return service.estimate(body)


@router.post("/api/v1/validate")
async def api_validate(
    body: CreateTrainingJobRequest,
    service: ServiceDep,
    principal: ReadPrincipal,
) -> dict[str, object]:
    summary, _, _ = await service.validate_job_request_async(body, principal=principal)
    return summary


@router.post("/api/v1/jobs", response_model=JobRecord, status_code=202)
async def api_create_job(
    body: CreateTrainingJobRequest,
    service: ServiceDep,
    principal: TrainPrincipal,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> JobRecord:
    return await service.submit_job(body, principal=principal, idempotency_key=idempotency_key)


@router.get("/api/v1/jobs", response_model=list[JobRecord])
async def api_list_jobs(
    service: ServiceDep,
    principal: ReadPrincipal,
    status: JobStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
) -> list[JobRecord]:
    return await service.registry.list_jobs(
        tenant_id=principal.tenant_id, status=status, limit=limit, offset=offset
    )


@router.get("/api/v1/jobs/{job_id}", response_model=JobRecord)
async def api_get_job(
    job_id: str,
    service: ServiceDep,
    principal: ReadPrincipal,
) -> JobRecord:
    return await service.registry.get_job(job_id, tenant_id=principal.tenant_id)


@router.post("/api/v1/jobs/{job_id}/cancel", response_model=JobRecord)
async def api_cancel_job(
    job_id: str,
    service: ServiceDep,
    principal: TrainPrincipal,
) -> JobRecord:
    return await service.orchestrator.request_cancel(job_id, tenant_id=principal.tenant_id)


@router.get("/api/v1/jobs/{job_id}/events")
async def api_job_events_sse(
    job_id: str,
    service: ServiceDep,
    principal: ReadPrincipal,
    after_seq: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    # Enforce tenant ownership before opening the stream.
    await service.registry.get_job(job_id, tenant_id=principal.tenant_id)

    async def event_gen() -> AsyncGenerator[str, None]:
        async for ev in service.orchestrator.subscribe(
            job_id, tenant_id=principal.tenant_id, after_seq=after_seq
        ):
            if ev is None:
                yield ": keepalive\n\n"
                continue
            payload = json.dumps(ev.model_dump(mode="json"), ensure_ascii=False)
            yield f"id: {ev.seq}\nevent: {ev.event_type}\ndata: {payload}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/v1/adapters", response_model=list[AdapterRecord])
async def api_list_adapters(
    service: ServiceDep,
    principal: ReadPrincipal,
    stage: AdapterStage | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
) -> list[AdapterRecord]:
    return await service.registry.list_adapters(
        tenant_id=principal.tenant_id, stage=stage, limit=limit, offset=offset
    )


@router.get("/api/v1/adapters/{adapter_id}", response_model=AdapterRecord)
async def api_get_adapter(
    adapter_id: str,
    service: ServiceDep,
    principal: ReadPrincipal,
) -> AdapterRecord:
    return await service.registry.get_adapter(adapter_id, tenant_id=principal.tenant_id)


@router.post("/api/v1/adapters/{adapter_id}/promote", response_model=AdapterRecord)
async def api_promote_adapter(
    adapter_id: str,
    body: PromoteAdapterRequest,
    service: ServiceDep,
    principal: AdminPrincipal,
) -> AdapterRecord:
    adapter = await service.registry.promote_adapter(
        adapter_id,
        tenant_id=principal.tenant_id,
        target_stage=body.stage,
        actor=principal.subject,
        reason=body.reason,
    )
    service.metrics.adapter_promotions.labels(stage=body.stage.value).inc()
    return adapter


@router.delete("/api/v1/adapters/{adapter_id}", status_code=204)
async def api_delete_adapter(
    adapter_id: str,
    service: ServiceDep,
    principal: AdminPrincipal,
) -> Response:
    await service.registry.delete_adapter(
        adapter_id, tenant_id=principal.tenant_id, actor=principal.subject
    )
    return Response(status_code=204)


@router.post("/api/v1/adapters/merge", response_model=AdapterRecord, status_code=201)
async def api_merge_adapters(
    body: MergeAdaptersRequest,
    service: ServiceDep,
    principal: MergePrincipal,
) -> AdapterRecord:
    return await service.merge_adapters(body, principal=principal)


@router.post("/api/v1/adapters/{adapter_id}/export", response_model=AdapterRecord)
async def api_export_adapter(
    adapter_id: str,
    body: ExportMergedModelRequest,
    service: ServiceDep,
    principal: MergePrincipal,
) -> AdapterRecord:
    return await service.export_adapter(adapter_id, body, principal=principal)


@router.get("/api/v1/audit")
async def api_list_audit(
    service: ServiceDep,
    principal: AdminPrincipal,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[dict[str, Any]]:
    return await service.registry.list_audit_events(tenant_id=principal.tenant_id, limit=limit)


def _scope_route_label(scope: ASGIScope) -> str:
    route = scope.get("route")
    template = getattr(route, "path", None)
    return template if isinstance(template, str) and template else "unmatched"


def _sanitize_request_id(raw: bytes | None) -> str:
    if raw is not None:
        decoded = raw.decode("latin-1").strip()
        if _SAFE_REQUEST_ID_RE.match(decoded):
            return decoded
    return uuid.uuid4().hex


def _problem_response(
    *,
    status_code: int,
    code: str,
    detail: str,
    request_id: str,
    instance: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        headers=headers,
        content={
            "type": f"https://agentic-platform.local/problems/peft/{code}",
            "title": code.replace("_", " ").title(),
            "status": status_code,
            "detail": detail,
            "instance": instance,
            "request_id": request_id,
        },
        media_type="application/problem+json",
    )


class _RequestGuardMiddleware:
    """Pure ASGI middleware enforcing request IDs, pre-auth limits, framing, body limits, headers, and metrics."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        cfg: PEFTServiceSettings,
        service: PEFTApplicationService,
        pre_auth_limiter: SlidingWindowRateLimiter,
    ) -> None:
        self.app = app
        self._cfg = cfg
        self._service = service
        self._pre_auth_limiter = pre_auth_limiter
        self._trusted_proxies = _compile_trusted_proxies(cfg.rate_limit.trusted_proxies)

    async def __call__(self, scope: ASGIScope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "/"))
        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers", ()))
        req_id_raw: bytes | None = None
        content_lengths: list[bytes] = []
        transfer_encodings: list[bytes] = []
        forwarded_for_values: list[bytes] = []
        for name, value in raw_headers:
            lower = name.lower()
            if lower == b"x-request-id" and req_id_raw is None:
                req_id_raw = value
            elif lower == b"content-length":
                content_lengths.append(value)
            elif lower == b"transfer-encoding":
                transfer_encodings.append(value)
            elif lower == b"x-forwarded-for":
                forwarded_for_values.append(value)

        req_id = _sanitize_request_id(req_id_raw)
        client_ip = _resolve_client_ip(scope, self._trusted_proxies, forwarded_for_values)
        state = scope.setdefault("state", {})
        state["request_id"] = req_id
        state["client_ip"] = client_ip
        tok = REQUEST_ID_VAR.set(req_id)
        tenant_tok = TENANT_ID_VAR.set("-")
        started = time.monotonic()
        status_code = 500

        sec_headers: list[tuple[bytes, bytes]] = [
            (b"x-request-id", req_id.encode("latin-1")),
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
            (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"),
        ]
        if self._cfg.is_strict:
            sec_headers.append(
                (b"strict-transport-security", b"max-age=63072000; includeSubDomains")
            )
        sec_keys = {k for k, _ in sec_headers}

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                existing = [
                    (k, v)
                    for k, v in message.get("headers", ())
                    if k.lower() not in sec_keys
                ]
                existing.extend(sec_headers)
                message = {**message, "headers": existing}
            await send(message)

        try:
            # Enforce pre-auth IP rate limit BEFORE reading/buffering any request body.
            # Exempt only GET/HEAD liveness/readiness probes (and CORS OPTIONS preflight).
            is_probe = path in {"/healthz", "/readyz"} and method in {"GET", "HEAD"}
            if not is_probe and method != "OPTIONS":
                bucket_prefix = "metrics" if path == "/metrics" else "ip"
                ip_allowed, ip_retry = self._pre_auth_limiter.check(f"{bucket_prefix}:{client_ip}")
                state["pre_auth_checked"] = True
                if not ip_allowed:
                    self._service.metrics.rate_limit_rejections.inc()
                    detail = (
                        "Metrics request rate limit exceeded."
                        if bucket_prefix == "metrics"
                        else "Pre-authentication request rate limit exceeded."
                    )
                    resp = _problem_response(
                        status_code=429,
                        code="rate_limit_exceeded",
                        detail=detail,
                        request_id=req_id,
                        instance=path,
                        headers={"Retry-After": str(ip_retry)},
                    )
                    await resp(scope, receive, send_wrapper)
                    return

            # RFC 9112 §6.3: reject ambiguous framing combining Content-Length and Transfer-Encoding.
            if content_lengths and transfer_encodings:
                resp = _problem_response(
                    status_code=400,
                    code="ambiguous_framing",
                    detail="Request must not include both Content-Length and Transfer-Encoding headers.",
                    request_id=req_id,
                    instance=path,
                )
                await resp(scope, receive, send_wrapper)
                return

            max_bytes = self._cfg.training.max_request_body_bytes
            if len(content_lengths) > 1:
                resp = _problem_response(
                    status_code=400,
                    code="invalid_content_length",
                    detail="Multiple Content-Length headers are not allowed.",
                    request_id=req_id,
                    instance=path,
                )
                await resp(scope, receive, send_wrapper)
                return

            if content_lengths:
                raw_len = content_lengths[0].strip()
                if not _ASCII_UINT_RE.match(raw_len):
                    resp = _problem_response(
                        status_code=400,
                        code="invalid_content_length",
                        detail="Content-Length must be a non-negative base-10 integer.",
                        request_id=req_id,
                        instance=path,
                    )
                    await resp(scope, receive, send_wrapper)
                    return
                parsed_len = int(raw_len)
                if parsed_len > max_bytes:
                    resp = _problem_response(
                        status_code=413,
                        code="payload_too_large",
                        detail="Request body exceeds configured limit.",
                        request_id=req_id,
                        instance=path,
                    )
                    await resp(scope, receive, send_wrapper)
                    return

            app_receive = receive
            if method in _BODY_METHODS:
                # Buffer strictly up to max_bytes BEFORE invoking FastAPI/auth so oversized
                # chunked or lying-Content-Length bodies always yield RFC 9457 413.
                body_chunks: list[bytes] = []
                received_bytes = 0
                while True:
                    msg = await receive()
                    msg_type = msg.get("type")
                    if msg_type == "http.disconnect":
                        return
                    if msg_type == "http.request":
                        chunk = msg.get("body", b"")
                        received_bytes += len(chunk)
                        if received_bytes > max_bytes:
                            resp = _problem_response(
                                status_code=413,
                                code="payload_too_large",
                                detail="Request body exceeds configured limit.",
                                request_id=req_id,
                                instance=path,
                            )
                            await resp(scope, receive, send_wrapper)
                            return
                        if chunk:
                            body_chunks.append(chunk)
                        if not msg.get("more_body", False):
                            break
                full_body = b"".join(body_chunks)
                sent_body = False

                async def replay_receive() -> Message:
                    nonlocal sent_body
                    if not sent_body:
                        sent_body = True
                        return {"type": "http.request", "body": full_body, "more_body": False}
                    return await receive()

                app_receive = replay_receive

            await self.app(scope, app_receive, send_wrapper)
        finally:
            self._service.metrics.http_request_duration.labels(
                method=method,
                route=_scope_route_label(scope),
                status=str(status_code),
            ).observe(time.monotonic() - started)
            TENANT_ID_VAR.reset(tenant_tok)
            REQUEST_ID_VAR.reset(tok)


def create_app(settings: PEFTServiceSettings | None = None) -> FastAPI:
    """Create and configure the standalone PEFT FastAPI microservice."""
    cfg = settings or load_settings()
    configure_logging(cfg.obs.log_level)
    otel_provider = maybe_configure_otel(cfg.obs)

    service = PEFTApplicationService(cfg)
    verifier = PEFTAuthVerifier(cfg)
    rate_limiter = SlidingWindowRateLimiter(cfg.rate_limit, max_requests=cfg.rate_limit.requests_per_minute)
    pre_auth_limiter = SlidingWindowRateLimiter(
        cfg.rate_limit, max_requests=cfg.rate_limit.pre_auth_requests_per_minute
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        app.state.peft_service = service
        app.state.auth_verifier = verifier
        app.state.rate_limiter = rate_limiter
        app.state.pre_auth_limiter = pre_auth_limiter
        await service.start()
        try:
            yield
        finally:
            await service.close()
            shutdown_otel(otel_provider)

    app = FastAPI(
        title="AIAgent PEFT Microservice",
        version=cfg.obs.service_version,
        description="Production Parameter-Efficient Fine-Tuning service (26 methods, SFT/DPO/ORPO/KTO/GRPO, merge & registry).",
        lifespan=lifespan,
        docs_url=None if cfg.is_strict else "/docs",
        redoc_url=None if cfg.is_strict else "/redoc",
        openapi_url=None if cfg.is_strict else "/openapi.json",
    )
    app.state.peft_service = service
    app.state.auth_verifier = verifier
    app.state.rate_limiter = rate_limiter
    app.state.pre_auth_limiter = pre_auth_limiter
    maybe_instrument_fastapi(app, cfg.obs)

    @app.exception_handler(PEFTServiceError)
    async def peft_error_handler(request: Request, exc: PEFTServiceError) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", ""))
        headers: dict[str, str] = {}
        if isinstance(exc, PEFTRateLimitError) and "retry_after_seconds" in exc.detail:
            headers["Retry-After"] = str(exc.detail["retry_after_seconds"])
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content=exc.to_problem(instance=str(request.url.path), request_id=req_id or None),
            media_type="application/problem+json",
        )

    # Pure ASGI request guard inside CORS so CORS headers wrap 400/413/429/401/403 responses.
    app.add_middleware(
        _RequestGuardMiddleware,
        cfg=cfg,
        service=service,
        pre_auth_limiter=pre_auth_limiter,
    )
    origins = cfg.auth.allowed_origins or (["*"] if not cfg.is_strict else [])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials="*" not in origins,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"] if cfg.is_strict else ["*"],
        allow_headers=(
            ["Authorization", "Content-Type", "Idempotency-Key", "X-Request-Id"]
            if cfg.is_strict
            else ["*"]
        ),
    )
    app.include_router(router)
    return app
