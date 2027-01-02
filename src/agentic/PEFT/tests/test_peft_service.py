"""Unit, security, API, and 26-method mocked-library contract tests for the PEFT microservice."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
import types
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from src.agentic.PEFT.app import create_app
from src.agentic.PEFT.catalog import METHOD_CATALOG, list_methods, recommend_method
from src.agentic.PEFT.config import (
    AuthSettings,
    PEFTServiceSettings,
    RateLimitSettings,
    StorageSettings,
    TrainingSettings,
)
from src.agentic.PEFT.dataset import validate_and_summarize_dataset
from src.agentic.PEFT.errors import PEFTSecurityError, PEFTValidationError
from src.agentic.PEFT.estimator import estimate_resources
from src.agentic.PEFT.factory import build_peft_config, validate_config_compatibility
from src.agentic.PEFT.registry import PEFTRegistry, compute_directory_manifest
from src.agentic.PEFT.schemas import (
    AdapterRecord,
    BOFTConfigSpec,
    CreateTrainingJobRequest,
    DatasetSpec,
    EstimateRequest,
    ExportMergedModelRequest,
    JobRecord,
    JobStatus,
    LoftQConfigSpec,
    LoRAConfigSpec,
    MergeAdaptersRequest,
    MiSSConfigSpec,
    OFTConfigSpec,
    OptimizerHyperparams,
    PEFTMethod,
    PolyConfigSpec,
    PrecisionDtype,
    PromptTuningConfigSpec,
    QLoRAConfigSpec,
    QuantizationConfig,
    RecommendMethodRequest,
    RoAdConfigSpec,
    TaskKind,
    TrainingObjective,
    XLoRAConfigSpec,
)
from src.agentic.PEFT.security import (
    PEFTAuthVerifier,
    safe_resolve_under,
    validate_external_adapter_reference,
    validate_model_reference,
)


def _dev_settings(tmp_path: Path, **overrides: Any) -> PEFTServiceSettings:
    return PEFTServiceSettings(
        environment="test",
        auth=AuthSettings(
            require_auth=True,
            api_keys={
                "admin-key": ["peft:admin"],
                "read-key": ["peft:read"],
                "train-key": ["peft:read", "peft:train"],
            },
            metrics_auth_token=SecretStr("metrics-secret"),
        ),
        storage=StorageSettings(backend="sqlite", root_dir=tmp_path / "peft"),
        training=TrainingSettings(
            allow_simulated_fallback=True,
            max_concurrent_jobs=1,
            heartbeat_interval_seconds=1.0,
        ),
        **overrides,
    )


def _install_fake_peft(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    calls: dict[str, list[dict[str, Any]]] = {}

    class _Recorder:
        def __init__(self, cls_name: str, **kwargs: Any) -> None:
            calls.setdefault(cls_name, []).append(kwargs)
            self.cls_name = cls_name
            self.kwargs = kwargs

    fake_peft = types.ModuleType("peft")
    fake_peft.TaskType = types.SimpleNamespace(  # type: ignore[attr-defined]
        CAUSAL_LM="CAUSAL_LM",
        SEQ_2_SEQ_LM="SEQ_2_SEQ_LM",
        SEQ_CLS="SEQ_CLS",
        TOKEN_CLS="TOKEN_CLS",
        QUESTION_ANS="QUESTION_ANS",
        FEATURE_EXTRACTION="FEATURE_EXTRACTION",
    )
    fake_peft.PromptTuningInit = types.SimpleNamespace(RANDOM="RANDOM", TEXT="TEXT")  # type: ignore[attr-defined]

    def _make_cls(name: str, allowed: set[str] | None = None) -> Any:
        def _ctor(**kwargs: Any) -> _Recorder:
            if allowed is not None:
                extra = set(kwargs.keys()) - allowed
                if extra:
                    raise TypeError(f"{name} got unexpected keyword arguments: {sorted(extra)}")
            return _Recorder(name, **kwargs)

        return _ctor

    for name in (
        "LoraConfig",
        "LoftQConfig",
        "EvaConfig",
        "CordaConfig",
        "AdaLoraConfig",
        "LoHaConfig",
        "LoKrConfig",
        "VeraConfig",
        "RandLoraConfig",
        "VBLoRAConfig",
        "MissConfig",
        "FourierFTConfig",
        "OFTConfig",
        "BOFTConfig",
        "IA3Config",
        "PromptTuningConfig",
        "PrefixTuningConfig",
        "PromptEncoderConfig",
        "XLoraConfig",
    ):
        setattr(fake_peft, name, _make_cls(name))

    # Enforce strict kwarg contracts matching upstream peft >= 0.22.
    fake_peft.RoadConfig = _make_cls(  # type: ignore[attr-defined]
        "RoadConfig",
        {"task_type", "inference_mode", "target_modules", "modules_to_save", "variant", "group_size", "init_weights"},
    )
    fake_peft.PolyConfig = _make_cls(  # type: ignore[attr-defined]
        "PolyConfig",
        {"task_type", "inference_mode", "target_modules", "exclude_modules", "modules_to_save", "r", "poly_type", "n_tasks", "n_skills", "n_splits", "init_weights"},
    )
    fake_peft.LNTuningConfig = _make_cls(  # type: ignore[attr-defined]
        "LNTuningConfig",
        {"task_type", "inference_mode", "target_modules", "exclude_modules", "modules_to_save"},
    )

    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    orig_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None) -> Any:
        if name == "peft":
            return object()
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    return calls


def test_catalog_covers_all_enum_methods_and_dora_not_mergeable() -> None:
    assert set(METHOD_CATALOG.keys()) == set(PEFTMethod)
    assert len(list_methods()) == len(PEFTMethod)
    assert METHOD_CATALOG[PEFTMethod.DORA].supports_adapter_merging is False
    assert METHOD_CATALOG[PEFTMethod.LNTUNING].peft_config_class == "LNTuningConfig"


def test_factory_builds_all_26_methods_with_valid_peft_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_peft(monkeypatch)
    for method, meta in METHOD_CATALOG.items():
        raw_cfg = dict(meta.default_config)
        if method == PEFTMethod.XLORA:
            raw_cfg["adapters"] = {"a1": "adp_0123456789abcdef"}
        req = CreateTrainingJobRequest.model_validate(
            {
                "name": f"test-{method.value}",
                "base_model": "Qwen/Qwen2.5-7B-Instruct",
                "peft_config": raw_cfg,
                "dataset": {
                    "source_type": "inline",
                    "path_or_id": "inline",
                    "inline_records": [{"text": "hello"}],
                },
            }
        )
        built = build_peft_config(req.peft_config, task_type=TaskKind.CAUSAL_LM, base_model=req.base_model)
        assert built is not None
        if method == PEFTMethod.LNTUNING:
            assert built.cls_name == "LNTuningConfig"
        if method == PEFTMethod.PROMPT_TUNING:
            assert built.kwargs["tokenizer_name_or_path"] == "Qwen/Qwen2.5-7B-Instruct"
    assert "LNTuningConfig" in calls
    assert "MissConfig" in calls
    assert "RoadConfig" in calls
    assert "PolyConfig" in calls


def test_schema_and_compat_invariants() -> None:
    with pytest.raises(ValidationError):
        MiSSConfigSpec(r=64, init_weights="mini", mini_r=None)
    assert MiSSConfigSpec(r=64, init_weights="mini", mini_r=16, bias="MiSS_only").bias == "MiSS_only"
    with pytest.raises(ValidationError):
        MiSSConfigSpec(r=64, bias="miss_only")  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="mutually exclusive"):
        OFTConfigSpec(r=8, oft_block_size=32)
    with pytest.raises(ValidationError, match="mutually exclusive"):
        BOFTConfigSpec(boft_block_size=4, boft_block_num=8)
    with pytest.raises(ValidationError, match="quantizes the base model internally"):
        LoftQConfigSpec(quantization=QuantizationConfig())

    limits = TrainingSettings()
    with pytest.raises(PEFTValidationError, match="RoadConfig"):
        validate_config_compatibility(
            RoAdConfigSpec(exclude_modules=["lm_head"]),
            objective=TrainingObjective.SFT,
            task_type=TaskKind.CAUSAL_LM,
            hyperparams=OptimizerHyperparams(),
            limits=limits,
        )
    with pytest.raises(PEFTValidationError, match="PolyConfig"):
        validate_config_compatibility(
            PolyConfigSpec(layers_to_transform=[0]),
            objective=TrainingObjective.SFT,
            task_type=TaskKind.CAUSAL_LM,
            hyperparams=OptimizerHyperparams(),
            limits=limits,
        )
    with pytest.raises(PEFTValidationError, match="dedicated method='eva'"):
        validate_config_compatibility(
            LoRAConfigSpec(init_lora_weights="eva"),
            objective=TrainingObjective.SFT,
            task_type=TaskKind.CAUSAL_LM,
            hyperparams=OptimizerHyperparams(),
            limits=limits,
        )


def test_qlora_uses_less_vram_than_lora_and_recommender_works() -> None:
    lora = estimate_resources(EstimateRequest(model_params_billions=7.0, peft_config=LoRAConfigSpec()))
    qlora = estimate_resources(EstimateRequest(model_params_billions=7.0, peft_config=QLoRAConfigSpec()))
    assert qlora.base_weights_vram_gb < lora.base_weights_vram_gb
    assert qlora.estimated_total_vram_gb < lora.estimated_total_vram_gb
    rec = recommend_method(
        RecommendMethodRequest(model_params_billions=14.0, gpu_vram_gb=24.0, priority="quality")
    )
    assert rec.recommended_method == PEFTMethod.QLORA


def test_strict_environment_and_supply_chain_guards(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        PEFTServiceSettings(environment="production")

    root = tmp_path / "datasets"
    root.mkdir()
    with pytest.raises(PEFTSecurityError, match="escapes"):
        safe_resolve_under(root, "../../etc/passwd")

    strict_like = PEFTServiceSettings(
        environment="development",
        training=TrainingSettings(require_pinned_revision=True, allowed_model_prefixes=["Qwen/"]),
    )
    with pytest.raises(PEFTSecurityError, match="40-char"):
        validate_model_reference("Qwen/Qwen2.5-7B-Instruct", "main", strict_like)
    with pytest.raises(PEFTSecurityError, match="allowed_model_prefixes"):
        validate_external_adapter_reference("evil/adapter", "a" * 40, strict_like)
    with pytest.raises(PEFTSecurityError, match="40-char"):
        validate_external_adapter_reference("Qwen/lora-adapter", "main", strict_like)

    # Strict JWT requires tenant_id/org_id claim and enforces revoked_jtis.
    secret = "super-secret-hs256-key-at-least-32-bytes"
    cfg = PEFTServiceSettings(
        environment="test",
        auth=AuthSettings(
            require_auth=True,
            jwt_secret_key=SecretStr(secret),
            jwt_algorithm="HS256",
            jwt_allowed_algorithms=["HS256"],
            revoked_jtis=["bad-jti"],
        ),
    )
    verifier = PEFTAuthVerifier(cfg)
    now = int(time.time())
    revoked_tok = jwt.encode(
        {"sub": "u1", "iat": now, "exp": now + 60, "iss": "agentic-platform", "aud": "peft-service", "jti": "bad-jti", "tenant_id": "acme"},
        secret,
        algorithm="HS256",
    )
    with pytest.raises(Exception, match="revoked"):
        verifier.verify_bearer(f"Bearer {revoked_tok}")


def test_dataset_validation_and_symlink_manifest_guard(tmp_path: Path) -> None:
    cfg = _dev_settings(tmp_path)
    with pytest.raises(PEFTValidationError, match="incompatible"):
        validate_and_summarize_dataset(
            DatasetSpec(
                source_type="inline",
                path_or_id="pref",
                inline_records=[{"prompt": "p", "chosen": "a", "rejected": "b"}],
            ),
            TrainingObjective.SFT,
            cfg,
        )
    with pytest.raises(PEFTValidationError, match="label"):
        validate_and_summarize_dataset(
            DatasetSpec(
                source_type="inline",
                path_or_id="cls",
                inline_records=[{"text": "hello"}],
            ),
            TrainingObjective.CLASSIFICATION,
            cfg,
        )

    art = tmp_path / "art"
    art.mkdir()
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("nope", encoding="utf-8")
    link = art / "leak.txt"
    try:
        link.symlink_to(secret_file)
    except OSError:
        return  # Windows without symlink privilege
    with pytest.raises(PEFTSecurityError, match="Symlink"):
        compute_directory_manifest(art)


def test_registry_orphan_recovery(tmp_path: Path) -> None:
    cfg = _dev_settings(tmp_path)

    async def _run() -> None:
        reg = PEFTRegistry(cfg)
        await reg.start()
        job = JobRecord(
            job_id="job_orphan1",
            tenant_id="acme",
            created_by="u1",
            name="orphan",
            base_model="Qwen/Qwen2.5-7B-Instruct",
            task_type=TaskKind.CAUSAL_LM,
            objective=TrainingObjective.SFT,
            method=PEFTMethod.LORA,
            peft_config={},
            dataset={},
            hyperparams={},
            status=JobStatus.RUNNING,
        )
        await reg.save_job(job)
        await reg.close()

        reg2 = PEFTRegistry(cfg)
        recovered = await reg2.start()
        assert recovered == 1
        after = await reg2.get_job("job_orphan1", tenant_id="acme")
        assert after.status == JobStatus.INTERRUPTED
        await reg2.close()

    asyncio.run(_run())


def test_api_lifecycle_audit_rate_limit_and_security(tmp_path: Path) -> None:
    app = create_app(_dev_settings(tmp_path))
    admin_hdr = {"Authorization": "Bearer admin-key"}
    read_hdr = {"Authorization": "Bearer read-key"}

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["database_ok"] is True
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer metrics-secret"}).status_code == 200

        # Invalid Content-Length returns RFC 9457 400.
        bad_len = client.post("/api/v1/estimate", headers={**read_hdr, "Content-Length": "abc"}, content=b"{}")
        assert bad_len.status_code == 400
        assert bad_len.headers["content-type"].startswith("application/problem+json")

        methods = client.get("/api/v1/methods", headers=read_hdr)
        assert methods.status_code == 200
        assert len(methods.json()) == len(PEFTMethod)

        payload: dict[str, Any] = {
            "name": "demo-lora",
            "base_model": "Qwen/Qwen2.5-7B-Instruct",
            "objective": "sft",
            "peft_config": {"method": "lora", "r": 8, "lora_alpha": 16},
            "dataset": {
                "source_type": "inline",
                "path_or_id": "inline-demo",
                "inline_records": [
                    {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
                ],
            },
            "hyperparams": {"max_steps": 2},
            "simulated": True,
        }
        assert client.post("/api/v1/jobs", json=payload, headers=read_hdr).status_code == 403

        # XLoRA path traversal blocked at validation.
        bad_xlora = {
            **payload,
            "peft_config": {"method": "xlora", "adapters": {"bad": "../../etc/passwd"}},
        }
        assert client.post("/api/v1/validate", json=bad_xlora, headers=read_hdr).status_code == 403

        # Idempotent submission.
        r1 = client.post("/api/v1/jobs", json=payload, headers={**admin_hdr, "Idempotency-Key": "k1"})
        r2 = client.post("/api/v1/jobs", json=payload, headers={**admin_hdr, "Idempotency-Key": "k1"})
        assert r1.status_code == 202
        assert r1.json()["job_id"] == r2.json()["job_id"]
        job_id = r1.json()["job_id"]

        final_job: dict[str, Any] = {}
        for _ in range(60):
            res = client.get(f"/api/v1/jobs/{job_id}", headers=read_hdr)
            assert res.status_code == 200
            final_job = res.json()
            if final_job["status"] == JobStatus.SUCCEEDED.value:
                break
            time.sleep(0.05)
        assert final_job["status"] == JobStatus.SUCCEEDED.value
        adp1 = final_job["adapter_id"]
        assert adp1

        # SSE endpoint replays events cleanly for completed job.
        sse = client.get(f"/api/v1/jobs/{job_id}/events", headers=read_hdr)
        assert sse.status_code == 200
        assert "event: succeeded" in sse.text

        # Second adapter for merge + delete cleanup test.
        payload2 = {**payload, "name": "demo-lora-2"}
        job_id_2 = client.post("/api/v1/jobs", json=payload2, headers=admin_hdr).json()["job_id"]
        adp2 = None
        for _ in range(60):
            res = client.get(f"/api/v1/jobs/{job_id_2}", headers=read_hdr).json()
            if res["status"] == JobStatus.SUCCEEDED.value:
                adp2 = res["adapter_id"]
                break
            time.sleep(0.05)
        assert adp2

        merged = client.post(
            "/api/v1/adapters/merge",
            json={
                "name": "demo-merged",
                "adapter_ids": [adp1, adp2],
                "combination_type": "ties",
                "simulated": True,
            },
            headers=admin_hdr,
        )
        assert merged.status_code == 201
        merged_id = merged.json()["adapter_id"]

        # Promote draft -> staging -> production with audit reason.
        assert client.post(
            f"/api/v1/adapters/{merged_id}/promote",
            json={"stage": "staging", "reason": "qa-ok"},
            headers=admin_hdr,
        ).status_code == 200
        assert client.post(
            f"/api/v1/adapters/{merged_id}/promote",
            json={"stage": "production", "reason": "release-1"},
            headers=admin_hdr,
        ).status_code == 200
        assert client.delete(f"/api/v1/adapters/{merged_id}", headers=admin_hdr).status_code == 409

        # Export simulated safetensors manifest.
        exp = client.post(
            f"/api/v1/adapters/{adp1}/export",
            json={"output_name": "demo-export", "simulated": True},
            headers=admin_hdr,
        )
        assert exp.status_code == 200
        adp1_path = Path(exp.json()["artifact_path"])
        assert adp1_path.exists()

        # Delete draft adapter removes disk artifact and records audit event.
        assert client.delete(f"/api/v1/adapters/{adp1}", headers=admin_hdr).status_code == 204
        assert not adp1_path.exists()

        audit = client.get("/api/v1/audit", headers=admin_hdr)
        assert audit.status_code == 200
        actions = {row["action"] for row in audit.json()}
        assert {"job.submit", "adapter.merge", "adapter.promote", "adapter.export", "adapter.delete"} <= actions

    # Rate limit returns 429 with Retry-After.
    rl_app = create_app(_dev_settings(tmp_path / "rl", rate_limit=RateLimitSettings(enabled=True, requests_per_minute=1)))
    with TestClient(rl_app) as client:
        assert client.get("/api/v1/methods", headers=read_hdr).status_code == 200
        blocked = client.get("/api/v1/methods", headers=read_hdr)
        assert blocked.status_code == 429
        assert "retry-after" in blocked.headers

    # Pre-auth IP rate limit triggers BEFORE JWT/JWKS verification and body buffering.
    pre_rl_app = create_app(
        _dev_settings(
            tmp_path / "pre_rl",
            rate_limit=RateLimitSettings(
                enabled=True,
                requests_per_minute=100,
                pre_auth_requests_per_minute=1,
            ),
        )
    )
    with TestClient(pre_rl_app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/api/v1/methods", headers={"Authorization": "Bearer bogus"}).status_code == 401
        pre_blocked = client.post(
            "/api/v1/estimate",
            headers={"Authorization": "Bearer bogus"},
            content=b"x" * 1024,
        )
        assert pre_blocked.status_code == 429
        assert "retry-after" in pre_blocked.headers
        # Non-GET/HEAD requests to /healthz must NOT bypass pre-auth rate limiting.
        assert client.post("/healthz", content=b"x" * 1024).status_code == 429
        assert client.get("/readyz").status_code == 200

    # Trusted proxy X-Forwarded-For isolates client IP buckets (incl. IPv4-mapped IPv6 peer).
    proxy_app = create_app(
        _dev_settings(
            tmp_path / "proxy_rl",
            rate_limit=RateLimitSettings(
                enabled=True,
                requests_per_minute=100,
                pre_auth_requests_per_minute=1,
                trusted_proxies=["127.0.0.1/32"],
            ),
        )
    )
    with TestClient(proxy_app, client=("::ffff:127.0.0.1", 50000)) as client:
        assert (
            client.get(
                "/api/v1/methods",
                headers={**read_hdr, "X-Forwarded-For": "203.0.113.10"},
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/api/v1/methods",
                headers={**read_hdr, "X-Forwarded-For": "203.0.113.10"},
            ).status_code
            == 429
        )
        assert (
            client.get(
                "/api/v1/methods",
                headers={**read_hdr, "X-Forwarded-For": "203.0.113.11"},
            ).status_code
            == 200
        )

    # Pure ASGI middleware rejects ambiguous framing, duplicate/malformed Content-Length, and oversized bodies.
    tiny_app = create_app(
        _dev_settings(tmp_path / "tiny", training=TrainingSettings(allow_simulated_fallback=True, max_request_body_bytes=4096))
    )
    with TestClient(tiny_app) as client:
        bad_underscore = client.post("/api/v1/estimate", headers={**read_hdr, "Content-Length": "1_0"}, content=b"{}")
        assert bad_underscore.status_code == 400
        assert bad_underscore.headers["content-type"].startswith("application/problem+json")
        ambiguous = client.post(
            "/api/v1/estimate",
            headers={**read_hdr, "Content-Length": "2", "Transfer-Encoding": "chunked"},
            content=b"{}",
        )
        assert ambiguous.status_code == 400
        assert ambiguous.headers["content-type"].startswith("application/problem+json")
        oversized = client.post("/api/v1/estimate", headers=read_hdr, content=b"x" * 5000)
        assert oversized.status_code == 413
        assert oversized.headers["content-type"].startswith("application/problem+json")
        # Chunked transfer (no Content-Length) also returns RFC 9457 413.
        chunked_oversized = client.post(
            "/api/v1/estimate",
            headers={**read_hdr, "Transfer-Encoding": "chunked"},
            content=iter([b"x" * 3000, b"y" * 2000]),
        )
        assert chunked_oversized.status_code == 413
        assert chunked_oversized.headers["content-type"].startswith("application/problem+json")
        # Malformed X-Request-Id is replaced with a safe generated hex ID.
        ok = client.get("/healthz", headers={"X-Request-Id": "bad id with spaces!"})
        assert ok.status_code == 200
        assert ok.headers["x-request-id"] != "bad id with spaces!"


def test_seq2seq_detection_merge_weights_and_export_guards(tmp_path: Path) -> None:
    cfg = _dev_settings(tmp_path)
    sample_cases: tuple[dict[str, object], ...] = (
        {"input": "a", "output": "b"},
        {"source": "a", "target": "b"},
        {"prompt": "a", "completion": "b"},
        {"input": "a", "summary": "b"},
    )
    for sample in sample_cases:
        _, summary = validate_and_summarize_dataset(
            DatasetSpec(source_type="inline", path_or_id="s2s", inline_records=[sample]),
            TrainingObjective.SEQ2SEQ,
            cfg,
        )
        assert summary.resolved_format.value == "seq2seq"

    _, cls_summary = validate_and_summarize_dataset(
        DatasetSpec(
            source_type="inline",
            path_or_id="cls-custom",
            text_field="sentence",
            inline_records=[{"sentence": "great", "label": 1}],
        ),
        TrainingObjective.CLASSIFICATION,
        cfg,
    )
    assert cls_summary.record_count == 1

    with pytest.raises(ValidationError, match="finite"):
        MergeAdaptersRequest(name="m", adapter_ids=["a1", "a2"], weights=[float("nan"), 1.0])
    with pytest.raises(ValidationError, match="all be zero"):
        MergeAdaptersRequest(name="m", adapter_ids=["a1", "a2"], weights=[0.0, 0.0])
    assert MergeAdaptersRequest(
        name="m", adapter_ids=["a1", "a2"], precision=PrecisionDtype.FP16
    ).precision == PrecisionDtype.FP16
    assert ExportMergedModelRequest(
        output_name="out-fp16", precision=PrecisionDtype.FP16
    ).precision == PrecisionDtype.FP16


def test_registry_atomic_quota_idempotency_clear_and_ref_guard(tmp_path: Path) -> None:
    cfg = _dev_settings(tmp_path)

    async def _run() -> None:
        from src.agentic.PEFT.errors import PEFTConflictError, PEFTQueueFullError

        reg = PEFTRegistry(cfg)
        await reg.start()
        j1 = JobRecord(
            job_id="job_q1",
            tenant_id="acme",
            created_by="u1",
            name="q1",
            base_model="Qwen/Qwen2.5-7B-Instruct",
            task_type=TaskKind.CAUSAL_LM,
            objective=TrainingObjective.SFT,
            method=PEFTMethod.LORA,
            peft_config={"adapters": {"a": "adp_ref1"}},
            dataset={},
            hyperparams={},
            status=JobStatus.QUEUED,
            idempotency_key="idem-1",
        )
        saved, created = await reg.create_job_idempotent(j1, max_active_for_tenant=1)
        assert created is True
        assert saved.job_id == "job_q1"

        j2 = j1.model_copy(update={"job_id": "job_q2", "idempotency_key": "idem-2"})
        with pytest.raises(PEFTQueueFullError):
            await reg.create_job_idempotent(j2, max_active_for_tenant=1)

        # Clearing idempotency_key persists in SQLite so retries succeed.
        j1_cleared = saved.model_copy(update={"idempotency_key": None, "status": JobStatus.FAILED})
        await reg.save_job(j1_cleared)
        assert await reg.get_job_by_idempotency_key("acme", "idem-1") is None

        # Active XLoRA job referencing adp_ref1 blocks deletion.
        j3 = j1.model_copy(update={"job_id": "job_q3", "status": JobStatus.RUNNING, "idempotency_key": None})
        await reg.create_job_idempotent(j3, max_active_for_tenant=2)
        await reg.save_adapter(
            AdapterRecord(
                adapter_id="adp_ref1",
                tenant_id="acme",
                name="ref",
                base_model="Qwen/Qwen2.5-7B-Instruct",
                method=PEFTMethod.LORA,
                task_type=TaskKind.CAUSAL_LM,
                artifact_path="adapters/adp_ref1",
            )
        )
        with pytest.raises(PEFTConflictError, match="referenced by active job"):
            await reg.delete_adapter("adp_ref1", tenant_id="acme")

        # Atomic complete_job_with_adapter skips registering adapter if job is already terminal.
        j_done = j1.model_copy(
            update={"job_id": "job_term", "status": JobStatus.CANCELLED, "idempotency_key": None}
        )
        await reg.create_job_idempotent(j_done, max_active_for_tenant=10)
        late_adp = AdapterRecord(
            adapter_id="adp_late",
            tenant_id="acme",
            job_id="job_term",
            name="late",
            base_model="Qwen/Qwen2.5-7B-Instruct",
            method=PEFTMethod.LORA,
            task_type=TaskKind.CAUSAL_LM,
            artifact_path="adapters/adp_late",
        )
        def _mark_succeeded(cur: JobRecord) -> bool:
            cur.status = JobStatus.SUCCEEDED
            return True

        _, transitioned = await reg.complete_job_with_adapter(
            "job_term",
            tenant_id="acme",
            forbidden_statuses=frozenset({JobStatus.CANCELLED, JobStatus.SUCCEEDED, JobStatus.FAILED}),
            adapter=late_adp,
            updater=_mark_succeeded,
        )
        assert transitioned is False
        with pytest.raises(Exception, match="not found"):
            await reg.get_adapter("adp_late", tenant_id="acme")
        await reg.close()

    asyncio.run(_run())


def test_registry_legacy_migration_rollback_and_tenant_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sqlite3

    from src.agentic.PEFT.errors import PEFTConflictError, PEFTNotFoundError, PEFTQueueFullError
    from src.agentic.PEFT.orchestrator import PEFTJobOrchestrator
    from src.agentic.PEFT.registry import TERMINAL_STATUSES
    from src.agentic.PEFT.security import PEFTPrincipal
    from src.agentic.PEFT.service import PEFTApplicationService

    # Legacy SQLite DB lacking merged_export_path migrates and backfills cleanly.
    mig_dir = tmp_path / "mig"
    mig_dir.mkdir()
    legacy_rec = AdapterRecord(
        adapter_id="adp_mig",
        tenant_id="tenant-a",
        name="mig",
        base_model="Qwen/Qwen2.5-7B-Instruct",
        method=PEFTMethod.LORA,
        task_type=TaskKind.CAUSAL_LM,
        artifact_path=str(mig_dir / "adapters" / "adp_mig"),
        merged_export_path=str(mig_dir / "exports" / "tenant-a" / "e0"),
    )
    conn = sqlite3.connect(str(mig_dir / "peft_registry.sqlite3"))
    conn.execute(
        "CREATE TABLE adapters (adapter_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, name TEXT NOT NULL, "
        "stage TEXT NOT NULL, base_model TEXT NOT NULL, method TEXT NOT NULL, payload_json TEXT NOT NULL, "
        "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO adapters VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            legacy_rec.adapter_id,
            legacy_rec.tenant_id,
            legacy_rec.name,
            legacy_rec.stage.value,
            legacy_rec.base_model,
            legacy_rec.method.value,
            legacy_rec.model_dump_json(),
            legacy_rec.created_at.isoformat(),
            legacy_rec.updated_at.isoformat(),
        ),
    )
    conn.commit()
    conn.close()

    mig_cfg = _dev_settings(mig_dir)
    mig_cfg.storage.root_dir = mig_dir

    async def _run() -> None:
        reg = PEFTRegistry(mig_cfg)
        await reg.start()
        assert await reg.is_export_path_in_use(str(mig_dir / "exports" / "tenant-a" / "e0")) is True

        # Multi-statement rollback keeps DB clean if the second write raises.
        j = JobRecord(
            job_id="job_rb1",
            tenant_id="tenant-a",
            created_by="ua",
            name="rb",
            base_model="Qwen/Qwen2.5-7B-Instruct",
            task_type=TaskKind.CAUSAL_LM,
            objective=TrainingObjective.SFT,
            method=PEFTMethod.LORA,
            peft_config={},
            dataset={},
            hyperparams={},
            status=JobStatus.RUNNING,
        )
        await reg.create_job_idempotent(j, max_active_for_tenant=5)
        rb_adp = legacy_rec.model_copy(
            update={"adapter_id": "adp_rb", "job_id": "job_rb1", "merged_export_path": None}
        )
        orig_upsert_job = reg._sql_upsert_job
        orig_insert_audit = reg._sql_insert_audit

        def _boom_job(job: JobRecord, *, commit: bool = True) -> None:
            raise RuntimeError("boom-job")

        def _boom_audit(entry: dict[str, Any], *, commit: bool = True) -> None:
            raise RuntimeError("boom-audit")

        monkeypatch.setattr(reg, "_sql_upsert_job", _boom_job)
        with pytest.raises(RuntimeError, match="boom-job"):
            await reg.complete_job_with_adapter(
                "job_rb1",
                tenant_id="tenant-a",
                forbidden_statuses=TERMINAL_STATUSES,
                adapter=rb_adp,
                updater=lambda cur: (cur.model_dump() is not None),
            )
        monkeypatch.setattr(reg, "_sql_upsert_job", orig_upsert_job)
        # Unrelated commit must NOT commit rolled-back adapter row.
        await reg.record_audit(tenant_id="tenant-a", actor="ua", action="noop", target_id="x")
        with pytest.raises(PEFTNotFoundError):
            await reg.get_adapter("adp_rb", tenant_id="tenant-a")

        monkeypatch.setattr(reg, "_sql_insert_audit", _boom_audit)
        with pytest.raises(RuntimeError, match="boom-audit"):
            await reg.delete_adapter("adp_mig", tenant_id="tenant-a", actor="ua")
        monkeypatch.setattr(reg, "_sql_insert_audit", orig_insert_audit)
        await reg.record_audit(tenant_id="tenant-a", actor="ua", action="noop2", target_id="y")
        assert (await reg.get_adapter("adp_mig", tenant_id="tenant-a")).adapter_id == "adp_mig"
        await reg.close()

        # Tenant-isolated exports, atomic prev path, merge save failure cleanup, QueueFull audit safety.
        svc_cfg = _dev_settings(tmp_path / "svc", training=TrainingSettings(allow_simulated_fallback=True, max_concurrent_jobs=1, max_queue_depth=1))
        svc = PEFTApplicationService(svc_cfg)
        await svc.registry.start()
        p_a = PEFTPrincipal(subject="ua", tenant_id="tenant-a", scopes=frozenset({"peft:admin"}))
        p_b = PEFTPrincipal(subject="ub", tenant_id="tenant-b", scopes=frozenset({"peft:admin"}))
        a1 = AdapterRecord(
            adapter_id="adp_a1",
            tenant_id="tenant-a",
            name="a1",
            base_model="Qwen/Qwen2.5-7B-Instruct",
            method=PEFTMethod.LORA,
            task_type=TaskKind.CAUSAL_LM,
            artifact_path=str(svc_cfg.adapters_dir / "adp_a1"),
        )
        a2 = a1.model_copy(update={"adapter_id": "adp_a2", "artifact_path": str(svc_cfg.adapters_dir / "adp_a2")})
        b1 = a1.model_copy(update={"adapter_id": "adp_b1", "tenant_id": "tenant-b", "artifact_path": str(svc_cfg.adapters_dir / "adp_b1")})
        await svc.registry.save_adapter(a1)
        await svc.registry.save_adapter(a2)
        await svc.registry.save_adapter(b1)

        ea1 = await svc.export_adapter("adp_a1", ExportMergedModelRequest(output_name="same", simulated=True), principal=p_a)
        eb1 = await svc.export_adapter("adp_b1", ExportMergedModelRequest(output_name="same", simulated=True), principal=p_b)
        assert ea1.merged_export_path != eb1.merged_export_path
        old_a = Path(ea1.merged_export_path or "")
        ea2 = await svc.export_adapter("adp_a1", ExportMergedModelRequest(output_name="next", simulated=True), principal=p_a)
        assert not await asyncio.to_thread(old_a.exists)
        assert await asyncio.to_thread(Path(ea2.merged_export_path or "").exists)
        with pytest.raises(PEFTConflictError, match="already in use"):
            await svc.export_adapter("adp_a2", ExportMergedModelRequest(output_name="next", simulated=True), principal=p_a)

        merged = await svc.merge_adapters(
            MergeAdaptersRequest(
                name="m1",
                adapter_ids=["adp_a1", "adp_a2"],
                precision=PrecisionDtype.FP16,
                merge_into_base=True,
                simulated=True,
            ),
            principal=p_a,
        )
        manifest = json.loads((Path(merged.artifact_path) / "merge_manifest.json").read_text(encoding="utf-8"))
        assert manifest["precision"] == "fp16"

        # Simulated save_adapter failure inside merge_adapters cleans up reserved directory.
        before_dirs = set((svc_cfg.exports_dir / "tenant-a").iterdir())
        orig_save_adapter = svc.registry.save_adapter

        async def _boom_save(adapter: AdapterRecord, *, require_unique_export_path: bool = False) -> AdapterRecord:
            raise RuntimeError("save-boom")

        monkeypatch.setattr(svc.registry, "save_adapter", _boom_save)
        with pytest.raises(RuntimeError, match="save-boom"):
            await svc.merge_adapters(
                MergeAdaptersRequest(
                    name="m-fail",
                    adapter_ids=["adp_a1", "adp_a2"],
                    merge_into_base=True,
                    simulated=True,
                ),
                principal=p_a,
            )
        monkeypatch.setattr(svc.registry, "save_adapter", orig_save_adapter)
        assert set((svc_cfg.exports_dir / "tenant-a").iterdir()) == before_dirs

        # QueueFull emits no orphan job.submit audit and releases Idempotency-Key.
        req = CreateTrainingJobRequest(
            name="q-one",
            base_model="Qwen/Qwen2.5-7B-Instruct",
            peft_config=LoRAConfigSpec(),
            dataset=DatasetSpec(
                source_type="inline",
                path_or_id="i",
                inline_records=[{"text": "hello"}],
            ),
            simulated=True,
        )
        queued = await svc.submit_job(req, principal=p_a)
        with pytest.raises(PEFTQueueFullError):
            await svc.submit_job(req.model_copy(update={"name": "q-two"}), principal=p_a, idempotency_key="retry-k")
        submit_audits = [e for e in await svc.registry.list_audit_events(tenant_id="tenant-a") if e["action"] == "job.submit"]
        assert len(submit_audits) == 1
        assert await svc.registry.get_job_by_idempotency_key("tenant-a", "retry-k") is None

        # Cancelling queued job increments jobs_completed{status="cancelled"}.
        await svc.orchestrator.request_cancel(queued.job_id, tenant_id="tenant-a")
        cancelled_val = svc.metrics.jobs_completed.labels(method="lora", status="cancelled")._value.get()
        assert cancelled_val == 1.0

        # _cleanup_attempt_artifacts also removes partial tenant-scoped merged_export_dir.
        partial_exp = svc_cfg.exports_dir / "tenant-a" / f"q-one-{queued.job_id[:8]}"
        partial_exp.mkdir(parents=True, exist_ok=True)
        PEFTJobOrchestrator._cleanup_attempt_artifacts(
            adapters_dir=svc_cfg.adapters_dir,
            checkpoints_dir=svc_cfg.checkpoints_dir,
            exports_dir=svc_cfg.exports_dir,
            job_id=queued.job_id,
            tenant_id="tenant-a",
            job_name="q-one",
            merge_on_complete=True,
            resolved_resume_checkpoint=None,
        )
        assert not partial_exp.exists()
        await svc.close()

    asyncio.run(_run())


def test_xlora_schema_accepts_revisions_and_adapter_record_roundtrip() -> None:
    cfg = XLoRAConfigSpec(
        adapters={"fin": "Qwen/fin-lora"},
        adapter_revisions={"fin": "a" * 40},
    )
    assert cfg.adapter_revisions["fin"] == "a" * 40
    rec = AdapterRecord(
        adapter_id="adp_1",
        tenant_id="t1",
        name="n",
        base_model="Qwen/Qwen2.5-7B-Instruct",
        method=PEFTMethod.LORA,
        task_type=TaskKind.CAUSAL_LM,
        artifact_path="adapters/adp_1",
    )
    assert AdapterRecord.model_validate_json(rec.model_dump_json()).adapter_id == "adp_1"
    assert PromptTuningConfigSpec(tokenizer_name_or_path="Qwen/Qwen2.5-7B-Instruct").tokenizer_name_or_path
