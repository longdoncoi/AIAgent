# AIAgent PEFT Microservice

Microservice độc lập tại `src/agentic/PEFT` phục vụ **Parameter-Efficient Fine-Tuning (PEFT)** theo chuẩn production cho nền tảng AIAgent.

## 1. Các phương pháp PEFT được hỗ trợ (26 phương pháp)

| Nhóm | Phương pháp (`method`) | HuggingFace PEFT Config | Hỗ trợ Quantized | Hỗ trợ Multi-Adapter Merge | Merge vào Base |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Low-Rank** | `lora`, `qlora`, `rslora` | `LoraConfig` (+ `BitsAndBytesConfig`) | Có | Có (khi `use_dora=false`) | Có |
| **Low-Rank** | `dora` | `LoraConfig(use_dora=True)` | Có | Không (giới hạn PEFT) | Có |
| **Low-Rank** | `adalora`, `loha`, `lokr`, `vera`, `randlora`, `vblora`, `miss`, `fourierft` | `AdaLoraConfig`, `LoHaConfig`, `LoKrConfig`, `VeraConfig`, `RandLoraConfig`, `VBLoRAConfig`, `MissConfig`, `FourierFTConfig` | `adalora` | Không | Có |
| **Decomposition Init** | `pissa`, `loftq`, `eva`, `corda` | `LoraConfig` + `LoftQConfig` / `EvaConfig` / `CordaConfig` | `eva` (LoftQ tự quantize) | Không | Có |
| **Orthogonal** | `oft`, `boft`, `road` | `OFTConfig`, `BOFTConfig`, `RoadConfig` | Không | Không | Có |
| **Multiplicative / Norm** | `ia3`, `lntuning` | `IA3Config`, `LNTuningConfig` | `ia3` | Không | Có |
| **Soft Prompt** | `prompt_tuning`, `prefix_tuning`, `p_tuning` | `PromptTuningConfig`, `PrefixTuningConfig`, `PromptEncoderConfig` | Có | Không | Không |
| **Multi-Task / Routing** | `poly`, `xlora` | `PolyConfig`, `XLoraConfig` | `xlora` | Không | Không |

> **Lưu ý quan trọng về tương thích thư viện (2026+):**
> - `BoneConfig` đã bị gỡ khỏi `peft >= 0.19.0`; service sử dụng **`MissConfig` (`miss`)** với `bias="MiSS_only"`.
> - `LNTuningConfig` dùng viết hoa `LN`.
> - `transformers >= 5.25.0`: sử dụng `dtype=` (thay `torch_dtype=`) và `warmup_steps=` (float tỷ lệ trong `[0.0, 1.0)` thay `warmup_ratio=`).
> - `trl >= 1.21.0`: `ORPOConfig` / `ORPOTrainer` được import từ `trl.experimental.orpo`.
> - `OFTConfig` (`r` vs `oft_block_size`) và `BOFTConfig` (`boft_block_size` vs `boft_block_num`) bắt buộc loại trừ lẫn nhau.
> - `PromptTuningConfig` với `prompt_tuning_init="TEXT"` tự động truyền `tokenizer_name_or_path` từ `base_model`.

### Mục tiêu huấn luyện (Post-training Objectives)
- `sft` (`trl.SFTTrainer` / `SFTConfig` với `max_length`, `processing_class`, packing)
- `dpo` (`trl.DPOTrainer` / `DPOConfig`)
- `orpo` (`trl.experimental.orpo.ORPOTrainer` / `ORPOConfig`)
- `kto` (`trl.KTOTrainer` / `KTOConfig`)
- `grpo` (`trl.GRPOTrainer` / `GRPOConfig`)
- `classification` (`transformers.Trainer`, hỗ trợ `num_labels` và auto-tokenize)
- `seq2seq` (`transformers.Seq2SeqTrainer`, hỗ trợ auto-tokenize cặp source/target)

### Vòng đời Adapter chuẩn Production
- Ước lượng VRAM, số tham số trainable, dung lượng checkpoint & gợi ý cấu hình (`POST /api/v1/estimate`, `POST /api/v1/methods/recommend`).
- Dry-run validation bất đồng bộ (`POST /api/v1/validate`, hoặc `dry_run=true`).
- Thực thi **training thật trong subprocess `spawn` cô lập** (`worker_proc.py`): khi timeout hoặc hard cancel, process bị `SIGTERM` → `SIGKILL` để giải phóng 100% GPU VRAM.
- Hàng đợi giới hạn tải (`max_concurrent_jobs`, `max_queue_depth`, `max_jobs_per_tenant` kiểm tra nguyên tử trong lock), `Idempotency-Key` nguyên tử (tự rollback & giải phóng key khi `QueueFull`), retry có backoff (tự dọn artifact dở dang), `mp_queue.cancel_join_thread()` khi kill subprocess, khôi phục job mồ côi (`interrupted`) khi restart.
- Stream tiến độ realtime qua SSE (`GET /api/v1/jobs/{job_id}/events`) kèm keepalive `: keepalive` và sentinel kết thúc đáng tin cậy.
- Adapter Registry (SQLite WAL, cô lập tenant, manifest SHA-256 chặn symlink, lifecycle `draft` → `staging` → `production` → `archived`, chặn xóa adapter đang được job `XLoRA` sử dụng, bảo vệ export path dùng chung giữa các tenant & giữ `exist_ok=False`, ghi `audit_events` xem qua `GET /api/v1/audit`).
- Ghép nhiều adapter (`linear`, `ties`, `dare_linear`, `dare_ties`, `cat`, `magnitude_prune`, kiểm tra `weights` hữu hạn và khác 0, chọn `precision`) — tự flatten thư mục `merged/` để load lại trực tiếp — và xuất `merge_and_unload` theo đúng `task_type`, `precision`, và `safetensors`.

## 2. Bảo mật & Quan sát (Production Guardrails)
- **Fail-closed** trong `staging` / `production`:
  - Bắt buộc JWT `RS256`/`ES256` qua JWKS HTTPS, bắt buộc claim `tenant_id`/`org_id`, hỗ trợ thu hồi token (`revoked_jtis`), phân biệt lỗi JWKS (`503`) và token sai (`401`).
  - Bắt buộc `execution_backend=subprocess`, `rate_limit.enabled=true`, `metrics_auth_token`, `require_pinned_revision=true` (SHA 40 ký tự). Hỗ trợ tùy chọn `PEFT_TRAINING__REQUIRE_GPU=true` để ép `/readyz` fail khi không có CUDA.
  - Pre-auth IP rate limiting (`pre_auth_requests_per_minute`) chạy **trước** `verify_bearer` / `/metrics` để chặn DoS JWKS.
  - Cấm `trust_remote_code=true`, `memory` backend, `simulated=true`, static API key, wildcard CORS.
  - Kiểm tra supply-chain & path traversal cho `base_model`, `dataset`, `resume_from_checkpoint` (kèm kiểm tra quyền sở hữu tenant!), và `XLoRAConfigSpec.adapters` (`adapter_revisions`).
  - Pure ASGI middleware (`_RequestGuardMiddleware`) làm sạch `X-Request-Id`, chặn `Content-Length` xung đột/không hợp lệ (RFC 9457 `400`), và giới hạn request body trên cả `Content-Length` lẫn `Transfer-Encoding: chunked` (RFC 9457 `413`).
- **Readiness thật (`GET /readyz`)**: kiểm tra SQLite `SELECT 1`, dung lượng đĩa trống (`min_free_disk_bytes`), GPU CUDA (offload `asyncio.to_thread` + cache 60s), và `training_ready` (trả `503` nếu suy giảm ở strict mode).
- **RBAC scopes**: `peft:read`, `peft:train`, `peft:merge`, `peft:admin`.
- **Observability**: JSON logging cho cả service lẫn Uvicorn, Prometheus registry cô lập (bounded cardinality), OpenTelemetry auto-instrumentation & flush shutdown.

## 3. Cấu trúc thư mục

```text
src/agentic/PEFT/
├── pyproject.toml            # Dependencies riêng (đã gọn & giới hạn major version)
├── Dockerfile                # Multi-stage non-root (target cpu / gpu, cache env, PYTORCH_INDEX_URL)
├── deploy/
│   ├── docker-compose.yml    # Profile cpu (127.0.0.1) & gpu (staging read-only)
│   └── k8s.yaml              # Deployment (terminationGracePeriod=120s), PVC, Service, PDB, NetworkPolicy
├── config.py                 # Nested Pydantic v2 BaseSettings (prefix PEFT_, host mặc định 127.0.0.1)
├── errors.py                 # Typed errors -> RFC 9457 (gồm 429, 503)
├── schemas.py                # Discriminated union cho 26 phương pháp PEFT
├── catalog.py                # Metadata & bộ gợi ý phương pháp tự động
├── estimator.py              # Ước lượng VRAM / params / dung lượng adapter
├── factory.py                # Builder cấu hình thật (đã filter kwargs theo từng class)
├── dataset.py                # Validate, khử trùng lặp, băm SHA-256 & loader HF Datasets
├── engine.py                 # Engine training/alignment/merge/export thật (transformers v5 / peft 0.22 / trl 1.21)
├── worker_proc.py            # Subprocess `spawn` worker cô lập GPU VRAM
├── registry.py               # SQLite WAL / memory registry, atomic transitions, audit log & cleanup đĩa
├── orchestrator.py           # Async worker pool, subprocess kill, cancel, retry & SSE keepalive
├── security.py               # JWT/JWKS, tenant claim, JTI revocation, rate limiter, supply-chain guards
├── observability.py          # JSON logging (service + uvicorn), Prometheus metrics, OTel lifecycle
├── service.py                # Application facade (async offload, tenant quotas, audit)
├── app.py                    # FastAPI app (chunked body cap, strict CORS, REST/SSE/audit)
├── main.py                   # Uvicorn entrypoint
└── tests/
    └── test_peft_service.py  # Unit, security, lifecycle & 26-method mocked contract tests
```

## 4. Cài đặt & Chạy nhanh

### Chế độ Control Plane / Dev (CPU, không cần GPU)
```bash
python -c "import subprocess, sys, tomllib; deps = tomllib.load(open('src/agentic/PEFT/pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *deps])"
set PEFT_TRAINING__ALLOW_SIMULATED_FALLBACK=true
set PEFT_AUTH__REQUIRE_AUTH=false
python -m src.agentic.PEFT.main
```

### Chế độ Huấn luyện GPU thật
```bash
python -c "import subprocess, sys, tomllib; p = tomllib.load(open('src/agentic/PEFT/pyproject.toml', 'rb'))['project']; opt = p['optional-dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *p['dependencies'], *opt['train'], *opt['qlora'], *opt['otel']])"
```

### Khuyến nghị Lockfile Supply-Chain
Trước khi build image production, tạo lockfile có hash (`--generate-hashes` / `uv export`) trên môi trường GPU mục tiêu và dùng `pip install --require-hashes -r requirements.lock`.

### Chạy kiểm thử (khi tài nguyên máy đủ)
```bash
uv run --no-sync pytest src/agentic/PEFT/tests/test_peft_service.py -q --no-cov
```
