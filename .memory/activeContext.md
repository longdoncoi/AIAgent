# activeContext.md — Trạng thái hoạt động hiện tại

## Cập nhật 2026-12-01 — P0/P1 remediation: JWT production, release gate, E2E/HA/governance

- **P0 JWT production**: giữ và kiểm chứng bản sửa trong working tree (`deploy/k8s/configmap-secrets.yaml`, `src/agentic/core/config.py`, `src/agentic/api/deps.py`, production overlay, CI release job). Production render nạp vào `Settings` đạt `RENDERED_PRODUCTION_API_SETTINGS=PASS`; regression `tests/unit/test_p0_jwt_deployment_coherence.py` PASS.
- **Strict release gate**: thêm `evals/release_config.py` kiểm tra fail-closed JWT/JWKS/CORS/LiteLLM/embedding/Postgres/release flags; `evals/release_gate.py` ghi `evidence/prr/release-gate.json` với SHA, timestamp, từng stage, blockers, `all_passed`, `production_ready`, verdict. CI có `workflow_dispatch` để chạy gate và upload evidence. Local strict gate fail-closed đúng thiết kế (hiện báo thiếu toàn bộ release env; khi cấu hình đủ nhưng không có gateway thật sẽ fail `LLM gateway unreachable — no real generation or LLM judging possible`); không có bằng chứng release giả.
- **Real E2E/load/chaos harness**: `tests/e2e/test_api.py` dùng compiled Supervisor graph thật (chỉ stub A2A client); `tests/e2e/test_live_stack.py` chạy khi có `E2E_BASE_URL` + bearer token và ghi `evidence/e2e/live-stack.json`; `.github/workflows/live-e2e.yml` có live E2E, soak 100 users/5 phút với SLO gate của `tests/load/quality_gate.py`, và chaos drill cần self-hosted runner + `--confirm`; manifests `deploy/chaos/{pod-kill,network-partition}.yaml` và `scripts/run_chaos_drill.py` ghi evidence fail-closed.
- **HA/DR overlay**: `deploy/overlays/production-ha/` thay Postgres bằng CloudNativePG 3 instances + WAL archive/PITR 30 ngày + `ScheduledBackup`, Qdrant 3 node/RF3/WCF2 + bootstrap đúng peer + PDB + reconcile CronJob, Temporal 2 replica + database/role riêng + schema Job, xóa Redis single-node để buộc managed Redis multi-AZ qua `REDIS_URL`/`REDIS_STATE_URL`; ArgoCD production Application trỏ `deploy/overlays/production-ha`. Bổ sung NetworkPolicy cho CNPG, Qdrant P2P, Temporal→CNPG, PITR readiness; CronJob `postgres-pitr-readiness` fail-closed nếu archive lag > 900s hoặc <2 standby streaming. Overlay-added Qdrant CronJob được pin qua image transformer riêng và release workflow cập nhật cả `deploy/k8s/kustomization.yaml` lẫn overlay; `README.md` mô tả prerequisite, migration, verify sau sync và restore drill.
- **Release governance**: `scripts/validate_release_signoff.py` là validator duy nhất cho mô hình hai commit (board ký parent, tag trỏ attestation-only commit); `evidence/signoff/release-board.template.json` có đủ 9 ghế nhưng `template=true`, `production_ready=false`; `scripts/setup_github_governance.py` dry-run/apply/verify branch protection, ruleset main + tag, production environment không admin bypass; runbook `docs/runbooks/github-governance.md` và `docs/runbooks/live-release-verification.md` (live E2E, soak, chaos, HA/PITR, evidence bundle). CI gọi validator thay vì inline script, kiểm tra template, render cả hai overlay và chạy HA regression tests.
- **Đo kiểm local**: Ruff PASS; mypy PASS **108 files**; full suite `602 passed, 5 skipped`; coverage tổng **90.52%**, line **92.81%**, branch **82.92%**, core line **98.17%** (đạt gate 98%); `kubectl kustomize` render production + production-ha thành công, production-ha **141 resources**, không còn Redis single-node và không còn image placeholder ngoài `sha-REPLACE_WITH_COMMIT_SHA` được release workflow thay thế.
- **Blocker bên ngoài vẫn giữ nguyên**: không có Docker/kind/K8s context, LiteLLM/embedding/Qdrant thật, GitHub token `admin: false`, chưa có tag/9 chữ ký Board. Vì vậy chưa thể tuyên bố production-ready; cần chạy live E2E/load/chaos, restore drill PITR thật, cấu hình GitHub governance và thu chữ ký trước go-live.

## Cập nhật 2026-11-28 — Khắc phục critical branch coverage CI

- Run GitHub Actions `46152395575` đã qua Gitleaks, lint/audit và manifest validation; 554/554 test pass nhưng quality gate fail vì `src/agentic/memory/short_term.py` branch coverage `84.85% < 85.00%`.
- Bổ sung regression case cho nhánh `initialize_checkpointer()` trả lại cached checkpointer. Nhánh/dòng 126 từng thiếu nay đã được coverage; với mẫu số CI 66 nhánh, số nhánh phủ tăng từ 56 lên 57, tương ứng `86.36%`.
- Xác minh local: targeted test PASS; Ruff PASS; `make lint` PASS (mypy 104 source files).

## Cập nhật 2026-11-28 — Khắc phục GitHub Actions Gitleaks sau squash

- Job `Lint, Type Check & Vulnerability Audit` của run `46149979723` fail tại Gitleaks vì 2 fixture JWT test trong commit squash mới `dffd6d9`; đây là false-positive, không phải credential thật.
- Đã thêm đúng 2 fingerprint lịch sử vào `.gitleaksignore` và chuyển fixture hiện tại sang chuỗi ghép để tránh tái phát nếu lịch sử tiếp tục được squash.
- Xác minh: Gitleaks `8.30.1` quét đủ 22 commit và báo `no leaks found`; targeted test `18 passed`; `make lint` PASS (Ruff + mypy 104 files). `make test` local bị harness Windows treo ở các subprocess coverage lồng nhau và phải dừng, không ghi nhận assertion failure.

## Cập nhật 2026-11-28 — Source quality 10/10

- Đã hoàn tất hardening source theo rubric được cưỡng chế trong repository, tách biệt khỏi đánh giá production/go-live.
- Mở rộng Ruff sang `ASYNC/B/C4/RUF/SIM/UP`, mypy đạt trên 104 file; nâng pytest coverage gate lên 90%, ngưỡng độc lập lên line 92% / branch 81.5% / core line 98% và thêm per-file floors cho 10 module trọng yếu.
- Sửa A2A Ed25519 `kid`/key rotation, OpenTelemetry strict fail-closed và async JSONL eval I/O; thêm 28 test giá trị cao cho identity, audit, tracing, migrations, checkpointer, thread registry và MCP security.
- Gate cuối: `make lint` PASS; `make test` PASS **554/554**; coverage tổng **90.43%**, line **92.78%**, branch **82.62%**, core line **98.08%**; `uv lock --check` và `git diff --check` PASS.
- Bằng chứng: `evidence/prr/source-quality-10-of-10-2026-11-28.md`.

## Cập nhật 2026-11-28 — Khắc phục review P0/P1/P2

- Đã rà soát toàn bộ nhận định trong review và đóng các lỗi thuộc phạm vi source/config: SSE `fast_finalize`, model-serving K8s, reflector evidence, exact approved tool-call replay, A2A Ed25519 envelope, tenant-scoped thread registry, audit integrity v2, SLO/alerts/FinOps, semantic-cache entity guard, regex timeout, PII VN, Tempo/OTel và drift tài liệu.
- Gate mới nhất: `make lint` PASS (Ruff + mypy 103 files); `make test` PASS **526/526**, coverage tổng **88.42%**, line **90.94%**, branch **80.05%**, core line **97.31%**; production Kustomize render/parse **126 resources**; `uv lock --check` PASS.
- Báo cáo đối chiếu đầy đủ: `evidence/prr/review-remediation-2026-11-28.md`.
- Go-live vẫn **CHƯA ĐẠT** và `production_ready` phải giữ `false`: còn runtime eval/load/chaos/PITR trên cluster thật, audit anchor WORM với credential tách biệt, thay Temporal auto-setup/superuser bằng schema lifecycle + least-privilege credential, và đủ chữ ký Release Board.

## Trọng tâm

- Đợt kiểm định & khắc phục toàn diện theo chuẩn Kiến trúc sư trưởng được đo lại ngày **2026-11-28** đã đóng toàn bộ blocker phát hiện được trong phạm vi source/repository: test isolation, CI supply chain, GPU scheduled scaling, GPU OOM alerting, GitOps/PRR drift và production manifest validation.
- **Trạng thái hai tầng**:
  - **Mã nguồn, cấu hình, Kubernetes manifests, CI gates & kiểm thử tự động**: Đã gia cố đồng bộ. Kết quả đo gần nhất: `ruff` đạt; mypy đạt trên **102 files** (`src/`, `evals/`, `scripts/`); `uv lock --check` đạt; Bandit High sạch; production `pip-audit` sạch; Gitleaks quét đủ **22 commits / 6.94 MB** không phát hiện secret; production Kustomize render **115 resources**, kubeconform **97 valid / 0 invalid / 0 error / 18 CRD skipped**; full CI-style suite **521 passed, 0 skipped** và không có `RuntimeWarning`; stability run trước fallback junction đạt **1,458 passed, 3 skipped**, sau đó chính test bị skip được chạy lặp riêng và đạt **3/3**; line coverage **91.27%**, branch coverage **80.28%**, core line coverage **97.28%**. Red-team đạt **60/60** và restore smoke đạt.
  - **Go-Live Production 10/10**: **CHƯA ĐẠT** vì cụm dịch vụ staging/production thật (`LiteLLM` `reasoning-llm` 72B+ / `BAAI/bge-m3` / Qdrant / Redis / PostgreSQL+PgBouncer / OTel) chưa vận hành trong môi trường kiểm tra hiện tại (`evals/release_gate.py` thoát `1` do LLM gateway ngoại tuyến), chưa diễn tập tải/chaos/WAL PITR `RPO=0` trên cluster thật, và thiếu 9 chữ ký Release Board (`evidence/signoff/release-board.json`).

- **Release quality evidence mới nhất**: Toàn bộ blocker thuộc source của release gate đã được đóng. Smoke eval ngày 2026-11-28 đạt `exit=0` nhưng tự xác định là `heuristic_proxy` (routing **93%**, risk **96%**, tool selection **94%**, groundedness proxy **0.48**, faithfulness proxy **0.87**) vì gateway/embedding ngoại tuyến; kết quả này không được dùng làm bằng chứng release. Strict release gate vẫn fail-closed `exit=1` với lý do thực tế: `LLM gateway unreachable — no real generation or LLM judging possible`.

## Đã hoàn thành gần nhất (2026-11-28 Source Readiness Closure)

- **Deterministic tests**: cô lập process-wide reranker model cache trong test lặp; bỏ mock `asyncio.wait_for` gây rò coroutine `Event.wait()`; dùng Windows junction fallback để test traversal thực thi thay vì skip khi thiếu đặc quyền symlink; bổ sung 5 regression tests cho KEDA, alert sync, ArgoCD policy và CI supply chain.
- **GPU/SRE**: thêm KEDA cron scaler production cho vLLM, timezone `Asia/Ho_Chi_Minh`, min 1/max 4 và fallback 1; thêm `GPUOOMAlert` đồng nhất ở canonical/deployed Prometheus rules. `promtool` xác minh thành công **11 rules**.
- **Supply chain**: Gitleaks full-history được pin phiên bản/checksum và dùng exact-fingerprint ignore; build sinh/upload CycloneDX SBOM, BuildKit provenance và ký/xác minh digest bằng Cosign keyless OIDC.
- **GitOps/specification sync**: đồng bộ AGENTS, Architecture, specifications và PRR với chính sách ArgoCD manual-attested hiện hành; không ghi nhận auto-sync khi manifest không cấu hình auto-sync.
- **Đo kiểm**: parse thành công **36 YAML files / 127 documents**; Alembic upgrade `base -> 004` và downgrade `004 -> base` sinh SQL thành công; strict schema validation production overlay không có manifest invalid/error.

## Đã hoàn thành gần nhất (2026-11-27 Chief Architect PRR Remediations)

- **Schema, Migrations & SQL Hygiene**:
  - Thêm `migrations/versions/004_audit_logs_seq_and_checkpoints.py` bổ sung cột đơn điệu `audit_logs.chain_seq` (`BigInteger` Identity + `idx_audit_logs_chain_seq`) và pre-seed schema LangGraph `PostgresSaver` (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes.task_path`, `checkpoint_migrations` v0..9); thêm `path_separator = os` vào `alembic.ini`.
  - Tách `postgres_migration_uri` (`agentic-maintenance-secrets`) khỏi `postgres_app_uri`; `AUTO_RUN_MIGRATIONS=false` mặc định trên runtime và `main.py`/`short_term.py` chỉ chạy read-only `check_database_migrations()` fail-closed trong production thay vì chạy DDL `saver.setup()`. Đồng bộ `prepare_threshold=None` cho PgBouncer transaction pooling.
  - Khử toàn bộ 4 cảnh báo SQL `Bandit B608` tại `long_term.py` và `data_lifecycle.py` bằng static dict queries.
  - `data_lifecycle.py` & `audit.py`: RTBF `purge_user_data()` fan-out xóa key trên cả `redis-state` lẫn `redis-cache`; `audit.py` sắp xếp `ORDER BY chain_seq DESC, created_at DESC LIMIT 1` dưới `pg_advisory_xact_lock`.
- **Auth, Secrets, Caching & RAG**:
  - `core/config.py`: Bắt buộc `checkpoint_hmac_secret` riêng (khác `s2s_internal_token`) cho `service_role in {"all", "api", "maintenance"}`; mặc định `mcp_transport="streamable-http"` (`/mcp`); bổ sung `enforce_rag_rbac` & property `rag_rbac_strict` bật fail-closed trên `staging` và `production`.
  - `api/deps.py` & `middleware.py`: `TokenRevocationUnavailable` fail-closed (`HTTP 503` khi `redis-state` lỗi ở production) và `_VERIFIED_JWT_CTX` cache xác thực JWT off-event-loop (`asyncio.to_thread`) một lần mỗi request.
  - `api/routes/health.py` & `admin.py`: `/readyz` kiểm tra đồng thời `redis_url` và `redis_state_url` (fail-closed ở production); `/rag/cdc` gắn suffix `uuid` tránh trùng `workflow_id`.
  - `cache/locking.py`, `prompt_cache.py`, `rag_cache.py`: Bổ sung `adesynchronize_waiters()` async-safe; ưu tiên `redis_state_url` (noeviction) cho invalidation generation.
  - `rag/ingestion.py` & `retriever.py`: Cưỡng chế RAG RBAC ở cả `staging` & `production`; `_prune_docstore_nodes()` dọn leaf node cũ/đã xóa khỏi `docstore.json`.
  - `safety/guardrails.py` & `tools/servers/repo_server.py`: Quét obfuscated base64 trên cả bản gốc lẫn văn bản đã lọc zero-width/homoglyph; chặn `.env`/`.env.*`/`.envrc` ở mọi độ sâu thư mục (giữ `.env.example`).
- **A2A, Orchestrator, Temporal, Serving, K8s & Evals**:
  - `a2a/client.py` & `executor.py`: Tôn trọng `allow_local_agent_fallback`; idempotency Redis (`redis-state`) cho cả `execute` lẫn `execute_stream`.
  - `orchestrator/nodes/dispatch.py`, `hitl.py`, `finalize.py` & `workflows/{agent_workflow,worker}.py`: Hỗ trợ gom duyệt 2 pha tool-call song song tất định và `ToolCallApprovalRequired` non-retryable qua Temporal; `hitl.py` offload audit log bằng `asyncio.to_thread`; `finalize.py` truyền `tenant_id`; `worker.py` expose HTTP `/healthz` & `/readyz` trên `:9105` cùng SIGTERM graceful shutdown (`30s`) và tùy chọn `TEMPORAL_TLS_ENABLED`.
  - `deploy/k8s/`: Loại bỏ `PERMISSIVE` mTLS khỏi `istio-security.yaml` (thuần `STRICT` toàn namespace) và khóa `allow-agents-to-mcp-tools` đúng principal/cổng từng agent (loại trừ `rag`); đặt `RATE_LIMIT_DEGRADED_LOCAL_FALLBACK="false"` trong `configmap-secrets.yaml`; tách PVC `agentic-qdrant-backups` (streaming SHA-256 + upload fail-closed + dọn 14 ngày) và PVC RWX `agentic-mcp-scratch` (`mcp-scratch-storage.yaml`); đặt `HF_HOME="/opt/hf-cache"` & `HF_HUB_OFFLINE="1"` trên `temporal-worker` và `rag-bootstrap-job`; đồng bộ `BAAI/bge-m3` & `drop_params: true` trên `configs/litellm_config.yaml` / `llamacpp-embed.sh`; sửa `tc_03` (`expected_risk: "high"`) trong `golden_v1.jsonl` & `seed_eval.py`.
  - Bổ sung bộ test mới `tests/unit/test_chief_architect_remediations.py` và cập nhật test cũ khớp bất biến mới (`test_security_hardening_v3.py`, `test_production_hardening.py`, `test_prr_remediations.py`, `test_full_coverage.py`).

## Lịch sử nền tảng các đợt hardening trước (v1–v9)

- Đã hoàn tất trước đó: Ed25519 capability attenuation, tách ExternalSecrets theo service role, OIDC/JWKS, PSA `restricted`, Python 3.15 Chainguard compatibility (`_py315_dataclasses_compat.pth`), RAG citation gating, RTBF cross-backend, AsyncPostgresSaver + PgBouncer compatibility, FinOps bounded metrics, và CI/CD two-commit sign-off gate.

## Blocker Go-Live còn lại

1. Provision cụm dịch vụ production/staging thật (LiteLLM với `reasoning-llm` Qwen3-72B/frontier + `BAAI/bge-m3`, Qdrant, Redis, PostgreSQL/PgBouncer, OTel/Tempo) và chạy `evals/release_gate.py` đạt PASS toàn bộ (`ragas` + `deepeval`).
2. Chạy load/soak 100 users >=5 phút, chaos, cross-tenant probing, cross-pod approval-key probing, RTBF đối soát từng backend và migration/retention drill trên cluster thật.
3. HA overlay đã cấu hình CNPG WAL/PITR, nhưng **chưa diễn tập restore PITR thật** trên cluster; logical PVC backup hiện tại không đạt `RPO=0`.
4. Xác thực ExternalSecret/Vault, managed Redis multi-AZ, Alertmanager/Slack, LiteLLM budget rejection và spend-log allocation trên runtime thật.
5. Chạy `scripts/setup_github_governance.py --apply` bằng token có quyền admin, xác nhận `--verify-only` PASS, cấu hình GitHub secrets/variables và push thay đổi.
6. Chạy live E2E + soak 100 users/5 phút + chaos drill trên cluster thật; lưu evidence `evidence/e2e/live-stack.json`, `evidence/load/`, `evidence/chaos/chaos-drill.json`.
7. Thu đủ 9 chữ ký Release Board theo giao thức `C -> A -> tag`; không tự tạo `evidence/signoff/release-board.json`.
