# Local CI/CD Verification (Before Every Push)

Quy trình bắt buộc khớp với [.github/workflows/ci.yml](../.github/workflows/ci.yml) cho **mọi thay đổi source code, migrations, configs, deploy hoặc evals**. Chỉ push lên GitHub sau khi mọi bước khả dụng trên local đều **PASS** (hoặc đã ghi rõ lý do `SKIP`/tool thiếu và chưa claim sẵn sàng merge/release).

## Job 1 — `lint-and-audit`

Chạy đầy đủ trên toàn bộ phạm vi CI (không thu hẹp chỉ riêng `src/`):

```powershell
# 1. Secret scan (full history, fail closed)
gitleaks git . --config .gitleaks.toml --gitleaks-ignore-path .gitleaksignore --redact=100 --no-banner

# 2. Lockfile sync
uv lock --check

# 3. Ruff (CI scope)
uv run --no-sync ruff check src/ evals/ tests/ scripts/

# 4. Mypy strict (CI scope)
uv run --no-sync mypy src/ evals/ scripts/

# 5. Architecture contract (strict v2 Hexagonal DAG, nested imports, migrations purity)
uv run --no-sync python scripts/check_architecture.py --strict-v2

# 6. Static security scan (Bandit high-severity)
uv run --no-sync bandit -r src/ -lll -q

# 7. Dependency vulnerability audit (frozen export, không re-resolve)
uv export --frozen --no-dev --no-emit-project --output-file "$env:TEMP\production-requirements.txt"
uv run --no-sync pip-audit --desc on --no-deps --disable-pip --ignore-vuln CVE-2026-137940 --requirement "$env:TEMP\production-requirements.txt"
```

## Job 2 — `test-and-eval`

Yêu cầu Postgres 16 và Redis 7 (có thể bật bằng `deploy/docker/docker-compose.dev.yml`).

```powershell
# 1. v2 tests (luôn phải PASS cho mọi thay đổi v2)
uv run --no-sync pytest tests/v2/ -v --no-cov

# 2. Migration + full suite + coverage floors (khi đã có DB/Redis & đồng bộ v2)
$env:ENVIRONMENT = "test"
$env:CI = "true"
uv run --no-sync python scripts/ingest.py
$env:STRICT_MIGRATION = "true"
uv run --no-sync python scripts/migrate_db.py
uv run --no-sync pytest tests/ -n auto -v --cov=src --cov-branch --cov-report=term-missing --cov-report=json:coverage.json --cov-fail-under=85
uv run --no-sync python scripts/check_coverage_thresholds.py coverage.json

# 3. Smoke evals (CHỈ là smoke gate, không phải release verdict)
uv run --no-sync python evals/run_eval.py --mode smoke
uv run --no-sync python evals/promptfoo_runner.py --mode smoke
uv run --no-sync python scripts/generate_prr_evidence.py
```

## Job 3 — `validate-deploy`

```powershell
# 1. Parse toàn bộ YAML deploy + workflow
uv run --no-sync python -c "import yaml,glob; [list(yaml.safe_load_all(open(f,encoding='utf-8'))) for f in glob.glob('deploy/**/*.yaml',recursive=True)+glob.glob('.github/workflows/*.yml')]; print('YAML OK')"

# 2. Render Kustomize overlays (production & production-ha)
kubectl kustomize deploy/overlays/production > "$env:TEMP\agentic-production.yaml"
kubectl kustomize deploy/overlays/production-ha > "$env:TEMP\agentic-production-ha.yaml"

# 3. Kiểm tra template sign-off & manifest invariants (khớp ci.yml)
#    + chạy tests/v2/test_deploy_invariants.py
uv run --no-sync pytest tests/v2/test_deploy_invariants.py -v --no-cov
uv run --no-sync pytest tests/unit/test_deploy_hardening_v3.py tests/unit/test_observability_stack.py tests/unit/test_production_hardening_v10.py tests/unit/test_production_hardening_v11.py tests/unit/test_production_ha_overlay.py -v --no-cov
```

## Job 4 — `build-and-scan`

Yêu cầu Docker daemon đang chạy; `trivy` tùy chọn trên local (bắt buộc trong CI).

```powershell
foreach ($comp in @(
    @{ name = "api";   df = "deploy/docker/Dockerfile.api" },
    @{ name = "agent"; df = "deploy/docker/Dockerfile.agent" },
    @{ name = "mcp";   df = "deploy/docker/Dockerfile.mcp" }
)) {
    docker build -f $comp.df -t "$($comp.name):local-test" .
    docker run --rm --entrypoint python "$($comp.name):local-test" -c "import sys, src.agentic.domain.config, src.agentic.infrastructure.security.approvals; print('Runtime Python:', sys.version)"
}
# Nếu có trivy:
# trivy image --exit-code 1 --severity CRITICAL,HIGH --vuln-type os,library api:local-test
```

## Job 5 & 6 — `release-gate` & `publish-and-deploy` (CHỈ chạy trên CI/staging)

- Cần staging endpoints, secrets từ Vault/GitHub Environments, `release-board.json` ký thật (9 chữ ký), GHCR và Cosign.
- Tuyệt đối không giả mạo kết quả `eval-release` hoặc `release-board.json`.

## Quy tắc báo cáo trước khi push

Mỗi thay đổi code phải báo cáo bảng kết quả gồm 4 trạng thái: **`PASS`**, **`FAIL`**, **`SKIP (thiếu service/tool)`**, **`CI-ONLY`**. Không push khi còn mục **`FAIL`** hoặc chưa chạy kiểm tra khả dụng trên local. Chạy `git diff --check` lần cuối.
