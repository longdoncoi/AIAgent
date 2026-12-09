# safety-hitl.md — L8 Defense-in-Depth, Guardrails & HITL

Root: [AGENTS.md](../../AGENTS.md) · Architecture: [Architecture.md](../../Architecture.md)

## 1. AuthN, Edge Boundary & Guardrails
- **Strict Envs (`staging` & `production`)**: `require_authentication=True` fail-closed via `is_strict_environment` / `is_strict_env`; static test tokens (`admin_token`, `test_token`, `secret`) valid ONLY when `environment == "test"` (rejected in `development`/`staging`/`production`).
- **JWT & Revocation (`deps.py`, `middleware.py`)**: OIDC/JWKS (`JWT_JWKS_URL`, `jwt_allowed_algorithms`) + `jti` revocation check in `redis-state` (`JWT_REVOCATION_CHECK`, fail-closed `503` if `redis-state` down in `staging`/`production`), cached once per request off-event-loop (`asyncio.to_thread`).
- **Rate Limit & Ingress**: `RATE_LIMIT_DEGRADED_LOCAL_FALLBACK="false"` in K8s. Public Ingress disables NGINX CORS (`nginx.ingress.kubernetes.io/enable-cors: "false"`, FastAPI single CORS source) and exposes only `/api/v1/chat`, `/api/v1/approvals`, `/healthz`; `/api/v1/admin/*` restricted via `allow-agentic-api` NetworkPolicy.
- **Guardrails & PII (`guardrails.py`, `redaction.py`)**: Blocks targeted dangerous commands (`shutdown -h`, `shutdown now`, `shutdown /s`), detects obfuscated base64 across raw and zero-width/homoglyph-stripped text, enforces `TOXICITY_PATTERNS` without blocking benign academic terms (e.g. `"hate speech"`). `mask_pii` redacts API keys (`sk-*`, `ghp_*`) before phone numbers, handles spaced VN phones (`0912 345 678`, `+84 ...`), Luhn + context for credit cards, 9-digit CMND vs 12-digit CCCD, preserves `[CITATIONS]`, and safely wraps `sanitize_context` in A2A `execute_stream`.

## 2. Risk Levels & 2-Phase Tool-Call HITL
- **Low**: Read/search/chat -> auto-execute.
- **Medium**: Read-only sandbox test -> auto-execute with logged timeout/resource caps.
- **High (or undeclared tool -> default-deny)**: `repo_write_file`, `code_exec_python`, `code_exec_bash`, costly external APIs, data deletion. `_apply_risk_policy` scopes escalation to mutating/tool-gated agents (`coding`).
- **2-Phase Tool HITL (`REQUIRE_TOOL_CALL_APPROVAL=true`)**: When an unapproved gated tool is invoked, `build_react_graph` preserves `ToolCallApprovalRequired` (never swallowed into `ToolMessage`) -> graph hits `interrupt()` with exact `tool_name` + `tool_arguments` -> requires approval via `/api/v1/approvals` (same `tenant_id` + four-eyes in `staging`/`production`) before replay.

## 3. Ed25519 Capability & Secret Isolation
1. **API/Supervisor only** holds `APPROVAL_PRIVATE_KEY` (`kid` = `approval_key_id`, rotated via `approval_previous_public_keys`) and signs step capability + `approved_args_digests`.
2. **L3 Agents** hold `APPROVAL_PUBLIC_KEY` only, verify step/owner/fp/tool/args/TTL, and attenuate single-use call grant with nonce (`redis-state`).
3. **L4 MCP** verifies both step signature and attenuation chain at invocation boundary (rejects scope expansion, arg mismatch, expiry, replay). `repo_server` blocks `data/index`, `data/raw`, `.context`, and `.env`/`.env.*`/`.envrc` at any depth (except `.env.example`); shares RWX PVC `agentic-mcp-scratch` with `code_exec_server` (`32 KiB` output cap).
4. **K8s Isolation**: `agentic-sandbox` enforces PSA `restricted`, `ResourceQuota`, `LimitRange`, egress-blocking `NetworkPolicy`; Istio enforces namespace-wide `PeerAuthentication STRICT` (no `PERMISSIVE`) and `allow-agents-to-mcp-tools` per principal/port (excluding `rag`).
5. **Startup & Secrets**: Strict `SERVICE_ROLE` fails startup on missing or misplaced keys (agents/MCP/maintenance never hold `APPROVAL_PRIVATE_KEY`); separate Secrets per service role (no shared `agentic-secrets`).

## 4. Related PRR Reviews
- [REVIEW_SECURITY, GUARDRAILS & HITL.md](../reviews/REVIEW_SECURITY,%20GUARDRAILS%20&%20HITL.md) · [REVIEW_COMPLIANCE, PRIVACY & AI ETHICS.md](../reviews/REVIEW_COMPLIANCE,%20PRIVACY%20&%20AI%20ETHICS.md) · [REVIEW_FINOPS & COST GOVERNANCE.md](../reviews/REVIEW_FINOPS%20&%20COST%20GOVERNANCE.md)
