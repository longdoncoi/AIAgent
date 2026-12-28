# Transport and caching

## A2A

- Resolve `/.well-known/agent-card.json` and compare the advertised endpoint with `a2a/client.py`. Check `POST /a2a` for message/send, message/stream, tasks/get and tasks/cancel.
- Verify service token rotation, signed caller, target, tenant, owner, thread, turn and step. Keep the shared idempotency result and lock scoped to that identity. A key alone cannot bypass nonce checks.
- Reuse HTTP clients and close pools on shutdown. Retry a stream only before the first frame. Trace through both protocols with `traceparent`.

## MCP and inference

- Require stateless Streamable HTTP and JSON responses in production. Check X-Internal-Service-Token, X-Internal-Service-Name, caller allowlist, timeout and X-Approval-Grant at invocation. Preserve the last valid policy on reload failure. Limit local fallback to dev/test.
- For [MCP extensions](../../.agents/skills/add-mcp-tool/SKILL.md) check the corresponding server only. Retain path restrictions, output caps and sandbox isolation.
- Route ChatOpenAI, OpenAIEmbedding and AsyncOpenAI to LITELLM_BASE_URL. Keep the LiteLLM SDK out of the application. Check aliases in `configs/litellm_config.yaml` and [ports](../../.memory/techStack.md).

## Cache correctness

- RAG L1 and Redis L2 share tenant, department and role boundaries. Owner-only data requires private scope. Check invalidation generation in redis-state. Reject changed numbers, dates or versions and disable fuzzy fallback in strict environments.
- Redact both layers through `core/redaction.py` and preserve citations. Test a second tenant and stale data after invalidation.
- Prompt cache keys bind model alias, temperature and messages. Only eligible full-response calls at temperature ≤0.7 may hit. Bypass streaming, tool and structured invocations. Keep static system content first for prefix caching.
