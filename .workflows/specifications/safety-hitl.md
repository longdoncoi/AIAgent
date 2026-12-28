# Authorization and two-phase approval

## Edge

- Test tokens are test-only. Verify OIDC/JWKS, allowed algorithms, scopes and JTI revocation. Strict redis-state outage must fail closed (503). Keep rate-limit local fallback disabled in strict deployments.
- FastAPI owns CORS. Keep admin routes off public ingress. Check network policy and service identity separately.
- Probe raw and normalized inputs, obfuscation and benign controls. Check PII and API key masking across split stream chunks while preserving citations. Redact trace and error payloads.

## Tool invocation

1. Resolve `configs/policies.yaml` and the agent allowlist. Deny undeclared tools. Enforce time and resource caps. Plan approval alone cannot authorize a gated call.
2. Propagate ToolCallApprovalRequired through the graph to interrupt with exact tool name and arguments. Persist tenant, owner, thread and step. Require same-tenant review and four eyes in strict environments.
3. Only the authorized signer holds APPROVAL_PRIVATE_KEY. Bind the Ed25519 capability to step, owner, fingerprint, allowed tool, argument digest and expiry. Support key rotation.
4. Agents verify and narrow the grant. MCP verifies both signatures and scope at execution. Reject altered arguments, expired grants and replay. Use durable single-use state.
5. Check the queued resume against the current interrupt and checkpoint lease. Verify denial produces zero side effects and approved replay executes once.

## Deployment

Keep role secrets separate. Fail startup on misplaced keys. Test strict mTLS and per-principal access. Sandbox workloads need restricted privileges, quotas and egress limits. Block access to secrets and raw/index data via repository tools.
