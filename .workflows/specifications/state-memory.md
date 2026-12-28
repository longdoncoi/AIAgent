# Persistence checks

## Ownership and recovery

- `thread_registry.py` atomically claims public IDs per principal. Bind internal IDs to tenant and owner. Validate current thread, owner and interrupt step before resume.
- Keep checkpoint HMAC secrets independent from S2S tokens. Verify rotated signatures and reject unsigned production state.
- In FastAPI lifespan use AsyncPostgresSaver with async pools and `aget_state`. Check `/readyz` against storage and both Redis instances. Use the [migration skill](../../.agents/skills/db-migration/SKILL.md) for schema changes.
- Durable checkpoints, nonces, thread registry, revocations and invalidation counters belong in redis-state. Cache eviction must not erase them. RedisSaver stores blobs once per thread, channel and version. Check hydration and pruning.

## Retention and audit

- Check post-finalize consolidation, scoped retrieval, retention and dead-letter recovery independently. For SQLite tests use an isolated temporary directory.
- Preserve audit order with chain_seq, prev_hash and the advisory transaction lock. Keep immutability triggers and restricted grants. Offload synchronous recording and verify with `scripts/verify_audit_chain.py`.
- Separate owner erasure from explicit tenant corpus purge. Check both Redis stores, pending approvals, checkpoints, LTM and affected indexes. Verify an unrelated owner survives. Audit actor and target IDs.
- Check backup checksum, upload result and actual [restore evidence](../../docs/runbooks/live-release-verification.md). A successful backup alone cannot establish RPO.
