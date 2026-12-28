# Supervisor and agents

Paths below start in `src/agentic/`. Follow only the failing transition.

| Symptom | Contract to verify |
| --- | --- |
| Previous turn leaks | `orchestrator/state.py` builds a new turn_id, resets turn fields and preserves conversation history. Nodes return partial updates. |
| Incorrect routing | Compare PlannerStep with Step and `configs/prompts/planner.md`. Dispatch only dependency-ready steps. Fence prior outputs as untrusted. |
| Duplicate execution | Check [A2A retry scope](protocols-networking.md) or Temporal workflow ID before permitting a retry. |
| Approval stalls | Check [the grant](safety-hitl.md), durable pending record and queue lease. In production HTTP authorizes and enqueues. The worker resumes the checkpoint. |
| Final answer differs | Only a single low-risk chat step with fast path enabled, zero reflections and no degradation can bypass reflection. Check citations before finalization. |

## Agent boundary

- `agents/{chat,rag,coding}/` use agent-specific prompts. Compare discovery and dispatch aliases with [A2A registration](../../.agents/skills/add-subagent/SKILL.md).
- For RAG, verify tenant, roles, department and owner from signed context before hybrid retrieval and again before output. Tool arguments cannot grant access. Preserve source citations and abstain when evidence is missing.
- For ingestion, use Settings.data_root, tenant/source provenance and the distributed lock. Keep the manifest in redis-state and the rebuildable mirror in redis-cache. Check duplicate ingestion, stale leaf removal and Qdrant/KG isolation after deletion.
- Strict readiness includes neural reranker warm-up. Exercise cold starts separately from warm requests.
