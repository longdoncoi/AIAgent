"""Redis keys and atomic Lua scripts used by the distributed chat queue.

Keeping the scripts in a dedicated module makes the queue's locking and
reclaim invariants reviewable on their own; ``queue.py`` only orchestrates the
commands around them.
"""

from __future__ import annotations

ACTIVE_SLOTS_KEY = "agentic:chat:active_slots"
WAIT_QUEUE_KEY = "agentic:chat:wait_queue"
JOB_QUEUE_KEY = "agentic:chat:job_queue"
JOB_INFLIGHT_KEY = "agentic:chat:job_inflight"
JOB_INFLIGHT_DEADLINES_KEY = "agentic:chat:job_inflight_deadlines"
JOB_RETRY_KEY = "agentic:chat:job_retry"
JOB_KEY_PREFIX = "agentic:chat:job:"
JOB_CLAIM_PREFIX = "agentic:chat:job-claim:"
APPROVAL_DEDUPE_PREFIX = "agentic:chat:approval-dedupe:"

# Reclaim expired in-flight async jobs back onto the ready queue.
# KEYS[1] = inflight_deadlines zset, KEYS[2] = inflight list, KEYS[3] = job_queue list
# ARGV[1] = now_epoch (float)
RECLAIM_EXPIRED_JOBS_SCRIPT = """
local expired = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 32)
local moved = 0
for _, job_id in ipairs(expired) do
    redis.call('ZREM', KEYS[1], job_id)
    local removed = redis.call('LREM', KEYS[2], 1, job_id)
    if removed > 0 then
        redis.call('RPUSH', KEYS[3], job_id)
        moved = moved + 1
    end
end
-- Reconcile in-flight entries that never received a deadline (worker crash
-- between BLMOVE and ZADD). They would otherwise be stranded forever.
local inflight = redis.call('LRANGE', KEYS[2], 0, 63)
for _, job_id in ipairs(inflight) do
    if redis.call('ZSCORE', KEYS[1], job_id) == false then
        redis.call('LREM', KEYS[2], 1, job_id)
        redis.call('RPUSH', KEYS[3], job_id)
        moved = moved + 1
    end
end
return moved
"""

# Promote retryable jobs whose backoff elapsed back onto the ready queue.
# KEYS[1] = retry zset (member=job_id, score=due epoch), KEYS[2] = job_queue list
# ARGV[1] = now_epoch (float)
REQUEUE_DUE_JOBS_SCRIPT = """
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 32)
for _, job_id in ipairs(due) do
    redis.call('ZREM', KEYS[1], job_id)
    redis.call('RPUSH', KEYS[2], job_id)
end
return #due
"""

# Renew a job claim only while it still belongs to this worker, and extend the
# in-flight visibility deadline in the same atomic operation.
# KEYS[1] = claim key, KEYS[2] = inflight deadlines zset
# ARGV[1] = worker_id, ARGV[2] = claim ttl millis, ARGV[3] = deadline epoch,
# ARGV[4] = job_id
RENEW_JOB_CLAIM_SCRIPT = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then
    return 0
end
redis.call('PEXPIRE', KEYS[1], ARGV[2])
redis.call('ZADD', KEYS[2], ARGV[3], ARGV[4])
return 1
"""

# Atomic admission + FIFO queue check in Redis.
# KEYS[1] = active_slots zset (member=ticket_id, score=expiry_epoch)
# KEYS[2] = wait_queue zset (member=ticket_id, score=enqueue_epoch)
# ARGV[1] = ticket_id
# ARGV[2] = now_epoch (float)
# ARGV[3] = active_expiry_epoch (float)
# ARGV[4] = wait_stale_cutoff_epoch (float)
# ARGV[5] = max_concurrent (int)
# ARGV[6] = max_queue_depth (int)
# Returns: {status, position, active_count, wait_count}
# status: 1 = acquired, 0 = queued, -1 = queue_full
TRY_ACQUIRE_SCRIPT = """
local now = tonumber(ARGV[2])
local active_expiry = tonumber(ARGV[3])
local wait_cutoff = tonumber(ARGV[4])
local max_concurrent = tonumber(ARGV[5])
local max_queue_depth = tonumber(ARGV[6])
local ticket = ARGV[1]

redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', wait_cutoff)

local active = redis.call('ZCARD', KEYS[1])
local waiting = redis.call('ZCARD', KEYS[2])
local rank = redis.call('ZRANK', KEYS[2], ticket)

if redis.call('ZSCORE', KEYS[1], ticket) ~= false then
    return {1, 0, active, waiting}
end

if rank == false then
    if waiting >= max_queue_depth then
        return {-1, waiting, active, waiting}
    end
    redis.call('ZADD', KEYS[2], now, ticket)
    waiting = waiting + 1
    rank = redis.call('ZRANK', KEYS[2], ticket)
end

-- Fill every currently free slot from the FIFO queue in this atomic turn.
-- This avoids the old head-only admission bottleneck when several slots are
-- released together.
local free_slots = max_concurrent - active
if free_slots > 0 then
    local candidates = redis.call('ZRANGE', KEYS[2], 0, free_slots - 1)
    for _, candidate in ipairs(candidates) do
        redis.call('ZREM', KEYS[2], candidate)
        redis.call('ZADD', KEYS[1], active_expiry, candidate)
    end
    active = active + #candidates
    waiting = waiting - #candidates
end

if redis.call('ZSCORE', KEYS[1], ticket) ~= false then
    return {1, 0, active, waiting}
end
rank = redis.call('ZRANK', KEYS[2], ticket)
return {0, tonumber(rank) + 1, active, waiting}
"""

RELEASE_SLOT_SCRIPT = """
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('ZREM', KEYS[2], ARGV[1])
return {redis.call('ZCARD', KEYS[1]), redis.call('ZCARD', KEYS[2])}
"""

# Extend an active slot's expiry atomically, but only while the ticket is
# still present (a slot that was reclaimed is never resurrected).
# KEYS[1] = active_slots zset, ARGV[1] = ticket_id, ARGV[2] = new expiry epoch
RENEW_SLOT_SCRIPT = """
if redis.call('ZSCORE', KEYS[1], ARGV[1]) == false then
    return 0
end
redis.call('ZADD', KEYS[1], ARGV[2], ARGV[1])
return 1
"""
