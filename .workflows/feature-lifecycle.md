# Add behavior

1. Identify the public contract, allowed input and rejected case. Check for an existing implementation before adding one.
2. Write the smallest observable acceptance test. Record the missing behavior and a passing compatibility case on the baseline.
3. Implement one vertical slice. Use the relevant [skill](../.agents/skills/) for registration. Touch callers, policies or manifests only when the contract requires it.
4. Repeat both cases. Compare scores on fixed inputs for prompt, routing or RAG changes. Follow [preflight](pr-preflight.md) at handoff.
5. Record architectural decisions only when a durable boundary changes.
