# Fix a regression

1. Capture the failing case, expected output and first relevant error. Search that symptom in [known failures](../.memory/troubleshooting.md) if it recurs.
2. Reproduce on the original behavior with one deterministic test. Exclude setup errors. If intermittent, count failures over repeated identical trials.
3. Trace the first violated contract to its owner. Change only that cause and its regression test. If a hypothesis fails, use the new evidence before widening scope.
4. Rerun the same case and an unaffected neighbor. Report both counts under [root rules](../AGENTS.md). Record a new gotcha only if verified and reusable.
