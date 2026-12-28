# Measure one change at a time

Before implementation, name the behavior, smallest owning symbol, acceptance criterion and repeatable probe.
Use the same fixture, versions, options and environment on both runs. Record the baseline revision and any local differences.
A new regression test or temporary probe may supply the baseline. When live access is missing, use an isolated fixture for the behavior it can actually verify. Confirm the intended failure before changing the implementation.

| Change | Compare before and after |
| --- | --- |
| Bug, feature or test | Named cases passing/total plus expected and observed output. Include a negative or unaffected case. |
| Refactor | Equivalent results on identical cases and the targeted metric, e.g. function lines against the repo budget |
| Performance, cost or tokens | Same workload, model/tokenizer and cache state. Record sample size, warm-up, units, median and spread. Keep a quality check. |
| Config, schema or security | Rendered diff or migration state and allowed/denied case counts on an isolated target |

For each independent change report `path:symbol | test/command + input | criterion | baseline → result | evidence`.
Group hunks only when one probe covers them all. Include failures/skips and redact secrets.
Diff size alone cannot prove behavior. If a comparison is invalid, rerun or mark it unverified. Never infer success from old artifacts.

## Scope and exit

- Search a scoped path with `rg -n -C 3`. Expand only for an unresolved dependency or failing check. Reuse results until that area changes.
- Inspect `git diff -- <paths>` against initial status, including new files separately. Leave unrelated cleanup, formatting and user changes alone.
- For guidance, count physical lines including blanks, check relative links and affected contract tests. Compare token counts on the same files with the same tokenizer. Label bytes as bytes if tokenization is unavailable.
- Keep each instruction file ≤200 lines. Link to one owner for shared rules. Archive historical results separately from active guidance.

## Markdown length check

Run from the repo root in a POSIX shell. Includes untracked, non-ignored Markdown.

```sh
uv run --no-sync python -c "
from pathlib import Path
from subprocess import check_output
names = check_output(['git', 'ls-files', '-co', '--exclude-standard', '-z', '*.md'])
paths = [Path(name) for name in names.decode().split(chr(0)) if name]
sizes = {str(p): len(p.read_text(encoding='utf-8').splitlines()) for p in paths if p.is_file()}
over = {p: n for p, n in sizes.items() if n > 200}
print(len(sizes), max(sizes.values()), over)
raise SystemExit(bool(over))
"
```
