# GitHub governance runbook

This runbook closes the repository-side release controls: protected `main`,
required reviews/status checks, protected release tags, and a production
environment with required reviewers and no administrator bypass.

The code in this repository can be complete while these controls are still
absent on GitHub. `scripts/setup_github_governance.py` is the reproducible
source of truth; do not claim they are enabled until `--verify-only` passes.

## 1. Preconditions

- A token with repository **Administration: write** and **Contents: read**
  (classic PAT with `repo` + `admin:repo_hook` is sufficient for most orgs).
- The token owner must be allowed to manage the `production` environment.
- At least two GitHub users or teams with read access to the repository for
  production deployment approval.
- The required status check names must match the CI job names exactly:
  - `Lint, Type Check & Vulnerability Audit`
  - `Test Suite & Quality Evaluation Gate`
  - `Validate Deployment Manifests (fail-closed)`

## 2. Dry run

```bash
python scripts/setup_github_governance.py \
  --repo OWNER/REPO \
  --reviewer-user alice \
  --reviewer-user bob
```

This prints the branch protection, branch ruleset, tag ruleset, and environment
payloads without changing anything.

## 3. Apply

```bash
export GITHUB_TOKEN=...   # never commit or paste this value into an issue
python scripts/setup_github_governance.py \
  --repo OWNER/REPO \
  --apply \
  --reviewer-user alice \
  --reviewer-user bob
```

The script is idempotent:

- `main` branch protection: one approving review, code-owner review, stale
  review dismissal, last-push approval, linear history, no force push/deletion,
  administrators included.
- `main-protection` ruleset: active, **no bypass actors**.
- `release-tag-protection` ruleset: `refs/tags/v*`, active, no bypass actors.
- `production` environment: protected branches only, required reviewers,
  self-review prevented, admin bypass disabled where the API supports it.

## 4. Verify

```bash
python scripts/setup_github_governance.py \
  --repo OWNER/REPO \
  --verify-only
```

The command exits non-zero if any control is missing. It is safe to run in a
scheduled governance audit job with a read-only token that can read
administration settings.

### Administrator bypass remains true

Some GitHub plans expose `can_admins_bypass` as a read-only field in the REST
API. If the script reports:

```
production environment still allows administrator bypass
```

open **Settings → Environments → production** and clear **Allow administrators
to bypass configured protection rules**, then re-run `--verify-only`. Do not
mark the environment compliant until the API reports `can_admins_bypass: false`.

## 5. Release tag flow

1. Merge the tested source commit to `main`; all required checks must pass.
2. Create the attestation-only commit that changes exactly
   `evidence/signoff/release-board.json`. Copy the template and have all nine
   seats sign the **source commit** (the sole parent).
3. Create the annotated release tag on the attestation commit:
   ```bash
   git tag -a v1.2.3 -m "Release v1.2.3" <attestation-commit>
   git push origin v1.2.3
   ```
4. CI validates the two-commit shape with
   `scripts/validate_release_signoff.py`, runs the strict release gate, and
   only then publishes images and updates GitOps.
5. If validation fails, delete the tag **before** any artifact is published,
   fix the evidence, and repeat. The tag ruleset blocks force updates and
   deletion by non-bypass actors, so a release manager must perform the
   corrective action through the documented break-glass process.

## 6. Evidence to retain

- Output of `--verify-only` with the timestamp and repository.
- GitHub Actions run URLs for the tag build.
- `evidence/prr/release-gate.json` artifact.
- `evidence/e2e/live-stack.json`, `evidence/load/soak_stats.csv`, and
  `evidence/chaos/chaos-drill.json` artifacts (see
  [live-release-verification.md](live-release-verification.md)).
- Signed `release-board.json` (in the attestation commit only).
