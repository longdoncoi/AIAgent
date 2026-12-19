"""Apply and verify GitHub repository governance for the release pipeline.

The script is dry-run by default. ``--apply`` requires a token with repository
administration permission and fails closed if the resulting state does not
match the release policy.

GitHub's REST API does not expose the environment "allow administrators to
bypass" toggle in the create/update body on every plan. The script sends it,
falls back if the API rejects the field, and then verifies the live value. If
the value is still true, the script exits non-zero with the exact manual step.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, cast

import httpx

DEFAULT_REQUIRED_CHECKS = [
    "Lint, Type Check & Vulnerability Audit",
    "Test Suite & Quality Evaluation Gate",
    "Validate Deployment Manifests (fail-closed)",
]
API_VERSION = "2022-11-28"


def protection_payload(required_checks: list[str]) -> dict[str, Any]:
    """Branch protection for main: PR review, linear history, no force push."""
    return {
        "required_status_checks": {
            "strict": True,
            "contexts": required_checks,
        },
        "enforce_admins": True,
        "required_pull_request_reviews": {
            "dismiss_stale_reviews": True,
            "require_code_owner_reviews": True,
            "required_approving_review_count": 1,
            "require_last_push_approval": True,
        },
        "restrictions": None,
        "required_linear_history": True,
        "allow_force_pushes": False,
        "allow_deletions": False,
        "required_conversation_resolution": True,
    }


def ruleset_payload(
    required_checks: list[str], name: str = "main-protection"
) -> dict[str, Any]:
    """Repository ruleset with no bypass actors, including administrators."""
    return {
        "name": name,
        "target": "branch",
        "enforcement": "active",
        "bypass_actors": [],
        "conditions": {
            "ref_name": {
                "include": ["refs/heads/main"],
                "exclude": [],
            }
        },
        "rules": [
            {"type": "deletion"},
            {"type": "non_fast_forward"},
            {"type": "required_linear_history"},
            {
                "type": "pull_request",
                "parameters": {
                    "required_approving_review_count": 1,
                    "dismiss_stale_reviews_on_push": True,
                    "require_code_owner_review": True,
                    "require_last_push_approval": True,
                    "required_review_thread_resolution": True,
                },
            },
            {
                "type": "required_status_checks",
                "parameters": {
                    "strict_required_status_checks_policy": True,
                    "required_status_checks": [
                        {"context": context} for context in required_checks
                    ],
                },
            },
        ],
    }


def tag_ruleset_payload(name: str = "release-tag-protection") -> dict[str, Any]:
    """Protect release tags from deletion and force updates."""
    return {
        "name": name,
        "target": "tag",
        "enforcement": "active",
        "bypass_actors": [],
        "conditions": {
            "ref_name": {
                "include": ["refs/tags/v*"],
                "exclude": [],
            }
        },
        "rules": [
            {"type": "deletion"},
            {"type": "non_fast_forward"},
        ],
    }


def environment_payload(
    reviewers: list[dict[str, Any]], *, prevent_self_review: bool = True
) -> dict[str, Any]:
    """Production environment: protected branches, reviewers, no admin bypass."""
    return {
        "wait_timer": 0,
        "prevent_self_review": prevent_self_review,
        "reviewers": reviewers,
        "deployment_branch_policy": {
            "protected_branches": True,
            "custom_branch_policies": False,
        },
        # Not accepted by every GitHub plan/API version; the caller retries
        # without it and verifies the live value afterwards.
        "can_admins_bypass": False,
    }


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
    }


def _existing_reviewers(environment: dict[str, Any]) -> list[dict[str, Any]]:
    for rule in environment.get("protection_rules") or []:
        if rule.get("type") == "required_reviewers":
            return [
                {"type": item["type"], "id": item["reviewer"]["id"]}
                for item in rule.get("reviewers") or []
                if item.get("type") and item.get("reviewer", {}).get("id")
            ]
    return []


def _resolve_reviewers(
    client: httpx.Client, org: str, users: list[str], teams: list[str]
) -> list[dict[str, Any]]:
    reviewers: list[dict[str, Any]] = []
    for login in users:
        response = client.get(f"/users/{login}")
        response.raise_for_status()
        reviewers.append({"type": "User", "id": response.json()["id"]})
    for team in teams:
        if "/" not in team:
            raise SystemExit(
                f"--reviewer-team must be 'org/team-slug', received {team!r}"
            )
        team_org, slug = team.split("/", 1)
        if team_org != org:
            raise SystemExit(
                f"--reviewer-team {team!r} is outside the repository organisation {org!r}"
            )
        response = client.get(f"/orgs/{org}/teams/{slug}")
        response.raise_for_status()
        reviewers.append({"type": "Team", "id": response.json()["id"]})
    return reviewers


def _apply_environment(
    client: httpx.Client, repo: str, environment: str, payload: dict[str, Any]
) -> dict[str, Any]:
    url = f"/repos/{repo}/environments/{environment}"
    response = client.put(url, json=payload)
    if response.status_code == 422 and "can_admins_bypass" in payload:
        fallback = dict(payload)
        fallback.pop("can_admins_bypass")
        response = client.put(url, json=fallback)
        if response.is_success:
            print(
                "WARNING: GitHub rejected can_admins_bypass in the API body; "
                "the live value is verified below and may require the UI toggle."
            )
    response.raise_for_status()
    return cast(dict[str, Any], response.json())


def _upsert_ruleset(
    client: httpx.Client, repo: str, payload: dict[str, Any]
) -> dict[str, Any]:
    response = client.get(f"/repos/{repo}/rulesets")
    response.raise_for_status()
    existing = next(
        (item for item in response.json() if item.get("name") == payload["name"]),
        None,
    )
    if existing is None:
        created = client.post(f"/repos/{repo}/rulesets", json=payload)
        created.raise_for_status()
        return cast(dict[str, Any], created.json())
    updated = client.put(f"/repos/{repo}/rulesets/{existing['id']}", json=payload)
    updated.raise_for_status()
    return cast(dict[str, Any], updated.json())


def _verify(
    client: httpx.Client, repo: str, environment: str, required_checks: list[str]
) -> list[str]:
    errors: list[str] = []

    protection = client.get(f"/repos/{repo}/branches/main/protection")
    if protection.status_code != 200:
        errors.append(
            f"main branch protection is not readable (HTTP {protection.status_code})"
        )
    else:
        body = protection.json()
        if (body.get("enforce_admins") or {}).get("enabled") is not True:
            errors.append("branch protection does not enforce rules for administrators")
        if (body.get("allow_force_pushes") or {}).get("enabled") is not False:
            errors.append("branch protection allows force pushes")
        if (body.get("allow_deletions") or {}).get("enabled") is not False:
            errors.append("branch protection allows branch deletion")
        reviews = body.get("required_pull_request_reviews")
        if not isinstance(reviews, dict):
            errors.append("branch protection does not require pull-request reviews")
        elif int(reviews.get("required_approving_review_count") or 0) < 1:
            errors.append("branch protection requires zero approving reviews")
        checks = body.get("required_status_checks") or {}
        contexts = set(checks.get("contexts") or [])
        missing = set(required_checks) - contexts
        if missing:
            errors.append(f"branch protection is missing required checks: {sorted(missing)}")

    rulesets = client.get(f"/repos/{repo}/rulesets")
    if rulesets.status_code != 200:
        errors.append(f"rulesets are not readable (HTTP {rulesets.status_code})")
    else:
        for name in ("main-protection", "release-tag-protection"):
            ruleset = next(
                (item for item in rulesets.json() if item.get("name") == name),
                None,
            )
            if ruleset is None:
                errors.append(f"repository ruleset {name!r} is missing")
                continue
            if ruleset.get("enforcement") != "active":
                errors.append(f"repository ruleset {name!r} is not active")
            if ruleset.get("bypass_actors"):
                errors.append(f"repository ruleset {name!r} allows bypass actors")

    env = client.get(f"/repos/{repo}/environments/{environment}")
    if env.status_code != 200:
        errors.append(f"environment {environment!r} is not readable")
    else:
        body = env.json()
        if body.get("can_admins_bypass") is not False:
            errors.append(
                "production environment still allows administrator bypass; "
                "disable 'Allow administrators to bypass configured protection rules' "
                "in Settings > Environments, then re-run --verify-only"
            )
        if not _existing_reviewers(body):
            errors.append("production environment has no required reviewers")
        policy = body.get("deployment_branch_policy") or {}
        if policy.get("protected_branches") is not True:
            errors.append("production environment does not require a protected branch")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""))
    parser.add_argument("--environment", default="production")
    parser.add_argument("--ruleset-name", default="main-protection")
    parser.add_argument("--api-url", default="https://api.github.com")
    parser.add_argument("--required-check", action="append", dest="required_checks")
    parser.add_argument("--reviewer-user", action="append", default=[])
    parser.add_argument("--reviewer-team", action="append", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="write the governance state")
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="only verify the current governance state",
    )
    args = parser.parse_args(argv)

    if not args.repo or "/" not in args.repo:
        raise SystemExit("--repo owner/name (or GITHUB_REPOSITORY) is required")
    if (args.apply or args.verify_only) and not args.token:
        raise SystemExit("GITHUB_TOKEN with repository administration permission is required")

    required_checks = args.required_checks or DEFAULT_REQUIRED_CHECKS
    org = args.repo.split("/", 1)[0]
    protection = protection_payload(required_checks)
    ruleset = ruleset_payload(required_checks, name=args.ruleset_name)
    tag_ruleset = tag_ruleset_payload()
    env = environment_payload([])

    if not args.apply and not args.verify_only:
        print("DRY RUN: no GitHub state will be changed.")
        print(f"Repository: {args.repo}")
        print(f"Required checks: {required_checks}")
        print("Branch protection payload:")
        print(protection)
        print("Ruleset payload:")
        print(ruleset)
        print("Release tag ruleset payload:")
        print(tag_ruleset)
        print("Environment payload (reviewers must be supplied with --reviewer-user/--reviewer-team):")
        print(env)
        print("Re-run with --apply and a token to enforce this state.")
        return 0

    with httpx.Client(
        base_url=args.api_url.rstrip("/"),
        headers=_headers(args.token),
        timeout=30.0,
    ) as client:
        if args.apply:
            current = client.get(f"/repos/{args.repo}/environments/{args.environment}")
            existing_reviewers = (
                _existing_reviewers(current.json()) if current.status_code == 200 else []
            )
            resolved = _resolve_reviewers(
                client, org, args.reviewer_user, args.reviewer_team
            )
            reviewers = resolved or existing_reviewers
            if not reviewers:
                raise SystemExit(
                    "At least one --reviewer-user or --reviewer-team is required "
                    "for the production environment"
                )
            env = environment_payload(reviewers)

            response = client.put(
                f"/repos/{args.repo}/branches/main/protection", json=protection
            )
            response.raise_for_status()
            _upsert_ruleset(client, args.repo, ruleset)
            _upsert_ruleset(client, args.repo, tag_ruleset)
            _apply_environment(client, args.repo, args.environment, env)
            print("Governance state applied; verifying...")

        errors = _verify(client, args.repo, args.environment, required_checks)

    if errors:
        print("::error::GitHub governance verification FAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("GitHub governance verification PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
