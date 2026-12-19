"""Run real Chaos Mesh drills and record machine-readable evidence.

This script is intentionally fail-closed:

* it refuses to mutate a cluster without ``--confirm``;
* it requires an API URL and bearer token;
* it verifies both the disruption (readiness must fail closed) and recovery;
* it writes ``evidence/chaos/chaos-drill.json`` even when a scenario fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
POD_KILL = ROOT / "deploy" / "chaos" / "pod-kill.yaml"
NETWORK_PARTITION = ROOT / "deploy" / "chaos" / "network-partition.yaml"
EVIDENCE_PATH = ROOT / "evidence" / "chaos" / "chaos-drill.json"


def _load_document(path: Path) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise SystemExit(f"{path} must contain one YAML document")
    return document


def _kubectl_apply(document: dict[str, Any], namespace: str) -> None:
    document.setdefault("metadata", {})["namespace"] = namespace
    subprocess.run(
        ["kubectl", "apply", "-f", "-"],
        input=yaml.safe_dump(document),
        text=True,
        check=True,
    )


def _kubectl_delete(document: dict[str, Any], namespace: str) -> None:
    document.setdefault("metadata", {})["namespace"] = namespace
    subprocess.run(
        ["kubectl", "delete", "-f", "-", "--ignore-not-found=true"],
        input=yaml.safe_dump(document),
        text=True,
        check=True,
    )


def _wait_for_status(
    client: httpx.Client, path: str, expected: int, timeout_seconds: int
) -> tuple[bool, Any]:
    deadline = time.monotonic() + timeout_seconds
    last: Any = None
    while time.monotonic() < deadline:
        try:
            response = client.get(path)
            last = response.status_code
        except httpx.HTTPError as exc:
            last = f"{exc.__class__.__name__}: {exc}"
        if last == expected:
            return True, last
        time.sleep(2)
    return False, last


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _postgres_selector(raw: str) -> dict[str, str]:
    if "=" not in raw:
        raise SystemExit("--postgres-label must be key=value")
    key, value = raw.split("=", 1)
    return {key.strip(): value.strip()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", default="agentic-platform")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--token", default="")
    parser.add_argument("--postgres-label", default="cnpg.io/cluster=postgres")
    parser.add_argument("--evidence", type=Path, default=EVIDENCE_PATH)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    pod_kill = _load_document(POD_KILL)
    partition = _load_document(NETWORK_PARTITION)
    partition["spec"]["target"]["selector"]["labelSelectors"] = _postgres_selector(
        args.postgres_label
    )

    if args.dry_run:
        print("DRY RUN: no cluster resources will be changed.")
        print("PodChaos:")
        print(yaml.safe_dump(pod_kill))
        print("NetworkChaos:")
        print(yaml.safe_dump(partition))
        print("Planned checks: baseline ready, pod-kill availability, partition fail-closed, recovery.")
        return 0
    if not args.confirm:
        raise SystemExit("Refusing to mutate a cluster without --confirm")
    if not args.base_url or not args.token:
        raise SystemExit("--base-url and --token are required for a real chaos drill")
    if shutil.which("kubectl") is None:
        raise SystemExit("kubectl is not available on PATH")

    scenarios: list[dict[str, Any]] = []
    errors: list[str] = []
    headers = {"Authorization": f"Bearer {args.token}"}
    with httpx.Client(
        base_url=args.base_url.rstrip("/"),
        headers=headers,
        timeout=httpx.Timeout(30.0),
    ) as client:
        baseline_health = client.get("/healthz")
        baseline_ready = client.get("/readyz")
        baseline_ok = baseline_health.status_code == 200 and baseline_ready.status_code == 200
        scenarios.append(
            {
                "name": "baseline",
                "passed": baseline_ok,
                "health_status": baseline_health.status_code,
                "ready_status": baseline_ready.status_code,
            }
        )
        if not baseline_ok:
            errors.append("baseline health/readiness is not green")

        if baseline_ok:
            try:
                _kubectl_apply(pod_kill, args.namespace)
                recovered, observed = _wait_for_status(client, "/healthz", 200, 120)
                scenarios.append(
                    {
                        "name": "pod_kill_availability",
                        "passed": recovered,
                        "observed_status": observed,
                    }
                )
                if not recovered:
                    errors.append("API did not remain available after one pod kill")
            except subprocess.CalledProcessError as exc:
                errors.append(f"PodChaos apply failed: {exc}")
            finally:
                try:
                    _kubectl_delete(pod_kill, args.namespace)
                except subprocess.CalledProcessError as exc:
                    errors.append(f"PodChaos cleanup failed: {exc}")

            try:
                _kubectl_apply(partition, args.namespace)
                degraded, observed = _wait_for_status(client, "/readyz", 503, 90)
                scenarios.append(
                    {
                        "name": "partition_fail_closed",
                        "passed": degraded,
                        "observed_status": observed,
                    }
                )
                if not degraded:
                    errors.append("readiness did not fail closed during the DB partition")
            except subprocess.CalledProcessError as exc:
                errors.append(f"NetworkChaos apply failed: {exc}")
            finally:
                try:
                    _kubectl_delete(partition, args.namespace)
                except subprocess.CalledProcessError as exc:
                    errors.append(f"NetworkChaos cleanup failed: {exc}")

            recovered, observed = _wait_for_status(client, "/readyz", 200, 180)
            scenarios.append(
                {
                    "name": "partition_recovery",
                    "passed": recovered,
                    "observed_status": observed,
                }
            )
            if not recovered:
                errors.append("readiness did not recover after the DB partition was removed")

    payload = {
        "schema_version": "1.0",
        "artifact_type": "chaos_drill",
        "commit_sha": _git_sha(),
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "base_url_host": httpx.URL(args.base_url).host,
        "namespace": args.namespace,
        "scenarios": scenarios,
        "errors": errors,
        "passed": not errors,
    }
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if errors:
        print("::error::Chaos drill FAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("Chaos drill PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
