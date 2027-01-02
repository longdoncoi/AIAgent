"""Hardened Docker sandbox for local development ONLY (blocked in strict envs)."""

from __future__ import annotations

import asyncio
import subprocess

from src.agentic.domain.config import SandboxConfig
from src.agentic.ports.tools import SandboxResult


class DockerDevSandbox:
    """Ephemeral no-network container runner strictly forbidden in staging/production."""

    def __init__(self, config: SandboxConfig, *, strict: bool) -> None:
        if strict:
            raise ValueError("DockerDevSandbox is forbidden in strict environments; use KubernetesGVisorSandbox.")
        self._config = config

    def _run_sync(self, language: str, code: str, timeout_seconds: int) -> SandboxResult:
        image = "python:3.12-slim" if language == "python" else "busybox:1.36"
        runner = ["python3", "-c", code] if language == "python" else ["sh", "-c", code]
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
            "--memory=256m",
            "--cpus=0.5",
            image,
            *runner,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds, check=False)
            limit = self._config.max_log_bytes
            stdout = proc.stdout[:limit]
            stderr = proc.stderr[:limit]
            truncated = len(proc.stdout) > limit or len(proc.stderr) > limit
            return SandboxResult(proc.returncode, stdout, stderr, timed_out=False, truncated=truncated)
        except subprocess.TimeoutExpired:
            return SandboxResult(124, "", "Execution timed out.", timed_out=True)

    async def execute(
        self,
        language: str,
        code: str,
        *,
        timeout_seconds: int,
        tenant_id: str,
    ) -> SandboxResult:
        eff_timeout = max(1, min(timeout_seconds, self._config.execution_timeout_seconds))
        return await asyncio.to_thread(self._run_sync, language, code, eff_timeout)

    async def aclose(self) -> None:
        return None
