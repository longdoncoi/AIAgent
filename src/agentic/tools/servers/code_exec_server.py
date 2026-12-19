"""FastMCP / MCPServer for Sandboxed Code Execution (Port 9001)."""

import argparse
import asyncio
import contextlib
import json
import logging
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

# mcp>=2.0.0 exposes MCPServer; retain FastMCP import compatibility for legacy v1 deployments.
try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP  # type: ignore

from src.agentic.core.config import get_settings, is_strict_env

_k8s_clients: dict[tuple[int, str, str], tuple[Any, httpx.AsyncClient]] = {}


@asynccontextmanager
async def _acquire_k8s_client(
    base_url: str, verify: str, timeout: int, *, reuse: bool = True
) -> AsyncIterator[Any]:
    """Borrow a loop-scoped Kubernetes client unless isolated reuse is disabled."""
    if not reuse:
        async with httpx.AsyncClient(
            base_url=base_url,
            verify=verify,
            timeout=httpx.Timeout(min(timeout, 10)),
        ) as client:
            yield client
        return
    loop = asyncio.get_running_loop()
    stale = [k for k, (stored_loop, _cli) in _k8s_clients.items() if stored_loop.is_closed()]
    for k in stale:
        _k8s_clients.pop(k, None)
    key = (id(loop), base_url, verify)
    entry = _k8s_clients.get(key)
    if entry is None or entry[0] is not loop or entry[1].is_closed:
        cli = httpx.AsyncClient(
            base_url=base_url,
            verify=verify,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=50, keepalive_expiry=30.0),
        )
        _k8s_clients[key] = (loop, cli)
    yield _k8s_clients[key][1]


async def aclose_code_exec_clients() -> None:
    """Close pooled Kubernetes pod client pools cleanly."""
    entries = list(_k8s_clients.values())
    _k8s_clients.clear()
    for loop_ref, cli in entries:
        if not cli.is_closed and not loop_ref.is_closed():
            await cli.aclose()

logger = logging.getLogger(__name__)
mcp = FastMCP(
    "code_exec_server", instructions="Executes Python and shell code in a controlled environment."
)

# UX-only guardrails. A substring denylist is NOT a security boundary for a
# general-purpose execution tool; real isolation is the gVisor/Docker sandbox.
PROHIBITED_COMMAND_PATTERNS = [
    "rm -rf /",
    "mkfs",
    ":(){ :|:& };:",
    "dd if=/dev/zero",
    "shutdown",
    "reboot",
    "init 0",
    "/etc/shadow",
    "/etc/passwd",
    "pty.spawn",
    "socket.socket",
    "nc -e",
    "bash -i",
]


def _bounded_timeout(timeout: int) -> int:
    return max(1, min(timeout, get_settings().max_execution_timeout_seconds, 60))


_MAX_SANDBOX_OUTPUT_CHARS = 32_768
# Hard byte ceiling applied while reading process/pod logs. Reading everything
# first and truncating afterwards let a multi-GB `print` exhaust the MCP
# server before the output was ever bounded.
_MAX_SANDBOX_LOG_BYTES = 128 * 1024


def _truncate_output(text: str, limit: int = _MAX_SANDBOX_OUTPUT_CHARS) -> str:
    """Bound stdout/stderr returned by sandboxed execution to prevent OOM and context bloat."""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [output truncated at {limit} chars; omitted {omitted} chars]"


async def _read_limited(
    stream: asyncio.StreamReader | None, limit: int
) -> tuple[bytes, bool]:
    """Read at most ``limit`` bytes; report whether more data was available."""
    if stream is None:
        return b"", False
    chunks: list[bytes] = []
    remaining = limit + 1
    while remaining > 0:
        chunk = await stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    data = b"".join(chunks)
    return data[:limit], len(data) > limit


async def _feed_stdin(
    proc: asyncio.subprocess.Process, payload: bytes | None
) -> None:
    stdin = getattr(proc, "stdin", None)
    if stdin is None:
        return
    try:
        if payload:
            stdin.write(payload)
            await stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        with contextlib.suppress(Exception):
            stdin.close()


async def _communicate_bounded(
    proc: asyncio.subprocess.Process,
    payload: bytes | None,
    timeout: float,
) -> tuple[int | None, bytes, bytes]:
    """Collect stdout/stderr without buffering unbounded child output.

    Stdin is fed concurrently with reads so a command that prints while still
    consuming its script cannot deadlock on a full stdout pipe. Real
    subprocesses always expose ``asyncio.StreamReader`` pipes here (the spawn
    sites pass ``stdout=PIPE``/``stderr=PIPE``); alternate process objects that
    only implement ``communicate()`` keep that contract.
    """
    stdout_stream = getattr(proc, "stdout", None)
    stderr_stream = getattr(proc, "stderr", None)
    if not isinstance(stdout_stream, asyncio.StreamReader) or not isinstance(
        stderr_stream, asyncio.StreamReader
    ):
        try:
            raw_out, raw_err = await asyncio.wait_for(
                proc.communicate(input=payload), timeout=timeout
            )
        except TimeoutError:
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
            raise
        return proc.returncode, raw_out or b"", raw_err or b""

    feed = asyncio.create_task(_feed_stdin(proc, payload))
    reads = asyncio.gather(
        _read_limited(stdout_stream, _MAX_SANDBOX_LOG_BYTES),
        _read_limited(stderr_stream, _MAX_SANDBOX_LOG_BYTES),
    )
    try:
        (stdout, stdout_truncated), (stderr, stderr_truncated) = await asyncio.wait_for(
            reads, timeout=timeout
        )
    except TimeoutError:
        with contextlib.suppress(Exception):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        feed.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await feed
        raise
    if stdout_truncated or stderr_truncated:
        with contextlib.suppress(Exception):
            proc.kill()
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except TimeoutError:
        with contextlib.suppress(Exception):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
    feed.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await feed
    return proc.returncode, stdout, stderr


def _build_isolated_env() -> dict[str, str]:
    """Scrubs sensitive credentials and API keys from child environment."""
    safe_keys = {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "TMP",
        "TEMP",
        "PYTHONIOENCODING",
        "LC_ALL",
        "LANG",
    }
    return {k: v for k, v in os.environ.items() if k.upper() in safe_keys}


def _k8s_api_config() -> tuple[str, str, str] | None:
    """Return in-cluster API endpoint, token and CA certificate paths."""
    host = os.environ.get("KUBERNETES_SERVICE_HOST")
    port = os.environ.get("KUBERNETES_SERVICE_PORT_HTTPS", "443")
    token_path = os.environ.get(
        "KUBERNETES_SERVICE_ACCOUNT_TOKEN_FILE",
        "/var/run/secrets/kubernetes.io/serviceaccount/token",
    )
    ca_path = os.environ.get(
        "KUBERNETES_SERVICE_ACCOUNT_CA_FILE",
        "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt",
    )
    if not host or not Path(token_path).is_file() or not Path(ca_path).is_file():
        return None
    return f"https://{host}:{port}", token_path, ca_path


def _is_k8s_available() -> bool:
    """Check whether the in-cluster Kubernetes API credentials are available."""
    settings = get_settings()
    if not (settings.enable_k8s_sandbox or "KUBERNETES_SERVICE_HOST" in os.environ):
        return False
    return _k8s_api_config() is not None


async def _run_k8s_pod(
    pod: Mapping[str, object],
    namespace: str,
    pod_name: str,
    timeout: int,
    *,
    script_payload: str | None = None,
    script_filename: str = "payload.py",
) -> tuple[str, int]:
    """Create, monitor and remove an ephemeral sandbox Pod via the Kubernetes API."""
    config = _k8s_api_config()
    if config is None:
        raise RuntimeError("Kubernetes in-cluster API credentials are unavailable")

    api_url, token_path, ca_path = config
    token = (
        await asyncio.to_thread(Path(token_path).read_text, encoding="utf-8")
    ).strip()
    headers = {"Authorization": f"Bearer {token}"}
    pod_path = f"/api/v1/namespaces/{namespace}/pods"
    instance_path = f"{pod_path}/{pod_name}"
    secret_name = f"{pod_name}-script"
    secret_path = f"/api/v1/namespaces/{namespace}/secrets/{secret_name}"
    created = False
    secret_created = False

    async with _acquire_k8s_client(api_url, ca_path, timeout) as client:
        req_timeout = httpx.Timeout(min(timeout, 10))
        try:
            if script_payload is not None:
                secret_body = {
                    "apiVersion": "v1",
                    "kind": "Secret",
                    "metadata": {"name": secret_name, "namespace": namespace},
                    "type": "Opaque",
                    "stringData": {script_filename: script_payload},
                }
                s_resp = await client.post(
                    f"/api/v1/namespaces/{namespace}/secrets",
                    json=secret_body,
                    headers=headers,
                    timeout=req_timeout,
                )
                s_resp.raise_for_status()
                secret_created = True
            response = await client.post(pod_path, json=pod, headers=headers, timeout=req_timeout)
            response.raise_for_status()
            created = True

            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            while True:
                if loop.time() >= deadline:
                    raise TimeoutError
                response = await client.get(instance_path, headers=headers, timeout=req_timeout)
                response.raise_for_status()
                status = response.json().get("status", {})
                phase = status.get("phase")
                if phase in {"Succeeded", "Failed"}:
                    container_statuses = status.get("containerStatuses") or []
                    terminated = (
                        container_statuses[0].get("state", {}).get("terminated", {})
                        if container_statuses
                        else {}
                    )
                    exit_code = int(terminated.get("exitCode", 1 if phase == "Failed" else 0))
                    break
                await asyncio.sleep(0.25)

            response = await client.get(
                f"{instance_path}/log",
                headers=headers,
                timeout=req_timeout,
                # K8s supports a hard byte ceiling on log retrieval. Without
                # it the API server streams the whole log into this process.
                params={"limitBytes": str(_MAX_SANDBOX_LOG_BYTES)},
            )
            response.raise_for_status()
            return _truncate_output(response.text), exit_code
        finally:
            if created:
                try:
                    await client.delete(
                        instance_path,
                        headers=headers,
                        timeout=req_timeout,
                        params={"gracePeriodSeconds": "0", "propagationPolicy": "Background"},
                    )
                except Exception:
                    logger.warning("Failed to clean up Kubernetes sandbox pod %s", pod_name)
            if secret_created:
                try:
                    await client.delete(
                        secret_path,
                        headers=headers,
                        timeout=req_timeout,
                        params={"gracePeriodSeconds": "0", "propagationPolicy": "Background"},
                    )
                except Exception:
                    logger.warning("Failed to clean up Kubernetes sandbox secret %s", secret_name)


async def _execute_in_k8s_sandbox(code_or_cmd: str, is_python: bool, timeout: int = 30) -> str:
    """Executes execution payload inside an isolated ephemeral Kubernetes Pod with gVisor sandbox."""
    settings = get_settings()
    pod_name = f"sandbox-{uuid.uuid4().hex[:8]}"
    timeout = _bounded_timeout(timeout)
    image = (
        "python:3.12-slim@sha256:a0e2dd78cc679ddfffea960fe45ecfcff9ac2f68d67917a0edfcde5c2100151b"
        if is_python
        else "alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc"
    )
    script_filename = "payload.py" if is_python else "payload.sh"
    command_flag = ["python", f"/sandbox/{script_filename}"] if is_python else ["sh", f"/sandbox/{script_filename}"]

    overrides = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": settings.k8s_sandbox_namespace,
            "labels": {"app": "agentic-sandbox", "sandbox": "untrusted"},
        },
        "spec": {
            "runtimeClassName": settings.k8s_sandbox_runtime_class,
            "automountServiceAccountToken": False,
            "activeDeadlineSeconds": timeout + 5,
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "runner",
                    "image": image,
                    "command": command_flag,
                    "resources": {
                        "limits": {"cpu": "500m", "memory": "256Mi"},
                        "requests": {"cpu": "100m", "memory": "64Mi"},
                    },
                    "securityContext": {
                        "allowPrivilegeEscalation": False,
                        "readOnlyRootFilesystem": True,
                        "runAsNonRoot": True,
                        "runAsUser": 65534,
                        "capabilities": {"drop": ["ALL"]},
                        "seccompProfile": {"type": "RuntimeDefault"},
                    },
                    "volumeMounts": [
                        {"name": "tmp", "mountPath": "/tmp"},
                        {"name": "sandbox-script", "mountPath": "/sandbox", "readOnly": True},
                    ],
                }
            ],
            "volumes": [
                {"name": "tmp", "emptyDir": {"medium": "Memory", "sizeLimit": "64Mi"}},
                {"name": "sandbox-script", "secret": {"secretName": f"{pod_name}-script"}},
            ],
        },
    }

    try:
        out_str, exit_code = await asyncio.wait_for(
            _run_k8s_pod(
                overrides,
                settings.k8s_sandbox_namespace,
                pod_name,
                timeout,
                script_payload=code_or_cmd,
                script_filename=script_filename,
            ),
            timeout=timeout + 2,
        )
        output = [f"[KUBERNETES GVISOR SANDBOX ACTIVE: pod={pod_name}]"]
        if out_str:
            output.append(f"STDOUT:\n{out_str}")
        output.append(f"Exit Code: {exit_code}")
        return "\n".join(output)
    except TimeoutError:
        return f"Kubernetes sandbox execution timed out after {timeout} seconds."
    except Exception as e:
        if is_strict_env(settings):
            # Strict environments must fail closed: host Docker is not an
            # equivalent isolation boundary to the gVisor pod.
            raise
        logger.warning(f"Kubernetes sandbox execution error ({e}). Attempting Docker fallback.")
        if _is_docker_available():
            return await _execute_in_docker(code_or_cmd, is_python=is_python, timeout=timeout)
        raise


def _is_docker_available() -> bool:
    """Checks whether Docker daemon is active and usable for containerized sandbox."""
    settings = get_settings()
    if is_strict_env(settings) or not settings.enable_docker_sandbox:
        return False
    if not shutil.which("docker"):
        return False
    try:
        res = shutil.which("docker")
        return bool(res)
    except Exception:
        return False


async def _execute_in_docker(code_or_cmd: str, is_python: bool, timeout: int = 30) -> str:
    """Executes execution payload inside an isolated, un-networked ephemeral Docker container."""
    timeout = _bounded_timeout(timeout)
    container_name = f"agentic-sandbox-{uuid.uuid4().hex[:12]}"
    # Feed the payload over stdin instead of bind-mounting a host temp file:
    # a bind mount breaks when the daemon is remote and leaks the host path
    # namespace into the container.
    docker_args = [
        "run",
        "-i",
        "--rm",
        "--name",
        container_name,
        "--network",
        "none",
        "--read-only",
        "--user",
        "65534:65534",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "64",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "--memory",
        "512m",
        "--cpus",
        "1.0",
        (
            "python:3.12-slim@sha256:a0e2dd78cc679ddfffea960fe45ecfcff9ac2f68d67917a0edfcde5c2100151b"
            if is_python
            else "alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc"
        ),
    ]
    docker_args.extend(["python", "-"] if is_python else ["sh", "-s"])

    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            *docker_args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        returncode, stdout, stderr = await _communicate_bounded(
            proc, code_or_cmd.encode("utf-8"), timeout
        )
        out_str = _truncate_output(stdout.decode("utf-8", errors="replace"))
        err_str = _truncate_output(stderr.decode("utf-8", errors="replace"))
        output = ["[DOCKER SANDBOX ISOLATION ACTIVE]"]
        if out_str:
            output.append(f"STDOUT:\n{out_str}")
        if err_str:
            output.append(f"STDERR:\n{err_str}")
        output.append(f"Exit Code: {returncode}")
        return "\n".join(output)
    except TimeoutError:
        try:
            if proc is not None:
                proc.kill()
                await proc.wait()
            cleanup = await asyncio.create_subprocess_exec(
                "docker", "rm", "-f", container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await cleanup.wait()
        except Exception:
            pass
        return f"Execution timed out in container after {timeout} seconds."
    except Exception as e:
        return f"Docker execution error: {e!s}"


async def execute_python_code(code: str, timeout: int = 30) -> str:
    """Executes Python code in an isolated environment with scrubbed credentials."""
    timeout = _bounded_timeout(timeout)
    # Check for obvious destructive commands
    for pattern in PROHIBITED_COMMAND_PATTERNS:
        if pattern in code:
            return f"Security Exception: Execution blocked due to prohibited pattern: '{pattern}'."

    # 1. Prefer Kubernetes gVisor Pod Sandbox if in Kubernetes cluster
    if _is_k8s_available():
        try:
            return await _execute_in_k8s_sandbox(code, is_python=True, timeout=timeout)
        except Exception as e:
            logger.warning(f"K8s sandbox execution failed: {e}")

    # 2. Prefer Docker container isolation if local Docker daemon is available
    if _is_docker_available():
        return await _execute_in_docker(code, is_python=True, timeout=timeout)

    settings = get_settings()
    if is_strict_env(settings) or not settings.allow_host_code_execution:
        return (
            "Security Exception: Host subprocess execution is strictly disabled in production. "
            "An isolated container sandbox (Kubernetes gVisor / Docker) is required."
        )

    safe_env = _build_isolated_env()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                code,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tmp_dir,
                env=safe_env,
            )
            returncode, stdout, stderr = await _communicate_bounded(proc, None, timeout)
            out_str = _truncate_output(stdout.decode("utf-8", errors="replace"))
            err_str = _truncate_output(stderr.decode("utf-8", errors="replace"))

            output = ["[SUBPROCESS ISOLATION]"]
            if out_str:
                output.append(f"STDOUT:\n{out_str}")
            if err_str:
                output.append(f"STDERR:\n{err_str}")
            output.append(f"Exit Code: {returncode}")
            return "\n".join(output) if output else "Executed with no output (Exit Code: 0)"
        except TimeoutError:
            try:
                if proc is not None:
                    proc.kill()
                    res_w = proc.wait()
                    if asyncio.iscoroutine(res_w):
                        await res_w
            except Exception:
                pass
            return f"Execution timed out after {timeout} seconds."
        except Exception as e:
            return f"Execution error: {e!s}"


async def execute_bash_command(command: str, timeout: int = 30) -> str:
    """Executes shell command in an isolated environment with scrubbed credentials."""
    timeout = _bounded_timeout(timeout)
    for pattern in PROHIBITED_COMMAND_PATTERNS:
        if pattern in command:
            return f"Security Exception: Execution blocked due to prohibited pattern: '{pattern}'."

    # 1. Prefer Kubernetes gVisor Pod Sandbox if in Kubernetes cluster
    if _is_k8s_available():
        try:
            return await _execute_in_k8s_sandbox(command, is_python=False, timeout=timeout)
        except Exception as e:
            logger.warning(f"K8s sandbox execution failed: {e}")

    # 2. Prefer Docker container isolation if local Docker daemon is available
    if _is_docker_available():
        return await _execute_in_docker(command, is_python=False, timeout=timeout)

    settings = get_settings()
    if is_strict_env(settings) or not settings.allow_host_code_execution:
        return (
            "Security Exception: Host shell execution is strictly disabled in production. "
            "An isolated container sandbox (Kubernetes gVisor / Docker) is required."
        )

    safe_env = _build_isolated_env()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tmp_dir,
                env=safe_env,
            )
            returncode, stdout, stderr = await _communicate_bounded(proc, None, timeout)
            out_str = _truncate_output(stdout.decode("utf-8", errors="replace"))
            err_str = _truncate_output(stderr.decode("utf-8", errors="replace"))

            output = []
            if out_str:
                output.append(f"STDOUT:\n{out_str}")
            if err_str:
                output.append(f"STDERR:\n{err_str}")
            output.append(f"Exit Code: {returncode}")
            return "\n".join(output) if output else "Command executed with no output."
        except TimeoutError:
            try:
                if proc is not None:
                    proc.kill()
                    res_w = proc.wait()
                    if asyncio.iscoroutine(res_w):
                        await res_w
            except Exception:
                pass
            return f"Command timed out after {timeout} seconds."
        except Exception as e:
            return f"Command execution error: {e!s}"


@mcp.tool()
async def code_exec_python(code: str, timeout: int = 30) -> str:
    """Execute Python code in an isolated subprocess.

    Args:
        code: The Python script string to execute.
        timeout: Maximum execution time in seconds.
    """
    return await execute_python_code(code, timeout=timeout)


@mcp.tool()
async def code_exec_bash(command: str, timeout: int = 30) -> str:
    """Execute a bash or shell command.

    Args:
        command: The terminal command string.
        timeout: Maximum execution time in seconds.
    """
    return await execute_bash_command(command, timeout=timeout)


def get_sandbox_capabilities_core() -> str:
    """Return non-sensitive sandbox isolation capabilities and execution limits as JSON."""
    settings = get_settings()
    k8s_available = _is_k8s_available()
    docker_available = _is_docker_available()
    sandbox_available = k8s_available or docker_available
    payload = {
        "server": "code_exec_server",
        "k8s_gvisor_available": k8s_available,
        "docker_available": docker_available,
        "host_execution_allowed": (
            not is_strict_env(settings) and bool(settings.allow_host_code_execution)
        ),
        "max_timeout_seconds": min(int(settings.max_execution_timeout_seconds), 60),
        "max_output_chars": _MAX_SANDBOX_OUTPUT_CHARS,
        # Docker applies the no-network flag directly; Kubernetes relies on
        # the deployed NetworkPolicy, which is part of the sandbox contract.
        "network_isolated": sandbox_available,
        "read_only_root_fs": sandbox_available,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def get_prohibited_patterns_core() -> str:
    """Return guardrail command patterns blocked prior to sandbox dispatch."""
    return json.dumps({"prohibited_patterns": list(PROHIBITED_COMMAND_PATTERNS)}, indent=2)


def build_debug_execution_prompt_core(
    code: str, stderr: str, exit_code: int = 1
) -> list[dict[str, str]]:
    """Build a structured debugging prompt for a failed sandbox execution."""
    bounded_code = _truncate_output(code, limit=4096)
    bounded_stderr = _truncate_output(stderr, limit=4096)
    return [
        {
            "role": "user",
            "content": (
                f"Analyze why this sandboxed execution failed with exit code {exit_code}.\n"
                "Identify the root cause and provide a minimal, safe fix.\n\n"
                f"Code/Command:\n```\n{bounded_code}\n```\n\n"
                f"Captured STDERR:\n```\n{bounded_stderr}\n```"
            ),
        }
    ]


def build_write_unit_test_prompt_core(
    target_module: str, behavior: str
) -> list[dict[str, str]]:
    """Build a structured prompt for authoring isolated pytest unit tests."""
    return [
        {
            "role": "user",
            "content": (
                f"Write isolated pytest unit tests for module '{target_module}'.\n"
                f"Target behavior to verify: {behavior}\n"
                "Mock external network/filesystem side effects, verify both happy path "
                "and failure/edge cases, and ensure deterministic execution."
            ),
        }
    ]


@mcp.resource(
    "sandbox://environment/capabilities",
    name="sandbox_capabilities",
    title="Sandbox Capabilities",
    description="Active sandbox isolation backend, timeout bounds, and resource limits.",
    mime_type="application/json",
)
async def sandbox_capabilities_resource() -> str:
    """Expose active sandbox runtime isolation metadata as an MCP resource."""
    return await asyncio.to_thread(get_sandbox_capabilities_core)


@mcp.resource(
    "sandbox://policies/prohibited-patterns",
    name="sandbox_prohibited_patterns",
    title="Prohibited Command Patterns",
    description="Command patterns blocked before sandbox container creation.",
    mime_type="application/json",
)
async def sandbox_prohibited_patterns_resource() -> str:
    """Expose the list of prohibited execution patterns as an MCP resource."""
    return get_prohibited_patterns_core()


@mcp.prompt(
    name="debug_execution_failure",
    title="Debug Execution Failure",
    description="Analyze a failed sandboxed run from source snippet, stderr, and exit code.",
)
async def debug_execution_failure_prompt(
    code: str, stderr: str, exit_code: int = 1
) -> list[dict[str, Any]]:
    """Prompt template for debugging a failed code execution."""
    return build_debug_execution_prompt_core(code, stderr, exit_code)


@mcp.prompt(
    name="write_unit_test",
    title="Write Unit Test",
    description="Generate an isolated pytest unit test suite for a target module.",
)
async def write_unit_test_prompt(target_module: str, behavior: str) -> list[dict[str, Any]]:
    """Prompt template for writing unit tests."""
    return build_write_unit_test_prompt_core(target_module, behavior)


def main() -> None:
    from src.agentic.tools.servers.security import run_mcp_server

    parser = argparse.ArgumentParser(description="Code Execution MCP Server")
    parser.add_argument("--port", type=int, default=9001, help="Port to listen on (HTTP mode)")
    parser.add_argument(
        "--transport",
        type=str,
        default="stdio",
        choices=["stdio", "sse", "streamable-http"],
        help="MCP transport",
    )
    args = parser.parse_args()
    run_mcp_server(mcp, transport=args.transport, port=args.port)


if __name__ == "__main__":
    main()
