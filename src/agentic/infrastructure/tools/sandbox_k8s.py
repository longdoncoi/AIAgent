"""Hardened Kubernetes gVisor sandbox runner (ConfigMap script mount — NO etcd Secret)."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

from src.agentic.domain.config import SandboxConfig
from src.agentic.ports.tools import SandboxResult

logger = logging.getLogger(__name__)


class KubernetesGVisorSandbox:
    """Executes untrusted Python/Bash inside ephemeral gVisor Pods.

    Fixes v1 defects:
    1. Uses ephemeral ConfigMap (never etcd-backed Kubernetes Secret) matching
       tightened ``deploy/k8s/sandbox-rbac.yaml`` permissions.
    2. Propagates real Kubernetes API errors instead of masking 403/RBAC failures
       as "Host subprocess execution disabled".
    3. Keeps full hardening: automountServiceAccountToken=false, readOnlyRootFS,
       UID/GID 65534, cap-drop ALL, seccomp RuntimeDefault, bounded log reads.
    """

    def __init__(self, config: SandboxConfig) -> None:
        self._config = config

    def _run_sync(self, language: str, code: str, timeout_seconds: int, tenant_id: str) -> SandboxResult:
        from kubernetes import client
        from kubernetes import config as k8s_config
        from kubernetes.client.rest import ApiException

        try:
            k8s_config.load_incluster_config()
        except Exception:
            k8s_config.load_kube_config()

        v1 = client.CoreV1Api()
        ns = self._config.k8s_namespace
        run_id = uuid.uuid4().hex[:12]
        pod_name = f"sbx-{run_id}"
        cm_name = f"{pod_name}-script"
        ext = "py" if language == "python" else "sh"
        cmd = ["python3", f"/script/run.{ext}"] if language == "python" else ["sh", f"/script/run.{ext}"]
        image = "python:3.12-slim" if language == "python" else "busybox:1.36"
        labels = {
            "app": "agentic-sandbox",
            "sandbox": "untrusted",
            "agentic.io/tenant": tenant_id[:63],
            "agentic.io/run": run_id,
        }

        cm = client.V1ConfigMap(
            metadata=client.V1ObjectMeta(name=cm_name, namespace=ns, labels=labels),
            data={f"run.{ext}": code},
        )
        pod = client.V1Pod(
            metadata=client.V1ObjectMeta(name=pod_name, namespace=ns, labels=labels),
            spec=client.V1PodSpec(
                runtime_class_name=self._config.k8s_runtime_class,
                restart_policy="Never",
                automount_service_account_token=False,
                active_deadline_seconds=timeout_seconds,
                security_context=client.V1PodSecurityContext(
                    run_as_non_root=True,
                    run_as_user=65534,
                    run_as_group=65534,
                    seccomp_profile=client.V1SeccompProfile(type="RuntimeDefault"),
                ),
                volumes=[
                    client.V1Volume(
                        name="script",
                        config_map=client.V1ConfigMapVolumeSource(name=cm_name, default_mode=0o444),
                    ),
                    client.V1Volume(
                        name="tmp",
                        empty_dir=client.V1EmptyDirVolumeSource(size_limit="64Mi"),
                    ),
                ],
                containers=[
                    client.V1Container(
                        name="runner",
                        image=image,
                        command=cmd,
                        security_context=client.V1SecurityContext(
                            read_only_root_filesystem=True,
                            allow_privilege_escalation=False,
                            capabilities=client.V1Capabilities(drop=["ALL"]),
                        ),
                        resources=client.V1ResourceRequirements(
                            requests={"cpu": "100m", "memory": "128Mi"},
                            limits={"cpu": "500m", "memory": "256Mi"},
                        ),
                        volume_mounts=[
                            client.V1VolumeMount(name="script", mount_path="/script", read_only=True),
                            client.V1VolumeMount(name="tmp", mount_path="/tmp"),
                        ],
                    )
                ],
            ),
        )

        created_pod = False
        created_cm = False
        try:
            v1.create_namespaced_config_map(ns, cm)
            created_cm = True
            v1.create_namespaced_pod(ns, pod)
            created_pod = True

            deadline = time.monotonic() + timeout_seconds + 15
            exit_code = 1
            timed_out = False
            while time.monotonic() < deadline:
                status = v1.read_namespaced_pod_status(pod_name, ns).status
                phase = getattr(status, "phase", "")
                if phase in {"Succeeded", "Failed"}:
                    c_statuses = getattr(status, "container_statuses", None) or []
                    if c_statuses and c_statuses[0].state and c_statuses[0].state.terminated:
                        exit_code = int(c_statuses[0].state.terminated.exit_code or 0)
                    else:
                        exit_code = 0 if phase == "Succeeded" else 1
                    break
                time.sleep(0.25)
            else:
                timed_out = True
                exit_code = 124

            raw_logs = v1.read_namespaced_pod_log(
                pod_name, ns, limit_bytes=self._config.max_log_bytes
            )
            truncated = len(raw_logs.encode("utf-8")) >= self._config.max_log_bytes
            return SandboxResult(
                exit_code=exit_code,
                stdout=raw_logs,
                stderr="Execution timed out." if timed_out else "",
                timed_out=timed_out,
                truncated=truncated,
            )
        except ApiException as exc:
            # Propagate real K8s API / RBAC error instead of hiding behind misleading message!
            logger.error("K8s gVisor sandbox API error (%s): %s", exc.status, exc.reason)
            raise RuntimeError(f"K8s sandbox failed ({exc.status}): {exc.reason}") from exc
        finally:
            if created_pod:
                try:
                    v1.delete_namespaced_pod(pod_name, ns, grace_period_seconds=0)
                except Exception:
                    logger.debug("Sandbox pod cleanup failed for %s", pod_name, exc_info=True)
            if created_cm:
                try:
                    v1.delete_namespaced_config_map(cm_name, ns)
                except Exception:
                    logger.debug("Sandbox ConfigMap cleanup failed for %s", cm_name, exc_info=True)

    async def execute(
        self,
        language: str,
        code: str,
        *,
        timeout_seconds: int,
        tenant_id: str,
    ) -> SandboxResult:
        eff_timeout = max(1, min(timeout_seconds, self._config.execution_timeout_seconds))
        return await asyncio.to_thread(self._run_sync, language, code, eff_timeout, tenant_id)

    async def aclose(self) -> None:
        return None
