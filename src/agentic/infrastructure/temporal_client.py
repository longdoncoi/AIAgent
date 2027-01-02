"""Infrastructure Temporal WorkflowEngineProtocol client with AES-256-GCM payload encryption."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.agentic.domain.config import ProtocolsConfig
from src.agentic.infrastructure.crypto import KeyringAESGCM, derive_subkey


class TemporalWorkflowEngine:
    """Lazy-connecting Temporal client implementing WorkflowEngineProtocol."""

    def __init__(
        self,
        config: ProtocolsConfig,
        *,
        fallback_secret: str = "",
        strict: bool = False,
    ) -> None:
        self._config = config
        self._fallback_secret = fallback_secret
        self._strict = strict
        self._client: Any | None = None

    async def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        from temporalio.api.common.v1 import Payload
        from temporalio.client import Client
        from temporalio.converter import DataConverter, PayloadCodec

        if self._config.temporal_payload_key and self._config.temporal_payload_key.get_secret_value().strip():
            secret = self._config.temporal_payload_key.get_secret_value().strip()
        elif self._strict:
            raise RuntimeError("TEMPORAL_PAYLOAD_KEY is required for Temporal client in strict mode.")
        else:
            secret = self._fallback_secret
        cipher = KeyringAESGCM(
            active_kid="t1",
            keys={"t1": derive_subkey(secret, "agentic.temporal.payload.v2")},
        )
        strict_flag = self._strict
        encoding = b"binary/encrypted-aes-gcm-v2"

        class _Codec(PayloadCodec):
            async def encode(self, payloads: Sequence[Payload]) -> list[Payload]:
                return [
                    Payload(metadata={"encoding": encoding}, data=cipher.encrypt(p.SerializeToString()))
                    for p in payloads
                ]

            async def decode(self, payloads: Sequence[Payload]) -> list[Payload]:
                out: list[Payload] = []
                for p in payloads:
                    if p.metadata.get("encoding") == encoding:
                        out.append(Payload.FromString(cipher.decrypt(p.data)))
                    elif strict_flag:
                        raise ValueError("Refusing unencrypted Temporal payload in strict mode.")
                    else:
                        out.append(p)
                return out

        self._client = await Client.connect(
            self._config.temporal_host,
            namespace=self._config.temporal_namespace,
            tls=self._config.temporal_tls_enabled,
            data_converter=DataConverter(payload_codec=_Codec()),
        )
        return self._client

    async def start_agent_workflow(
        self,
        *,
        workflow_id: str,
        tenant_id: str,
        owner_id: str,
        thread_id: str,
        steps: list[dict[str, object]],
    ) -> str:
        client = await self._ensure_client()
        enriched = [
            {**s, "tenant_id": tenant_id, "owner_id": owner_id, "thread_id": thread_id}
            for s in steps
        ]
        handle = await client.start_workflow(
            "AgentExecutionWorkflow",
            args=[
                enriched,
                self._config.temporal_heartbeat_timeout_seconds,
                self._config.temporal_continue_as_new_events,
            ],
            id=workflow_id,
            task_queue=self._config.temporal_task_queue,
        )
        return str(handle.id)

    async def signal(
        self,
        workflow_id: str,
        signal_name: str,
        payload: dict[str, object] | None = None,
    ) -> None:
        client = await self._ensure_client()
        handle = client.get_workflow_handle(workflow_id)
        if payload is not None:
            await handle.signal(signal_name, payload)
        else:
            await handle.signal(signal_name)

    async def describe(self, workflow_id: str) -> dict[str, object]:
        client = await self._ensure_client()
        handle = client.get_workflow_handle(workflow_id)
        desc = await handle.describe()
        return {"id": str(desc.id), "status": str(desc.status)}

    async def aclose(self) -> None:
        self._client = None
