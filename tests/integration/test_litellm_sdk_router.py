"""End-to-end tests for in-process LiteLLM SDK Router (vLLM GPU -> llama.cpp CPU fallback).

Uses local OpenAI-compatible HTTP mock servers (no GPU or external network needed)
to exercise real ``litellm.Router`` routing, fallback, cooldown/recovery,
streaming, tool calling, structured output, embedding, and strict env guards.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from src.agentic.core.config import Settings
from src.agentic.llm import gateway
from src.agentic.llm.router import (
    BLOCKED_LITELLM_VERSIONS,
    aclose_router,
    get_configured_endpoints,
    get_router,
    load_router_config,
    reload_router,
)
from src.agentic.observability.metrics import MODEL_PROXY_FALLBACK_TOTAL
from src.agentic.rag.embedding import (
    LiteLLMRouterEmbedding,
    invalidate_embedding_provider_cache,
)


class _MockBackendState:
    def __init__(self, name: str, model_label: str) -> None:
        self.name = name
        self.model_label = model_label
        self.status_code = 200
        self.delay_seconds = 0.0
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self.calls.append(payload)

    def call_count(self) -> int:
        with self._lock:
            return len(self.calls)


@contextmanager
def _mock_openai_server(state: _MockBackendState) -> Iterator[str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                code = 200 if state.status_code == 200 else 503
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.record(body)
            if state.delay_seconds > 0:
                time.sleep(state.delay_seconds)
            if state.status_code != 200:
                err = json.dumps(
                    {
                        "error": {
                            "message": f"{state.name} simulated failure",
                            "type": "server_error",
                        }
                    }
                ).encode("utf-8")
                self.send_response(state.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            if self.path.endswith("/embeddings"):
                resp = json.dumps(
                    {
                        "object": "list",
                        "model": state.model_label,
                        "data": [
                            {"object": "embedding", "index": i, "embedding": [0.25, 0.5, 0.75, 1.0]}
                            for i, _ in enumerate(body.get("input", []))
                        ],
                        "usage": {"prompt_tokens": 4, "total_tokens": 4},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for token in ("hello ", f"from {state.name}"):
                    chunk = {
                        "id": "chatcmpl-stream-1",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": state.model_label,
                        "choices": [
                            {"index": 0, "delta": {"content": token}, "finish_reason": None}
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                final = {
                    "id": "chatcmpl-stream-1",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": state.model_label,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10},
                }
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                return

            if body.get("tools"):
                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": body["tools"][0]["function"]["name"],
                                "arguments": json.dumps({"city": "Hanoi"}),
                            },
                        }
                    ],
                }
                finish_reason = "tool_calls"
            elif isinstance(body.get("response_format"), dict):
                message = {
                    "role": "assistant",
                    "content": json.dumps({"verdict": "SAFE", "reason": f"ok:{state.name}"}),
                }
                finish_reason = "stop"
            else:
                message = {"role": "assistant", "content": f"reply:{state.name}"}
                finish_reason = "stop"

            resp = json.dumps(
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": state.model_label,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _write_router_config(
    tmp_path: Path,
    *,
    vllm_url: str,
    llama_url: str,
    embed_url: str,
    allowed_fails: int = 2,
    cooldown_time: float = 1.0,
    timeout: float = 2.0,
) -> Path:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "litellm_settings": {"drop_params": True, "telemetry": False, "set_verbose": False},
        "model_list": [
            {
                "model_name": "reasoning-llm",
                "litellm_params": {
                    "model": "openai/mock-vllm-72b",
                    "api_base": vllm_url,
                    "api_key": "os.environ/VLLM_API_KEY",
                },
            },
            {
                "model_name": "coding-llm",
                "litellm_params": {
                    "model": "openai/mock-vllm-coder",
                    "api_base": vllm_url,
                    "api_key": "os.environ/VLLM_API_KEY",
                },
            },
            {
                "model_name": "llama-chat-backup",
                "litellm_params": {
                    "model": "openai/mock-custom-cpu",
                    "api_base": llama_url,
                    "api_key": "os.environ/LLAMA_API_KEY",
                },
            },
            {
                "model_name": "text-embedding-bge",
                "litellm_params": {
                    "model": "openai/BAAI/bge-m3",
                    "api_base": embed_url,
                    "api_key": "os.environ/EMBEDDING_API_KEY",
                },
            },
        ],
        "router_settings": {
            "routing_strategy": "least-busy",
            "num_retries": 0,
            "retry_after": 0,
            "timeout": timeout,
            "allowed_fails": allowed_fails,
            "cooldown_time": cooldown_time,
            "enable_pre_call_checks": True,
            "fallbacks": [
                {"reasoning-llm": ["llama-chat-backup"]},
                {"coding-llm": ["llama-chat-backup"]},
            ],
        },
    }
    cfg_path = cfg_dir / "litellm_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


class _Verdict(BaseModel):
    verdict: str
    reason: str


@tool
def get_weather(city: str) -> str:
    """Return weather for a city."""
    return f"sunny in {city}"


@pytest.mark.asyncio
async def test_litellm_router_vllm_primary_and_llamacpp_fallback_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm_state = _MockBackendState("vllm-gpu", "mock-vllm-72b")
    llama_state = _MockBackendState("llama-cpu", "mock-custom-cpu")
    embed_state = _MockBackendState("embed-cpu", "BAAI/bge-m3")

    with (
        _mock_openai_server(vllm_state) as vllm_url,
        _mock_openai_server(llama_state) as llama_url,
        _mock_openai_server(embed_state) as embed_url,
    ):
        _write_router_config(
            tmp_path,
            vllm_url=vllm_url,
            llama_url=llama_url,
            embed_url=embed_url,
            allowed_fails=2,
            cooldown_time=1.0,
            timeout=1.5,
        )
        test_settings = Settings(
            environment="test",
            project_root=tmp_path,
            enable_prompt_cache=False,
            vllm_api_key="sk-test-vllm",
            llama_api_key="sk-test-llama",
            embedding_api_key="sk-test-embed",
            litellm_local_model_cost_map=True,
            litellm_telemetry=False,
        )
        monkeypatch.setattr("src.agentic.llm.router.get_settings", lambda: test_settings)
        monkeypatch.setattr("src.agentic.llm.gateway.get_settings", lambda: test_settings)
        gateway.reload_gateway_config()

        import litellm

        router = get_router(test_settings)
        assert litellm.telemetry is False
        assert str(getattr(litellm, "__version__", "")) not in BLOCKED_LITELLM_VERSIONS
        roles = {ep.role for ep in get_configured_endpoints(test_settings)}
        assert roles == {"primary", "backup", "embedding"}

        # 1. Normal GPU route preserves SystemMessage and routes to vLLM
        llm = gateway.get_llm(alias="reasoning-llm", temperature=0.0, streaming=False)
        res_ok = await llm.ainvoke(
            [SystemMessage(content="keep-me"), HumanMessage(content="ping")]
        )
        assert res_ok.content == "reply:vllm-gpu"
        assert vllm_state.calls[0]["messages"][0]["role"] == "system"
        assert vllm_state.calls[0]["messages"][0]["content"] == "keep-me"
        assert llama_state.call_count() == 0

        # 2. Tool calling & structured output on primary vLLM
        bound = llm.bind_tools([get_weather])
        tool_resp = await bound.ainvoke([HumanMessage(content="weather in Hanoi?")])
        assert tool_resp.tool_calls and tool_resp.tool_calls[0]["args"] == {"city": "Hanoi"}

        structured = llm.with_structured_output(_Verdict, method="json_schema")
        verdict = await structured.ainvoke([HumanMessage(content="check safety")])
        assert isinstance(verdict, _Verdict) and verdict.verdict == "SAFE"
        assert verdict.reason == "ok:vllm-gpu"

        # 3. Streaming on primary vLLM
        stream_llm = gateway.get_llm(alias="reasoning-llm", temperature=0.0, streaming=True)
        chunks = [ch.content async for ch in stream_llm.astream([HumanMessage(content="hi")])]
        assert "".join(str(c) for c in chunks) == "hello from vllm-gpu"

        # 4. Failover vLLM (500) -> llama.cpp CPU fallback (even with custom model name)
        before_fb = MODEL_PROXY_FALLBACK_TOTAL.labels(
            requested_alias="reasoning-llm", observed_model="mock-custom-cpu"
        )._value.get()
        vllm_state.status_code = 500
        fb_resp = await llm.ainvoke([HumanMessage(content="need fallback")])
        assert fb_resp.content == "reply:llama-cpu"
        after_fb = MODEL_PROXY_FALLBACK_TOTAL.labels(
            requested_alias="reasoning-llm", observed_model="mock-custom-cpu"
        )._value.get()
        assert after_fb >= before_fb + 1

        # 5. Structured output works during fallback to llama.cpp CPU
        fb_verdict = await structured.ainvoke([HumanMessage(content="check fallback safety")])
        assert isinstance(fb_verdict, _Verdict) and fb_verdict.reason == "ok:llama-cpu"

        # 6. Embedding routes to dedicated embedding endpoint via litellm.Router
        embedder = LiteLLMRouterEmbedding(model_name="text-embedding-bge", timeout=5.0, max_retries=0)
        vec = await embedder._aget_text_embedding("hello")
        assert vec == [0.25, 0.5, 0.75, 1.0]
        assert embed_state.call_count() == 1

        # 7. Recovery after cooldown brings primary vLLM back online
        vllm_state.status_code = 200
        gateway.reload_gateway_config()
        recovered_llm = gateway.get_llm(alias="reasoning-llm", temperature=0.0, streaming=False)
        res_recovered = await recovered_llm.ainvoke([HumanMessage(content="back online")])
        assert res_recovered.content == "reply:vllm-gpu"
        assert router is not None

        await aclose_router()
        invalidate_embedding_provider_cache()


def test_litellm_router_strict_env_fails_closed_without_keys(tmp_path: Path) -> None:
    _write_router_config(
        tmp_path,
        vllm_url="http://vllm-svc:8001/v1",
        llama_url="http://llama-backup-svc:8080/v1",
        embed_url="http://embedding-svc:8081/v1",
    )
    reload_router()
    strict_settings = Settings.model_construct(
        environment="production",
        project_root=tmp_path,
        litellm_api_key="sk-real-prod-key-12345",
        vllm_api_key="",
        llama_api_key="",
        embedding_api_key="",
        reasoning_llm_api_base="",
        fast_llm_api_base="",
        coding_llm_api_base="",
        llama_backup_api_base="",
        embedding_api_base="",
        vllm_base_url="",
        llama_chat_base_url="",
        llama_embed_base_url="",
        litellm_router_redis_enabled=False,
        redis_url="",
        litellm_local_model_cost_map=True,
        litellm_telemetry=False,
    )
    with pytest.raises(RuntimeError, match="VLLM_API_KEY"):
        load_router_config(strict_settings)

    placeholder_settings = strict_settings.model_copy(
        update={
            "vllm_api_key": "sk-vllm-dummy",
            "llama_api_key": "sk-real-llama-key",
            "embedding_api_key": "sk-real-embed-key",
        }
    )
    with pytest.raises(RuntimeError, match="placeholder api_key"):
        load_router_config(placeholder_settings)
    reload_router()
