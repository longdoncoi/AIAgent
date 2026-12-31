"""Immutable A2A AgentCard definitions (no mutable module-level singletons)."""

from __future__ import annotations

from dataclasses import dataclass

from src.agentic.domain.models import AgentName


@dataclass(frozen=True)
class AgentCardSpec:
    name: AgentName
    title: str
    description: str
    url: str
    skills: tuple[str, ...]
    streaming: bool = True

    def to_a2a_dict(self) -> dict[str, object]:
        return {
            "name": self.title,
            "description": self.description,
            "url": self.url.rstrip("/"),
            "version": "2.0.0",
            "capabilities": {"streaming": self.streaming, "pushNotifications": False},
            "defaultInputModes": ["text/plain"],
            "defaultOutputModes": ["text/plain"],
            "skills": [{"id": s, "name": s, "description": f"Execute {s}"} for s in self.skills],
        }


def build_agent_card(name: AgentName, *, url: str) -> AgentCardSpec:
    specs: dict[AgentName, tuple[str, str, tuple[str, ...]]] = {
        "chat": ("ChatAgent", "General conversational assistant with web search.", ("chat", "web_search")),
        "rag": ("RAGAgent", "Enterprise hybrid RAG and Knowledge Graph agent.", ("search_policy", "graph_qa")),
        "coding": (
            "CodingAgent",
            "Repository analysis and gVisor-sandboxed code execution agent.",
            ("repo_read", "repo_write", "code_exec"),
        ),
    }
    title, desc, skills = specs[name]
    return AgentCardSpec(name=name, title=title, description=desc, url=url, skills=skills)
