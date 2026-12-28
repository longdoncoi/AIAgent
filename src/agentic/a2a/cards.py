"""AgentCard / AgentSkill specifications backed by the official ``a2a-sdk`` models.

All cards inherit from ``a2a.types.AgentCard`` and ``a2a.types.AgentSkill`` so
they plug directly into ``A2AStarletteApplication`` and ``DefaultRequestHandler``
while preserving backwards-compatible convenience fields (``endpoint`` and
string-based ``skills``) for existing callers and tests.
"""

from __future__ import annotations

from typing import Annotated, Any

from a2a.types import (
    AgentCapabilities as SDKAgentCapabilities,
)
from a2a.types import (
    AgentCard as SDKAgentCard,
)
from a2a.types import (
    AgentProvider as SDKAgentProvider,
)
from a2a.types import (
    AgentSkill as SDKAgentSkill,
)
from a2a.types import (
    APIKeySecurityScheme,
    SecurityScheme,
)
from a2a.types import (
    In as SecuritySchemeIn,
)
from a2a.utils.constants import (
    AGENT_CARD_WELL_KNOWN_PATH,
    PREV_AGENT_CARD_WELL_KNOWN_PATH,
)
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    field_validator,
    model_validator,
)

# Standard A2A v0.3+ well-known path plus legacy /.well-known/agent.json alias.
AGENT_CARD_DISCOVERY_PATH = PREV_AGENT_CARD_WELL_KNOWN_PATH
AGENT_CARD_STANDARD_PATH = AGENT_CARD_WELL_KNOWN_PATH


class AgentCapabilities(SDKAgentCapabilities):
    """Optional capabilities advertised by an A2A agent."""

    streaming: bool | None = False
    push_notifications: bool | None = False
    state_transition_history: bool | None = False


class AgentProvider(SDKAgentProvider):
    """Organization operating the agent (A2A metadata)."""

    organization: str = "Agentic Platform"
    url: str = "https://agentic-platform.local"


class AgentSkill(SDKAgentSkill):
    """A2A ``AgentSkill``: a single addressable capability of an agent."""

    tags: list[str] = Field(default_factory=list)
    examples: list[str] | None = Field(default_factory=list)


class SkillCard(BaseModel):
    """Legacy skill descriptor kept for backwards compatibility."""

    name: str = Field(..., description="Unique skill name")
    description: str = Field(..., description="Description of the capability")


class SkillList(list[AgentSkill]):
    """List of :class:`AgentSkill` that also accepts legacy string membership.

    Historical callers do ``"general_chit_chat" in card.skills``. The A2A schema
    requires objects instead; this container keeps both behaviours working.
    """

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return any(skill.id == item or skill.name == item for skill in self)
        return super().__contains__(item)


def _coerce_skill(value: Any) -> Any:
    """Normalise one legacy string / SkillCard / SDKAgentSkill into an AgentSkill."""
    if isinstance(value, AgentSkill):
        return value
    if isinstance(value, SDKAgentSkill):
        return AgentSkill.model_validate(value.model_dump())
    if isinstance(value, SkillCard):
        return AgentSkill(
            id=value.name,
            name=value.name.replace("_", " ").title(),
            description=value.description,
            tags=[value.name],
        )
    if isinstance(value, str):
        readable = value.replace("_", " ").strip().title()
        return AgentSkill(
            id=value,
            name=readable or value,
            description=f"Capability: {readable or value}",
            tags=[value],
        )
    if isinstance(value, dict):
        data = dict(value)
        data.setdefault("id", data.get("name", ""))
        data.setdefault("tags", [])
        data.setdefault("examples", [])
        return data
    return value


def _coerce_skills(value: Any) -> Any:
    """Field-level validator: accept a single skill or any iterable of skills."""
    if value is None:
        return []
    if isinstance(value, (str, AgentSkill, SDKAgentSkill, SkillCard, dict)):
        return [_coerce_skill(value)]
    if isinstance(value, (list, tuple, set)):
        return [_coerce_skill(item) for item in value]
    return value


Skills = Annotated[list[AgentSkill], BeforeValidator(_coerce_skills), AfterValidator(SkillList)]


def _default_security_schemes() -> dict[str, SecurityScheme]:
    return {
        "internalServiceToken": SecurityScheme(
            root=APIKeySecurityScheme(
                in_=SecuritySchemeIn.header,
                name="X-Internal-Service-Token",
                description="Service-to-service token issued to the Supervisor.",
            )
        )
    }


def _default_security() -> list[dict[str, list[str]]]:
    return [{"internalServiceToken": []}]


def _legacy_skills(*names: str) -> list[AgentSkill]:
    """Build A2A skills from the legacy string skill names."""
    return [_coerce_skill(name) for name in names]


class AgentCard(SDKAgentCard):
    """Official ``a2a.types.AgentCard`` subclass with convenience defaults & aliases."""

    url: str = Field(default="", description="Base URL where the agent serves A2A JSON-RPC requests")
    endpoint: str = Field(
        default="",
        exclude=True,
        description="Legacy alias for the A2A base URL",
    )
    version: str = Field(default="1.0.0")
    provider: AgentProvider | None = Field(default_factory=AgentProvider)
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    default_input_modes: list[str] = Field(
        default_factory=lambda: ["text/plain", "application/json"]
    )
    default_output_modes: list[str] = Field(
        default_factory=lambda: ["text/plain", "application/json"]
    )
    skills: Skills = Field(default_factory=SkillList)  # type: ignore[assignment]
    security_schemes: dict[str, SecurityScheme] | None = Field(
        default_factory=_default_security_schemes
    )
    security: list[dict[str, list[str]]] | None = Field(default_factory=_default_security)
    supports_authenticated_extended_card: bool | None = False

    @field_validator("capabilities", mode="before")
    @classmethod
    def _coerce_capabilities(cls, value: Any) -> Any:
        """Accept the legacy ``capabilities=['streaming']`` / ``[]`` form."""
        if isinstance(value, (list, tuple, set)):
            flags = {str(item).lower() for item in value}
            return AgentCapabilities(
                streaming=bool(flags & {"streaming", "stream"}),
                push_notifications=bool(flags & {"push", "pushnotifications"}),
                state_transition_history=bool(flags & {"history", "statetransitionhistory"}),
            )
        return value

    @model_validator(mode="after")
    def _sync_endpoint_and_url(self) -> AgentCard:
        """Keep the legacy ``endpoint`` and the spec ``url`` in sync."""
        if not self.url and self.endpoint:
            self.url = self.endpoint
        if not self.endpoint and self.url:
            self.endpoint = self.url
        return self


_STREAMING_CAPABILITIES = AgentCapabilities(streaming=True, state_transition_history=True)


def configure_agent_card_urls(settings: Any | None = None) -> None:
    """Bind advertised card URLs to configured service endpoints."""
    if settings is None:
        from src.agentic.core.config import get_settings

        settings = get_settings()
    urls = {
        "chat_agent": str(settings.a2a_chat_agent_url),
        "rag_agent": str(settings.a2a_rag_agent_url),
        "coding_agent": str(settings.a2a_coding_agent_url),
    }
    for card in (CHAT_AGENT_CARD, RAG_AGENT_CARD, CODING_AGENT_CARD):
        url = urls.get(card.name)
        if url:
            card.url = url
            card.endpoint = url

CHAT_AGENT_CARD = AgentCard(
    name="chat_agent",
    description="Handles natural language dialogue, summarization, query clarification, and general explanations.",
    url="http://localhost:9100/a2a",
    capabilities=_STREAMING_CAPABILITIES,
    skills=_legacy_skills("general_chit_chat", "text_summarization", "query_disambiguation"),
)

RAG_AGENT_CARD = AgentCard(
    name="rag_agent",
    description="Queries enterprise knowledge bases, technical policies, and documentation to deliver grounded QA.",
    url="http://localhost:9101/a2a",
    capabilities=_STREAMING_CAPABILITIES,
    skills=_legacy_skills("enterprise_knowledge_search", "policy_lookup", "grounded_qa"),
)

CODING_AGENT_CARD = AgentCard(
    name="coding_agent",
    description="Inspects source code repositories, writes programs, executes test scripts in sandbox, and debugs.",
    url="http://localhost:9102/a2a",
    capabilities=_STREAMING_CAPABILITIES,
    skills=_legacy_skills(
        "code_generation", "code_review", "sandbox_execution", "git_repo_inspection"
    ),
)

_CARDS: dict[str, AgentCard] = {
    "chat": CHAT_AGENT_CARD,
    "chat_agent": CHAT_AGENT_CARD,
    "rag": RAG_AGENT_CARD,
    "rag_agent": RAG_AGENT_CARD,
    "coding": CODING_AGENT_CARD,
    "coding_agent": CODING_AGENT_CARD,
}


def get_agent_card(agent_name: str) -> AgentCard | None:
    """Retrieves the AgentCard for a given agent name."""
    return _CARDS.get(agent_name)


def agent_card_discovery_document(card: AgentCard) -> dict[str, Any]:
    """Build the JSON document served at ``/.well-known/agent-card.json``."""
    configure_agent_card_urls()
    document: dict[str, Any] = card.model_dump(mode="json", by_alias=True, exclude_none=True)
    document.setdefault("url", card.url or card.endpoint)
    return document


def add_agent_card_discovery_route(app: Any, card: AgentCard) -> None:
    """Register ``GET /.well-known/agent.json`` and ``/.well-known/agent-card.json`` on an app."""
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def _well_known_agent_json(_request: Any = None) -> JSONResponse:
        return JSONResponse(agent_card_discovery_document(card))

    existing_paths = {getattr(route, "path", None) for route in getattr(app, "routes", [])}
    for discovery_path in (AGENT_CARD_STANDARD_PATH, AGENT_CARD_DISCOVERY_PATH):
        if discovery_path not in existing_paths:
            app.routes.append(Route(discovery_path, _well_known_agent_json, methods=["GET"]))
