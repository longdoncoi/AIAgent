"""LangChain message helpers shared by the A2A executor and its tests."""

from __future__ import annotations


def message_has_tool_calls(message: object) -> bool:
    """Detect tool-call intent in a chat-model end event.

    Model calls that end in tool calls are intermediate ReAct steps; their
    streamed text is preamble/reasoning and must never become an A2A artifact.
    """
    if message is None:
        return False
    if getattr(message, "tool_calls", None) or getattr(message, "tool_call_chunks", None):
        return True
    generations = getattr(message, "generations", None)
    if not generations:
        return False
    for generation_group in generations:
        group = (
            generation_group
            if isinstance(generation_group, (list, tuple))
            else [generation_group]
        )
        for generation in group:
            inner = getattr(generation, "message", None)
            if inner is not None and message_has_tool_calls(inner):
                return True
    return False
