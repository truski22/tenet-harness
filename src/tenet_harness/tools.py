"""Tool contracts: the unit the model can call (Tool) and the unit of extension (Toolset)."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from .events import Source
from .runs import RunContext


class ToolResult(BaseModel):
    """What a tool returns. ``sources`` say where the data comes from (URLs, document references); research
    runs carry them from a task's tools to its result, so answers can list them."""

    status: Literal["success", "clarification_required", "error"]
    data: Any = None
    message: str = ""
    sources: list[Source] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _without_empty_sources(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Most tools cite nothing: keep their messages, events and audit entries exactly as before.
        data: dict[str, Any] = handler(self)
        if not self.sources:
            data.pop("sources", None)
        return data


class Effect(StrEnum):
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: type[BaseModel]
    execute: Callable[[RunContext, BaseModel], ToolResult]
    effect: Effect = Effect.READ


@dataclass(frozen=True)
class Toolset:
    """Unit of extension: a cohesive group of tools exposed to the model together.

    ``always_on`` toolsets are bound on every turn; the rest are selected per turn by the
    agent's router so the prompt only carries relevant schemas. ``external`` marks systems
    outside this machine: their results are untrusted data and their writes need approval.
    """

    id: str
    summary: str
    tools: tuple[Tool, ...]
    always_on: bool = False
    external: bool = False
    instructions: str = ""
    keywords: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()  # sample user requests; drive semantic routing
    max_result_chars: int = 4000
    available: Callable[[], bool] = lambda: True
