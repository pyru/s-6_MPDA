"""
All Pydantic v2 models used across memory, perception, decision, and action.
Every boundary between cognitive layers is typed via these contracts.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short_id() -> str:
    return "art:" + uuid.uuid4().hex[:16]


# ── Memory layer ──────────────────────────────────────────────────────────────

class FactEntry(BaseModel):
    """A single key-value fact stored in durable memory."""
    key: str
    value: str
    durable: bool = False   # True = persists across runs; False = current run only
    created_at: str = Field(default_factory=_now_iso)


class Artifact(BaseModel):
    """A fetched page or large content block stored by the action layer."""
    id: str = Field(default_factory=_short_id)
    source: str          # URL or descriptive label
    content: str         # raw markdown / text
    content_type: str = "text/markdown"
    created_at: str = Field(default_factory=_now_iso)


class MemoryState(BaseModel):
    """
    Durable memory that persists across runs in state/memory.json.
    Only facts and artifacts are persisted; goals are short-term (per-run).
    """
    facts: list[FactEntry] = Field(default_factory=list)
    artifacts: dict[str, Artifact] = Field(default_factory=dict)


# ── Perception layer ──────────────────────────────────────────────────────────

class Goal(BaseModel):
    """A single sub-task the agent must accomplish to answer the user query."""
    id: str = Field(default_factory=_short_id)
    description: str
    status: Literal["open", "done"] = "open"
    slots: dict[str, str] = Field(default_factory=dict)       # named typed params extracted from the description
    ambiguities: list[str] = Field(default_factory=list)      # unresolved questions Perception surfaced
    artifact_ids: list[str] = Field(default_factory=list)
    attach_artifact_id: Optional[str] = None   # explicit artifact to attach to decision prompt
    notes: str = ""


class PerceptionOutput(BaseModel):
    """Typed output of the perception layer (initial parse or goal update)."""
    goals: list[Goal]
    new_facts: list[FactEntry] = Field(default_factory=list)
    summary: str = ""


# ── Decision layer ────────────────────────────────────────────────────────────

class DecisionOutput(BaseModel):
    """
    Typed output of the decision layer.
    - action_type='tool_call' → tool_name + tool_args are populated.
    - action_type='final_answer' → answer is populated.
    """
    action_type: Literal["tool_call", "final_answer"]
    tool_name: str = ""
    tool_args: dict[str, Any] = Field(default_factory=dict)
    answer: str = ""
    reasoning: str


# ── Action layer ──────────────────────────────────────────────────────────────

class ToolCallRequest(BaseModel):
    """A typed MCP tool call issued by the decision layer."""
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)


class ToolCallResult(BaseModel):
    """Result returned by the action layer after executing an MCP tool."""
    tool_name: str
    tool_args: dict[str, Any]
    result: Any = None
    error: Optional[str] = None
    success: bool
    artifact_id: Optional[str] = None   # set when content is stored as Artifact
