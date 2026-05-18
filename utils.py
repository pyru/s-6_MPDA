"""
Shared utilities for the cognitive layer (perception, decision, memory).

Centralises JSON parsing, LLM output formatting, and tuneable limits so
each layer module stays focused on its own responsibilities.
"""
from __future__ import annotations

import json
from typing import Any

from schemas import Goal, MemoryState

# ── Tuneable limits ────────────────────────────────────────────────────────────
MAX_HISTORY: int = 6               # recent tool calls kept in decision prompt
ARTIFACT_EXCERPT_LEN: int = 4_000  # chars per artifact excerpt sent to decision
RESULT_PREVIEW_LEN: int = 1_500    # chars of tool result shown to perception


# ── JSON parsing ───────────────────────────────────────────────────────────────

def parse_json_llm(raw: str) -> Any:
    """
    Parse LLM output as JSON.
    Strips markdown code fences (```json ... ```) if present before parsing.
    Raises json.JSONDecodeError when content is genuinely unparseable.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = (
            raw.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        return json.loads(cleaned)


# ── Shared prompt formatters ───────────────────────────────────────────────────

def goal_text(goal: Goal) -> str:
    """Format a single goal for Decision or logging."""
    lines = [f"  [{goal.id}] ({goal.status}) {goal.description}"]
    if goal.slots:
        lines.append(f"    slots: {goal.slots}")
    if goal.ambiguities:
        lines.append(f"    ambiguities: {goal.ambiguities}")
    if goal.notes:
        lines.append(f"    notes: {goal.notes}")
    if goal.artifact_ids:
        lines.append(f"    artifacts: {goal.artifact_ids}")
    return "\n".join(lines)


def goals_text(goals: list[Goal]) -> str:
    """Format a goal list into a compact, LLM-readable string."""
    if not goals:
        return "(none)"
    return "\n".join(goal_text(g) for g in goals)


def facts_text(state: MemoryState) -> str:
    """Format durable memory facts into a compact, LLM-readable string."""
    if not state.facts:
        return "(none)"
    return "\n".join(f"  {f.key}: {f.value}" for f in state.facts)


def artifacts_summary_text(state: MemoryState) -> str:
    """One-line summary per artifact — source + size."""
    if not state.artifacts:
        return "(none)"
    return "\n".join(
        f"  [{aid}] {a.source} ({len(a.content):,} chars)"
        for aid, a in state.artifacts.items()
    )
