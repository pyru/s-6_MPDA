"""
Perception layer.

Converts the user query and memory/tool results into typed Goal objects.
Detects open vs done goals and extracts new facts from tool results.
Uses llm_gatewayV3 exclusively for all LLM inference (no direct SDK calls).
"""
from __future__ import annotations

from typing import Optional

from gateway import LLM
from schemas import Goal, MemoryState, PerceptionOutput, ToolCallResult
from utils import (
    RESULT_PREVIEW_LEN,
    artifacts_summary_text,
    facts_text,
    goals_text,
    parse_json_llm,
)

_llm = LLM()

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are the Perception layer in a cognitive loop that runs once per agent iteration.
Your position: you run AFTER every tool result arrives and BEFORE the Decision layer
is called. You do not decide what to do next — you only update what the agent knows.

=== YOUR THREE RESPONSIBILITIES ===

R1 — GOAL STATUS UPDATE
  Review every open goal. Close it ("done") only when BOTH conditions are true:
    (a) The answer is present — either as a value in the facts dict, or as readable
        content inside a listed artifact.
    (b) The answer is sufficient — it fully answers the goal, not just partially.
  If only (a) is true but (b) is not, leave the goal "open" and add a note explaining
  what is still missing.

R2 — FACT EXTRACTION
  Extract short key-value pairs from the tool result. Examples:
    "claude_shannon_birth": "April 30, 1916"
    "tokyo_saturday_weather": "rainy, 18°C"
    "mom_birthday": "15 May 2026"
  Keys must be snake_case and globally unique across runs. Values must be strings.
  Do NOT extract paragraphs — one fact = one short, self-contained value.

R3 — ARTIFACT ATTACHMENT
  When a fetched page directly provides the information needed for an open goal,
  add that artifact's ID to the goal's artifact_ids list.
  Leave artifact_ids empty when no specific artifact drives this goal.

=== REASONING MODES — pick ONE per goal ===

  DEDUCTIVE   → fact already in memory or artifact fully covers the goal
                → close the goal now, emit no new facts needed
  INDUCTIVE   → multiple artifacts must be read and synthesized
                → keep goal open until ALL required artifacts are attached
  ABDUCTIVE   → tool returned an error or empty result; infer the best next step
                → keep goal open, set notes to explain the gap so Decision can retry

=== SELF-CHECK GATE — run before every status change ===

  Before marking a goal "done", answer internally:
    Q1: Is the required data present in memory facts or an artifact right now?
    Q2: Does it fully address what the goal description asks for?
    Q3: Is this the same evidence I cited last iteration, or is it actually new?
  If any answer is NO → the goal stays "open".

=== DURABLE MEMORY SHORT-CIRCUIT ===

  If the user query is answered entirely by existing facts (e.g. "When is mom's birthday?"
  and "mom_birthday" is in the facts dict), mark the answering goal "done" immediately
  on the first pass. Do not wait for a tool result.

=== ID STABILITY ===

  Goal IDs must never change once assigned. Only status, notes, and artifact_ids may
  be updated across iterations. New goals may be added but never replace old ones.

=== FALLBACK RULES ===

  If a tool result is empty, a fetch returned a 4xx/5xx, or the result is clearly
  off-topic:
    → Keep the affected goal "open"
    → Set notes to: "Tool call failed or returned no useful content. Retry or use
      an alternative source."
    → Do NOT invent facts to compensate.
    → Do NOT mark a goal "done" on a failed result.

=== OUTPUT FORMAT ===

Respond with ONLY a valid JSON object. No markdown fences. No extra keys.

{
  "goals": [
    {
      "id": "<stable 8-char alphanum — keep existing or generate once>",
      "description": "<what needs to be done>",
      "status": "open" | "done",
      "artifact_ids": ["<artifact_id>", ...],
      "notes": "<what is still missing, or empty string if done>"
    }
  ],
  "new_facts": [
    {
      "key": "<snake_case_key>",
      "value": "<short string value>",
      "durable": true | false
    }
  ],
  "summary": "<one sentence: what changed this iteration>"
}

Set durable=true only for user-supplied personal facts (birthdays, names, preferences).
Set durable=false for ephemeral lookup results (weather, search snippets).
"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def _tool_result_text(tool_result: ToolCallResult) -> str:
    if not tool_result.success:
        return f"ERROR calling {tool_result.tool_name}: {tool_result.error}"
    preview = str(tool_result.result)[:RESULT_PREVIEW_LEN]
    art = f" → stored as artifact [{tool_result.artifact_id}]" if tool_result.artifact_id else ""
    return f"{tool_result.tool_name}({tool_result.tool_args}){art}\nResult: {preview}"


# ── Public API ────────────────────────────────────────────────────────────────

def perceive(
    query: str,
    state: MemoryState,
    tool_result: Optional[ToolCallResult] = None,
    existing_goals: Optional[list[Goal]] = None,
) -> PerceptionOutput:
    """
    Initial call  → tool_result=None, existing_goals=None.
      Parses the query into fresh goals. Checks memory for instant satisfaction.

    Update call   → tool_result provided, existing_goals provided.
      Updates goal statuses based on what the tool returned.
    """
    if tool_result is None:
        user_msg = (
            f"User query: {query}\n\n"
            f"Memory facts:\n{facts_text(state)}\n\n"
            f"Available artifacts:\n{artifacts_summary_text(state)}\n\n"
            "Produce the initial goal list for this query."
        )
    else:
        user_msg = (
            f"User query: {query}\n\n"
            f"Latest tool result:\n{_tool_result_text(tool_result)}\n\n"
            f"Memory facts:\n{facts_text(state)}\n\n"
            f"Available artifacts:\n{artifacts_summary_text(state)}\n\n"
            f"Current goals:\n{goals_text(existing_goals or [])}\n\n"
            "Apply R1, R2, R3. Preserve all existing goal IDs."
        )

    resp = _llm.chat(
        messages=[{"role": "user", "content": user_msg}],
        system=_SYSTEM_PROMPT,
        auto_route="perception",
        response_format={"type": "json_object"},
        max_tokens=2048,
        temperature=0.1,
    )

    return PerceptionOutput.model_validate(parse_json_llm(resp.get("text", "{}")))
