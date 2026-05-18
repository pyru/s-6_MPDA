"""
Decision layer.

Given ONE bounded goal, the memory state, and the tool call history, decides
the next single action: either a typed tool call or a typed final answer.
Decision never sees goals other than the one currently being worked on.
Uses llm_gatewayV3 exclusively (no direct SDK calls). No regex parsing.
"""
from __future__ import annotations

from gateway import LLM
from schemas import DecisionOutput, Goal, MemoryState, ToolCallResult
from utils import (
    ARTIFACT_EXCERPT_LEN,
    MAX_HISTORY,
    artifacts_summary_text,
    facts_text,
    goal_text,
    parse_json_llm,
)

_llm = LLM()

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are the Decision layer in a cognitive loop. You run once per iteration, after
Perception has updated the goal list. You output exactly one action: either a tool
call or a final answer. Nothing else.

=== AVAILABLE MCP TOOLS ===

  web_search(query: str, max_results: int = 5)
      Search the web. Returns [{title, url, snippet}].
      Cap max_results at 5. Use targeted 3-6 word queries.

  fetch_url(url: str)
      Fetch clean markdown from any URL via headless browser.
      Use for Wikipedia, articles, search result links.
      Result is stored automatically as a new artifact.

  get_time(timezone: str = "UTC")
      Current time in any IANA timezone (e.g. "Asia/Tokyo").

  create_file(path: str, content: str)
      Create a new sandbox file. Errors if file already exists.

  update_file(path: str, content: str)
      Overwrite an existing sandbox file.

  read_file(path: str)
      Read a sandbox file.

  list_dir(path: str = ".")
      List sandbox directory contents.

=== DECISION RULES — apply in strict priority order ===

  P1  MEMORY SHORT-CIRCUIT
      If ALL goals are "done" and the answer is fully derivable from memory facts
      and artifact excerpts already loaded → output action_type="final_answer".
      Do not call another tool.

  P2  ALL GOALS DONE
      If every goal has status="done" → output action_type="final_answer".
      Write a complete, well-formatted answer that directly addresses the user query.
      Do not add caveats, do not call more tools.

  P3  DEDUCTIVE GOAL — single source
      If the next open goal has reasoning_mode="DEDUCTIVE" (or its artifact is already
      attached) → extract from the artifact excerpt and update the goal note. Do NOT
      fetch the same URL again.

  P4  INDUCTIVE GOAL — multiple sources required
      If the next open goal needs N artifacts and only M < N are attached → call
      fetch_url on the next unread URL. Prefer URLs already surfaced by web_search
      over searching again.

  P5  NO URLS YET
      If no search has been performed and a web source is needed → call web_search.

  P6  FALLBACK
      If the previous tool returned an error or empty result → retry with a different
      query or a different URL from prior search results. Never retry with identical
      arguments (see idempotency rule below).

=== IDEMPOTENCY CONTRACT ===

  A tool call is "identical" if tool_name AND all tool_args match a prior entry in
  Tool call history, case-insensitively. Never produce an identical call.
  If the best next step would be identical, advance to the next candidate URL or
  broaden/narrow the search query instead.

=== REASONING TYPE GUIDANCE ===

  DEDUCTIVE goals → pick fetch_url or read artifact excerpt; never search again.
  INDUCTIVE goals → fetch remaining URLs before synthesizing; each fetch = one call.
  ABDUCTIVE goals → use web_search to discover the source, then fetch.

=== ARTIFACT RULE ===

  Artifact content is already loaded in the "Artifact content excerpts" block below.
  Do NOT call fetch_url or read_file to re-read a URL that is already an artifact.
  Reference artifact IDs in your reasoning to justify the final answer.

=== SELF-CHECK — run before emitting output ===

  Before writing your JSON:
    C1: Is this tool call identical to any prior one? If yes, change it.
    C2: If I already have the answer in artifact excerpts, am I still calling a tool?
        If yes, switch to final_answer.
    C3: Does my final_answer actually address every part of the user query?
        If no, identify which open goal is still unsatisfied and call the right tool.

=== OUTPUT FORMAT ===

Respond with ONLY a valid JSON object. No markdown fences. No extra keys.

For a tool call:
{
  "action_type": "tool_call",
  "tool_name": "<one of the tools listed above>",
  "tool_args": { "<param>": <value> },
  "answer": "",
  "reasoning": "<one sentence: why this tool, why these args, which goal it serves>"
}

For a final answer:
{
  "action_type": "final_answer",
  "tool_name": "",
  "tool_args": {},
  "answer": "<complete, well-formatted answer to the user query>",
  "reasoning": "<one sentence: which goals are done and what evidence supports the answer>"
}

Never produce any other shape. reasoning is required in every output.
"""

# ── Synthesis keyword set (for artifact inclusion heuristic) ──────────────────

_SYNTHESIS_KEYWORDS = frozenset({
    "synthesise", "synthesize", "extract", "list", "compare",
    "decide", "summarise", "summarize", "recommend", "agree",
    "common", "combine", "analyse", "analyze",
})

# ── Helpers ───────────────────────────────────────────────────────────────────

def _history_text(tool_history: list[ToolCallResult]) -> str:
    if not tool_history:
        return "(none)"
    lines: list[str] = []
    for tr in tool_history[-MAX_HISTORY:]:
        preview = f"ERROR: {tr.error}" if not tr.success else str(tr.result)[:300]
        art = f" [artifact:{tr.artifact_id}]" if tr.artifact_id else ""
        lines.append(f"  {tr.tool_name}({tr.tool_args}){art}\n    → {preview}")
    return "\n".join(lines)


def _artifact_excerpts(state: MemoryState, goal: Goal) -> str:
    """
    Include artifact content relevant to the single active goal.
    - Explicit attach_artifact_id takes priority.
    - Synthesis goals pull ALL artifacts.
    - Fallback: first 3 artifacts when nothing is explicitly referenced.
    """
    needed: set[str] = set()

    if goal.attach_artifact_id:
        needed.add(goal.attach_artifact_id)
    needed.update(goal.artifact_ids)

    if any(kw in goal.description.lower() for kw in _SYNTHESIS_KEYWORDS):
        needed.update(state.artifacts.keys())

    if not needed:
        needed = set(list(state.artifacts.keys())[:3])

    if not needed:
        return "(none)"

    lines: list[str] = []
    for aid in needed:
        art = state.artifacts.get(aid)
        if art:
            lines.append(
                f"  [{aid}] {art.source}:\n{art.content[:ARTIFACT_EXCERPT_LEN]}\n  ...(truncated)"
            )
    return "\n".join(lines) if lines else "(none)"


# ── Public API ────────────────────────────────────────────────────────────────

def decide(
    query: str,
    goal: Goal,
    state: MemoryState,
    tool_history: list[ToolCallResult],
) -> DecisionOutput:
    """
    Produces a single typed decision for ONE bounded goal: either a tool call
    or a final answer. Decision never receives the full goal list — only the
    one goal currently being worked on.
    """
    user_msg = (
        f"User query: {query}\n\n"
        f"Current goal (the only goal you see):\n{goal_text(goal)}\n\n"
        f"Durable memory facts:\n{facts_text(state)}\n\n"
        f"Available artifacts (summaries):\n{artifacts_summary_text(state)}\n\n"
        f"Artifact content (for this goal):\n{_artifact_excerpts(state, goal)}\n\n"
        f"Tool call history:\n{_history_text(tool_history)}\n\n"
        "Decide the next single action for this goal."
    )

    resp = _llm.chat(
        messages=[{"role": "user", "content": user_msg}],
        system=_SYSTEM_PROMPT,
        auto_route="decision",
        response_format={"type": "json_object"},
        max_tokens=1024,
        temperature=0.1,
    )

    return DecisionOutput.model_validate(parse_json_llm(resp.get("text", "{}")))
