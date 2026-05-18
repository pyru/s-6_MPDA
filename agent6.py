"""
agent6.py — Session 6 Agentic AI Assignment.

Wires memory, perception, decision, and action together in an iterative loop.

Architecture:
  Perception   — orchestrator. Reads the query and emits a complete goal list
                 with typed slots and surfaced ambiguities. Called every iteration.
  Decision     — works on ONE goal at a time and never sees other goals. Returns
                 a tool call or a final answer for that goal.
  Memory       — carries facts and artifacts across goals and across runs.
                 Read uses keyword search (no LLM). Write uses LLM for classification.
  Action       — dispatches MCP tool calls. Pushes large results to the artifact
                 store and records compact facts in memory.

Usage:
    uv run python agent6.py "Your query here"
    uv run python agent6.py --clean "Your query here"   # clear state first
"""
from __future__ import annotations

import asyncio
import datetime as _dt
import json
import shutil
import sys
import uuid as _uuid
from pathlib import Path

# ── Import cognitive layers ────────────────────────────────────────────────────
from action import MCPClient, record_tool_result
from decision import decide
from memory import Memory
from perception import perceive
from schemas import Goal, MemoryState, ToolCallRequest

MAX_ITERATIONS = 20
STATE_DIR = Path(__file__).parent / "state"

# Keywords that trigger memory.remember() pre-processing.
# Only explicit intent words — NOT content words like "birthday" which also
# appear in retrieval queries ("When is mom's birthday?") and would cause a
# spurious classify call on Run 2 of Query C.
_REMEMBER_TRIGGERS = frozenset({
    "remember", " my ", "note that", "store", "save", "remind",
})

# Keywords that mark a goal as needing multi-artifact synthesis.
# Kept here for the force-attach safety net applied before Decision.
_SYNTHESIS_KEYWORDS = frozenset({
    "synthesise", "synthesize", "extract", "list", "compare",
    "decide", "summarise", "summarize", "recommend", "agree",
    "common", "combine", "analyse", "analyze",
})


# ── Trace capture ──────────────────────────────────────────────────────────────

class _TraceTee:
    """Tee stdout to a capture buffer while still writing to the real stdout."""
    def __init__(self, real):
        self._real = real
        self.buf: list[str] = []

    def write(self, s: str) -> int:
        self._real.write(s)
        if s:
            self.buf.append(s)
        return len(s)

    def flush(self) -> None:
        self._real.flush()

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def _write_trace(query: str, text: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": _uuid.uuid4().hex[:8],
        "query": query,
        "ts": _dt.datetime.now().isoformat(timespec="seconds"),
        "text": text,
    }
    with open(STATE_DIR / "traces.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ── Utility ────────────────────────────────────────────────────────────────────

def _should_remember(query: str) -> bool:
    # Pad with a space so " my " matches "My ..." at the start of the string too.
    q = " " + query.lower() + " "
    return any(t in q for t in _REMEMBER_TRIGGERS)


def _goals_open(goals: list[Goal]) -> list[Goal]:
    return [g for g in goals if g.status == "open"]


def _goals_all_done(goals: list[Goal]) -> bool:
    return bool(goals) and all(g.status == "done" for g in goals)


def _merge_goals(existing: list[Goal], updated: list[Goal]) -> list[Goal]:
    """
    Merge perception's updated list into the running list.
    - Sticky-done: a goal already marked 'done' is never reverted.
    - slots / ambiguities / attach_artifact_id from updated perception are propagated.
    - New goal IDs (from updated) are appended.
    """
    by_id = {g.id: g for g in existing}
    for ug in updated:
        if ug.id in by_id:
            eg = by_id[ug.id]
            if eg.status != "done":           # sticky-done guard
                eg.status = ug.status
            eg.notes = ug.notes
            eg.artifact_ids = ug.artifact_ids
            eg.slots = ug.slots
            eg.ambiguities = ug.ambiguities
            if ug.attach_artifact_id:         # propagate Perception's attach decision
                eg.attach_artifact_id = ug.attach_artifact_id
        else:
            existing.append(ug)
    return existing


def _force_attach_artifacts(goals: list[Goal], state: MemoryState) -> list[Goal]:
    """
    Safety net: attach the most recent artifact to any open synthesis goal
    that has no attachment yet.  Reduces dependence on the model knowing
    which artifact to reference.
    """
    if not state.artifacts:
        return goals
    latest_id = list(state.artifacts.keys())[-1]
    for g in goals:
        if (
            g.status == "open"
            and not g.attach_artifact_id
            and any(kw in g.description.lower() for kw in _SYNTHESIS_KEYWORDS)
        ):
            g.attach_artifact_id = latest_id
    return goals


def _attached_artifacts(goals: list[Goal], state: MemoryState) -> list[tuple[str, int]]:
    """Return (artifact_id, content_length) for every open goal with attach_artifact_id."""
    seen: set[str] = set()
    result: list[tuple[str, int]] = []
    for g in goals:
        if g.status == "open" and g.attach_artifact_id:
            aid = g.attach_artifact_id
            if aid not in seen and aid in state.artifacts:
                seen.add(aid)
                result.append((aid, len(state.artifacts[aid].content)))
    return result


def _print_goals(goals: list[Goal], active_id: str = "") -> None:
    for g in goals:
        marker = " ←" if g.id == active_id and g.status == "open" else ""
        print(f"  [{g.status}] {g.description}{marker}")
        if g.slots:
            print(f"    slots: {g.slots}")
        if g.ambiguities:
            print(f"    ambiguities: {g.ambiguities}")
        if g.attach_artifact_id:
            print(f"    attach={g.attach_artifact_id}")


# ── Core agent loop ────────────────────────────────────────────────────────────

async def run(query: str, max_iterations: int = MAX_ITERATIONS) -> str:
    mem = Memory()
    state = mem.load()

    print("=" * 60)
    print(f"[agent]  query : {query}")
    print(f"[agent]  loaded: {len(state.facts)} facts, {len(state.artifacts)} artifacts")
    print("=" * 60)

    # ── Pre-classify query for durable facts ──────────────────────────────
    if _should_remember(query):
        state, kw = mem.remember(state, query)
        if kw:
            print(f"[memory.remember]  classified {query[:80]!r} as fact")
            print(f"                   keywords: {kw}")
            mem.save(state)

    # ── 1. Initial perception — Perception acts as orchestrator ───────────
    print("\n[perception]  parsing query…")
    perception = perceive(query=query, state=state)
    goals: list[Goal] = perception.goals
    for fact in perception.new_facts:
        state = mem.upsert_fact(state, fact.key, fact.value, durable=fact.durable)
    mem.save(state)

    print(f"[perception]  {len(goals)} goal(s):")
    _print_goals(goals)

    # ── 2. Agent loop ──────────────────────────────────────────────────────
    tool_history: list = []
    final_answer: str = ""

    async with MCPClient() as mcp:
        for iteration in range(max_iterations):
            print(f"\n{'─' * 20} iter {iteration + 1} {'─' * 20}")

            # Memory read — keyword search, no LLM call
            _, _, hits = mem.keyword_search(state, query)
            print(f"[memory.read]  {hits} hit{'s' if hits != 1 else ''}")

            # Force-attach artifacts to open synthesis goals (safety net)
            goals = _force_attach_artifacts(goals, state)

            # Perception is the orchestrator — show full goal state
            open_goals = _goals_open(goals)
            print("[perception]")
            _print_goals(goals, active_id=open_goals[0].id if open_goals else "")

            if not open_goals:
                # All goals done — produce final answer
                print("[agent]  all goals satisfied, requesting final answer")
                decision = decide(
                    query=query,
                    goal=goals[-1],   # pass last goal for context
                    state=state,
                    tool_history=tool_history,
                )
                if decision.action_type == "final_answer":
                    final_answer = decision.answer
                break

            # Log every artifact being attached this iteration
            for aid, nbytes in _attached_artifacts(goals, state):
                print(f"[attach]  {aid} ({nbytes:,} bytes)")

            # ── Decision: works on the FIRST open goal only ───────────────
            active_goal = open_goals[0]
            decision = decide(
                query=query,
                goal=active_goal,
                state=state,
                tool_history=tool_history,
            )

            if decision.action_type == "final_answer":
                final_answer = decision.answer
                print(f"[decision]  ANSWER: {decision.answer[:120]}")
                # Mark all remaining open goals done (answer satisfies the query)
                for g in goals:
                    if g.status == "open":
                        g.status = "done"
                mem.save(state)
                # Print cleanup iteration showing all goals resolved
                print(f"\n{'─' * 20} iter {iteration + 2} {'─' * 20}")
                print("[perception]")
                _print_goals(goals)
                if _goals_all_done(goals):
                    n = len(goals)
                    print(f"\n[done] all {n} goal{'s' if n != 1 else ''} satisfied")
                break

            # ── Tool call path ────────────────────────────────────────────
            if not decision.tool_name:
                print("[decision]  WARNING: tool_call with no tool_name — skipping")
                continue

            args_str = json.dumps(decision.tool_args or {})
            print(f"[decision]  TOOL_CALL: {decision.tool_name}({args_str})")

            req = ToolCallRequest(
                tool_name=decision.tool_name,
                tool_args=decision.tool_args or {},
            )
            tool_result = await mcp.call_tool(req)

            # Record BEFORE logging so artifact_id is available for the log line
            state, artifact_id = record_tool_result(state, tool_result, mem)
            if artifact_id:
                tool_result.artifact_id = artifact_id

            if tool_result.success:
                if artifact_id and artifact_id in state.artifacts:
                    nbytes = len(state.artifacts[artifact_id].content)
                    preview = state.artifacts[artifact_id].content[:100].replace("\n", " ")
                    print(f"[action]  → [artifact {artifact_id}, {nbytes:,} bytes] preview: {preview}")
                else:
                    preview = str(tool_result.result)[:180]
                    print(f"[action]  → {preview}")
            else:
                print(f"[action]  ERROR: {tool_result.error}")

            tool_history.append(tool_result)

            # ── Perception — update full goal list (orchestrator role) ─────
            updated_perception = perceive(
                query=query,
                state=state,
                tool_result=tool_result,
                existing_goals=goals,
            )
            goals = _merge_goals(goals, updated_perception.goals)
            for fact in updated_perception.new_facts:
                state = mem.upsert_fact(state, fact.key, fact.value, durable=fact.durable)
            mem.save(state)

            # Short-circuit when all goals satisfied
            if _goals_all_done(goals):
                print(f"\n[done] all {len(goals)} goal{'s' if len(goals) != 1 else ''} satisfied")
                decision = decide(
                    query=query,
                    goal=goals[-1],
                    state=state,
                    tool_history=tool_history,
                )
                if decision.action_type == "final_answer":
                    final_answer = decision.answer
                break

        else:
            print("\n[agent] max iterations reached — requesting best-effort answer")
            open_goals = _goals_open(goals)
            fallback_goal = open_goals[0] if open_goals else goals[-1]
            decision = decide(
                query=query,
                goal=fallback_goal,
                state=state,
                tool_history=tool_history,
            )
            if decision.action_type == "final_answer":
                final_answer = decision.answer
            else:
                final_answer = (
                    "Agent reached the iteration limit without completing all goals. "
                    "Partial facts collected:\n"
                    + "\n".join(f"  {f.key}: {f.value}" for f in state.facts)
                )

    mem.save(state)

    print("\n" + "=" * 60)
    print("FINAL:")
    print("=" * 60)
    print(final_answer)
    return final_answer


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    args = sys.argv[1:]

    if args and args[0] == "--clean":
        args = args[1:]
        if STATE_DIR.exists():
            shutil.rmtree(STATE_DIR)
            print("[agent] state/ directory cleared.")

    if not args:
        print(__doc__)
        sys.exit(1)

    query = " ".join(args)

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    _tee = _TraceTee(sys.stdout)
    sys.stdout = _tee
    try:
        asyncio.run(run(query))
    finally:
        if sys.stdout is _tee:
            sys.stdout = _tee._real
        _write_trace(query, "".join(_tee.buf))


if __name__ == "__main__":
    main()
