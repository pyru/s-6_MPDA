"""
Short-term and durable memory.

Durable facts and artifacts persist across runs in state/memory.json.
Goals are short-term and managed by agent6.py within a single run.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from gateway import LLM
from schemas import Artifact, FactEntry, MemoryState
from utils import parse_json_llm

_llm = LLM()

_REMEMBER_SYSTEM = """\
You are a memory classifier. Analyze the user message and extract any durable facts
the user wants remembered across sessions (names, dates, birthdays, preferences, etc.).

Output ONLY a valid JSON object, no markdown fences:
{
  "facts": [
    {
      "key": "<snake_case_key>",
      "value": "<value string>",
      "keywords": ["<word1>", "<word2>", ...]
    }
  ]
}
If the message contains no durable facts to remember, return {"facts": []}.\
"""

_STOP_WORDS = frozenset({
    "the", "and", "for", "are", "this", "that", "with", "from", "what",
    "when", "where", "how", "tell", "give", "find", "search", "fetch",
    "read", "check", "get", "show", "list", "use", "top", "let", "me",
    "its", "was", "has", "had", "not", "but", "can", "you", "they",
})

STATE_DIR = Path(__file__).parent / "state"
MEMORY_FILE = STATE_DIR / "memory.json"


class Memory:
    def __init__(self) -> None:
        STATE_DIR.mkdir(exist_ok=True)

    # ── Persistence ───────────────────────────────────────────────────────────

    def load(self) -> MemoryState:
        """Load durable memory from disk. Returns an empty state on first run."""
        if MEMORY_FILE.exists():
            try:
                raw = MEMORY_FILE.read_text(encoding="utf-8")
                return MemoryState.model_validate(json.loads(raw))
            except Exception:
                pass
        return MemoryState()

    def save(self, state: MemoryState) -> None:
        """Persist only durable facts and all artifacts to disk."""
        persistent = MemoryState(
            facts=[f for f in state.facts if f.durable],
            artifacts=state.artifacts,
        )
        MEMORY_FILE.write_text(persistent.model_dump_json(indent=2), encoding="utf-8")

    # ── Facts ─────────────────────────────────────────────────────────────────

    def upsert_fact(self, state: MemoryState, key: str, value: str, durable: bool = True) -> MemoryState:
        """Insert or update a fact. durable=True means it survives across runs."""
        for fact in state.facts:
            if fact.key == key:
                fact.value = value
                fact.durable = durable
                return state
        state.facts.append(FactEntry(key=key, value=value, durable=durable))
        return state

    def get_fact(self, state: MemoryState, key: str) -> Optional[str]:
        for fact in state.facts:
            if fact.key == key:
                return fact.value
        return None

    def facts_as_text(self, state: MemoryState) -> str:
        if not state.facts:
            return "(none)"
        return "\n".join(f"  {f.key}: {f.value}" for f in state.facts)

    # ── Artifacts ─────────────────────────────────────────────────────────────

    def add_artifact(self, state: MemoryState, artifact: Artifact) -> MemoryState:
        state.artifacts[artifact.id] = artifact
        return state

    def get_artifact(self, state: MemoryState, art_id: str) -> Optional[Artifact]:
        return state.artifacts.get(art_id)

    def artifacts_summary(self, state: MemoryState) -> str:
        if not state.artifacts:
            return "(none)"
        return "\n".join(
            f"  [{aid}] {a.source} ({len(a.content):,} chars)"
            for aid, a in state.artifacts.items()
        )

    def artifact_excerpt(self, state: MemoryState, art_id: str, max_chars: int = 8000) -> str:
        """Return truncated artifact content for inclusion in LLM prompts."""
        art = state.artifacts.get(art_id)
        return art.content[:max_chars] if art else ""

    # ── Durable fact classification ───────────────────────────────────────────

    def remember(self, state: MemoryState, text: str) -> tuple[MemoryState, list[str]]:
        """
        Use LLM (auto_route='memory') to extract durable facts from arbitrary text.
        Stores them via upsert_fact and returns (updated_state, keyword_list).
        Returns (state, []) when nothing worth storing is found.
        """
        resp = _llm.chat(
            messages=[{"role": "user", "content": text}],
            system=_REMEMBER_SYSTEM,
            auto_route="memory",
            response_format={"type": "json_object"},
            max_tokens=256,
            temperature=0.0,
        )
        try:
            parsed = parse_json_llm(resp.get("text", "{}"))
        except json.JSONDecodeError:
            return state, []

        keywords_all: list[str] = []
        for fact in parsed.get("facts", []):
            key = fact.get("key", "")
            value = fact.get("value", "")
            if key and value:
                state = self.upsert_fact(state, key, value, durable=True)
                keywords_all.extend(fact.get("keywords", []))
        return state, keywords_all

    # ── Keyword search ────────────────────────────────────────────────────────

    def keyword_search(
        self, state: MemoryState, query: str
    ) -> tuple[list[FactEntry], list[str], int]:
        """
        Find facts and artifact IDs relevant to the query via keyword overlap.
        Returns (matching_facts, matching_artifact_ids, total_hit_count).
        """
        words = {
            w.lower()
            for w in re.split(r"\W+", query)
            if len(w) > 2 and w.lower() not in _STOP_WORDS
        }

        matching_facts = [
            fact for fact in state.facts
            if any(w in (fact.key + " " + fact.value).lower() for w in words)
        ]
        matching_art_ids = [
            aid for aid, art in state.artifacts.items()
            if any(w in art.source.lower() for w in words)
        ]

        hits = len(matching_facts) + len(matching_art_ids)
        return matching_facts, matching_art_ids, hits
