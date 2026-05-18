"""
Action layer.

Executes MCP tool calls through the MCP stdio server only (no direct tool
reimplementation). Records tool results, artifacts, and extracted facts into
memory via the Memory class.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

from memory import Memory
from schemas import Artifact, MemoryState, ToolCallRequest, ToolCallResult

try:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The 'mcp' package is required. Install with: uv sync\n"
        f"Original error: {exc}"
    )

SERVER_SCRIPT = Path(__file__).parent / "mcp_server.py"

# Tools whose large text results should be saved as Artifacts
_ARTIFACT_TOOLS = {"fetch_url"}


# ── Text extraction from MCP results ─────────────────────────────────────────

def _mcp_to_text(mcp_result: Any) -> tuple[str, bool]:
    """
    Extract plain text and error flag from an MCP CallToolResult.
    Returns (text, is_error).
    """
    is_error = bool(getattr(mcp_result, "isError", False))
    content = getattr(mcp_result, "content", [])
    if isinstance(content, list):
        parts = [c.text for c in content if hasattr(c, "text") and c.text]
        return "\n".join(parts), is_error
    return str(content), is_error


def _try_parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text


# ── MCP Client ────────────────────────────────────────────────────────────────

class MCPClient:
    """
    Persistent MCP stdio session for the duration of one agent run.
    The server process is started once and reused for all tool calls.
    """

    def __init__(self) -> None:
        self._session: Optional[ClientSession] = None
        self._streams_cm: Any = None
        self._session_cm: Any = None

    async def __aenter__(self) -> "MCPClient":
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER_SCRIPT)],
        )
        self._streams_cm = stdio_client(params)
        read, write = await self._streams_cm.__aenter__()
        self._session_cm = ClientSession(read, write)
        self._session = await self._session_cm.__aenter__()
        await self._session.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._session_cm is not None:
            try:
                await self._session_cm.__aexit__(exc_type, exc_val, exc_tb)
            except Exception:
                pass
        if self._streams_cm is not None:
            try:
                await self._streams_cm.__aexit__(exc_type, exc_val, exc_tb)
            except Exception:
                pass

    async def call_tool(self, req: ToolCallRequest) -> ToolCallResult:
        """Execute one MCP tool call and return a typed result."""
        assert self._session is not None, "MCPClient must be used as async context manager"
        try:
            mcp_result = await self._session.call_tool(req.tool_name, req.tool_args)
            text, is_error = _mcp_to_text(mcp_result)
            parsed = _try_parse_json(text)
            return ToolCallResult(
                tool_name=req.tool_name,
                tool_args=req.tool_args,
                result=parsed,
                error=text if is_error else None,
                success=not is_error,
            )
        except Exception as exc:
            return ToolCallResult(
                tool_name=req.tool_name,
                tool_args=req.tool_args,
                result=None,
                error=str(exc),
                success=False,
            )


# ── Post-action memory recording ──────────────────────────────────────────────

def record_tool_result(
    state: MemoryState,
    result: ToolCallResult,
    mem: Memory,
) -> tuple[MemoryState, Optional[str]]:
    """
    Persist tool result data into memory.

    For fetch_url results → create an Artifact and return its ID.
    For web_search results → store URLs and snippet summary as facts.
    Returns (updated_state, artifact_id_or_None).
    """
    if not result.success:
        return state, None

    artifact_id: Optional[str] = None

    # ── Fetch URL → Artifact ──────────────────────────────────────────────
    if result.tool_name in _ARTIFACT_TOOLS and isinstance(result.result, dict):
        content = result.result.get("text", "")
        if content:
            source = result.tool_args.get("url", "fetched-page")
            artifact = Artifact(source=source, content=content)
            state = mem.add_artifact(state, artifact)
            artifact_id = artifact.id

    # ── Web search → compact facts ────────────────────────────────────────
    elif result.tool_name == "web_search" and isinstance(result.result, list):
        query_key = result.tool_args.get("query", "search")[:50]
        # Store up to 5 URLs so the decision layer can fetch them
        urls = [r.get("url", "") for r in result.result if r.get("url")]
        state = mem.upsert_fact(state, f"urls:{query_key}", json.dumps(urls[:5]))
        # Store short snippet summary for reference
        snippets = "; ".join(
            f"{r.get('title', '')}({r.get('url', '')[:60]}): {r.get('snippet', '')[:100]}"
            for r in result.result[:5]
        )
        state = mem.upsert_fact(state, f"snippets:{query_key}", snippets)

    return state, artifact_id
