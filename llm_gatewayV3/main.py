import os, time, json
from pathlib import Path
from typing import Literal, Optional
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from jsonschema import Draft202012Validator, ValidationError
from pydantic import BaseModel

ROOT = Path(__file__).parent
AGENT_STATE_DIR = ROOT.parent / "state"
load_dotenv(ROOT.parent / ".env", override=True)

import db
import providers as P
from router import Router, RouterPool, DEFAULT_ROUTER_ORDER, LIMITS, SHORTCUTS
from cache import GeminiCache
from schemas import ChatRequest, ChatResponse, ToolCall, RouterDecision, ResponseFormat

DEFAULT_ORDER = ["ollama", "gemini", "openai", "anthropic", "nvidia", "groq", "cerebras", "openrouter", "github"]
ORDER = [x.strip() for x in os.getenv("LLM_ORDER", ",".join(DEFAULT_ORDER)).split(",") if x.strip()]
ROUTER_ORDER = [x.strip() for x in os.getenv("ROUTER_ORDER", ",".join(DEFAULT_ROUTER_ORDER)).split(",") if x.strip()]
PORT = int(os.getenv("GATEWAY_V3_PORT", "8101"))

# Tier -> worker failover order. TINY prefers small fast workers; LARGE prefers
# long-context Gemini; HUGE is rejected (Summarizer Agent will live in V7).
TIER_TO_ORDER = {
    "TINY":  ["github", "openrouter", "groq", "nvidia", "cerebras", "openai", "anthropic", "gemini", "ollama"],
    "LARGE": ["gemini", "openai", "anthropic", "groq", "nvidia", "cerebras", "github", "openrouter", "ollama"],
}

# Router envelope: cap the sample at ~800 chars (first 400 + last 400).
# Keeps router input under 400 tokens regardless of worker payload size, so
# routing decisions never burn through router quota on big prompts.
ROUTER_SAMPLE_HEAD = 400
ROUTER_SAMPLE_TAIL = 400
ROUTER_PROMPT = (
    "You are a routing classifier. Given a token_count and a content sample, "
    "output exactly one of: TINY, LARGE, or HUGE.\n\n"
    "Rules:\n"
    "- TINY: token_count below 1000 with simple factual content.\n"
    "- LARGE: token_count between 1000 and 8000, OR token_count below 1000 "
    "but content is dense (code, base64, multilingual, technical).\n"
    "- HUGE: token_count above 8000.\n\n"
    "Output the single word and nothing else."
)


def _estimate_tokens(text: str) -> int:
    """words * 1.4 — deliberately rough. The router sample handles the cases
    where rough isn't good enough (code, CJK, base64)."""
    return int(len(text.split()) * 1.4)


def _build_sample(text: str) -> str:
    if len(text) <= ROUTER_SAMPLE_HEAD + ROUTER_SAMPLE_TAIL + 10:
        return text
    return text[:ROUTER_SAMPLE_HEAD] + "\n...\n" + text[-ROUTER_SAMPLE_TAIL:]


def _tier_from_count(tokens: int) -> Literal["TINY", "LARGE", "HUGE"]:
    """Deterministic fallback when the router LLM is unreachable or replies
    with garbage. Pure token-count rule, identical thresholds."""
    if tokens > 8000:
        return "HUGE"
    if tokens >= 1000:
        return "LARGE"
    return "TINY"


def _parse_tier(text: str) -> Optional[Literal["TINY", "LARGE", "HUGE"]]:
    up = (text or "").upper()
    for tier in ("HUGE", "LARGE", "TINY"):
        if tier in up:
            return tier
    return None


async def _classify_tier(role: Literal["perception", "memory", "decision"], router_pool: RouterPool, prompt_text: str):
    """Run a router-LLM classification. Returns a RouterDecision (without
    chosen_worker_* fields, which are filled in by the caller after worker pick).

    Failover: try each router provider in order. Only fall back to the
    pure token-count rule when all routers in the pool have failed.
    """
    estimated = _estimate_tokens(prompt_text)

    # Short-circuit HUGE — no need to spend a router call.
    if estimated > 8000:
        return RouterDecision(
            role=role, tier="HUGE", estimated_tokens=estimated,
            router_provider="(skipped)", router_model="(skipped)",
            router_latency_ms=0, fallback_used=True,
        )

    sample = _build_sample(prompt_text)
    envelope = f"token_count: {estimated}\nsample:\n{sample}"
    call_role = f"router_{role}"

    last_provider = ""
    last_model = ""
    last_latency = 0

    for name in router_pool.candidates():
        ok, why = router_pool.state[name].can_use(LIMITS[name], 400)
        if not ok:
            continue
        provider = router_pool.providers[name]
        t0 = time.time()
        router_pool.state[name].record(0)
        last_provider = name
        last_model = provider.model
        try:
            result = await provider.chat(
                messages=[{"role": "user", "content": envelope}],
                system_blocks=ROUTER_PROMPT,
                max_tokens=8, temperature=0,
                model=None, tools=None, tool_choice=None,
                reasoning="off", response_format=None,
                cache_system=False,
            )
            latency = int((time.time() - t0) * 1000)
            last_latency = latency
            tokens = (result.get("input_tokens") or 0) + (result.get("output_tokens") or 0)
            router_pool.state[name].tokens_today += tokens
            router_pool.state[name].tokens_minute.append((time.time(), tokens))
            tier = _parse_tier(result.get("text", ""))
            # Sanity clamp: HUGE is only valid when the deterministic count
            # agrees. Small router LLMs occasionally hallucinate HUGE on small
            # inputs that look "dense" (URLs, JSON brackets, code fragments).
            # The 8000-token ceiling is hard — override the LLM here to keep
            # the request servable.
            if tier == "HUGE" and estimated <= 8000:
                tier = "LARGE"
            if tier is None:
                # Router returned text we couldn't classify — try the next router
                # rather than giving up immediately. Log this attempt as a soft
                # failure with the actual response captured.
                db.log_call(provider=name, model=result.get("model", provider.model),
                            input_tokens=result.get("input_tokens", 0),
                            output_tokens=result.get("output_tokens", 0),
                            latency_ms=latency, status="error",
                            error=f"unparseable tier reply: {result.get('text','')[:100]}",
                            prompt_chars=len(envelope),
                            call_role=call_role, router_decision="unparseable")
                continue
            db.log_call(provider=name, model=result.get("model", provider.model),
                        input_tokens=result.get("input_tokens", 0),
                        output_tokens=result.get("output_tokens", 0),
                        latency_ms=latency, status="ok",
                        prompt_chars=len(envelope), response_chars=len(result.get("text", "")),
                        call_role=call_role, router_decision=tier)
            return RouterDecision(
                role=role, tier=tier, estimated_tokens=estimated,
                router_provider=name, router_model=result.get("model", provider.model),
                router_latency_ms=latency, fallback_used=False,
            )
        except Exception as e:
            latency = int((time.time() - t0) * 1000)
            last_latency = latency
            db.log_call(provider=name, model=provider.model,
                        status="error", error=str(e)[:500],
                        latency_ms=latency, call_role=call_role,
                        router_decision="error")
            # Move on to the next router. No backoff for routing — keep the
            # router pool aggressive since each call is cheap.
            continue

    # All routers in the pool failed — deterministic token-count fallback.
    return RouterDecision(
        role=role, tier=_tier_from_count(estimated), estimated_tokens=estimated,
        router_provider=last_provider or "(unavailable)",
        router_model=last_model or "(unavailable)",
        router_latency_ms=last_latency, fallback_used=True,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    app.state.cache = GeminiCache(ttl_seconds=300)
    app.state.providers = P.build_providers(app.state.cache)
    app.state.router = Router(app.state.providers, ORDER)
    app.state.router_providers = P.build_router_providers()
    app.state.router_pool = RouterPool(app.state.router_providers, ROUTER_ORDER)
    yield


app = FastAPI(title="LLM Gateway V3", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")


def _normalize_messages(req: ChatRequest):
    if req.messages:
        return list(req.messages)
    msgs = []
    msgs.append({"role": "user", "content": req.prompt or ""})
    return msgs


def _system_blocks(req: ChatRequest):
    """Returns the system_blocks payload to hand to the provider adapter."""
    if req.system is None:
        return None
    if isinstance(req.system, str):
        if req.cache_system:
            return [{"text": req.system, "cache": True}]
        return req.system
    return [b.model_dump() if hasattr(b, "model_dump") else b for b in req.system]


def _est_tokens(messages, system_blocks, max_tokens):
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    if isinstance(system_blocks, str):
        chars += len(system_blocks)
    elif isinstance(system_blocks, list):
        for b in system_blocks:
            chars += len(b.get("text", "") if isinstance(b, dict) else "")
    return chars // 4 + max_tokens


def _backoff_for(err: Exception, has_model_override: bool = False):
    msg = str(err).lower()
    status = getattr(err, "status", None)
    if status == 429:
        if "queue" in msg: return 15, "server queue full"
        if "quota" in msg or "rpm" in msg or "per minute" in msg: return 60, "RPM quota burned"
        if "rpd" in msg or "per day" in msg or "daily" in msg: return 3600, "RPD quota burned"
        return 30, "rate limited"
    if status and 500 <= status < 600: return 20, f"upstream {status}"
    if status == 408 or "timeout" in msg: return 10, "timeout"
    if status in (401, 403):
        # When the caller explicitly picked a model, 403/404 likely means
        # "this model not available to your account" rather than "key dead".
        # Don't blackball the whole provider for 10 minutes.
        if has_model_override:
            return 0, ""
        return 600, "auth error"
    if status == 404 and has_model_override:
        return 0, ""
    return 0, ""


def _attempts_str(attempts):
    return "; ".join(f"{a['provider']}:{a['reason']}" for a in attempts)


def _required_caps(req: ChatRequest):
    caps = []
    if req.tools: caps.append("tools")
    if req.reasoning and req.reasoning != "off": caps.append("reasoning")
    if req.response_format: caps.append("structured")
    return caps


def _validate_structured(text: str, schema: dict):
    try:
        obj = json.loads(text)
    except Exception as e:
        raise ValueError(f"output is not JSON: {e}")
    Draft202012Validator(schema).validate(obj)
    return obj


@app.post("/v1/chat")
async def chat(req: ChatRequest):
    router = app.state.router
    router_pool = app.state.router_pool
    messages = _normalize_messages(req)
    system_blocks = _system_blocks(req)
    prompt_text = "".join(str(m.get("content", "")) for m in messages)
    est = _est_tokens(messages, system_blocks, req.max_tokens)
    explicit_override = bool(req.provider)
    required_caps = _required_caps(req)

    # V3: auto_route runs a router-LLM classifier first and uses tier-specific
    # failover order. Explicit `provider` overrides routing (caller knows best).
    router_decision: Optional[RouterDecision] = None
    if req.auto_route and not req.provider:
        router_decision = await _classify_tier(req.auto_route, router_pool, prompt_text)
        if router_decision.tier == "HUGE":
            raise HTTPException(
                503,
                {
                    "error": "input exceeds 8000 tokens",
                    "hint": "Use the Summarizer Agent (V7, not yet implemented). "
                            "For now, chunk the input or set provider=g explicitly to try Gemini anyway.",
                    "router_decision": router_decision.model_dump(),
                },
            )
        # Replace failover order with the tier-specific one, intersected with
        # what's actually wired in this gateway.
        tier_order = TIER_TO_ORDER[router_decision.tier]
        candidates = [p for p in tier_order if p in router.providers]
    else:
        candidates = router.candidates(req.provider) if req.provider else list(router.order)

    if req.provider and not candidates:
        raise HTTPException(400, f"unknown provider '{req.provider}'. Try one of: {list(router.providers)} or shortcuts {list(SHORTCUTS)}")

    all_attempts = []
    last_err = None

    # When explicit provider is requested and the only blocker is cooldown,
    # wait briefly rather than 503-ing — this is what users intuitively expect.
    if explicit_override and len(candidates) == 1:
        import asyncio as _asyncio
        deadline = time.time() + 30
        while time.time() < deadline:
            name, _ = router.pick(est, candidates, required_caps=required_caps)
            if name is not None:
                break
            cd = router.state[candidates[0]].snapshot(LIMITS[candidates[0]])["cooldown_remaining"]
            if cd <= 0 or cd > 30:
                break
            await _asyncio.sleep(min(cd + 0.05, 5))

    for _ in range(len(candidates) + 1):
        name, atts = router.pick(est, candidates, required_caps=required_caps)
        all_attempts.extend(atts)
        if name is None:
            break

        provider = router.providers[name]
        t0 = time.time()
        router.state[name].record(0)

        try:
            if req.stream:
                async def gen():
                    try:
                        agg = []
                        async for chunk in provider.stream(messages,
                                                          max_tokens=req.max_tokens,
                                                          temperature=req.temperature,
                                                          model=req.model,
                                                          tools=req.tools,
                                                          tool_choice=req.tool_choice,
                                                          reasoning=req.reasoning,
                                                          response_format=req.response_format,
                                                          system_blocks=system_blocks,
                                                          cache_system=bool(req.cache_system)):
                            agg.append(chunk)
                            if chunk.startswith("[[TOOL_CALL_DELTA]]"):
                                yield f"data: {json.dumps({'provider': name, 'tool_call_delta': chunk[len('[[TOOL_CALL_DELTA]] '):]})}\n\n"
                            else:
                                yield f"data: {json.dumps({'provider': name, 'delta': chunk})}\n\n"
                        text = "".join(agg)
                        latency = int((time.time() - t0) * 1000)
                        db.log_call(provider=name, model=req.model or provider.model,
                                    latency_ms=latency, status="ok",
                                    prompt_chars=len(prompt_text), response_chars=len(text),
                                    override=req.provider, attempted=_attempts_str(all_attempts))
                        yield f"data: {json.dumps({'done': True, 'provider': name})}\n\n"
                    except Exception as e:
                        db.log_call(provider=name, model=req.model or provider.model,
                                    status="error", error=str(e)[:500],
                                    latency_ms=int((time.time() - t0) * 1000),
                                    prompt_chars=len(prompt_text),
                                    override=req.provider, attempted=_attempts_str(all_attempts))
                        yield f"data: {json.dumps({'error': str(e)[:300]})}\n\n"
                return StreamingResponse(gen(), media_type="text/event-stream")

            result = await provider.chat(messages,
                                         max_tokens=req.max_tokens,
                                         temperature=req.temperature,
                                         model=req.model,
                                         tools=req.tools,
                                         tool_choice=req.tool_choice,
                                         reasoning=req.reasoning,
                                         response_format=req.response_format,
                                         system_blocks=system_blocks,
                                         cache_system=bool(req.cache_system))
            latency = int((time.time() - t0) * 1000)

            # Optional: validate structured output and (single) retry on failure.
            parsed = None
            if req.response_format and req.response_format.schema_ and not result["tool_calls"]:
                try:
                    parsed = _validate_structured(result["text"], req.response_format.schema_)
                except (ValueError, ValidationError) as ve:
                    # one corrective retry
                    fix_msgs = list(messages) + [
                        {"role": "assistant", "content": result["text"]},
                        {"role": "user", "content": f"Your previous reply did not match the required JSON schema: {ve}. Reply ONLY with valid JSON conforming to the schema."},
                    ]
                    result = await provider.chat(fix_msgs,
                                                 max_tokens=req.max_tokens,
                                                 temperature=0,
                                                 model=req.model,
                                                 response_format=req.response_format,
                                                 system_blocks=system_blocks,
                                                 cache_system=bool(req.cache_system))
                    try:
                        parsed = _validate_structured(result["text"], req.response_format.schema_)
                    except (ValueError, ValidationError) as ve2:
                        raise HTTPException(503, f"structured output failed validation: {ve2}")

            tokens = (result["input_tokens"] or 0) + (result["output_tokens"] or 0)
            router.state[name].tokens_today += tokens
            router.state[name].tokens_minute.append((time.time(), tokens))
            if router_decision is not None:
                router_decision.chosen_worker_provider = name
                router_decision.chosen_worker_model = result["model"]
            db.log_call(provider=name, model=result["model"],
                        input_tokens=result["input_tokens"], output_tokens=result["output_tokens"],
                        cache_create_tokens=result["cache_creation_input_tokens"],
                        cache_read_tokens=result["cache_read_input_tokens"],
                        latency_ms=latency, status="ok",
                        prompt_chars=len(prompt_text), response_chars=len(result["text"]),
                        override=req.provider, attempted=_attempts_str(all_attempts),
                        tool_calls=len(result["tool_calls"]),
                        reasoning_applied=result["reasoning_applied"],
                        tool_dialect=result["tool_call_dialect"],
                        call_role="worker",
                        router_decision=router_decision.tier if router_decision else None)
            return ChatResponse(
                provider=name,
                model=result["model"],
                text=result["text"],
                tool_calls=[ToolCall(**tc) for tc in result["tool_calls"]],
                stop_reason=result["stop_reason"],
                input_tokens=result["input_tokens"],
                output_tokens=result["output_tokens"],
                cache_creation_input_tokens=result["cache_creation_input_tokens"],
                cache_read_input_tokens=result["cache_read_input_tokens"],
                latency_ms=latency,
                tool_call_dialect=result["tool_call_dialect"],
                reasoning_applied=result["reasoning_applied"],
                parsed=parsed,
                attempted=all_attempts,
                router_decision=router_decision,
            ).model_dump()

        except P.ProviderError as e:
            last_err = str(e)
            secs, reason = _backoff_for(e, has_model_override=bool(req.model))
            if secs > 0:
                router.state[name].mark_unavailable(secs, reason)
            db.log_call(provider=name, model=req.model or provider.model,
                        status="error", error=str(e)[:500],
                        latency_ms=int((time.time() - t0) * 1000),
                        prompt_chars=len(prompt_text),
                        override=req.provider, attempted=_attempts_str(all_attempts))
            tag = f"failed: {str(e)[:100]}"
            if secs > 0: tag += f" → backoff {secs:.0f}s ({reason})"
            all_attempts.append({"provider": name, "reason": tag})
            if explicit_override or not getattr(e, "retryable", True):
                raise HTTPException(502, f"{name} failed: {e}")
            candidates = [c for c in candidates if c != name]
            continue
        except HTTPException:
            raise
        except Exception as e:
            last_err = str(e)
            secs, reason = _backoff_for(e, has_model_override=bool(req.model))
            if secs > 0:
                router.state[name].mark_unavailable(secs, reason)
            db.log_call(provider=name, model=req.model or provider.model,
                        status="error", error=str(e)[:500],
                        latency_ms=int((time.time() - t0) * 1000),
                        prompt_chars=len(prompt_text),
                        override=req.provider, attempted=_attempts_str(all_attempts))
            all_attempts.append({"provider": name, "reason": f"exception: {str(e)[:120]}"})
            if explicit_override:
                raise HTTPException(502, f"{name} failed: {e}")
            candidates = [c for c in candidates if c != name]
            continue

    raise HTTPException(503, f"all providers unavailable. attempts: {all_attempts}. last_error: {last_err}")


@app.get("/v1/providers")
async def list_providers():
    r = app.state.router
    return {
        "order": r.order,
        "providers": list(r.providers.keys()),
        "shortcuts": SHORTCUTS,
        "limits": LIMITS,
        "models": {n: p.model for n, p in r.providers.items()},
    }


@app.get("/v1/capabilities")
async def capabilities():
    r = app.state.router
    out = {}
    for name, p in r.providers.items():
        caps = dict(getattr(p, "capabilities", {}))
        # per-model overrides
        caps = P.model_capabilities(name, p.model, caps)
        caps["model"] = p.model
        caps.update({
            "max_ctx": LIMITS[name]["max_ctx"],
            "rpm": LIMITS[name]["rpm"],
            "rpd": LIMITS[name]["rpd"],
        })
        out[name] = caps
    return out


@app.get("/v1/status")
async def status():
    r = app.state.router
    return {"order": r.order, "live": r.all_status(),
            "today": db.aggregate(call_role="worker"), "limits": LIMITS}


@app.get("/v1/routers")
async def routers():
    """V3: router pool — separate from the worker pool. Shows which router LLMs
    are wired, the failover order, and live rate-state."""
    rp = app.state.router_pool
    return {
        "order": rp.order,
        "providers": list(rp.providers.keys()),
        "models": {n: p.model for n, p in rp.providers.items()},
        "live": rp.all_status(),
        "today": db.aggregate(call_role="router"),
        "limits": {k: LIMITS[k] for k in rp.providers},
        "tier_to_order": TIER_TO_ORDER,
    }


@app.get("/v1/calls")
async def calls(limit: int = 100, provider: Optional[str] = None, status: Optional[str] = None):
    return db.recent(limit=limit, provider=provider, status=status)


@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(str(ROOT / "static" / "dashboard.html"))


@app.get("/traces", response_class=HTMLResponse)
async def traces_page():
    return FileResponse(str(ROOT / "static" / "traces.html"))


class _TraceSeedRequest(BaseModel):
    runs: list[dict]


@app.post("/api/traces/seed")
async def api_traces_seed(req: _TraceSeedRequest):
    """Write reference/demo traces to the trace file."""
    import uuid as _u
    import datetime as _d
    AGENT_STATE_DIR.mkdir(parents=True, exist_ok=True)
    trace_file = AGENT_STATE_DIR / "traces.jsonl"
    with open(trace_file, "w", encoding="utf-8") as f:
        for run in req.runs:
            record = {
                "run_id": _u.uuid4().hex[:8],
                "query": run.get("query", "demo"),
                "ts": _d.datetime.now().isoformat(timespec="seconds"),
                "text": run.get("text", ""),
            }
            f.write(json.dumps(record) + "\n")
    return {"ok": True, "count": len(req.runs)}


@app.get("/api/traces")
async def api_traces(limit: int = 10):
    """Return the last `limit` agent runs from state/traces.jsonl, newest first."""
    trace_file = AGENT_STATE_DIR / "traces.jsonl"
    if not trace_file.exists():
        return {"runs": [], "_debug": {"path": str(trace_file), "exists": False}}
    runs = []
    with open(trace_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    runs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return {"runs": runs[-limit:][::-1], "_debug": {"path": str(trace_file), "exists": True, "count": len(runs)}}


@app.get("/pop", response_class=HTMLResponse)
async def pop_page():
    return FileResponse(str(ROOT / "static" / "pop.html"))


# ── PoP prompt evaluator ───────────────────────────────────────────────────────

_POP_EVAL_SYSTEM = """\
You are a prompt quality evaluator. Analyze the provided system prompt against 8 criteria
from the PoP.md rubric. Score each criterion true (passes) or false (fails) and give a
one-sentence explanation grounded in the actual text of the prompt.

Criteria:
1. explicit_reasoning       — The prompt requires the model to show or state its
   reasoning (e.g. a mandatory "reasoning" field, chain-of-thought instruction, or
   explanation requirement in the output format).
2. structured_output        — The prompt mandates a specific structured format such as
   JSON with defined field names, a schema, or a strict output template.
3. tool_separation          — Tool names, descriptions, arguments, and usage constraints
   are described separately from the main task instructions, making each tool's contract
   self-contained and unambiguous.
4. conversation_loop        — The prompt is designed to work iteratively: it handles
   state updates across turns, continuation from prior results, or repeated invocations.
5. instructional_framing    — Rules and constraints are explicit, numbered, and
   unambiguous. The model knows exactly what is and is not allowed.
6. internal_self_checks     — The prompt embeds guard rules the model must self-apply
   before acting (e.g. "only mark done when the data is present",
   "do not re-fetch if already stored", "never repeat identical arguments").
7. reasoning_type_awareness — The prompt specifies or implies the type of reasoning
   required (deductive, sequential decision, extractive, synthesising from multiple
   sources, memory-retrieval, etc.).
8. fallbacks                — The prompt explicitly addresses edge cases or fallback
   behavior (what to do when the normal path is blocked, data is missing, or a
   hard limit is reached).

Output ONLY a valid JSON object, no markdown fences:
{
  "explicit_reasoning":       {"pass": true,  "explanation": "one sentence"},
  "structured_output":        {"pass": true,  "explanation": "one sentence"},
  "tool_separation":          {"pass": false, "explanation": "one sentence"},
  "conversation_loop":        {"pass": true,  "explanation": "one sentence"},
  "instructional_framing":    {"pass": true,  "explanation": "one sentence"},
  "internal_self_checks":     {"pass": false, "explanation": "one sentence"},
  "reasoning_type_awareness": {"pass": true,  "explanation": "one sentence"},
  "fallbacks":                {"pass": false, "explanation": "one sentence"},
  "overall_score": 5,
  "overall_clarity": "One or two sentences summarising overall quality and the main gaps."
}
"""


class _EvalRequest(BaseModel):
    prompt: str
    provider: Optional[str] = None   # if set, use this provider; else auto-pick


@app.post("/pop/evaluate")
async def pop_evaluate(req: _EvalRequest):
    """Evaluate a system prompt against the 8-criterion PoP.md rubric."""
    if not req.prompt.strip():
        raise HTTPException(400, "prompt must not be empty")

    router = app.state.router
    est = _estimate_tokens(req.prompt) + 600

    if req.provider:
        # Caller pinned a specific provider — resolve via the same shortcut table
        # the main /v1/chat endpoint uses.
        pin_candidates = router.candidates(req.provider)
        if not pin_candidates:
            raise HTTPException(400, f"unknown provider '{req.provider}'. Available: {list(router.providers)}")
        name, _ = router.pick(est, pin_candidates, required_caps=[])
        if name is None:
            raise HTTPException(503, f"provider '{req.provider}' is currently unavailable (rate-limited or cooling down)")
        _rf = ResponseFormat(type="json_object")
    else:
        # Auto-pick: prefer providers with native JSON mode.
        all_candidates = list(router.order)
        _rf = ResponseFormat(type="json_object")
        name, _ = router.pick(est, all_candidates, required_caps=["structured"])
        if name is None:
            _rf = None
            name, _ = router.pick(est, all_candidates, required_caps=[])
        if name is None:
            raise HTTPException(503, "no LLM providers available for evaluation")

    provider = router.providers[name]
    t0 = time.time()
    try:
        result = await provider.chat(
            messages=[{
                "role": "user",
                "content": (
                    f"Evaluate this system prompt:\n\n{req.prompt}\n\n"
                    "Reply with ONLY the JSON object. "
                    "Do NOT use markdown code fences. "
                    "Start your response with { and end with }."
                ),
            }],
            system_blocks=_POP_EVAL_SYSTEM,
            max_tokens=4096,
            temperature=0.1,
            model=None,
            tools=None,
            tool_choice=None,
            reasoning="off",
            response_format=_rf,
            cache_system=False,
        )
    except Exception as e:
        raise HTTPException(502, f"LLM call failed: {e}")

    latency_ms = int((time.time() - t0) * 1000)
    text = result.get("text", "").strip()

    db.log_call(
        provider=name, model=result.get("model", provider.model),
        input_tokens=result.get("input_tokens", 0),
        output_tokens=result.get("output_tokens", 0),
        latency_ms=latency_ms, status="ok",
        prompt_chars=len(req.prompt),
        call_role="pop_eval",
    )

    # Parse — raw_decode finds the first complete JSON object and stops there,
    # tolerating any text before (fences) or after (trailing notes) the JSON.
    start = text.find('{')
    if start == -1:
        raise HTTPException(500, f"LLM returned no JSON object: {text[:300]}")
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError:
        raise HTTPException(500, f"LLM returned malformed JSON: {text[:300]}")

    parsed["_meta"] = {
        "evaluated_by": f"{name}/{result.get('model', provider.model)}",
        "latency_ms": latency_ms,
        "prompt_chars": len(req.prompt),
    }
    return parsed


@app.get("/help", response_class=HTMLResponse)
async def help_page():
    return FileResponse(str(ROOT / "static" / "help.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=PORT, reload=False)
