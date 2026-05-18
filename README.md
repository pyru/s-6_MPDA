# Session 6 – Agentic AI Assignment

An AI agent that can search the web, read pages, remember things between sessions, and answer questions — built from scratch without LangChain or any agent framework.

---

## What it does

You give the agent a question in plain English. It figures out what steps are needed, calls the right tools (web search, URL fetch, file read/write, clock), remembers what it finds, and gives you a final answer.

Example: *"Search for Python asyncio best practices, read the top 3 results, and summarize what they agree on."*
The agent will: search → fetch each page → read the content → write a summary. All automatically.

---

## How it works (simple version)

```
Your question
  → Perception  (breaks the question into goals)
  → Decision    (picks the next tool to call)
  → Action      (calls the tool via MCP)
  → Perception  (checks if goals are done)
  → repeat until done
  → Final answer
```

Four Python files handle each role:

| File | What it does |
|------|-------------|
| `agent6.py` | Runs the loop above |
| `perception.py` | Reads results and updates the goal list |
| `decision.py` | Decides what tool to call next |
| `action.py` | Calls the tool and saves the result |
| `memory.py` | Saves facts and web pages between runs |
| `mcp_server.py` | The tool server (search, fetch, files, clock) |
| `schemas.py` | Data types shared by all the above |
| `gateway.py` | Talks to the LLM Gateway |

---

## Quick start

### Step 1 – Install

```bash
cd "S#6_Assignment"
uv sync
uv run playwright install chromium
```

### Step 2 – Add your API keys

```bash
copy .env.example .env
```

Open `.env` and fill in at least one LLM key (e.g. `GEMINI_API_KEY`) and optionally `TAVILY_API_KEY` for web search.

### Step 3 – Start the LLM Gateway

Open a terminal and run:
```bash
cd llm_gatewayV3
uv run python main.py
```

Gateway runs at `http://localhost:8101`. Keep this terminal open.

---

## Run the 4 assignment queries

Open a **second** terminal in the `S#6_Assignment` folder.

### Query A – Fetch a Wikipedia page

```bash
uv run python agent6.py --clean "Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his birth date, death date, and three key contributions to information theory."
```

What happens: agent fetches the Wikipedia page (~263 KB), extracts the three facts, answers.

### Query B – Web search with multiple goals

```bash
uv run python agent6.py --clean "What's the weather in Tokyo right now, and suggest 5 things to do there this week?"
```

What happens: agent searches for weather, searches for activities, combines both into one answer.

### Query C – Remember something between sessions

**Run 1** – store a fact:
```bash
uv run python agent6.py --clean "My mom's birthday is May 1. Please remember that and also create a reminder file at reminders/mom_birthday.txt"
```

**Run 2** – recall it (no `--clean`, uses saved memory):
```bash
uv run python agent6.py "When is mom's birthday?"
```

What happens: Run 1 saves the birthday to `state/memory.json`. Run 2 loads it and answers instantly — no web search needed.

### Query D – Read multiple pages and synthesize

```bash
uv run python agent6.py --clean "Search for 'Python asyncio best practices', read the top 3 results, and give me a short numbered list of the advice they agree on."
```

What happens: agent searches, fetches 3 pages, reads all of them, finds common advice, writes a numbered list.

---

## Web dashboard

While the gateway is running, open `http://localhost:8101` in your browser.

| Page | What you see |
|------|-------------|
| `/` | LLM call history, token counts, provider status |
| `/traces` | Live run traces — click **Load Reference Traces** to see highlighted example output for all 4 queries |
| `/pop` | Evaluate any system prompt against 8 quality criteria |

---

## Folder layout

```
S#6_Assignment/
├── agent6.py           ← main agent loop
├── perception.py       ← goal tracking
├── decision.py         ← next-action picker
├── action.py           ← tool execution
├── memory.py           ← load/save facts and pages
├── schemas.py          ← shared data types (Pydantic v2)
├── gateway.py          ← LLM gateway wrapper
├── mcp_server.py       ← tool server (9 tools)
├── PoP.md              ← prompt quality rubric
├── .env.example        ← copy this to .env and add keys
├── state/              ← saved memory (auto-created, not in git)
└── llm_gatewayV3/      ← LLM gateway (runs on port 8101)
    ├── main.py
    ├── static/
    │   ├── dashboard.html
    │   ├── traces.html
    │   └── pop.html
    └── ...
```

---

## Environment variables

| Variable | Required | What it's for |
|----------|----------|---------------|
| `GEMINI_API_KEY` | At least one LLM key | Google Gemini |
| `OPENAI_API_KEY` | At least one LLM key | OpenAI GPT |
| `GROQ_API_KEY` | At least one LLM key | Groq (fast, free tier) |
| `TAVILY_API_KEY` | Recommended | Web search (falls back to DuckDuckGo if missing) |
| `LLM_GATEWAY_V3_URL` | Optional | Gateway URL (default: `http://localhost:8101`) |

---

## Clear saved state

```bash
# Option 1: use the --clean flag before any query
uv run python agent6.py --clean "your query here"

# Option 2: delete manually
Remove-Item -Recurse -Force state\
```
