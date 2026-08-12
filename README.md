# Agentic RAG + Multi-Agent Debate (LangGraph)

An agent built as a LangGraph state graph that decides whether to search a knowledge base as one of several tools, and can branch into a multi-agent debate loop between two agent nodes before producing a final answer — real conditional branching and cycles, not a linear chain.

Project #11 in the AI engineering learning sequence. Originally two separate projects (Agentic RAG, Multi-Agent Debate System) merged into one, since both are fundamentally agent-control-flow problems — exactly what LangGraph is built for.

## What it does

1. A **router node** classifies each incoming question as needing retrieval (a documented fact) or debate (a judgment call / tradeoff)
2. The **retrieve path** runs real RAG — LlamaIndex + Gemini embeddings over two real project READMEs (Project 5, Project 8)
3. The **debate path** loops two agent nodes, `debate_for` and `debate_against`, back and forth for several real turns — each side sees the running transcript and responds to the other's specific point, not just restating its own position
4. A **judge node** reads the full transcript and synthesizes a final, weighted decision
5. Tested with two real questions that take genuinely different paths through the same compiled graph: a factual one ("what does Project 5's README say about the Ollama fallback") and a real debatable tradeoff from this project's own history ("should Project 5 have used Redis or an in-process cache")

## Why this matters

A linear chain can't make this distinction — every question gets treated the same way. Real conditional branching means the model's own classification decision changes which nodes actually execute. A debate loop that forces both sides to respond to specific points, rather than a single model asked "what do you think" once, produces a more defensible final call on a real tradeoff.

## Real problems hit while building this

- **Forgot to set LlamaIndex's `Settings.llm`.** Only `Settings.embed_model` was set; the query engine defaulted to trying OpenAI and crashed with "No API key found for OpenAI." Fixed by setting `Settings.llm` to Gemini too, and installing the missing `llama-index-llms-google-genai` package.
- **Retrieval answers were technically evasive.** The query engine answered "it doesn't mention Project 5" even though it had found the exact right content, because the raw question's framing ("what does Project 5's README say") didn't literally appear in the document text. Fixed by reframing the question into a direct content query via an LLM call before it ever reaches the query engine.
- **Free-tier rate limit hit almost immediately.** One graph run makes 7+ LLM calls (router, reframe, retrieve, up to 4 debate turns, judge) — well past a 5-requests-per-minute cap. Added a retry-with-wait wrapper around every LLM call.
- **The retry masked a bigger problem: a real daily quota.** `gemini-2.5-flash`'s free tier caps at 20 requests/day, shared across every project this session that used the same API key — not fixable by retrying, since a daily cap doesn't reset in 15 seconds. Switched models for headroom.
- **First model swap picked a deprecated model.** `gemini-2.5-flash-lite` still appears in the API's own model-list endpoint but 404s on actual generation calls ("no longer available to new users") — a model can be listed and still rejected. Diagnosed by listing `generateContent`-capable models directly instead of guessing again, landed on `gemini-flash-lite-latest` (an alias, so it can't go stale the same way).
- **Different model, different response shape.** The new model returned `response.content` as a list of content blocks instead of a plain string, crashing every place that called `.upper()` or string methods on it directly. Fixed with a small `get_text()` helper that handles both shapes.

## Setup

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install langgraph langchain-google-genai llama-index llama-index-embeddings-google-genai llama-index-llms-google-genai python-dotenv
```

`.env`:
```
GEMINI_API_KEY=...
```

## Usage

```bash
python graph.py
```

## Stack

Python, LangGraph (`StateGraph`), LangChain (`langchain-google-genai`), LlamaIndex (`MarkdownNodeParser`, `VectorStoreIndex`), Gemini Embeddings (`gemini-embedding-2`), Gemini (`gemini-flash-lite-latest`)

## What this taught me

- Real graph orchestration means the model's own decision changes which nodes actually run — proven by two different questions taking two genuinely different paths through the same compiled graph, not just different output text
- A cycle (`debate_for` ↔ `debate_against`) is fundamentally different from a chain — state (the transcript, the turn count) has to be threaded through deliberately on every loop iteration, it doesn't happen automatically
- Free-tier API quotas come in more than one shape — per-minute and per-day — and usage is shared across every project using the same key, so a whole session's earlier work compounds against a later project's budget
- A model showing up in a `list()` call doesn't guarantee it's actually usable — deprecation can hit before a model is removed from discovery entirely, so verify against a real generation call, not just presence in the list
- Response object shape isn't guaranteed stable across models even within the same provider and SDK — code that assumes `.content` is always a string is fragile; a small normalization helper is cheap insurance against the next model swap
