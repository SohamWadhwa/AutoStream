# AutoStream AI Agent — Social-to-Lead Agentic Workflow

A conversational AI agent built for **AutoStream**, a fictional SaaS company offering automated AI video editing tools for content creators. The agent identifies user intent, answers product questions via RAG, and captures qualified leads — all within a stateful multi-turn conversation.

> Built as part of the **ServiceHive Machine Learning Intern Assignment**.

---

## Project Structure

```
autostream_agent/
├── agent.py            # LangGraph graph — nodes, edges, routing logic
├── rag.py              # BM25-based retrieval over the local knowledge base
├── tools.py            # mock_lead_capture() tool (simulates CRM API call)
├── main.py             # CLI entry point / conversation loop
├── knowledge_base.json # AutoStream pricing, plans, and policies
├── requirements.txt
├── .env.example
└── README.md
```

---

## How to Run Locally

### 1. Prerequisites

- Python 3.9 or higher
- Gemini API Key

### 2. Clone & Install

```bash
git clone <your-repo-url>

python -m venv .venv
source .venv/bin/activate      

pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp .env.example .env
```

### 4. Run the Agent

```bash
python main.py
```

You'll see an interactive CLI. Type your message and press Enter to chat. Type `reset` to start a fresh session, or `quit` / `exit` to stop.

---

## Example Conversation Flow

```
You:   Hi, tell me about your pricing.
Agent: AutoStream has two plans — Basic at $29/month (10 videos, 720p)
       and Pro at $79/month (unlimited videos, 4K, AI captions). ...

You:   That sounds great. I want to try the Pro plan for my YouTube channel.
Agent: Awesome! I just need a few quick details to get you signed up:
       your full name, email address, and your creator platform.

You:   I'm Alice Chen.
Agent: Thanks! Could you also share your email address and creator platform.

You:   alice@example.com
Agent: Almost there! Could you also share your creator platform
       (e.g. YouTube, Instagram, TikTok)?

You:   YouTube
Agent: You're all set, Alice Chen! Your AutoStream Pro account is being activated...

════════════════════════════════════════════
  ✅  LEAD CAPTURED SUCCESSFULLY
════════════════════════════════════════════
  Name     : Alice Chen
  Email    : alice@example.com
  Platform : YouTube
════════════════════════════════════════════
```

---

## Architecture Explanation (~200 words)

**Why LangGraph?**  
LangGraph was chosen over AutoGen because it provides an explicit, inspectable directed graph of nodes and edges, perfect for a workflow where conversation routing logic needs to be deterministic and auditable. Each node has a single responsibility (classify, retrieve, collect, capture), making the agent easy to extend or debug. LangGraph's conditional edges let us encode the routing rules, "if lead info is complete, go to capture; otherwise, keep collecting", as plain Python functions rather than hidden LLM reasoning.

**State Management**  
State is managed using LangGraph's `TypedDict`-based `AgentState` with a `MemorySaver` checkpointer. Every `graph.invoke()` call is keyed by a `thread_id` (the session ID), and LangGraph automatically persists and restores the full state — conversation history, collected lead fields (`name`, `email`, `platform`), and flags (`collecting_lead`, `lead_captured`) — between turns. The `messages` field uses the built-in `add_messages` reducer so new messages are appended rather than overwritten, giving the LLM full conversational context on every turn.

**RAG Pipeline**  
The knowledge base is stored in `knowledge_base.json` as discrete text chunks. At runtime, `rag.py` builds a BM25 index over those chunks. On each general query, the top-3 most relevant chunks are retrieved and injected into the LLM's system prompt as grounded context, preventing hallucinated pricing or policy information.

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, the recommended approach uses the **WhatsApp Business API** (via Meta Cloud API or a provider like Twilio) with a **webhook-based FastAPI backend**:

### Architecture

```
WhatsApp User
     │
     │  (sends message)
     ▼
Meta / Twilio WhatsApp API
     │
     │  HTTP POST (webhook event: JSON payload)
     ▼
FastAPI Webhook Server  ──►  LangGraph Agent  ──►  Anthropic Claude API
     │                            │
     │                       MemorySaver
     │                     (keyed by WhatsApp
     │                      sender phone number)
     │
     │  (calls Send Message API)
     ▼
WhatsApp User receives reply
```

### Key Implementation Steps

**1. Expose a Webhook Endpoint**

```python
# server.py
from fastapi import FastAPI, Request
from langchain_core.messages import HumanMessage
from agent import build_graph

app = FastAPI()
graph = build_graph()

@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    body = await request.json()

    # Parse WhatsApp message payload (Meta API format)
    entry = body["entry"][0]["changes"][0]["value"]
    message = entry["messages"][0]
    sender_phone = message["from"]        # used as thread_id for memory
    user_text    = message["text"]["body"]

    # Invoke the agent — state is automatically persisted per phone number
    config = {"configurable": {"thread_id": sender_phone}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
    )

    # Extract and send reply
    reply = next(
        (m.content for m in reversed(result["messages"])
         if hasattr(m, "content") and m.__class__.__name__ == "AIMessage"),
        "Sorry, something went wrong."
    )
    send_whatsapp_message(to=sender_phone, text=reply)
    return {"status": "ok"}
```

**2. Register the Webhook**  
In Meta's Developer Portal (or Twilio Console), point the WhatsApp webhook URL to `https://<your-domain>/webhook`. Use a verification token for the GET handshake Meta requires on registration.

**3. Phone Number → Session Mapping**  
The sender's phone number is used directly as the LangGraph `thread_id`. This means each WhatsApp contact automatically gets their own isolated, persistent conversation state — no additional session-management code needed.

**4. Production Considerations**
- Replace `MemorySaver` (in-process) with `AsyncSqliteSaver` or `PostgresSaver` for durability across server restarts.
- Deploy behind HTTPS (required by Meta's webhook validation).
- Use a message queue (e.g., Redis + Celery) to handle concurrent webhook calls without blocking.
- Add idempotency checks using WhatsApp message IDs to avoid processing duplicate deliveries.

---

## Evaluation Checklist

| Criterion | Implementation |
|---|---|
| Intent detection | `classify_intent` node — 3-way LLM classifier |
| RAG pipeline | BM25 retrieval from `knowledge_base.json` |
| State management | LangGraph `MemorySaver` + `AgentState` TypedDict |
| Tool calling | `mock_lead_capture()` — only fires when all 3 fields are present |
| Multi-turn memory | `add_messages` reducer + `thread_id`-keyed checkpointer |
| Premature tool guard | `after_lead_router` blocks capture until name + email + platform are collected |
| Code clarity | Single-responsibility nodes, typed state, docstrings throughout |

---

## Tech Stack

| Component | Choice | Reason |
|---|---|---|
| LLM | Gemini 2.0 Flash | Free tier available, fast, strong instruction-following |
| Agent Framework | LangGraph | Explicit graph topology, deterministic routing, built-in state persistence |
| Retrieval | BM25 (`rank-bm25`) | Lightweight, no embedding model or vector DB required |
| Knowledge Base | Local JSON | Simple, portable, easily editable |
| Memory | LangGraph `MemorySaver` | Zero-config in-process checkpointing |
