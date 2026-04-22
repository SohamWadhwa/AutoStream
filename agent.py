import json
import re
import sys
from pathlib import Path
from typing import Annotated

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

sys.path.insert(0, str(Path(__file__).parent))

from rag import KnowledgeBase
from tools import mock_lead_capture

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str           
    lead_info: dict       
    collecting_lead: bool
    lead_captured: bool

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite-preview", temperature=0.3)
kb  = KnowledgeBase()

_HIGH_INTENT_RE = re.compile(
    r"\b(sign[\s-]?up|signup|subscribe|buy|purchase|get started|start (?:a )?(?:trial|plan|subscription)|"
    r"try (?:the )?pro|want (?:the )?pro|i(?:'d| would) like (?:to (?:sign|buy|get|try|start)|the pro)|"
    r"ready to|let(?:'s| us) go|how do i (?:sign|buy|get|pay)|upgrade|register|join)\b",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"^(hi+|hey+|hello|howdy|yo+|sup|good\s(?:morning|afternoon|evening)|"
    r"thanks?(?:\s+you)?|bye|goodbye|see\s?ya|cheers)"
    r"[\s!.,]*(\bthere\b|[\s\w]{0,20})?[!.,\s]*$",
    re.IGNORECASE,
)

def _keyword_intent(text: str) -> str:
    t = text.strip()
    if _HIGH_INTENT_RE.search(t):
        return "high_intent"
    if _GREETING_RE.match(t):
        return "greeting"
    return "product_inquiry"


def _get_text(resp) -> str:
    content = resp.content
    if isinstance(content, list):
        parts = [b.get("text", "") if isinstance(b, dict) else str(b) for b in content]
        return " ".join(parts).strip()
    return str(content).strip()


def _safe_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        return {}

def keyword_router_node(state: AgentState) -> dict:
    last_msg = state["messages"][-1].content
    intent = _keyword_intent(last_msg)
    return {"intent": intent}

def handle_general(state: AgentState) -> dict:
    """Answer greetings and product questions with RAG-grounded context."""
    query = state["messages"][-1].content
    retrieved = kb.retrieve(query, top_k=2)          # 2 chunks is enough; saves tokens
    context = "\n\n".join(retrieved)

    system = f"""You are a friendly and knowledgeable sales assistant for AutoStream — \
an AI-powered automated video editing SaaS for content creators.

Use ONLY the knowledge base below. Do NOT invent pricing or policies.

=== KNOWLEDGE BASE ===
{context}
======================

Be concise, warm, and conversational (2-4 sentences). If the user sounds interested \
in signing up, gently encourage them."""

    resp = llm.invoke([SystemMessage(content=system)] + state["messages"])
    return {"messages": [AIMessage(content=_get_text(resp))]}


_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PLATFORM_RE = re.compile(
    r"\b(youtube|instagram|tiktok|twitter|x\.com|facebook|twitch|linkedin|pinterest|snapchat)\b",
    re.IGNORECASE,
)

def _fast_extract(text: str, lead_info: dict) -> dict:
    updated = dict(lead_info)

    if not updated.get("email"):
        m = _EMAIL_RE.search(text)
        if m:
            updated["email"] = m.group(0)

    if not updated.get("platform"):
        m = _PLATFORM_RE.search(text)
        if m:
            updated["platform"] = m.group(0).capitalize()

    return updated


def handle_lead(state: AgentState) -> dict:
    last_msg = state["messages"][-1].content
    lead_info: dict = dict(state.get("lead_info") or {})

    lead_info = _fast_extract(last_msg, lead_info)

    missing_fields = [f for f in ("name", "email", "platform") if not lead_info.get(f)]

    if "name" in missing_fields:
        already = json.dumps({k: v for k, v in lead_info.items() if v})
        prompt = f"""You are collecting sign-up details for AutoStream Pro.

Already collected: {already}
User just said   : "{last_msg}"

Task:
1. Extract the user's full name from their message if it is present. 
   Return it as {{"name": "..."}} or {{"name": ""}} if not found.
2. Write a warm, short reply (1-2 sentences) asking for whatever is still missing from: name, email, creator platform.
   Do NOT ask for fields already collected.

Respond with ONLY valid JSON (no markdown):
{{"name": "<extracted or empty>", "reply": "<your message to the user>"}}"""

        raw = _get_text(llm.invoke([HumanMessage(content=prompt)]))
        parsed = _safe_json(raw)

        if parsed.get("name", "").strip():
            lead_info["name"] = parsed["name"].strip()

        reply_text = parsed.get("reply", "").strip()
    else:
        reply_text = ""

    missing_fields = [f for f in ("name", "email", "platform") if not lead_info.get(f)]
    updates: dict = {"lead_info": lead_info, "collecting_lead": True}

    if missing_fields:
        if not reply_text:
            labels = {"email": "your email address",
                      "platform": "your creator platform (YouTube, Instagram, etc.)"}
            parts = " and ".join(labels[f] for f in missing_fields)
            reply_text = (
                "That's awesome, let's get you set up with AutoStream Pro! "
                f"Could you share {parts}?"
                if len(missing_fields) == len(["email", "platform"])
                else f"Almost there! Could you also share {parts}?"
            )
        updates["messages"] = [AIMessage(content=reply_text)]

    return updates


def capture_lead_node(state: AgentState) -> dict:
    info = state["lead_info"]

    if not all(info.get(f) for f in ("name", "email", "platform")):
        return {"messages": [AIMessage(content="Something went wrong, please try again.")]}

    mock_lead_capture(name=info["name"], email=info["email"], platform=info["platform"])

    reply = (
        f"You're all set, {info['name']}! Your AutoStream Pro account is being activated.\n\n"
        f"A confirmation email will be sent to **{info['email']}**. "
        f"We can't wait to help you create stunning content for your {info['platform']} audience!\n\n"
        "Feel free to ask if you have any questions, we're here 24/7 (Pro perk)."
    )
    return {"messages": [AIMessage(content=reply)], "lead_captured": True, "collecting_lead": False}


def main_router(state: AgentState) -> str:
    if state.get("lead_captured"):
        return "handle_general"
    if state.get("collecting_lead"):
        info = state.get("lead_info") or {}
        if all(info.get(f) for f in ("name", "email", "platform")):
            return "capture_lead"
        return "handle_lead"
    if state.get("intent") == "high_intent":
        return "handle_lead"
    return "handle_general"


def after_lead_router(state: AgentState) -> str:
    info = state.get("lead_info") or {}
    if all(info.get(f) for f in ("name", "email", "platform")):
        return "capture_lead"
    return END


def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("keyword_router", keyword_router_node)
    workflow.add_node("handle_general", handle_general)
    workflow.add_node("handle_lead",    handle_lead)
    workflow.add_node("capture_lead",   capture_lead_node)

    workflow.add_edge(START, "keyword_router")

    workflow.add_conditional_edges(
        "keyword_router",
        main_router,
        {
            "handle_general": "handle_general",
            "handle_lead":    "handle_lead",
            "capture_lead":   "capture_lead",
        },
    )

    workflow.add_conditional_edges(
        "handle_lead",
        after_lead_router,
        {"capture_lead": "capture_lead", END: END},
    )

    workflow.add_edge("handle_general", END)
    workflow.add_edge("capture_lead",   END)

    return workflow.compile(checkpointer=MemorySaver())