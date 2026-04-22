"""
main.py — CLI entry point for the AutoStream conversational AI agent.

Usage
─────
  $ cp .env.example .env          # add your GOOGLE_API_KEY
  $ python main.py

Get a free Gemini API key at: https://aistudio.google.com/apikey

The conversation state (messages, lead info, intent flags) is fully preserved
across turns via LangGraph's MemorySaver checkpointer, keyed by session_id.
"""

import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

# ── Bootstrap ────────────────────────────────────────────────────────────────

# Load .env from the project root (works whether you run from project dir or not)
load_dotenv(Path(__file__).parent / ".env")

if not os.getenv("GOOGLE_API_KEY"):
    sys.exit(
        "\n❌  GOOGLE_API_KEY is not set.\n"
        "    Copy .env.example to .env and add your key.\n"
        "    Get a free key at: https://aistudio.google.com/apikey\n"
    )

# Import after env is loaded so ChatGoogleGenerativeAI can read the key
from agent import build_graph  # noqa: E402


# ── Helpers ───────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════╗
║                      AutoStream                      ║
╚══════════════════════════════════════════════════════╝
Type  'quit' or 'exit' to end  |  'reset' to new session
"""

WELCOME = (
    "Hi there! Welcome to AutoStream an AI-powered video editing platform "
    "built for content creators.\n\n"
    "I can help you with pricing, features, or getting you signed up. "
    "What would you like to know?"
)


def get_last_ai_message(result: dict) -> str | None:
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage):
            return msg.content
    return None

def main() -> None:
    print(BANNER)

    graph = build_graph()

    def new_session() -> tuple[dict, str]:
        session_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": session_id}}
        print(f"\n[Session ID: {session_id[:8]}…]\n")
        print(f"Agent: {WELCOME}\n")
        return config, session_id

    config, _ = new_session()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAgent: Goodbye! Come back anytime.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit"}:
            print("\nAgent: Thanks for stopping by. Have a great day!")
            break

        if user_input.lower() == "reset":
            config, _ = new_session()
            continue

        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
            )
        except Exception as exc:
            print(f"\n[Error] Something went wrong: {exc}\n")
            continue

        reply = get_last_ai_message(result)
        if reply:
            print(f"\nAgent: {reply}\n")
        else:
            print("\n[Agent produced no output — please try again.]\n")


if __name__ == "__main__":
    main()