"""FastAPI server: a thin chat frontend over the gym support graph.

The frontend is deliberately tiny — one static HTML page with a chat box. All
the interesting behavior is in the graph. Each browser session gets a
``thread_id``; the graph's checkpointer keys conversation state on it, so the
``active_agent`` survives across turns.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from langchain.messages import AIMessage
from pydantic import BaseModel

load_dotenv()  # pull .env (model + LangSmith keys) into the environment

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from .graph import build_graph  # noqa: E402  (must follow load_dotenv)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="LangGym Support")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# The text server persists per-thread state, so each request sends only the new
# message. (The voice path calls build_graph() with no checkpointer — stateless.)
graph = build_graph(checkpointer=InMemorySaver())


class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    active_agent: str


def _format_reply(content: any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "text"):
                val = item.text() if callable(item.text) else item.text
                parts.append(str(val))
        return "".join(parts).strip() if parts else str(content)
    return str(content)


@app.get("/", response_class=HTMLResponse)
@app.get("/api", response_class=HTMLResponse)
@app.get("/api/index.py", response_class=HTMLResponse)
def index():
    html_file = STATIC_DIR / "index.html"
    if html_file.exists():
        return HTMLResponse(content=html_file.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>LangGym Support Server</h1>")


@app.post("/chat", response_model=ChatResponse)
@app.post("/api/chat", response_model=ChatResponse)
@app.post("/api/index.py/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    result = graph.invoke(
        {"messages": [{"role": "user", "content": req.message}]},
        config={"configurable": {"thread_id": req.thread_id}},
    )
    reply = "(no response)"
    for m in reversed(result["messages"]):
        if isinstance(m, AIMessage) and m.content:
            reply = _format_reply(m.content)
            break
    return ChatResponse(reply=reply, active_agent=result.get("active_agent") or "triage")


def main() -> None:
    """Console entry point: `pipecat-langgraph-example`."""
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"\n  LangGym Support running at http://{host}:{port}\n")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
