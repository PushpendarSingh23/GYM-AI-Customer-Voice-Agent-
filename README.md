# Gym AI Customer Voice Agent — Multi-Agent Support Bot

A multi-agent customer-support system for a fitness facility, built with **LangChain / LangGraph** multi-agent **handoffs**, traced with **LangSmith**, and served across **Railway** (persistent production deployment) and **Vercel** (serverless deployment) as well as a local real-time **Pipecat voice bot** from the same state graph.

🌐 **Live Railway Production URL:** [https://gym-ai-customer-voice-agent-production.up.railway.app](https://gym-ai-customer-voice-agent-production.up.railway.app)  
🌐 **Live Vercel Production URL:** [https://gym-ai-customer-voice-agent.vercel.app](https://gym-ai-customer-voice-agent.vercel.app)

It demonstrates the **"agents as graph nodes"** pattern: a **triage** front desk plus three specialists — **cancellation**, **credits**, and **booking** — each a distinct node in the graph. The customer stays "inside" a specialist across turns because the active agent is stored in state.

> The graph re-enters at `START` every turn and routes straight to the `active_agent`. State remembers where the conversation is — the engine does not freeze you inside a node.

```
START ──(route_initial: active_agent or "triage")──► triage ──┐
                                                               ├─► cancellation ─┐
                                                               ├─► credits ──────┼─► (route_after_agent) ─► END
                                                               └─► booking ──────┘            ▲
                                                   specialists ── transfer_to_triage ─────────┘
```

Each agent's handoff tools (`transfer_to_cancellation`, `transfer_to_credits`, `transfer_to_booking`, `transfer_to_triage`) return a `Command(goto=..., graph=Command.PARENT)` that jumps to a sibling node and updates `active_agent` using the LangChain / LangGraph multi-agent handoff pattern.

---

## 🌟 Key Capabilities

- **Cancel a membership:** Give any ID (e.g. `mem_123`); it is verified and processed in state.
- **Check credits:** Returns a mock credit breakdown (group class / personal training / guest passes).
- **Book a class:** Lists a schedule and spends one credit per booking.
- **Web UI & API:** Responsive full-stack web chat interface with live badge indicator showing the active agent in real-time.
- **Multi-Provider LLM Engine:** Seamlessly supports Google Gemini (`gemini-3.5-flash-lite`, $0 free tier), Anthropic Claude, OpenAI, and Groq with automatic fallback.
- **Real-Time Voice Bot:** Pipeline integrating Speech-to-Text (STT via Faster-Whisper / OpenAI), LLM graph processing, and Text-to-Speech (TTS via Piper / OpenAI) with barge-in interruption handling via Pipecat and WebRTC.

All data is mocked in-process (`mock_data.py`). There is no external database dependency: tool side effects mutate an in-memory dictionary that cleanly resets on server restart.

---

## 📁 Repository Layout

```
.
├── api/
│   └── index.py                 # Vercel Serverless Function entrypoint (ASGI adapter)
├── src/gym_support/
│   ├── graph.py                 # Core 4-agent nodes & handoff routing
│   ├── tools.py                 # Business logic tools + transfer_to_* handoffs
│   ├── prompts.py               # System prompts per agent
│   ├── mock_data.py             # In-memory membership data store
│   ├── server.py                # FastAPI web server (GET / page + POST /chat)
│   ├── voice.py                 # Pipecat real-time voice bot (local WebRTC)
│   ├── langgraph_llm_service.py # Adapter running the graph as Pipecat LLM stage
│   ├── eval.py                  # Evaluation suite measuring latency & routing
│   └── static/
│       └── index.html           # Interactive web chat interface
├── vercel.json                  # Vercel deployment & URL rewrite configuration
├── requirements.txt             # Lightweight dependencies for cloud serverless deployment
├── pyproject.toml               # Full dependencies including local voice engine
├── start_text_chat.bat          # 1-click Windows launcher for Web Text Chat
└── start_voice_bot.bat          # 1-click Windows launcher for Real-Time Voice Bot
```

---

## 🚀 Live Production Deployment

### 1. Railway (Persistent Container Deployment)
- **Production Web Application:** [https://gym-ai-customer-voice-agent-production.up.railway.app](https://gym-ai-customer-voice-agent-production.up.railway.app)
- **API Endpoint:** `POST https://gym-ai-customer-voice-agent-production.up.railway.app/chat`
- **Architecture:** Continuous background process running FastAPI on Uvicorn via Nixpacks builder. Automatically syncs with GitHub `main`.

### 2. Vercel (Serverless Function Deployment)
- **Production Web Application:** [https://gym-ai-customer-voice-agent.vercel.app](https://gym-ai-customer-voice-agent.vercel.app)
- **API Endpoint:** `POST https://gym-ai-customer-voice-agent.vercel.app/chat`
- **Architecture:** Zero-cost serverless lambda deployment with lightweight dependency tree.

### API Request & Response Format
- **Request Format:**
  ```json
  {
    "thread_id": "unique-session-id",
    "message": "Can you check how many credits I have left? My membership id is mem_123"
  }
  ```
- **Response Format:**
  ```json
  {
    "reply": "You have the following credits left on your membership:\n- Group class: 8\n- Personal training: 2\n- Guest pass: 3",
    "active_agent": "credits"
  }
  ```

---

## 💻 Local Setup & Execution

### Prerequisites
Requires **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)**.

```bash
uv sync
cp .env.example .env
```

### Environment Variables (`.env`)

Configure any of the following model providers in `.env`:

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Recommended for $0 Free tier (`gemini-3.5-flash-lite`) |
| `ANTHROPIC_API_KEY` | Optional: Anthropic Claude execution |
| `OPENAI_API_KEY` | Optional: OpenAI model execution / voice bot |
| `GROQ_API_KEY` | Optional: Groq Llama-3.3 execution |
| `CHAT_MODEL` | Optional override (e.g. `google_genai:gemini-3.5-flash-lite`) |
| `VOICE_ENGINE` | Set to `local` for Faster-Whisper + Piper TTS (100% free offline) or `cloud` for OpenAI |
| `LANGSMITH_TRACING` | Optional: `true` to enable tracing in LangSmith |
| `LANGSMITH_API_KEY` | Optional: LangSmith API Key |

### Running Locally on Windows (1-Click)

- Double-click **`start_text_chat.bat`** to start the web chat server at `http://127.0.0.1:8000`.
- Double-click **`start_voice_bot.bat`** to start the real-time voice bot at `http://localhost:7860`.

### Running Locally with CLI

#### 1. Web Text Chat (FastAPI)
```bash
uv run python -m gym_support.server
```
Open `http://127.0.0.1:8000` to interact with the web chat interface.

#### 2. Real-Time Voice Bot (Pipecat)
```bash
uv run python -m gym_support.voice
```
Open `http://localhost:7860`, click **Connect**, allow microphone access, and speak directly to the AI agent.

#### 3. Evaluation Suite
```bash
uv run python -m gym_support.eval
```

---

## ⚙️ Architecture & Hosting Details

- **Frontend & Web API:** FastAPI served serverlessly via Vercel's Python ASGI runtime. Cleanly decoupled with a lightweight `requirements.txt` to stay under cloud function size quotas.
- **Agent Orchestration:** LangGraph state machine maintaining multi-turn conversational context (`InMemorySaver`) and executing automatic handoffs between specialist nodes.
- **Voice Agent:** Pipecat pipeline using WebRTC transport for continuous full-duplex bi-directional audio streaming with barge-in interruption. Designed for low-latency desktop or edge server environments.

---

## 📜 License

This project is licensed under the MIT License.
