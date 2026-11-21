# Intelligent AI Research Assistant

[![Python Version](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%201.2-orange.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%200.115-green.svg)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![Tests Passing](https://img.shields.io/badge/Tests-154%2F154%20Passing-brightgreen.svg)](#testing--verification)

A production-grade, multi-agent AI research assistant built with **LangGraph**, **LangChain**, **FastAPI**, **ChromaDB**, and **Ollama / Google Gemini**. Features strict anti-hallucination document grounding, an 8-tool ecosystem, SQLite/Redis conversation memory, Human-in-the-Loop approval workflows, hierarchical multi-agent collaboration, 12 advanced RAG techniques, full observability with automatic LLM fallback, real-time Server-Sent Events (SSE) streaming, and Ragas-compatible automated evaluation.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Key Features Across 13 Phases](#key-features-across-13-phases)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quickstart Guide](#quickstart-guide)
- [API Reference](#api-reference)
- [Web UI Dashboard](#web-ui-dashboard)
- [Testing & Verification](#testing--verification)
- [Environment Configuration](#environment-configuration)

---

## Architecture Overview

```mermaid
flowchart TD
    User([User Request / UI]) --> API[FastAPI REST API / SSE Gateway]
    API --> Analyzer[Intent Analyzer Node]

    Analyzer -->|Direct Answer| Direct[Direct Answer Node]
    Analyzer -->|Document Query / Tools| Agent[LangGraph Agent Node]

    Agent -->|Tool Invocations| CheckHITL{Sensitive Action?}
    CheckHITL -->|Yes: DB / Email| Gate[HITL Approval Gate Node]
    Gate -->|interrupt| Human([Human Decision: Approve / Reject])
    Human -->|Command resume| Tools[ToolNode Execution]
    CheckHITL -->|No: Standard Tool| Tools

    Tools --> Agent
    Agent -->|All iterations done| Synth[Synthesizer Node]

    Direct --> End([End Response])
    Synth --> End

    subgraph "Advanced RAG & Tool Ecosystem"
        Tools -.-> DocSearch[12-Strategy RAG Engine]
        Tools -.-> WebSearch[Web Search]
        Tools -.-> PyExec[Python Restricted Sandbox]
        Tools -.-> Calc[Safe Calculator]
        Tools -.-> MemoryTool[Long-Term Memory Search]
    end

    subgraph "Multi-Agent Swarm (Complex Research)"
        Supervisor[Supervisor Agent] --> ResearchAgent[Web Researcher]
        Supervisor --> DocAgent[Document Specialist]
        Supervisor --> AnalystAgent[Data Analyst]
        Supervisor --> WriterAgent[Report Synthesizer]
    end
```

---

## Key Features Across 13 Phases

| Phase | Module | Capabilities |
| :--- | :--- | :--- |
| **1. Factory** | `app/llm/`, `app/embeddings/` | Dual LLM abstraction (Ollama `qwen3:4b` + Gemini OpenAI-compatible), embedding factory (`qwen3-embedding:0.6b`). |
| **2. Core Agent** | `app/agent/` | Stateful LangGraph agent, rule-based intent analyzer, dynamic routing edges, state synthesis. |
| **3. Production RAG** | `app/rag/`, `app/vector_store/` | PyMuPDF text & page extraction, metadata preservation, persistent ChromaDB vector storage. |
| **4. Tool Ecosystem** | `app/tools/` | 8 tools: Calculator, DateTime, DocumentSearch, WebSearch, Python Sandbox (restricted execution), Weather, DatabaseSearch, Summarizer. |
| **5. Memory** | `app/memory/` | Short-term thread checkpointers (`MemorySaver` / SQLite) + Long-term user memories (SQLite / Redis). |
| **6. Human-in-the-Loop** | `app/hitl/` | LangGraph `interrupt()` for sensitive tools (DB mutations, external actions), `Command(resume=...)`, SQLite audit trail. |
| **7. Structured Output** | `app/structured/` | Pydantic response models, citation validation, JSON cleaner, 3-attempt LLM schema repair loop. |
| **8. Multi-Agent Swarm** | `app/multi_agent/` | 5-agent team: Supervisor coordinates Web Researcher, Document Expert, Data Analyst, and Final Report Writer. |
| **9. Advanced RAG** | `app/rag/advanced/` | 12 techniques: Basic, Multi-query, Query rewriter, Hybrid search (BM25), MMR, Contextual compression, Reranking, Parent-Child, Metadata filtering, Self-query, Corrective RAG (CRAG), and Retrieval evaluation. |
| **10. Observability** | `app/observability/` | Automatic Gemini-to-Ollama fallback, dual failure safety, token & cost tracking ($0.075/$0.30 per 1M tokens), Redis sliding window rate limiter, response caching, LangSmith distributed tracing. |
| **11. SSE Streaming** | `app/streaming/` | SSE wire protocol, real-time token streaming, agent lifecycle transitions, private `<think>...</think>` CoT suppression state machine. |
| **12. Evaluation** | `app/evaluation/` | 8 Ragas-compatible metrics: Retrieval Relevance, Answer Relevance, Faithfulness, Context Precision@K, Context Recall, Citation Correctness, Tool Accuracy, Composite Score. |
| **13. API & Web UI** | `app/api/`, `app/main.py`, `app/ui/` | Complete FastAPI REST API, Bearer authentication, PDF ingestion, SSE endpoints, and responsive TailwindCSS Web UI. |

---

## Project Structure

```
lang_chat/
├── app/
│   ├── agent/               # LangGraph StateGraph, nodes, edges, state definition
│   ├── api/                 # FastAPI REST routers, dependencies, and schemas
│   ├── config/              # Pydantic Settings and environment management
│   ├── core/                # Custom exceptions and structured logging
│   ├── embeddings/          # Embedding factory (Ollama, OpenAI)
│   ├── evaluation/          # Ragas-compatible metrics, datasets, benchmark runner
│   ├── hitl/                # Human-in-the-loop gatekeeper, interceptor, audit logging
│   ├── llm/                 # LLM factory (Ollama, Gemini OpenAI-compatible)
│   ├── memory/              # Short-term checkpoints & Long-term user memory
│   ├── multi_agent/         # 5-Agent hierarchical supervisor architecture
│   ├── observability/       # Cost accounting, fallback executor, caching, rate limiting
│   ├── rag/                 # PDF ingestion, chunking, retriever, and 12 Advanced RAG strategies
│   │   └── advanced/        # Hybrid search, reranking, parent-child, CRAG, etc.
│   ├── streaming/           # SSE generator, reasoning token filter, FastAPI streaming
│   ├── structured/          # Pydantic schema validation & LLM repair loop
│   ├── tools/               # 8 production tools and centralized ToolRegistry
│   ├── ui/                  # Single-page interactive Web Application (HTML/Tailwind/JS)
│   ├── vector_store/        # ChromaDB persistent vector database adapter
│   └── main.py              # FastAPI application entrypoint and lifespan manager
├── data/                    # Local storage (SQLite databases, ChromaDB collections, uploads)
├── scripts/                 # 13 automated phase verification scripts (verify_phase1 to 13)
├── tests/                   # 18 test suites containing 154 unit and integration tests
├── .env.example             # Template for environment configuration
├── pytest.ini               # Pytest async configuration
├── requirements.txt         # Pinned production dependencies
└── README.md
```

---

## Prerequisites

- **Python 3.11+**
- *(Optional)* **Ollama**: For local inference (`qwen3:4b` and `qwen3-embedding:0.6b`).
- *(Optional)* **Google Gemini API Key**: For cloud inference.
- *(Optional)* **Redis**: For distributed session caching (in-memory fallback is active if Redis is offline).

---

## Quickstart Guide

### 1. Clone & Set Up Environment
```bash
git clone <repository-url>
cd lang_chat

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` to select your LLM provider:
```ini
DEFAULT_LLM_PROVIDER=ollama      # or gemini
GEMINI_API_KEY=your_key_here     # required if using gemini
ENABLE_LLM_FALLBACK=true
```

If using local Ollama:
```bash
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
```

### 3. Launch Application
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Interactive Web UI**: [http://localhost:8000/](http://localhost:8000/)
- **Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc API Docs**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## API Reference

### Health & Readiness
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | System health check (LLMs, vector store, caching). |

### Authentication
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/auth/register` | Register a new user account. |
| `POST` | `/api/auth/login` | Login and obtain a Bearer token. |
| `GET` | `/api/auth/profile` | Retrieve authenticated user profile. |

### Document Management
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/documents/upload` | Multipart upload, page extraction, chunking, and ChromaDB indexing. |
| `GET` | `/api/documents` | List uploaded documents for the user. |
| `GET` | `/api/documents/{id}` | Inspect document metadata and chunk previews. |
| `DELETE` | `/api/documents/{id}` | Delete document and remove all vector embeddings from ChromaDB. |

### Chat & Streaming
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/chat` | Non-streaming turn (returns response, citations, intent, HITL prompts). |
| `POST` | `/api/chat/stream` | Server-Sent Events (SSE) stream (tokens, reasoning status, tool events). |
| `GET` | `/api/chat/history/{thread_id}` | Retrieve conversation message history. |
| `POST` | `/api/chat/resume` | Resume a paused Human-in-the-Loop workflow (`approve: true/false`). |

### Multi-Agent & Telemetry
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/multi-agent/research` | Trigger 5-agent supervisor research workflow. |
| `GET` | `/api/telemetry/metrics` | Retrieve token usage, dollar cost, cache stats, and rate limits. |
| `POST` | `/api/eval/benchmark` | Execute Ragas evaluation benchmarks over test datasets. |

---

## Web UI Dashboard

The built-in single-page web application (`/` or `/ui`) provides:
1. **Research Chat**: Real-time SSE streaming with collapsible reasoning indicators, tool invocation badges, and grounded citation tags.
2. **Interactive HITL Modals**: On-screen Approve/Reject confirmation dialogs whenever the agent initiates sensitive actions.
3. **Document Knowledge Base**: Drag-and-drop PDF upload, page count and chunk tracking, and deletion.
4. **Multi-Agent Research Swarm**: Topic input, live agent handoff audit visualization (Supervisor -> Research -> Document -> Analyst -> Writer), and final report rendering.
5. **Telemetry & Benchmarks**: Live cards for cost ($), token count, cache hit ratio, and one-click Ragas evaluation execution.

---

## Testing & Verification

Run the complete test suite (154 tests across 18 modules):
```bash
pytest
```

Run any of the 13 automated phase verification pipelines:
```bash
python scripts/verify_phase1.py   # LLM & Embedding Factory
python scripts/verify_phase2.py   # LangGraph Agent & Routing
python scripts/verify_phase3.py   # PDF Ingestion & RAG
python scripts/verify_phase4.py   # 8 Production Tools
python scripts/verify_phase5.py   # Short & Long-Term Memory
python scripts/verify_phase6.py   # Human-in-the-Loop
python scripts/verify_phase7.py   # Structured Output & Repair
python scripts/verify_phase8.py   # Multi-Agent Swarm
python scripts/verify_phase9.py   # 12 Advanced RAG Techniques
python scripts/verify_phase10.py  # Observability & Fallback
python scripts/verify_phase11.py  # Streaming Responses & SSE
python scripts/verify_phase12.py  # Evaluation & Benchmarks
python scripts/verify_phase13.py  # FastAPI REST Endpoints & Web UI
```

---

## License

MIT License. Designed and developed as a production-grade AI Research Assistant platform.

