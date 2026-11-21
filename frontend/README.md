# Angular 21 Research Assistant Dashboard

A modern, standalone Angular 21 Single Page Application (SPA) designed to interface with the **Intelligent AI Research Assistant** FastAPI backend. Provides real-time SSE streaming, Human-in-the-Loop approval workflows, vector document management, multi-agent research visualization, and Ragas-compatible telemetry benchmarking.

---

## Features & API Coverage

### 1. 🔐 Authentication (`/api/auth`)
- **Register Account** (`POST /api/auth/register`): User account creation with username, email, full name, and password validation.
- **Login & Token Store** (`POST /api/auth/login`): Obtains a Bearer access token stored in `localStorage`.
- **User Profile** (`GET /api/auth/profile`): Displays profile information and registration timestamp.
- **HTTP Auth Interceptor**: Functional interceptor automatically attaches `Authorization: Bearer <token>` and `X-User-Id` to all outgoing HTTP requests.

### 2. 📁 Document Management (`/api/documents`)
- **Drag-and-Drop PDF Upload** (`POST /api/documents/upload`): Multipart file upload with chunking and persistent ChromaDB vector storage.
- **Document Catalog** (`GET /api/documents`): Filterable table of indexed documents, tracking total pages, chunks, file size, and upload timestamps.
- **Document Details & Inspector** (`GET /api/documents/{id}`): Modal inspection of document metadata and top vector chunk previews with page numbers.
- **Delete & Un-index** (`DELETE /api/documents/{id}`): Removes document record and purges all corresponding vector embeddings from ChromaDB.

### 3. 💬 Research Chat & SSE Streaming (`/api/chat`)
- **Real-Time Token Streaming** (`POST /api/chat/stream`): Server-Sent Events (SSE) streaming via `fetch` and `ReadableStream`.
- **Reasoning State Machine**: Live reasoning status pills (`"Analyzing intent..."`, `"Executing tool..."`, `"Synthesizing response..."`).
- **Tool Invocations**: Active badges with loading spinner for all 8 tools (Calculator, DateTime, DocumentSearch, WebSearch, Python Sandbox, Weather, DatabaseSearch, Summarizer).
- **Grounded Citations**: Clickable citation pills linking answers to specific PDF document pages and chunks.
- **Human-in-the-Loop (HITL) Workflow** (`POST /api/chat/resume`): Interactive approval card/modal when the agent triggers sensitive operations (database writes, external mutations), enabling **Approve** or **Reject** with optional decision notes.
- **Thread Management** (`GET /api/chat/history/{thread_id}`): Multi-session conversation history loader and thread switcher.

### 4. 🤖 Multi-Agent Swarm (`/api/multi-agent`)
- **Hierarchical Swarm Workflow** (`POST /api/multi-agent/research`): 5-agent research team:
  - **Supervisor Agent**: Decomposes complex queries and delegates subtasks.
  - **Web Researcher**: Live search and fact verification.
  - **Document Specialist**: Semantic vector queries across ChromaDB.
  - **Data Analyst**: Calculations, statistical analysis, and data synthesis.
  - **Report Writer**: Comprehensive final report drafting with citations.
- **Document Scoping**: Ability to constrain research topics to specific uploaded PDFs.
- **Agent Handoff Trail**: Visual step-by-step audit of agent delegations, confidence scores, and summaries.
- **Report Markdown Viewer**: Full publication-grade markdown renderer with copy-to-clipboard.

### 5. 📊 Telemetry & Evaluation (`/api/telemetry`, `/api/eval`, `/health`)
- **Live Infrastructure Health** (`GET /health`): Diagnostic status for LLMs (Ollama, Gemini), ChromaDB, and caching.
- **Usage & Cost Metrics** (`GET /api/telemetry/metrics`): Real-time tracking of token usage (prompt vs. completion), financial cost (\$USD), cache hits/misses, hit ratio, and sliding-window rate limit status (60s).
- **Ragas Benchmark Suite** (`POST /api/eval/benchmark`): 1-click execution of automated evaluation benchmarks across 8 metrics:
  1. *Retrieval Relevance*
  2. *Answer Relevance*
  3. *Faithfulness*
  4. *Context Precision@K*
  5. *Context Recall*
  6. *Citation Correctness*
  7. *Tool Selection Accuracy*
  8. *Composite Overall Score*

---

## Project Structure

```
frontend/
├── proxy.conf.json              # Dev server proxy configuration (/api & /health -> :8000)
├── angular.json                 # Angular build & serve configurations
├── package.json                 # Angular 21, RxJS, Marked dependencies
├── src/
│   ├── index.html               # App shell, Tailwind CSS CDN & FontAwesome icons
│   ├── styles.scss              # Markdown typography, scrollbars & animations
│   ├── main.ts                  # App bootstrap with standalone applicationConfig
│   └── app/
│       ├── app.ts               # Root component state & polling orchestrator
│       ├── app.html             # Shell layout (Navbar, RouterOutlet, Footer)
│       ├── app.routes.ts        # Tab & page routing configuration
│       ├── app.config.ts        # HTTP Client, Fetch API & Auth Interceptor providers
│       ├── core/
│       │   ├── models/          # TypeScript API request/response schemas
│       │   ├── interceptors/    # Bearer token & multi-tenant auth interceptor
│       │   └── services/        # AuthService, DocumentService, ChatService, MultiAgentService, TelemetryService
│       └── components/
│           ├── navbar/          # Top brand bar, telemetry pills, health badge
│           ├── auth-modal/      # Sign In, Registration, & Profile modal
│           ├── chat/            # Research chat with SSE streaming, tools, citations & HITL
│           ├── documents/       # Drag-and-drop PDF ingestion & chunk inspector
│           ├── multi-agent/     # 5-Agent research launcher, trail, & markdown report
│           └── telemetry/       # KPIs, system diagnostics, & Ragas benchmark scorecard
```

---

## Getting Started

### Development Mode (with Live Reload & Proxy)
1. Start the FastAPI backend on port 8000:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
2. In a separate terminal, start the Angular development server:
   ```bash
   cd frontend
   npm start
   ```
3. Open your browser at [http://localhost:4200/](http://localhost:4200/). Requests to `/api/*` and `/health` will automatically proxy to the FastAPI backend at `http://localhost:8000`.

### Production Build & FastAPI Hosting
1. Build the production Angular bundle:
   ```bash
   cd frontend
   npm run build
   ```
2. Once built, the FastAPI backend will automatically serve the Angular Dashboard at [http://localhost:8000/dashboard/](http://localhost:8000/dashboard/).
