# Chat Multi Agents RAG

A production-ready multi-agent chat application that routes user queries to specialised AI agents (Coder, Web Search, RAG) via a LangGraph supervisor pattern, with a Chainlit UI and Langfuse observability.

## 🏗 Architecture

```
User ↔ Chainlit UI ↔ LangGraph Supervisor ↔ Specialist Agents
                                                  ├── 💻 Coder
                                                  ├── 🔍 Web Search
                                                  └── 📚 RAG (placeholder)
```

- **Supervisor** — analyses intent, routes to the right agent, aggregates results
- **Coder** — code generation, debugging, review (direct LLM)
- **Web Search** — real-time Tavily search with citations (ReAct agent)
- **RAG** — Document retrieval and analysis using Docling, Jina Embeddings, and PGVector

## 🛠️ Setup

### 0. Install UV

```bash
# Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

**Required:**
- `OPENROUTER_API_KEY` — sign up at [openrouter.ai](https://openrouter.ai)

**Optional:**
- `TAVILY_API_KEY` — for web search ([tavily.com](https://tavily.com))
- Langfuse credentials — for tracing (see below)

#### Switching LLM Provider

Set `LLM_PROVIDER` in `.env`:

| Provider | Variable | Notes |
|----------|----------|-------|
| `openrouter` (default) | `OPENROUTER_API_KEY` | Access to 200+ models |
| `openai` | `OPENAI_API_KEY` | Direct OpenAI access |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | Enterprise Azure |

### 3. Setup RAG Vector Database (Optional)

The RAG Agent uses PGVector, Docling and Jina Embeddings to retrieve documents.

1. Start the PGVector database:
```bash
docker-compose up -d
```
2. Put PDFs, DOCX, or Markdown files inside a `data/` folder at the root of the project.
3. Ingest documents into the PGVector database:
```bash
uv run python src/chat_multi_agents_rag/create_rag_db.py --dir ./data
```

### 4. Install pre-commit hooks

```bash
uv run pre-commit install
```

## 🚀 Start the App

```bash
# Hot-reload dev server
uv run chainlit run src/chat_multi_agents_rag/app.py -w

# Or via script entry point
uv run start-app
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## 📊 Langfuse Observability Setup

Langfuse provides tracing, token usage tracking, and latency monitoring for all agent operations.

### Deploy Langfuse Locally

1. Create a `docker-compose.langfuse.yml`:

```yaml
version: "3.8"

services:
  langfuse-server:
    image: langfuse/langfuse:2
    ports:
      - "3000:3000"
    environment:
      - DATABASE_URL=postgresql://postgres:postgres@db:5432/postgres
      - NEXTAUTH_SECRET=mysecret
      - SALT=mysalt
      - NEXTAUTH_URL=http://localhost:3000
    depends_on:
      - db

  db:
    image: postgres:16-alpine
    environment:
      - POSTGRES_USER=postgres
      - POSTGRES_PASSWORD=postgres
      - POSTGRES_DB=postgres
    volumes:
      - langfuse_db:/var/lib/postgresql/data

volumes:
  langfuse_db:
```

2. Start Langfuse:

```bash
docker compose -f docker-compose.langfuse.yml up -d
```

3. Open [http://localhost:3000](http://localhost:3000), create an account, then create a project and get your API keys.

4. Update `.env`:

```env
LANGFUSE_ENABLED=true
LANGFUSE_HOST=http://localhost:3000
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

5. Enable tracing in the Chainlit settings panel (⚙️ → "Enable Langfuse Tracing").

### What Gets Traced

- Supervisor routing decisions
- Individual agent invocations
- Token usage per agent and total
- Latency per agent and overall
- Errors with full context
- Tags: `agent_type`, `model_used`, `session_id`

## 🧪 Tests

```bash
uv run pytest
```

## 🧹 Linting & Formatting

```bash
uv run ruff check src tests
uv run ruff check --fix && uv run ruff format
```

## 🛡️ Type Checking

```bash
uv run ty check
```

## 📁 Project Structure

```
src/chat_multi_agents_rag/
├── app.py                  # Chainlit entry point
├── main.py                 # CLI entry point
├── create_rag_db.py        # RAG database ingestion script
├── core/
│   ├── config.py           # Settings (all env vars)
│   ├── constants.py        # Agent names, limits
│   ├── display.py          # Rich terminal helpers
│   ├── logging.py          # Loguru setup
│   └── types.py            # Type aliases
├── agents/
│   ├── state.py            # GlobalState TypedDict
│   ├── base.py             # Middleware, factories
│   ├── coder.py            # Coder agent
│   ├── web_search.py       # Web Search agent
│   ├── rag.py              # RAG agent (PGVector integration)
│   └── supervisor.py       # Supervisor node
├── graph/
│   └── builder.py          # StateGraph construction
├── llm/
│   └── provider.py         # Multi-provider LLM factory
└── observability/
    └── langfuse_handler.py # Langfuse callbacks
```
