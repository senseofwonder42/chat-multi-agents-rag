# Global Architecture

The Multi-Agent RAG System is built around a dynamic **LangGraph** workflow that manages interactions between a supervisor agent and specialized worker agents. The user interface is powered by **Chainlit**, providing a conversational chat interface with streaming responses and state management.

## Core Components

- **App & UI (`app.py`)**: Uses Chainlit to expose a chat interface. It manages session states, persistent conversation storage (via SQLite), agent toggles (Coder, Web Search, RAG), and streams LLM output back to the user token-by-token.
- **Graph (`graph/builder.py`)**: Defines a LangGraph `StateGraph`. It constructs a state machine routing requests from a Supervisor to specialized agents depending on the task user.
- **Agents (`agents/`)**: Specialized nodes within the LangGraph:
  - **Supervisor**: Evaluates user queries and delegates tasks to the appropriate worker agent (Coder, Web Search, RAG) or finishes the interaction.
  - **Coder**: Generates and debugs Python code.
  - **Code Executor**: An interactive step that executes the generated code with human-in-the-loop approval.
  - **Web Search**: Searches the web for facts and references using external tools.
  - **RAG**: Retrieves document-based context from an external Vector database.
- **Core Layer**: Manages configuration, SQLite-based conversation tracking, display settings, and custom data layers for Chainlit.
- **LLM Provider**: Connects to language models (e.g., via OpenRouter/OpenAI) with capabilities for tool formatting and streaming.

## Workflow Overview

```mermaid
graph TD
    User([User]) --> App[Chainlit App]
    App --> Graph[LangGraph StateGraph]
    
    subgraph Multi-Agent Workflow
        START --> Supervisor
        Supervisor -- delegates --> Coder[Coder Agent]
        Supervisor -- delegates --> Web[Web Search Agent]
        Supervisor -- delegates --> RAG[RAG Agent]
        
        Coder -- returns pending code --> Executor[Code Executor]
        Executor -- requires approval --> AskApprove{Human Approval?}
        AskApprove -- Yes --> Executes[Executes Code]
        AskApprove -- No --> Cancels[Cancels]
        Executes --> Supervisor
        Cancels --> Supervisor
        
        Web --> Supervisor
        RAG --> Supervisor
        Supervisor -- concludes --> FINISH[END]
    end
```

The system is designed to be highly extensible. New agents can be added by implementing new nodes in the `agents/` folder and routing them in the `graph/builder.py`.
