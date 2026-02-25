# Application UI (`app.py`)

The Chainlit application acts as the frontend interface for the multi-agent system, linking the user with the complex LangGraph state machine beneath. 

## Key Features

1. **Persistent Conversations**: 
   - Utilizes `SQLiteDataLayer` to enable Chainlit's sidebar history.
   - Provides mechanisms to load and resume past threads seamlessly without losing context, restoring the `MemorySaver` checkpointer for LangGraph.

2. **Dynamic Agent Routing**:
   - The UI includes toggles that allow users to turn specific agents (Coder, Web Search, RAG) ON or OFF. 
   - When settings are changed, the LangGraph builder is reinvoked to restructure the graph dynamically.

3. **Human-in-the-Loop Interruptions**:
   - The Code Executor agent requires explicit approval. When the LangGraph hits this node, it interrupts execution.
   - `app.py` captures this interruption, pausing the stream and presenting the user with an "Approve / Reject" prompt mechanism.

4. **Streaming Execution**:
   - Integrates with LangGraph's `astream_events` (v2 API) to capture token-level streaming.
   - Provides real-time rendering of model output to the end-user while updating agent identity tracking in the UI.

## Flow Diagram

```mermaid
sequenceDiagram
    participant User
    participant App as Chainlit App
    participant DB as SQLite Store
    participant Graph as LangGraph Engine

    User->>App: Send Message
    App->>DB: Save User Message
    App->>Graph: Invoke astream_events(state)
    loop Graph Execution
        Graph-->>App: Stream token (on_chat_model_stream)
        App-->>User: Display partial response
        opt Code Executor Interrupt
            Graph-->>App: Paused (Interrupt)
            App-->>User: Request Approval UI
            User->>App: Approve Check
            App->>Graph: Resume Engine
        end
    end
    Graph-->>App: Chain End (Output)
    App->>DB: Save AI Message
```
