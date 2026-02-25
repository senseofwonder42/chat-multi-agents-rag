# Graph Components (`graph/`)

The graph is the orchestrator module in the project, entirely built on **LangGraph**. It translates the logical steps into an executable state machine.

## Components

- **`builder.py`**: Contains the definition of the graph connections (`build_graph` function).
- **`GlobalState`** (from `agents/state.py`): The state definition explicitly typed as a TypedDict containing the global list of messages, the current active agent pool, logs of used agents, and shared variable buffers (like `pending_code`).

## Dynamic Graph Construction

The `build_graph` function adjusts the topology of the system based on active agent configurations supplied by the user UI (via `active_agents` dict mapping).

```mermaid
stateDiagram-v2
    [*] --> Supervisor
    
    Supervisor --> Coder : Route (extracts code?)
    Coder --> CodeExecutor : Contains Code blocks
    Coder --> Supervisor : No code blocks
    CodeExecutor --> Supervisor : After Execution
    
    Supervisor --> WebSearch : Route
    WebSearch --> Supervisor : Results
    
    Supervisor --> RAG : Route
    RAG --> Supervisor : Documents retrieved
    
    Supervisor --> [*] : FINISH
```

### Conditional Edges
- `_route_from_supervisor`: Routes to the designated worker node (or END) based on the supervisor's `next_agent` decision.
- `_route_after_coder`: Specialized routing. If the Coder generates python code, it explicitly routes the graph to the `CodeExecutor` side-agent instead of falling back immediately to the supervisor.
