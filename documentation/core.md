# Core Layer (`core/`)

The Core module acts as the foundation and utility layer for the multi-agent application.

## Sub-Components

- **`config.py`**: Uses Pydantic to establish robust environment configurations (`.env` file parsing for LLM variables, keys, and default tuning parameters).
- **`constants.py`**: Universal constants used across the toolset. Defines literal string constants like node names (`AGENT_CODER`, `AGENT_RAG`) preserving type-safety when building the graph connections.
- **`chainlit_data_layer.py` & `conversation_store.py`**:
  - `ConversationStore`: Native bridge interacting directly with a local `SQLite` database. Controls reading and mutating specific chat interactions, metadata, and timestamps.
  - `SQLiteDataLayer`: Implements Chainlit's standard BaseDataLayer interfacing methods to connect Chainlit's history management feature seamlessly with `ConversationStore`.
- **`logging.py`**: Specialized application-level logging intercepting outputs and routing them effectively using standard handlers or Loguru frameworks.
- **`types.py`**: Shared definitions and type hinting templates (e.g. TypeDict structures, ENUM allocations, or Pydantic models).
