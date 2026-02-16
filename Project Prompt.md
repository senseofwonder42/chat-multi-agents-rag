# Multi-Agent Chat Application - Development Prompt

## Project Overview
Build a production-ready multi-agent chat application with an intuitive UI that allows users to interact with specialized AI agents (Coder, Web Search, and RAG). The system uses an agent supervisor pattern to orchestrate agent collaboration and provides comprehensive monitoring and tracing capabilities.

---

## Technical Stack

### Core Framework
- **UI Framework**: Chainlit (https://github.com/Chainlit/chainlit)
- **Agent Orchestration**: LangGraph with LangChain
- **LLM Provider**: OpenRouter (must support both LLMs and VLMs)
- **Monitoring**: Langfuse (on-premise deployment)

### Development Tools
- **Logging**: Loguru for structured logging
- **Terminal Display**: Rich for beautiful terminal output
- **Type Hints**: Full typing annotations throughout
- **Documentation**: Comprehensive docstrings and inline comments

---

## Architecture Requirements

### 1. Agent System Architecture

#### Agent Supervisor Pattern
Implement a LangGraph-based supervisor that:
- Receives user queries and analyzes intent
- Determines which agent(s) should handle the request
- Routes queries to appropriate agents
- Aggregates responses from multiple agents when needed
- Handles error states and fallback logic
- Maintains conversation context across agent interactions

#### Agent Types

**Coder Agent**
- Handles programming-related queries
- Generates, explains, and debugs code
- Supports multiple programming languages
- Can execute code snippets safely (consider sandboxing)
- Provides code review and optimization suggestions

**Web Search Agent**
- Performs real-time web searches
- Synthesizes information from multiple sources
- Provides cited responses with source URLs
- Handles current events and factual queries
- Implements rate limiting and error handling

**RAG Agent**
- **PLACEHOLDER IMPLEMENTATION FOR NOW**
- Interface should be designed to support:
  - Complex pipeline with Docling for document processing
  - Visual encoding using Qwen VL for multimodal documents
  - Vector database integration (prepare for ChromaDB/Pinecone/Weaviate)
  - Hybrid search capabilities (dense + sparse retrieval)
- Current implementation: Return placeholder responses indicating future RAG functionality
- Design with extensibility in mind for future pipeline integration

### 2. Chainlit Interface Requirements

#### Main Chat Interface
- Clean, modern chat UI using Chainlit's native components
- Display agent status indicators (which agent is currently active)
- Show thinking process/intermediate steps (optional toggle)
- Support for rich message formatting (code blocks, tables, images)
- Message history persistence

#### Agent Control Panel
Implement interactive buttons/toggles for:
- **Enable/Disable Individual Agents**
  - Coder Agent [ON/OFF]
  - Web Search Agent [ON/OFF]
  - RAG Agent [ON/OFF]
- Display current agent states in the UI
- Persist agent preferences in session state
- Visual feedback when toggling agents (colors, icons)

#### Additional UI Features
- System settings panel for:
  - Model selection (from OpenRouter)
  - Temperature control
  - Max tokens configuration
  - Langfuse tracing toggle
- File upload capability (for future RAG integration)
- Export conversation functionality
- Clear conversation button

### 3. LangGraph Workflow Design

#### Supervisor Node
```
User Input → Supervisor Analysis → Agent Selection → Agent Execution → Response Aggregation → User Output
```

#### State Management
- Define TypedDict for conversation state
- Track: current_query, agent_history, conversation_context, active_agents, intermediate_results
- Implement state persistence for multi-turn conversations

#### Conditional Routing Logic
- Route based on query analysis (keywords, intent classification)
- Support parallel agent execution when appropriate
- Implement fallback routing when primary agent fails
- Handle multi-agent collaboration scenarios

### 4. OpenRouter Integration

#### LLM Configuration
- Support dynamic model selection from OpenRouter catalog
- Configure for both standard LLMs and Vision Language Models (VLMs)
- Implement proper error handling for API failures
- Add retry logic with exponential backoff
- Support streaming responses when available


### 5. Langfuse Integration (On-Premise)

#### Monitoring Setup
- Deploy Langfuse locally using Docker/Docker Compose
- Configure connection to local Langfuse instance
- Implement Langfuse decorators/callbacks for all agent operations

#### Tracing Requirements
- Trace supervisor decision-making
- Track individual agent invocations
- Log token usage per agent and total per conversation
- Monitor latency for each agent and overall response time
- Capture errors and failures with full context
- Tag traces with: agent_type, model_used, user_id, session_id

#### Metrics to Track
- Agent selection accuracy
- Average response time per agent
- Token consumption breakdown
- Error rates and types
- User satisfaction indicators (if implemented)

---

## Code Quality Standards

### Documentation Requirements

#### Docstrings
Use Google-style docstrings for all:
- Classes: Purpose, attributes, usage examples
- Functions: Parameters, return values, raises, examples
- Modules: Overview, main components, usage patterns

#### Inline Comments
- Explain complex logic and algorithms
- Document design decisions
- Highlight important edge cases
- Reference external documentation when applicable

### Type Hints
- Full type annotations for all function signatures
- Use `typing` module for complex types (Union, Optional, Literal, etc.)
- Define custom types for domain objects (AgentType, ConversationState, etc.)
- Use TypedDict for structured dictionaries

### Logging Strategy

#### Loguru Configuration

#### Logging Guidelines
- **DEBUG**: Detailed agent reasoning, state transitions
- **INFO**: Agent invocations, user interactions, successful operations
- **WARNING**: Fallback routes, degraded functionality, rate limits
- **ERROR**: API failures, exceptions, unexpected states
- Include context: user_id, session_id, agent_name, timestamp

### Rich Terminal Output

#### Display Components
- Progress bars for long-running operations
- Formatted tables for agent status
- Syntax-highlighted code blocks
- Colored status messages (green=success, red=error, yellow=warning)
- Live display for streaming responses

---

---


## RAG Pipeline - Future Implementation Notes

### Design Considerations for Future Development

**Docling Pipeline Approach**
- Document parsing and structure extraction
- Table and figure extraction
- Multi-modal content handling
- Metadata preservation

**Qwen VL Visual Encoding Approach**
- Image and diagram understanding
- Chart and graph interpretation
- Visual question answering
- Multi-modal embedding generation

**Hybrid Implementation**
- Combine text extraction (Docling) with visual understanding (Qwen VL)
- Route based on document type
- Unified retrieval over multi-modal embeddings

**Current Placeholder Implementation**
- Define RAG agent interface
- Mock response generation
- Log RAG-related queries for future analysis
- UI placeholder for file upload


## Example Notebook Code Integration

I have a sample of code for agent graph in  the folder notebooks analyse it and 

1. Extract reusable components into proper modules
2. Refactor for production and propose changes to improve it
3. Integrate with Chainlit and Langfuse

Do not hesitate to ask me questions if you need clarification or have any doubts.