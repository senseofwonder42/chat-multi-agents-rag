# Agents (`agents/`)

This directory contains the implementations for each specialized agent (node) connected within the global graph. Each agent is a python function that consumes the `GlobalState` and returns an update dictionary representing the `partial_state`.

## The Supervisor (`supervisor.py`)
The "brain" of the operation. It assesses the user query and the chat history, then decides which worker to summon next by defining `next_agent`. 
- Incorporates structured LLM outputs to enforce a valid routing decision.

## The Coder & Code Executor (`coder.py` & `code_executor.py`)
- **Coder**: Dedicated to writing, analyzing, and reviewing software code. When it writes pure python blocks, those properties are captured in `pending_code`.
- **Code Executor**: Safely executes Python code blocks derived from the Coder using dynamic `subprocess` invocations or direct evaluation. Its output (stdout/stderr) is fed back into the `GlobalState`.

## Web Search (`web_search.py`)
Uses tools (like Tavily or DuckDuckGo) to provide the Supervisor with up-to-date facts from the outside internet, circumventing the LLM's static training cutoff.

## RAG (`rag.py`)
Responsible for enterprise or local knowledge retrieval through embedding search. 
- *Integration*: Connects with PGVector via Langchain modules and uses Docling for structure parsing and Jina AI for robust embeddings.
