# RAG Database Creation Script

The script `src/chat_multi_agents_rag/create_rag_db.py` is used to parse local documents, chunk them, embed them, and finally store them inside a PGVector database.

## Architecture

This script combines two major components before persisting the data:

1. **Docling**: Fast, reliable, and structure-aware document parsing. It exports highly structured files (PDFs, DOCX, Markdown) down to pure markdown.
2. **Jina Embeddings (`jina-embeddings-v5-text-small-retrieval`)**: An optimal embedding space downloaded via HuggingFace that transforms the markdown chunk strings into dense vectors suitable for similarity search.
3. **PGVector (`langchain-postgres`)**: The storage engine that manages these dense vectors natively within PostgreSQL.

## How to execute

### 1. Database Setup
You need a PostgreSQL database running with the `pgvector` extension. A `docker-compose.yml` file is provided at the root of the project to instantiate one easily:
```bash
docker-compose up -d
```
This spawns a database reachable at `postgresql://user:password@localhost:5432/rag_db`.

### 2. Environment Variables
Ensure your `.env` contains the required database connections string:
```
PG_CONNECTION_STRING="postgresql://user:password@localhost:5432/rag_db"
```

### 3. Provide Data
Create a directory to store your files (e.g., `data/`) and add `.pdf`, `.md`, or `.docx` documents inside it:
```bash
mkdir -p data
# Copy your pdfs here
```

### 4. Run the Script
Use the main project manager `uv` to execute the script:
```bash
uv run python src/chat_multi_agents_rag/create_rag_db.py --dir ./data
```

The script will:
- Iterate through each file in `./data/`.
- Parse its content into markdown with Docling.
- Split its content using LangChain's `RecursiveCharacterTextSplitter`.
- Ingest it row-by-row into `langchain_pg_embedding` inside PostgreSQL.
