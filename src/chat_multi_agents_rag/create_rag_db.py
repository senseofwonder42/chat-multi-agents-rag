import os
import argparse
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres.vectorstores import PGVector
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from docling.document_converter import DocumentConverter
except ImportError:
    print("Docling is not installed. Please run `uv add docling`.")
    exit(1)

# Load environment variables
load_dotenv()

# Configuration
PG_CONNECTION_STRING = os.getenv("PG_CONNECTION_STRING", "postgresql://user:password@localhost:5432/rag_db")
COLLECTION_NAME = "knowledge_base"

# Initialize Jina embeddings via centralized lazy loader
from chat_multi_agents_rag.core.embeddings import get_jina_embeddings
embeddings = get_jina_embeddings()

def process_directory(directory_path: str) -> list[Document]:
    """Parse all compatible documents in a directory using Docling."""
    converter = DocumentConverter()
    docs = []
    
    path = Path(directory_path)
    if not path.exists() or not path.is_dir():
        print(f"Error: Directory {directory_path} does not exist.")
        return []

    print(f"Scanning directory {directory_path} for documents (PDF, MD, DOCX, etc)...")
    
    for file_path in path.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in [".pdf", ".md", ".docx", ".txt"]:
            print(f"Parsing {file_path.name}...")
            try:
                # Convert PDF/MD/DOCX to markdown string using Docling
                result = converter.convert(str(file_path))
                markdown_text = result.document.export_to_markdown()
                
                # Create LangChain document
                doc = Document(
                    page_content=markdown_text,
                    metadata={"source": file_path.name, "path": str(file_path)}
                )
                docs.append(doc)
                print(f"Successfully parsed {file_path.name}")
            except Exception as e:
                print(f"Error parsing {file_path.name}: {e}")
                
    return docs

def split_documents(docs: list[Document]) -> list[Document]:
    """Split documents into logical chunks for better retrieval."""
    if not docs:
        return []
        
    print(f"Splitting {len(docs)} documents into chunks...")
    # Markdown-aware text splitting would ideally use MarkdownHeaderTextSplitter
    # Standard chunking as a fallback
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} text chunks.")
    return chunks

def store_in_pgvector(chunks: list[Document]):
    """Store the parsed document chunks in PGVector."""
    if not chunks:
        print("No chunks to store.")
        return
        
    print(f"Connecting to PGVector database at {PG_CONNECTION_STRING.split('@')[-1]}...")
    
    # Initialize connection and store
    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=PG_CONNECTION_STRING,
        use_jsonb=True,
    )
    
    print(f"Adding {len(chunks)} chunks to the database...")
    vectorstore.add_documents(chunks)
    print("Successfully added chunks to vector store.")

def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG PGVector database.")
    parser.add_argument("--dir", type=str, default="./data", help="Directory containing files to ingest")
    args = parser.parse_args()
    
    # Optional: create dir if it doesn't exist just to prevent errors
    if not Path(args.dir).exists():
         print(f"Directory {args.dir} does not exist. Creating it.")
         Path(args.dir).mkdir(parents=True, exist_ok=True)
         print(f"Please add some documents to {args.dir} and run this script again.")
         return

    docs = process_directory(args.dir)
    chunks = split_documents(docs)
    store_in_pgvector(chunks)
    
    print("\nIngestion complete! You can now use the RAG agent to answer questions based on these documents.")

if __name__ == "__main__":
    main()
