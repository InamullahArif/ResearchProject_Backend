"""
Step 3: Build the "filing cabinet" (vector database) from the knowledge base.

What this script does, in order:
  1. LOAD   - reads every document in the knowledge/ folder
  2. SPLIT  - cuts them into small pieces ("chunks")
  3. EMBED  - turns each chunk into a "meaning code" using nomic-embed-text
  4. STORE  - saves the chunks and their meaning codes in a Chroma database

Run it once (and again whenever you change the knowledge documents):
    python rag/ingest.py
"""
from pathlib import Path
import shutil

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Folders (worked out from where this file lives, so it runs from anywhere)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"   # where your notes are
VECTOR_DB_DIR = PROJECT_ROOT / "vectordb"    # where the filing cabinet will be saved


def load_documents():
    """1. LOAD: read every .md and .pdf file in the knowledge folder."""
    docs = []
    for path in sorted(KNOWLEDGE_DIR.iterdir()):
        if path.suffix == ".md":
            loaded = TextLoader(str(path), encoding="utf-8").load()
        elif path.suffix == ".pdf":
            loaded = PyPDFLoader(str(path)).load()   # one document per PDF page
        else:
            continue  # skip anything else
        for d in loaded:
            d.metadata["source"] = path.name          # remember which file it came from
        docs.extend(loaded)
        print(f"Loaded {path.name}: {len(loaded)} part(s)")
    return docs


def split_documents(docs):
    """2. SPLIT: cut the documents into chunks of about 800 characters."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,     # each chunk is about 800 characters (a paragraph or two)
        chunk_overlap=100,  # neighbouring chunks share 100 characters so no sentence is cut in half and lost
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def build_vector_db(chunks):
    """3 + 4. EMBED and STORE: give each chunk a meaning code and save it in Chroma."""
    if VECTOR_DB_DIR.exists():
        shutil.rmtree(VECTOR_DB_DIR)  # start fresh so old chunks do not pile up

    embeddings = OllamaEmbeddings(model="nomic-embed-text")  # the "meaning finder" you downloaded
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTOR_DB_DIR),
        collection_name="fraud_knowledge",
    )
    print(f"Saved {len(chunks)} chunks to {VECTOR_DB_DIR}")
    return db


def test_search(db):
    """Quick check: ask a question and see which chunks the database finds."""
    question = "Why is a large amount compared to normal spending suspicious?"
    print(f"\nTest question: {question}\n")
    results = db.similarity_search(question, k=3)   # find the 3 closest chunks
    for i, doc in enumerate(results, start=1):
        preview = doc.page_content[:200].replace("\n", " ")
        print(f"Result {i} (from {doc.metadata['source']}):\n  {preview}...\n")


if __name__ == "__main__":
    documents = load_documents()
    chunks = split_documents(documents)
    database = build_vector_db(chunks)
    test_search(database)
