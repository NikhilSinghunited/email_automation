import os
from pathlib import Path
from typing import List
 
import chromadb
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
 
# ---------- Config (edit if you like) ----------
COLLECTION_NAME = "mydocs"
DOC_FOLDER = "./documents"
CHROMA_PATH = "./chroma_db"
 
# ---------- App ----------
app = FastAPI(title="Email Automation", version="1.0.0")
 
# ---------- Embedding model (loaded once) ----------
embedder = SentenceTransformer("all-MiniLM-L6-v2")
 
# ---------- File loader ----------
def file_to_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        import fitz  # PyMuPDF
        doc = fitz.open(file_path)
        text = "".join([p.get_text() for p in doc])
        return text
    elif ext in [".md", ".txt"]:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")
 
# ---------- Chunking ----------
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += max(1, chunk_size - overlap)
    return chunks
 
# ---------- Chroma helpers ----------
def get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=CHROMA_PATH)
 
def get_collection():
    client = get_client()
    return client.get_or_create_collection(name=COLLECTION_NAME)
 
def index_exists() -> bool:
    p = Path(CHROMA_PATH)
    # crude existence check: any files under chroma path AND collection exists
    if not (p.exists() and any(p.iterdir())):
        return False
    try:
        _ = get_collection()
        return True
    except Exception:
        return False
 
def index_folder() -> int:
    """Index all supported files in DOC_FOLDER into the collection. Returns total chunks."""
    collection = get_collection()
    supported_exts = {".pdf", ".md", ".txt"}
    total_chunks = 0
 
    for root, _, files in os.walk(DOC_FOLDER):
        for fname in files:
            if os.path.splitext(fname)[1].lower() in supported_exts:
                file_path = os.path.join(root, fname)
                text = file_to_text(file_path)
                chunks = chunk_text(text)
                if not chunks:
                    continue
 
                embeddings = embedder.encode(chunks).tolist()
                ids = [f"{os.path.relpath(file_path, DOC_FOLDER)}::{i}" for i in range(len(chunks))]
 
                # Delete prior ids for this file (best-effort)
                try:
                    collection.delete(ids=ids)
                except Exception:
                    pass
 
                collection.add(documents=chunks, embeddings=embeddings, ids=ids)
                total_chunks += len(chunks)
 
    return total_chunks
 
def query_collection(query: str, top_k: int = 5):
    collection = get_collection()
    q_emb = embedder.encode([query]).tolist()
    return collection.query(query_embeddings=q_emb, n_results=top_k)
 
# ---------- Schemas ----------
class InitResponse(BaseModel):
    built: bool
    chunks: int
    message: str
 
class AskRequest(BaseModel):
    question: str
    top_k: int = 5
 
class AskResponse(BaseModel):
    question: str
    top_k: int
    results: List[str]
 
# ---------- Routes ----------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "collection": COLLECTION_NAME,
        "doc_folder": DOC_FOLDER,
        "chroma_path": CHROMA_PATH,
        "index_exists": index_exists(),
        "model": "sentence-transformers/all-MiniLM-L6-v2",
    }
 
@app.post("/init-index", response_model=InitResponse)
def init_index(force: bool = Query(False, description="Rebuild even if an index exists")):
    if index_exists() and not force:
        return InitResponse(built=False, chunks=0, message="Index already exists. Pass force=true to rebuild.")
 
    # (Re)build index
    chunks = index_folder()
    if chunks == 0:
        return InitResponse(built=False, chunks=0, message=f"No .pdf/.md/.txt files found in {DOC_FOLDER}.")
    return InitResponse(built=True, chunks=chunks, message="Index built successfully.")
 
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not index_exists():
        raise HTTPException(status_code=400, detail="Vector DB not found. Call /init-index first.")
 
    res = query_collection(req.question, top_k=req.top_k)
    docs = res.get("documents", [[]])[0] if res else []
    # show a short preview of each result
    previews = [(d[:300] + "...") if len(d) > 300 else d for d in docs]
 
    return AskResponse(question=req.question, top_k=req.top_k, results=previews)
 