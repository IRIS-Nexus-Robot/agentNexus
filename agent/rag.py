from pathlib import Path
import chromadb
from chromadb.config import Settings
import pypdf
import docx
from .llm import embed

CHROMA_DIR = Path(__file__).parent.parent / "data" / "chroma"
COLLECTION_NAME = "epf_docs"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 20
CHUNK_MAX_CHARS = 1500

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None


def _get_collection() -> chromadb.Collection:
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def reset_collection() -> None:
    """Supprime et recrée la collection vide.

    Indispensable après un changement de modèle d'embedding : la dimension des
    vecteurs change (ex. nomic 768 → bge-m3 1024) et Chroma rejette tout ajout
    de dimension incompatible dans une collection existante.
    """
    global _client, _collection
    client = _client or chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection absente : rien à supprimer
    _client = client
    _collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _chunk_text(text: str) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunk = " ".join(words[start:end])[:CHUNK_MAX_CHARS]
        if chunk.strip():
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def _extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = pypdf.PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in (".docx", ".doc"):
        doc = docx.Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    return ""


def ingest_directory(directory: Path, on_progress=None) -> int:
    """Ingest all supported documents from a directory. Returns chunk count.

    on_progress, si fourni, est appelé pour suivre l'avancement (l'embedding de
    chaque chunk est un appel réseau lent, l'ingestion peut durer). Signatures :
      on_progress("start", source, 0, n_chunks)        # début d'un document
      on_progress("chunk", source, i_courant, n_chunks) # chunk vectorisé
      on_progress("skip",  source, 0, 0)                # document sans texte
    """
    collection = _get_collection()
    total = 0
    for path in directory.rglob("*"):
        if path.suffix.lower() not in (".pdf", ".docx", ".doc", ".txt"):
            continue
        text = _extract_text(path)
        if not text.strip():
            if on_progress:
                on_progress("skip", path.name, 0, 0)
            continue
        chunks = _chunk_text(text)
        if on_progress:
            on_progress("start", path.name, 0, len(chunks))
        for i, chunk in enumerate(chunks):
            doc_id = f"{path.stem}_{i}"
            embedding = embed(chunk)
            collection.upsert(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"source": path.name}],
            )
            total += 1
            if on_progress:
                on_progress("chunk", path.name, i + 1, len(chunks))
    return total


def search(query: str, n_results: int = 4) -> list[dict]:
    """Semantic search over ingested documents."""
    collection = _get_collection()
    if collection.count() == 0:
        return []
    query_embedding = embed(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({"content": doc, "source": meta.get("source"), "score": 1 - dist})
    return hits