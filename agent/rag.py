from pathlib import Path
import chromadb
import pypdf
import docx
from .llm import embed
from config import settings

CHROMA_DIR = Path(__file__).parent.parent / "data" / "chroma"
COLLECTION_NAME = "epf_docs"
# Découpage en CARACTÈRES (bge-m3 accepte jusqu'à 8192 tokens en entrée, on a
# donc de la marge). 3000 car ≈ 500 mots : assez de contexte par extrait tout en
# gardant la recherche précise. Un petit doc curaté comme le catalogue des
# majeures (~3000 car) tient ainsi d'un seul tenant — sa liste des 10 majeures
# n'est jamais coupée puis récupérée à moitié (sinon le modèle complète de
# mémoire → hallucination).
CHUNK_SIZE = 3000
CHUNK_OVERLAP = 300

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None


def _make_client() -> chromadb.ClientAPI:
    """Client Chroma : serveur distant si CHROMA_HOST est défini, sinon index
    local sur disque. Le distant passe par chromadb.HttpClient, seul client
    disponible dans le paquet allégé chromadb-client (Pi 32-bit, où le paquet
    complet est ininstallable — sa dépendance onnxruntime n'existe pas en armv7)."""
    if settings.chroma_host:
        headers = {}
        if settings.chroma_token:
            headers["Authorization"] = f"Bearer {settings.chroma_token}"
        return chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            headers=headers,
        )
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _get_collection() -> chromadb.Collection:
    global _client, _collection
    if _collection is None:
        _client = _make_client()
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
    client = _client or _make_client()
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
    """Découpe le texte en fenêtres de CHUNK_SIZE caractères qui se chevauchent
    de CHUNK_OVERLAP. Les espaces multiples sont normalisés pour ne pas gaspiller
    la fenêtre en blancs (les PDF en produisent beaucoup)."""
    text = " ".join(text.split())
    if not text:
        return []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break  # ce chunk atteint la fin : pas de croupion redondant via l'overlap
        start += step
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