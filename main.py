from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from agent import agent
from agent.rag import ingest_directory

DOCS_DIR = Path(__file__).parent / "data" / "documents"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


class ChatRequest(BaseModel):
    message: str
    history: list[dict] | None = None
    voice: bool = False  # True → réponse nettoyée (texte brut) pour le Text-to-Speech


class ChatResponse(BaseModel):
    response: str
    navigation_triggered: bool = False
    destination: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="AgentNexus — Assistant EPF",
    description="Agent intelligent pour l'EPF : RAG sur documents + requêtes enseignants/salles + navigation robot",
    version="0.1.0",
    lifespan=lifespan,
)


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    try:
        result = agent.run(request.message, request.history)
        # Markdown conservé pour les dashboards web ; nettoyé pour la voix.
        response_text = (
            agent.clean_for_voice(result.response)
            if request.voice
            else result.response
        )
        return ChatResponse(
            response=response_text,
            navigation_triggered=result.navigation_triggered,
            destination=result.destination,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/documents/ingest")
async def ingest_documents() -> dict:
    """Re-index all documents from data/documents/."""
    try:
        count = ingest_directory(DOCS_DIR)
        return {"indexed_chunks": count}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Upload a PDF or Word document and immediately index it."""
    allowed = {".pdf", ".docx", ".doc", ".txt"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"Format non supporté : {suffix}")
    dest = DOCS_DIR / (file.filename or "upload")
    dest.write_bytes(await file.read())
    count = ingest_directory(DOCS_DIR)
    return {"file": file.filename, "indexed_chunks": count}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
