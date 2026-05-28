from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from agent import agent, llm
from agent import database as iris_api
from agent.rag import ingest_directory

DOCS_DIR = Path(__file__).parent / "data" / "documents"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryMessage] = []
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
        history = [m.model_dump() for m in request.history]
        result = agent.run(request.message, history, voice=request.voice)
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
async def health() -> JSONResponse:
    """
    Renvoie 200 si Ollama et l'API IRIS répondent, 503 sinon.
    Le détail par composant figure toujours dans le corps de la réponse.
    """
    components: dict[str, dict] = {}
    overall_ok = True

    for name, check in (("ollama", llm.ping), ("iris_api", iris_api.ping)):
        try:
            check()
            components[name] = {"status": "ok"}
        except Exception as exc:
            components[name] = {"status": "ko", "detail": str(exc)}
            overall_ok = False

    return JSONResponse(
        status_code=200 if overall_ok else 503,
        content={
            "status": "ok" if overall_ok else "degraded",
            "components": components,
        },
    )
