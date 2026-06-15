import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from agent import agent, llm, session
from agent import database as iris_api
from agent.rag import ingest_directory
from agent.states import RobotState, hub

# Niveau INFO pour faire remonter la traçabilité de l'agent (intention détectée,
# outils appelés, issue). basicConfig est sans effet si un handler racine existe
# déjà (ex. configuration de logging d'uvicorn), donc pas de double configuration.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DOCS_DIR = Path(__file__).parent / "data" / "documents"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# Message parlé de dernier recours : le robot lit toujours quelque chose de clair
# à voix haute plutôt que de renvoyer une 500 brute (roadmap Phase 6).
_FALLBACK_MESSAGE = (
    "Désolé, une erreur interne m'empêche de répondre pour l'instant. "
    "Réessayez dans un instant."
)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None  # absent → le serveur en génère un et le renvoie
    voice: bool = False  # True → réponse nettoyée (texte brut) pour le Text-to-Speech


class ChatResponse(BaseModel):
    session_id: str
    response: str
    navigation_triggered: bool = False
    destination: str | None = None


class StateUpdate(BaseModel):
    state: RobotState  # l'enum valide l'entrée → 422 automatique sur un état inconnu


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="AgentNexus — Assistant EPF",
    description="Agent intelligent pour l'EPF : RAG sur documents + requêtes enseignants/salles + navigation robot",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS : un front JS local (afficheur de « visage », dashboard) tourne sur un
# autre port que l'agent et doit pouvoir consommer l'API (dont le flux SSE
# /states/stream via EventSource). On autorise localhost/127.0.0.1 sur n'importe
# quel port — pas d'ouverture large. Pas de credentials (l'EventSource n'envoie
# pas de cookies).
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest) -> ChatResponse:
    # resolve() ne touche pas Redis : on a toujours un session_id à renvoyer,
    # même si la suite échoue.
    session_id = session.resolve(request.session_id)
    # L'agent réfléchit le temps de cette requête. On revient à `idle` en sortie
    # (filet pour tout client) ; la voix surcharge aussitôt par `speaking`.
    hub.publish(RobotState.THINKING)
    try:
        history = session.get_history(session_id)  # dégrade en [] si Redis KO
        result = agent.run(request.message, history, voice=request.voice)
        session.record(session_id, request.message, result.response)  # no-op si Redis KO
        # Markdown conservé pour les dashboards web ; nettoyé pour la voix.
        response_text = (
            agent.clean_for_voice(result.response)
            if request.voice
            else result.response
        )
        return ChatResponse(
            session_id=session_id,
            response=response_text,
            navigation_triggered=result.navigation_triggered,
            destination=result.destination,
        )
    except Exception:
        # Filet de sécurité : jamais de 500 brute vers la chaîne vocale. On loge
        # la cause réelle et on renvoie un message lisible à voix haute.
        logger.exception("Erreur inattendue dans /chat")
        return ChatResponse(session_id=session_id, response=_FALLBACK_MESSAGE)
    finally:
        hub.publish(RobotState.IDLE)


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
    Renvoie 200 si Ollama, l'API IRIS et Redis répondent, 503 sinon.
    Le détail par composant figure toujours dans le corps de la réponse.
    """
    components: dict[str, dict] = {}
    overall_ok = True

    for name, check in (("ollama", llm.ping), ("iris_api", iris_api.ping), ("redis", session.ping)):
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


@app.get("/states")
async def get_state() -> dict:
    """État courant du robot (instantané)."""
    return {"state": hub.current().value}


@app.post("/states")
async def set_state(update: StateUpdate) -> dict:
    """Pousse un nouvel état du robot. Appelé par NexustheVoice
    (listening / speaking / idle / sleeping) ; `thinking` est posé par /chat."""
    hub.publish(update.state)
    return {"state": hub.current().value}


@app.get("/states/stream")
async def stream_states() -> StreamingResponse:
    """Flux SSE des états : on reçoit l'état courant à la connexion, puis chaque
    changement. Exemple : `curl -N http://localhost:8001/states/stream`."""
    return StreamingResponse(
        hub.subscribe(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # désactive le buffering d'un éventuel proxy nginx
        },
    )
