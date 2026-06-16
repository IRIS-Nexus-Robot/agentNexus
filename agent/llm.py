import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import httpx
import ollama
from typing import Any
from config import settings

CHAT_MODEL  = settings.ollama_chat_model
EMBED_MODEL = settings.ollama_embed_model

# Client unique avec timeout : sans lui, un Ollama injoignable bloque l'agent
# indéfiniment au lieu de remonter une erreur qu'on peut dégrader proprement.
# L'hôte vient de settings.ollama_host (issu du .env ou de l'env OLLAMA_HOST) ;
# vide → défaut du paquet ollama (localhost). Si Ollama est derrière un proxy
# authentifié (VPS), on joint le jeton Bearer.
_headers = (
    {"Authorization": f"Bearer {settings.ollama_token}"} if settings.ollama_token else None
)
_client = ollama.Client(
    host=settings.ollama_host or None,
    timeout=settings.ollama_timeout,
    headers=_headers,
)

# Erreurs réseau / délai dépassé d'Ollama → on les regroupe pour que l'appelant
# (agent) puisse répondre « je ne peux pas pour l'instant » plutôt que de planter.
_UNAVAILABLE = (httpx.HTTPError, ConnectionError, TimeoutError)


class LLMUnavailable(RuntimeError):
    """Ollama est injoignable ou trop lent. Cas dégradable, pas un bug."""


def chat(messages: list[dict], tools: list[dict] | None = None) -> Any:
    kwargs: dict[str, Any] = {"model": CHAT_MODEL, "messages": messages}
    if tools:
        kwargs["tools"] = tools
    try:
        response = _client.chat(**kwargs)
    except _UNAVAILABLE as exc:
        raise LLMUnavailable(str(exc)) from exc
    return response.message


# Embeddings cloud : si embed_api_url est défini, on déporte UNIQUEMENT
# l'embedding vers un fournisseur compatible OpenAI (ex. Cloudflare Workers AI),
# pour décharger la RAM du VPS. Le chat, lui, reste sur Ollama. bge-m3 étant le
# même modèle des deux côtés, les vecteurs (1024-dim) restent compatibles Chroma.
_CLOUD_EMBED_MODEL = settings.embed_model or EMBED_MODEL


def embed(text: str) -> list[float]:
    if settings.embed_api_url:
        try:
            response = httpx.post(
                f"{settings.embed_api_url.rstrip('/')}/embeddings",
                headers={"Authorization": f"Bearer {settings.embed_api_key}"},
                json={"model": _CLOUD_EMBED_MODEL, "input": text},
                timeout=settings.ollama_timeout,
            )
            response.raise_for_status()
        except _UNAVAILABLE as exc:
            raise LLMUnavailable(str(exc)) from exc
        return response.json()["data"][0]["embedding"]
    try:
        response = _client.embeddings(model=EMBED_MODEL, prompt=text)
    except _UNAVAILABLE as exc:
        raise LLMUnavailable(str(exc)) from exc
    return response.embedding


def ping() -> None:
    """Vérifie la disponibilité d'Ollama. Lève une exception si injoignable."""
    _client.list()
