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


def embed(text: str) -> list[float]:
    try:
        response = _client.embeddings(model=EMBED_MODEL, prompt=text)
    except _UNAVAILABLE as exc:
        raise LLMUnavailable(str(exc)) from exc
    return response.embedding


def ping() -> None:
    """Vérifie la disponibilité d'Ollama. Lève une exception si injoignable."""
    _client.list()
