import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ollama
from typing import Any
from config import settings

CHAT_MODEL  = settings.ollama_chat_model
EMBED_MODEL = settings.ollama_embed_model


def chat(messages: list[dict], tools: list[dict] | None = None) -> Any:
    kwargs: dict[str, Any] = {"model": CHAT_MODEL, "messages": messages}
    if tools:
        kwargs["tools"] = tools
    response = ollama.chat(**kwargs)
    return response.message


def embed(text: str) -> list[float]:
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response.embedding


def ping() -> None:
    """Vérifie la disponibilité d'Ollama. Lève une exception si injoignable."""
    ollama.list()
