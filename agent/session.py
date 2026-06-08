"""
Mémoire de conversation côté serveur (roadmap Phase 3).

L'historique n'est plus transmis par l'appelant à chaque requête : il est
stocké dans Redis, par session, et identifié par un `session_id`. Redis est
partagé entre tous les workers (et machines), ce qui permet de monter
plusieurs process FastAPI tout en conservant une mémoire cohérente — chaque
client (dashboard admin, dashboard utilisateur, voix du robot) garde sa
propre conversation quel que soit le worker qui traite la requête.

Deux structures par session :
  - `session:{id}`         : liste Redis des derniers tours `{"role", "content"}`
                             sérialisés en JSON (fenêtre glissante de MAX_TURNS) ;
  - `session:{id}:summary` : un résumé textuel des tours plus anciens.

Plutôt que de *jeter* les tours qui sortent de la fenêtre, on les **replie dans
le résumé** : la conversation garde ainsi une trace des échanges anciens (qui
parle, ce qu'il cherche, salles/noms évoqués) sans gonfler le contexte du LLM.
Le résumé est recalculé par un appel LLM exécuté **en arrière-plan** (thread
daemon, hors du chemin de réponse `/chat`) : il sert aux tours *suivants*, donc
inutile de faire attendre la réponse courante. Si le LLM est indisponible, on
dégrade : les tours anciens sont simplement tronqués, comme avant.

Garde-fous Redis :
  - fenêtre glissante : `LTRIM` ne conserve que les MAX_TURNS derniers tours ;
  - TTL : `EXPIRE` est rafraîchi à chaque tour, donc une session inactive
    depuis plus de SESSION_TTL_SECONDS est purgée automatiquement par Redis.
"""
import json
import logging
import threading
from uuid import uuid4

import redis

from config import settings
from .llm import chat, LLMUnavailable

logger = logging.getLogger(__name__)

MAX_TURNS = 5  # tours (user + assistant) conservés en clair par session
SESSION_TTL_SECONDS = 30 * 60  # expiration d'une session inactive
_MAX_MESSAGES = MAX_TURNS * 2

# Timeouts socket : sans eux, un Redis injoignable bloque la requête /chat le
# temps du timeout TCP par défaut du système. La mémoire de session est un
# confort, pas un prérequis : on dégrade vite (cf. get_history / record).
_redis = redis.from_url(
    settings.redis_url,
    decode_responses=True,
    socket_connect_timeout=settings.redis_timeout,
    socket_timeout=settings.redis_timeout,
)


def _key(session_id: str) -> str:
    return f"session:{session_id}"


def _summary_key(session_id: str) -> str:
    return f"session:{session_id}:summary"


def ping() -> None:
    """Vérifie la disponibilité de Redis. Lève une exception si injoignable."""
    _redis.ping()


def resolve(session_id: str | None) -> str:
    """
    Retourne un `session_id` valide, en en générant un si l'appelant n'en
    fournit pas. L'identifiant retourné doit être renvoyé au client pour
    qu'il poursuive la même conversation.
    """
    return session_id or str(uuid4())


def get_history(session_id: str) -> list[dict]:
    """Historique de la session : résumé des échanges anciens (s'il existe) en
    tête, suivi des derniers tours conservés en clair.

    Si Redis est injoignable, on dégrade : conversation sans mémoire plutôt que
    requête en échec (la mémoire est un confort, pas un prérequis)."""
    try:
        summary = _redis.get(_summary_key(session_id))
        recent = _redis.lrange(_key(session_id), 0, -1)
    except redis.RedisError as exc:
        logger.warning(f"[session] Redis injoignable, conversation sans mémoire : {exc}")
        return []

    history: list[dict] = []
    if summary:
        history.append({
            "role": "system",
            "content": f"Résumé des échanges précédents : {summary}",
        })
    history.extend(json.loads(m) for m in recent)
    return history


# ── Résumé glissant des tours anciens ───────────────────────────────────────

_SUMMARY_PROMPT = (
    "Tu maintiens un résumé de conversation. Voici le résumé actuel, puis de "
    "nouveaux échanges plus anciens à y intégrer. Produis un résumé UNIQUE et "
    "court (3 à 4 phrases maximum), en français, qui conserve ce qui sera utile "
    "à la suite : qui parle, ce qu'il cherche, décisions prises, noms et salles "
    "évoqués. Ne réponds QUE par le résumé, sans préambule.\n\n"
    "Résumé actuel :\n{existing}\n\n"
    "Nouveaux échanges :\n{transcript}"
)


def _summarize(existing_summary: str, turns: list[dict]) -> str | None:
    """Replie `turns` dans `existing_summary`. Retourne None si le LLM est
    indisponible (l'appelant dégradera en tronquant simplement)."""
    transcript = "\n".join(f"{t['role']}: {t['content']}" for t in turns)
    prompt = _SUMMARY_PROMPT.format(existing=existing_summary or "(aucun)", transcript=transcript)
    try:
        message = chat([{"role": "user", "content": prompt}])
    except LLMUnavailable as exc:
        logger.warning(f"[session] résumé impossible (LLM indisponible) : {exc}")
        return None
    return (message.content or "").strip() or None


def _fold_overflow(session_id: str, overflow: list[str]) -> None:
    """Intègre les tours hors fenêtre dans le résumé, puis resserre la fenêtre
    aux MAX_TURNS derniers tours. Exécuté en arrière-plan (cf. _spawn_fold)."""
    key = _key(session_id)
    summary_key = _summary_key(session_id)
    try:
        existing = _redis.get(summary_key) or ""
    except redis.RedisError as exc:
        logger.warning(f"[session] Redis injoignable, résumé non mis à jour : {exc}")
        return

    new_summary = _summarize(existing, [json.loads(m) for m in overflow])

    try:
        if new_summary:
            _redis.set(summary_key, new_summary)
            _redis.expire(summary_key, SESSION_TTL_SECONDS)
        # On resserre la fenêtre dans tous les cas (même si le résumé a échoué)
        # pour éviter une croissance illimitée de la liste.
        _redis.ltrim(key, -_MAX_MESSAGES, -1)
        _redis.expire(key, SESSION_TTL_SECONDS)
    except redis.RedisError as exc:
        logger.warning(f"[session] Redis injoignable pendant le repli du résumé : {exc}")


def _spawn_fold(session_id: str, overflow: list[str]) -> None:
    """Lance le repli du résumé hors du chemin de réponse (le résumé n'est utile
    qu'aux tours suivants : pas besoin de faire attendre la réponse courante)."""
    threading.Thread(
        target=_fold_overflow,
        args=(session_id, overflow),
        daemon=True,
        name=f"summary-{session_id}",
    ).start()


def record(session_id: str, user_message: str, assistant_response: str) -> None:
    """
    Ajoute le tour courant à la session, rafraîchit le TTL, et replie en
    arrière-plan les tours qui dépassent la fenêtre dans le résumé.

    On ne mémorise que le message utilisateur et la réponse finale de
    l'assistant — pas les appels d'outils intermédiaires — pour garder un
    contexte propre et léger aux tours suivants.

    Si Redis est injoignable, on ne mémorise rien (dégradation silencieuse) :
    la réponse a déjà été produite, inutile de la faire échouer après coup.
    """
    key = _key(session_id)
    try:
        _redis.rpush(
            key,
            json.dumps({"role": "user", "content": user_message}, ensure_ascii=False),
            json.dumps({"role": "assistant", "content": assistant_response}, ensure_ascii=False),
        )
        _redis.expire(key, SESSION_TTL_SECONDS)
        _redis.expire(_summary_key(session_id), SESSION_TTL_SECONDS)
        # Tours au-delà de la fenêtre = tout sauf les _MAX_MESSAGES derniers.
        overflow = _redis.lrange(key, 0, -_MAX_MESSAGES - 1)
    except redis.RedisError as exc:
        logger.warning(f"[session] Redis injoignable, tour non mémorisé : {exc}")
        return

    if overflow:
        _spawn_fold(session_id, overflow)
