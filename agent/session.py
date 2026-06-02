"""
Mémoire de conversation côté serveur (roadmap Phase 3).

L'historique n'est plus transmis par l'appelant à chaque requête : il est
stocké dans Redis, par session, et identifié par un `session_id`. Redis est
partagé entre tous les workers (et machines), ce qui permet de monter
plusieurs process FastAPI tout en conservant une mémoire cohérente — chaque
client (dashboard admin, dashboard utilisateur, voix du robot) garde sa
propre conversation quel que soit le worker qui traite la requête.

Chaque session est une liste Redis `session:{id}` dont les éléments sont des
tours `{"role": ..., "content": ...}` sérialisés en JSON. Deux garde-fous :
  - fenêtre glissante : `LTRIM` ne conserve que les MAX_TURNS derniers tours ;
  - TTL : `EXPIRE` est rafraîchi à chaque tour, donc une session inactive
    depuis plus de SESSION_TTL_SECONDS est purgée automatiquement par Redis
    (pas de balayage manuel).
"""
import json
import logging
from uuid import uuid4

import redis

from config import settings

logger = logging.getLogger(__name__)

MAX_TURNS = 5  # tours (user + assistant) conservés par session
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
    """Historique de la session, sous forme de tours user/assistant.

    Si Redis est injoignable, on dégrade : conversation sans mémoire plutôt que
    requête en échec (la mémoire est un confort, pas un prérequis)."""
    try:
        return [json.loads(m) for m in _redis.lrange(_key(session_id), 0, -1)]
    except redis.RedisError as exc:
        logger.warning(f"[session] Redis injoignable, conversation sans mémoire : {exc}")
        return []


def record(session_id: str, user_message: str, assistant_response: str) -> None:
    """
    Ajoute le tour courant à la session, applique la fenêtre glissante et
    rafraîchit le TTL.

    On ne mémorise que le message utilisateur et la réponse finale de
    l'assistant — pas les appels d'outils intermédiaires — pour garder un
    contexte propre et léger aux tours suivants.

    Si Redis est injoignable, on ne mémorise rien (dégradation silencieuse) :
    la réponse a déjà été produite, inutile de la faire échouer après coup.
    """
    key = _key(session_id)
    pipe = _redis.pipeline()
    pipe.rpush(
        key,
        json.dumps({"role": "user", "content": user_message}, ensure_ascii=False),
        json.dumps({"role": "assistant", "content": assistant_response}, ensure_ascii=False),
    )
    pipe.ltrim(key, -_MAX_MESSAGES, -1)
    pipe.expire(key, SESSION_TTL_SECONDS)
    try:
        pipe.execute()
    except redis.RedisError as exc:
        logger.warning(f"[session] Redis injoignable, tour non mémorisé : {exc}")
