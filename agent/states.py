"""Canal d'états du robot (roadmap : retour temps réel de l'activité).

Le robot a un état courant — `idle`, `listening`, `thinking`, `speaking`,
`sleeping` — qu'on veut diffuser à qui veut l'écouter (afficheur de « visage »,
dashboard, debug). Modèle : un client **se branche et écoute**, le serveur
**parle dès qu'il y a un changement d'état** → Server-Sent Events (SSE).

L'agent ne pose lui-même qu'un seul état (`thinking`, pendant `/chat`) : les
autres dépendent de l'activité réelle du robot et sont **poussés** par
NexustheVoice (la boucle vocale) via `POST /states`. Ce module n'est donc qu'un
*hub* : il garde l'état courant et le rediffuse aux abonnés.

Propagation **en mémoire** (file asyncio par abonné) : zéro dépendance, suffisant
pour l'unique worker uvicorn du robot. Tout passe par la boucle asyncio (les
endpoints qui publient sont `async`), donc pas besoin de verrou.
"""
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from enum import Enum

logger = logging.getLogger(__name__)

# Délai (s) sans changement au bout duquel on émet un commentaire keep-alive pour
# garder la connexion SSE vivante (proxies, NAT) sans rien dire de neuf.
KEEPALIVE = 15.0


class RobotState(str, Enum):
    """États possibles du robot. `str` pour une sérialisation JSON directe."""

    IDLE = "idle"            # éveillé, au repos, prêt
    LISTENING = "listening"  # capte et transcrit la parole de l'utilisateur
    THINKING = "thinking"    # l'agent réfléchit (génération LLM en cours)
    SPEAKING = "speaking"    # parle (synthèse vocale en cours)
    SLEEPING = "sleeping"    # en veille, attend le mot d'éveil


def _sse(state: RobotState) -> str:
    """Sérialise un état en un événement SSE `state`."""
    payload = json.dumps({"state": state.value, "ts": time.time()})
    return f"event: state\ndata: {payload}\n\n"


class StateHub:
    """Garde l'état courant et le rediffuse aux abonnés SSE."""

    def __init__(self) -> None:
        self._current = RobotState.IDLE
        self._subscribers: set[asyncio.Queue[str]] = set()

    def current(self) -> RobotState:
        return self._current

    def publish(self, state: RobotState) -> None:
        """Change l'état courant et le pousse à tous les abonnés.

        No-op si l'état est inchangé : inutile de spammer le flux (et les
        afficheurs) avec des doublons."""
        if state == self._current:
            return
        self._current = state
        event = _sse(state)
        for queue in self._subscribers:
            queue.put_nowait(event)

    async def subscribe(self) -> AsyncIterator[str]:
        """Flux SSE d'un abonné : l'état courant d'emblée, puis chaque changement.

        Un keep-alive est émis si rien ne bouge pendant `KEEPALIVE` s. La file est
        retirée dans le `finally` (déconnexion du client → annulation du générateur)."""
        queue: asyncio.Queue[str] = asyncio.Queue()
        # L'abonné connaît l'état courant dès la connexion, sans attendre un changement.
        queue.put_nowait(_sse(self._current))
        self._subscribers.add(queue)
        try:
            while True:
                try:
                    yield await asyncio.wait_for(queue.get(), timeout=KEEPALIVE)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            self._subscribers.discard(queue)


# Singleton partagé par toute l'app.
hub = StateHub()
