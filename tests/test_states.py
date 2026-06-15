"""Hub d'états du robot (agent/states.py).

Le hub est asynchrone (files asyncio) mais sans dépendance réseau : on le pilote
via `asyncio.run` sur de petites coroutines, sans `pytest-asyncio` (absent des
deps). On vérifie le dédoublonnage, la diffusion aux abonnés, l'instantané, et la
validation de l'enum (qui produit le 422 de l'endpoint POST /states).
"""
import json

import pytest

from agent.states import RobotState, StateHub


def _data(event: str) -> dict:
    """Extrait le JSON d'un événement SSE `event: state\\ndata: {...}\\n\\n`."""
    for line in event.splitlines():
        if line.startswith("data:"):
            return json.loads(line[len("data:"):].strip())
    raise AssertionError(f"pas de ligne data dans : {event!r}")


def test_etat_initial_idle():
    assert StateHub().current() is RobotState.IDLE


def test_publish_change_l_etat_courant():
    hub = StateHub()
    hub.publish(RobotState.SPEAKING)
    assert hub.current() is RobotState.SPEAKING


def test_abonne_recoit_l_etat_courant_a_la_connexion():
    import asyncio

    hub = StateHub()
    hub.publish(RobotState.LISTENING)

    async def scenario():
        agen = hub.subscribe()
        first = await agen.__anext__()
        await agen.aclose()
        return first

    event = asyncio.run(scenario())
    assert _data(event)["state"] == "listening"


def test_abonne_recoit_les_changements_suivants():
    import asyncio

    hub = StateHub()

    async def scenario():
        agen = hub.subscribe()
        snapshot = await agen.__anext__()       # idle (état courant à la connexion)
        hub.publish(RobotState.THINKING)
        change = await agen.__anext__()          # le changement poussé
        await agen.aclose()
        return snapshot, change

    snapshot, change = asyncio.run(scenario())
    assert _data(snapshot)["state"] == "idle"
    assert _data(change)["state"] == "thinking"


def test_publish_dedoublonne():
    import asyncio

    hub = StateHub()

    async def scenario():
        agen = hub.subscribe()
        await agen.__anext__()                   # consomme l'instantané (idle)
        hub.publish(RobotState.SPEAKING)
        hub.publish(RobotState.SPEAKING)         # doublon → ne doit rien pousser
        hub.publish(RobotState.IDLE)
        # On ne doit voir que speaking puis idle (pas deux speaking).
        first = await agen.__anext__()
        second = await agen.__anext__()
        await agen.aclose()
        return first, second

    first, second = asyncio.run(scenario())
    assert _data(first)["state"] == "speaking"
    assert _data(second)["state"] == "idle"


def test_desabonnement_retire_la_file():
    import asyncio

    hub = StateHub()

    async def scenario():
        agen = hub.subscribe()
        await agen.__anext__()
        assert len(hub._subscribers) == 1
        await agen.aclose()                      # déconnexion → finally
        return len(hub._subscribers)

    assert asyncio.run(scenario()) == 0


def test_enum_valide_et_rejette():
    assert RobotState("sleeping") is RobotState.SLEEPING
    with pytest.raises(ValueError):
        RobotState("dancing")
