"""Fixtures et faux objets partagés par la suite de tests.

Les tests ne font AUCUN appel réseau : Ollama, l'API IRIS et la navigation
sont systématiquement remplacés par des doublures. On garantit ainsi qu'ils
tournent en CI, sans dépendance externe, et de façon déterministe.
"""
import sys
from pathlib import Path

# La racine du dépôt doit être importable (`agent`, `config`) quelle que soit
# la façon dont pytest est invoqué.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ── Doublures du LLM ────────────────────────────────────────────────────────
# agent.chat renvoie un objet `message` façon Ollama : il porte `.content`
# (texte) et `.tool_calls` (liste). Chaque tool_call expose
# `.function.name` et `.function.arguments` (un dict). On reproduit juste cette
# forme, sans dépendre du SDK ollama.

class FakeFunction:
    def __init__(self, name: str, arguments: dict):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, name: str, arguments: dict):
        self.function = FakeFunction(name, arguments)


class FakeMessage:
    def __init__(self, content: str = "", tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls or []


def tool_call(tool_name: str, **arguments) -> FakeToolCall:
    # Premier paramètre nommé `tool_name` (et non `name`) pour qu'un outil
    # ayant un argument `name=...` ne le percute pas.
    return FakeToolCall(tool_name, arguments)


def msg_tools(*calls: FakeToolCall) -> FakeMessage:
    """Un tour du LLM qui appelle un ou plusieurs outils."""
    return FakeMessage(tool_calls=list(calls))


def msg_final(content: str) -> FakeMessage:
    """Un tour du LLM qui conclut en texte (aucun outil)."""
    return FakeMessage(content=content)


class ScriptedChat:
    """Faux `chat` qui rejoue une liste de tours prédéfinis.

    Mémorise dans `tools_seen` la valeur du paramètre `tools` à chaque appel,
    pour vérifier le routage (quels outils étaient exposés à chaque tour).
    """

    def __init__(self, *turns: FakeMessage):
        self._turns = list(turns)
        self.tools_seen: list = []

    def __call__(self, messages, tools=None):
        self.tools_seen.append(tools)
        if self._turns:
            return self._turns.pop(0)
        return msg_final("(plus de tours scriptés)")
