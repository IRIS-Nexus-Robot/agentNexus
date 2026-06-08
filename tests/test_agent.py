"""Orchestration de l'agent (agent/agent.py).

Le LLM est scripté (ScriptedChat) : on contrôle exactement quels outils il
"décide" d'appeler, et on vérifie que l'agent réagit correctement — routage,
déclenchement de navigation, et dégradations gracieuses de la Phase 6.
Aucun appel réseau (Ollama, API IRIS, navigation tous mockés).
"""
import logging

import pytest

from agent import agent as agent_mod
from agent.database import IrisAPIError
from agent.llm import LLMUnavailable

from conftest import ScriptedChat, msg_tools, msg_final, tool_call


@pytest.fixture(autouse=True)
def _no_rag(monkeypatch):
    # route_info lance directement une recherche documentaire : on la neutralise
    # pour ne pas toucher ChromaDB / les embeddings.
    monkeypatch.setattr(agent_mod, "rag_search", lambda *a, **k: [])
    monkeypatch.setattr(agent_mod, "navigable_rooms", lambda: {"B101", "A204"})


def test_demande_de_deplacement_declenche_la_navigation(monkeypatch):
    monkeypatch.setattr(
        agent_mod, "launch_navigation", lambda room, stream_output=False: "launched"
    )
    chat = ScriptedChat(
        msg_tools(tool_call("route_navigation")),
        msg_tools(tool_call("navigate_to", room_code="B101")),
        msg_final("Je vous y conduis."),
    )
    monkeypatch.setattr(agent_mod, "chat", chat)

    result = agent_mod.run("Conduis-moi en B101", [])

    assert result.navigation_triggered is True
    assert result.destination == "B101"
    assert result.response == "Je vous y conduis."


def test_question_info_ne_declenche_pas_la_navigation(monkeypatch):
    chat = ScriptedChat(
        msg_tools(tool_call("route_info")),
        msg_final("Voici l'information demandée."),
    )
    monkeypatch.setattr(agent_mod, "chat", chat)

    result = agent_mod.run("Quelles sont les majeures ?", [])

    assert result.navigation_triggered is False
    assert result.destination is None
    assert result.response == "Voici l'information demandée."
    # Premier tour : seuls les méta-outils route_* sont exposés.
    premiers_outils = {t["function"]["name"] for t in chat.tools_seen[0]}
    assert premiers_outils == {"route_info", "route_annuaire", "route_navigation"}


def test_salle_hors_carte_ne_navigue_pas(monkeypatch):
    monkeypatch.setattr(
        agent_mod, "launch_navigation", lambda room, stream_output=False: "hors_carte"
    )
    chat = ScriptedChat(
        msg_tools(tool_call("route_navigation")),
        msg_tools(tool_call("navigate_to", room_code="Z999")),
        msg_final("Cette salle n'est pas sur ma carte."),
    )
    monkeypatch.setattr(agent_mod, "chat", chat)

    result = agent_mod.run("Emmène-moi en Z999", [])

    assert result.navigation_triggered is False
    assert result.destination is None


def test_api_iris_injoignable_ne_plante_pas(monkeypatch):
    def _boom(name):
        raise IrisAPIError("API IRIS injoignable")

    monkeypatch.setattr(agent_mod, "find_teacher", _boom)
    chat = ScriptedChat(
        msg_tools(tool_call("route_annuaire")),
        msg_tools(tool_call("find_teacher", name="Dupont")),
        msg_final("L'annuaire est momentanément injoignable."),
    )
    monkeypatch.setattr(agent_mod, "chat", chat)

    result = agent_mod.run("Où est le professeur Dupont ?", [])

    # L'erreur est rattrapée : l'agent conclut normalement, sans exception.
    assert result.response == "L'annuaire est momentanément injoignable."
    assert result.navigation_triggered is False


def test_llm_injoignable_renvoie_message_de_repli(monkeypatch):
    def _boom(messages, tools=None):
        raise LLMUnavailable("Ollama ne répond pas")

    monkeypatch.setattr(agent_mod, "chat", _boom)

    result = agent_mod.run("Bonjour", [])

    assert result.response == agent_mod._LLM_DOWN_MESSAGE
    assert result.navigation_triggered is False


def test_tracabilite_logue_intention_outils_et_issue(monkeypatch, caplog):
    monkeypatch.setattr(
        agent_mod, "launch_navigation", lambda room, stream_output=False: "launched"
    )
    chat = ScriptedChat(
        msg_tools(tool_call("route_navigation")),
        msg_tools(tool_call("navigate_to", room_code="P103")),
        msg_final("Je vous y conduis."),
    )
    monkeypatch.setattr(agent_mod, "chat", chat)

    with caplog.at_level(logging.INFO, logger="agent.agent"):
        agent_mod.run("Conduis-moi en P103", [])

    messages = "\n".join(r.message for r in caplog.records)
    assert "intention détectée : route_navigation" in messages
    assert "outil appelé : navigate_to" in messages
    assert "navigation=True" in messages


def test_garde_fou_anti_boucle_force_une_reponse(monkeypatch):
    # Modèle pathologique : il rappelle un outil à chaque tour sans jamais
    # conclure. Au-delà de MAX_TOOL_ROUNDS, l'agent retire les outils (tools=None)
    # et force une réponse en texte.
    class RunawayChat:
        def __init__(self):
            self.tools_seen = []

        def __call__(self, messages, tools=None):
            self.tools_seen.append(tools)
            if tools is None:
                return msg_final("Réponse forcée par le garde-fou.")
            return msg_tools(tool_call("route_info"))

    chat = RunawayChat()
    monkeypatch.setattr(agent_mod, "chat", chat)

    result = agent_mod.run("Question qui part en boucle", [])

    assert result.response == "Réponse forcée par le garde-fou."
    # Le dernier appel s'est fait sans outils : c'est le garde-fou qui a coupé.
    assert chat.tools_seen[-1] is None
    # Et il n'a pas bouclé indéfiniment : MAX_TOOL_ROUNDS tours d'outils au plus.
    appels_avec_outils = [t for t in chat.tools_seen if t is not None]
    assert len(appels_avec_outils) == agent_mod.MAX_TOOL_ROUNDS + 1
