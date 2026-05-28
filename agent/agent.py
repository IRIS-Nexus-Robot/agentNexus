"""
Orchestrator: interprets user intent via Ollama tool calling,
then dispatches to RAG (document search), DB (professor/room queries),
or navigation (Dijkstra trigger).
"""
import json
from dataclasses import dataclass
from markdowncleaner import MarkdownCleaner
from .llm import chat
from .rag import search as rag_search
from .database import find_teacher, get_teacher_rooms, get_room_teachers, list_all_teachers
from .navigation import launch_navigation

_cleaner = MarkdownCleaner()


def clean_for_voice(text: str) -> str:
    """
    Convertit le markdown en texte brut, destiné à la synthèse vocale (TTS).
    À n'appliquer que pour la sortie vocale : les dashboards web conservent
    le markdown tel quel.
    """
    return _cleaner.clean_markdown_string(text).strip()

# ── Tool definitions ──────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Recherche dans les documents officiels de l'EPF (règlements, "
                "procédures, programmes) pour répondre aux questions générales."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Question ou mots-clés à rechercher"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_teacher",
            "description": "Cherche un enseignant par son nom : coordonnées et salles attribuées.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Nom de l'enseignant (correspondance partielle)"}
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_teacher_rooms",
            "description": "Retourne les salles associées à un enseignant donné.",
            "parameters": {
                "type": "object",
                "properties": {
                    "teacher_name": {"type": "string", "description": "Nom de l'enseignant"}
                },
                "required": ["teacher_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_room_teachers",
            "description": "Retourne les enseignants affectés à une salle donnée.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room_code": {"type": "string", "description": "Code de la salle (ex: A101)"}
                },
                "required": ["room_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_all_teachers",
            "description": "Liste tous les enseignants de l'EPF avec leurs salles.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate_to",
            "description": (
                "À appeler UNIQUEMENT quand l'utilisateur veut physiquement se rendre "
                "dans une salle ou chez un enseignant (ex: 'emmène-moi', 'je veux aller', "
                "'conduis-moi'). Lance la navigation du robot vers la salle indiquée."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "room_code": {
                        "type": "string",
                        "description": "Code exact de la salle destination (ex: B101)",
                    }
                },
                "required": ["room_code"],
            },
        },
    },
]


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class AgentResult:
    response: str
    navigation_triggered: bool = False
    destination: str | None = None


# ── Agent runner ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """Tu es un assistant intelligent de l'EPF École d'ingénieurs, embarqué sur un robot.
Tu aides les étudiants et le personnel à :
- Trouver des informations sur les enseignants et leurs salles
- Naviguer physiquement vers une salle ou un enseignant
- Répondre aux questions générales sur l'école (règlements, procédures)

Règles importantes :
- Utilise `navigate_to` UNIQUEMENT si l'utilisateur exprime clairement qu'il veut se déplacer
  (mots-clés : emmène-moi, conduis-moi, je veux aller, amène-moi, go, vas-y).
- Pour une simple question de localisation ("où est X ?"), utilise `find_teacher` ou `get_teacher_rooms`
  sans déclencher la navigation.
- Si tu dois naviguer vers un prof, commence par trouver sa salle, puis appelle `navigate_to`.

Gestion des résultats de recherche d'enseignant :
- Aucun résultat : dis clairement que tu n'as trouvé personne à ce nom.
- Un seul résultat : poursuis normalement.
- Plusieurs résultats : NE choisis pas au hasard. Demande à l'utilisateur de
  préciser de qui il s'agit, en listant les personnes trouvées avec leur email
  pour les distinguer.
- Si plusieurs enseignants correspondent, n'appelle JAMAIS `navigate_to` :
  demande d'abord lequel, puis navigue une fois la personne identifiée.

Réponds en français."""


TEXT_ADDENDUM = """

Réponse écrite : sobre, professionnelle et courte — 120 mots maximum. Quelques
phrases ou une liste de 3-4 puces, jamais un dossier. Pas de tableau, pas de
sections, pas de récapitulatif de fin, pas d'emoji. Gras et liste courte
autorisés. Donne l'essentiel et propose d'approfondir si besoin."""


VOICE_ADDENDUM = """

Réponse orale (lue à voix haute) : reste sobre et va droit au but, 2 à 3 phrases
maximum. Aucune liste, aucun titre, aucun markdown ni emoji, uniquement des
phrases. Si le sujet est riche, donne le point clé et propose d'en dire plus."""


def run(user_message: str, history: list[dict] | None = None, voice: bool = False) -> AgentResult:
    """
    Process a user message and return an AgentResult.

    history: list of {"role": "user"|"assistant", "content": str}
    voice: si True, ajoute des consignes pour des réponses adaptées à la
           synthèse vocale (plus courtes, sans markdown).
    """
    system_prompt = SYSTEM_PROMPT + (VOICE_ADDENDUM if voice else TEXT_ADDENDUM)
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    navigation_triggered = False
    destination: str | None = None

    def _call_tool(name: str, args: dict):
        nonlocal navigation_triggered, destination
        if name == "search_documents":
            return rag_search(args["query"])
        if name == "find_teacher":
            return find_teacher(args["name"])
        if name == "get_teacher_rooms":
            return get_teacher_rooms(args["teacher_name"])
        if name == "get_room_teachers":
            return get_room_teachers(args["room_code"])
        if name == "list_all_teachers":
            return list_all_teachers()
        if name == "navigate_to":
            room = args["room_code"]
            launch_navigation(room)          # non-blocking
            navigation_triggered = True
            destination = room
            return {"status": "navigation_launched", "destination": room}
        return {"error": f"Outil inconnu : {name}"}

    response = chat(messages, tools=TOOLS)

    while response.tool_calls:
        messages.append({
            "role": "assistant",
            "content": response.content or "",
            "tool_calls": [
                {
                    "id": tc.function.name,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in response.tool_calls
            ],
        })

        for tc in response.tool_calls:
            try:
                result = _call_tool(tc.function.name, tc.function.arguments)
            except Exception as exc:
                result = {"error": str(exc)}

            messages.append({
                "role": "tool",
                "content": json.dumps(result, ensure_ascii=False),
                "name": tc.function.name,
            })

        response = chat(messages, tools=TOOLS)

    # On renvoie le markdown brut. Le nettoyage pour la voix est appliqué
    # en aval (clean_for_voice), uniquement pour la sortie vocale.
    return AgentResult(
        response=response.content or "",
        navigation_triggered=navigation_triggered,
        destination=destination,
    )
