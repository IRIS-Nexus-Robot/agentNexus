"""
Orchestrator: interprets user intent via Ollama tool calling,
then dispatches to RAG (document search), DB (professor/room queries),
or navigation (Dijkstra trigger).
"""
import json
import logging
import re
from dataclasses import dataclass
from .llm import chat, LLMUnavailable
from .rag import search as rag_search
from .database import (
    find_teacher, get_teacher_rooms, get_room_teachers, list_all_teachers, IrisAPIError,
)
from .navigation import launch_navigation, navigable_rooms

logger = logging.getLogger(__name__)

# Nettoyage markdown → texte brut pour la synthèse vocale. On retire la syntaxe
# (gras, titres, listes, liens, code, emoji) en gardant le texte lisible. Une
# bibliothèque générique (markdowncleaner) élaguait des lignes entières et vidait
# les phrases courtes : ici tout est explicite et prévisible.
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HRULE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$", re.MULTILINE)
_HEADER = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_BLOCKQUOTE = re.compile(r"^\s{0,3}>\s?", re.MULTILINE)
_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.MULTILINE)
_EMPHASIS = re.compile(r"\*\*\*|\*\*|\*|___|__|_")
# Emoji & symboles décoratifs : lus de travers par la TTS, on les supprime.
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF"
    "\U0000FE00-\U0000FE0F\U00002190-\U000021FF]"
)
_MULTISPACE = re.compile(r"[ \t]+")
_MULTINEWLINE = re.compile(r"\n{3,}")


def clean_for_voice(text: str) -> str:
    """
    Convertit le markdown en texte brut, destiné à la synthèse vocale (TTS).
    À n'appliquer que pour la sortie vocale : les dashboards web conservent
    le markdown tel quel.
    """
    text = _CODE_FENCE.sub("", text)
    text = _IMAGE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _HRULE.sub("", text)
    text = _HEADER.sub("", text)
    text = _BLOCKQUOTE.sub("", text)
    text = _LIST_MARKER.sub("", text)
    text = _EMPHASIS.sub("", text)
    text = _EMOJI.sub("", text)
    text = _MULTISPACE.sub(" ", text)
    text = _MULTINEWLINE.sub("\n\n", text)
    return text.strip()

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
    {
        "type": "function",
        "function": {
            "name": "list_navigable_rooms",
            "description": (
                "Liste les salles vers lesquelles le robot peut physiquement se "
                "déplacer (celles présentes sur sa carte). À utiliser quand on "
                "demande où le robot peut aller, ou quelles salles il connaît."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ── Sous-groupes d'outils & routage d'intention ─────────────────────────────────
# Le modèle choisit d'abord un domaine via un méta-outil `route_*`, ce qui n'expose
# ensuite que les 2-3 outils pertinents au lieu des 6 — moins de charge, meilleure
# orientation pour un petit modèle. Les `route_*` restent disponibles après routage
# pour qu'il puisse se corriger s'il s'est trompé de domaine.

_TOOLS_BY_NAME = {t["function"]["name"]: t for t in TOOLS}


def _group(*names: str) -> list[dict]:
    return [_TOOLS_BY_NAME[n] for n in names]


INFO_TOOLS = _group("search_documents")
ANNUAIRE_TOOLS = _group(
    "find_teacher", "get_teacher_rooms", "get_room_teachers", "list_all_teachers"
)
# La navigation embarque les outils annuaire nécessaires pour résoudre la salle
# d'un enseignant avant de déclencher le déplacement (cas « emmène-moi chez X »).
NAVIGATION_TOOLS = _group(
    "find_teacher", "get_teacher_rooms", "navigate_to", "list_navigable_rooms"
)


def _router_tool(name: str, description: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        },
    }


ROUTER_TOOLS = [
    _router_tool(
        "route_info",
        "Aiguille vers la recherche documentaire. À choisir pour les questions "
        "générales sur l'EPF : règlements, procédures, programmes, vie étudiante.",
    ),
    _router_tool(
        "route_annuaire",
        "Aiguille vers l'annuaire des enseignants. À choisir pour trouver un "
        "enseignant et ses coordonnées, savoir dans quelle salle il se trouve, "
        "ou quel enseignant occupe une salle donnée — sans déplacer le robot.",
    ),
    _router_tool(
        "route_navigation",
        "Aiguille vers la navigation du robot. À choisir quand l'utilisateur veut "
        "se rendre quelque part (emmène-moi, conduis-moi, je veux aller) OU veut "
        "savoir quelles salles le robot peut atteindre (salles disponibles, "
        "accessibles, « où peux-tu aller »).",
    ),
]

_ROUTES = {
    "route_info": INFO_TOOLS,
    "route_annuaire": ANNUAIRE_TOOLS,
    "route_navigation": NAVIGATION_TOOLS,
}

# Consigne d'ancrage jointe à tout retour de documents : sans elle, le modèle
# répond de mémoire et invente (ex. fausses majeures). Avec, il s'appuie sur les
# extraits et admet quand l'info manque.
_GROUNDING = (
    "Réponds uniquement à partir de ces extraits. Si l'information n'y figure pas, "
    "dis clairement que tu ne l'as pas — n'invente rien. Ne complète JAMAIS une "
    "liste de mémoire : si un extrait annonce un nombre d'éléments mais ne les "
    "détaille pas tous, ne cite que ceux réellement présents et signale que la "
    "liste fournie est partielle."
)


def _rag_payload(query: str) -> dict:
    return {"extraits": rag_search(query), "consigne": _GROUNDING}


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


# Message parlé de repli si le LLM lui-même est injoignable : on ne peut alors
# rien générer, le robot doit quand même dire quelque chose de clair à voix haute
# plutôt que planter ou rester muet (roadmap Phase 6).
_LLM_DOWN_MESSAGE = (
    "Désolé, je ne peux pas répondre pour l'instant : mon module de langage ne "
    "répond pas. Réessayez dans un instant."
)

# Garde-fou anti-boucle : un petit modèle peut rappeler des outils sans jamais
# conclure (re-router, re-chercher en rond). Au-delà de cette limite on coupe et
# on force une réponse en texte, outils retirés (roadmap Phase 6).
MAX_TOOL_ROUNDS = 6
_LOOP_GUARD_DIRECTIVE = (
    "Tu as appelé trop d'outils sans répondre. Donne maintenant ta réponse finale "
    "à l'utilisateur, en texte, à partir de ce que tu as déjà obtenu. N'appelle plus aucun outil."
)


# ── Trace de debug (mode verbose) ───────────────────────────────────────────────
# Permet de suivre le raisonnement de l'agent : outils exposés à chaque tour,
# domaine choisi, appels d'outils + arguments, résultats. Activé via `verbose=True`
# (cf. scripts/chat_cli.py true). N'écrit rien en mode normal.

_DIM, _RESET = "\033[2m", "\033[0m"


def _trace(msg: str) -> None:
    print(f"{_DIM}  ┊ {msg}{_RESET}")


def _tool_names(tools: list[dict]) -> str:
    return ", ".join(t["function"]["name"] for t in tools)


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def _fmt_result(result) -> str:
    preview = json.dumps(result, ensure_ascii=False)
    return preview if len(preview) <= 200 else preview[:200] + "…"


def run(
    user_message: str,
    history: list[dict] | None = None,
    voice: bool = False,
    verbose: bool = False,
    nav_stream: bool = False,
) -> AgentResult:
    """
    Process a user message and return an AgentResult.

    history: list of {"role": "user"|"assistant", "content": str}
    voice: si True, ajoute des consignes pour des réponses adaptées à la
           synthèse vocale (plus courtes, sans markdown).
    verbose: si True, trace le routage et les appels d'outils sur stdout.
    nav_stream: si True, affiche le déroulé de la mission de navigation
                (sous-module cartography) dans le terminal.
    """
    system_prompt = SYSTEM_PROMPT + (VOICE_ADDENDUM if voice else TEXT_ADDENDUM)
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    navigation_triggered = False
    destination: str | None = None
    # Au départ, seuls les méta-outils sont exposés : le modèle choisit un domaine
    # avant de voir les outils métier. Le routage bascule `active_tools` ensuite.
    active_tools = ROUTER_TOOLS

    def _call_tool(name: str, args: dict):
        nonlocal navigation_triggered, destination, active_tools
        if name in _ROUTES:
            # Méta-outil : on ouvre le sous-groupe correspondant (+ les routes,
            # gardées disponibles pour permettre une correction de domaine).
            active_tools = _ROUTES[name] + ROUTER_TOOLS
            # Le domaine info n'a qu'une source : la recherche documentaire. On la
            # lance tout de suite et on renvoie les extraits, plutôt que d'espérer
            # que le modèle rappelle search_documents (qu'il « oublie » et répond
            # alors de mémoire → hallucination).
            if name == "route_info":
                return _rag_payload(user_message)
            # Annuaire / navigation : pas de source unique à pré-charger, mais on
            # rappelle au modèle de passer par les outils du domaine plutôt que de
            # répondre de mémoire (sinon il invente, ex. fausses URL).
            return {
                "status": "ok",
                "consigne": (
                    "Réponds en appelant les outils de ce domaine. N'invente rien : "
                    "si aucun outil ne donne l'information, dis que tu ne l'as pas."
                ),
            }
        if name == "search_documents":
            return _rag_payload(args["query"])
        if name == "find_teacher":
            return find_teacher(args["name"])
        if name == "get_teacher_rooms":
            return get_teacher_rooms(args["teacher_name"])
        if name == "get_room_teachers":
            return get_room_teachers(args["room_code"])
        if name == "list_all_teachers":
            return list_all_teachers()
        if name == "list_navigable_rooms":
            return {"salles_navigables": sorted(navigable_rooms())}
        if name == "navigate_to":
            room = args["room_code"]
            status = launch_navigation(room, stream_output=nav_stream)  # non-blocking
            if status == "launched":
                navigation_triggered = True
                destination = room
                return {"status": "navigation_launched", "destination": room}
            if status == "hors_carte":
                # Salle absente de la carte du robot : on ne lance rien.
                return {
                    "status": "salle_hors_carte",
                    "room_code": room,
                    "salles_navigables": sorted(navigable_rooms()),
                    "consigne": (
                        "Cette salle n'est pas sur la carte du robot : tu ne peux pas "
                        "l'y conduire. Dis-le clairement et propose les salles accessibles."
                    ),
                }
            # status == "indisponible" : le système de navigation est en panne.
            return {
                "status": "navigation_indisponible",
                "consigne": (
                    "Le système de navigation du robot est momentanément indisponible : "
                    "tu ne peux conduire personne pour l'instant. Dis-le clairement, sans "
                    "inventer d'autre raison ni promettre de déplacement."
                ),
            }
        return {"error": f"Outil inconnu : {name}"}

    def _converse():
        """Boucle de dialogue LLM ↔ outils. Renvoie le message final du modèle.
        Peut lever LLMUnavailable (Ollama injoignable) ; c'est run() qui dégrade."""
        if verbose:
            _trace(f"outils exposés : {_tool_names(active_tools)}")
        response = chat(messages, tools=active_tools)

        rounds = 0
        while response.tool_calls:
            rounds += 1
            # Garde-fou : au-delà de MAX_TOOL_ROUNDS, on force une réponse en texte
            # (outils retirés) pour casser une éventuelle boucle d'appels d'outils.
            if rounds > MAX_TOOL_ROUNDS:
                logger.warning(
                    "garde-fou anti-boucle déclenché après %d tours d'outils", rounds - 1
                )
                if verbose:
                    _trace(f"garde-fou : {rounds - 1} tours d'outils atteints, réponse forcée")
                messages.append({"role": "user", "content": _LOOP_GUARD_DIRECTIVE})
                return chat(messages)  # sans outils → le modèle doit conclure
            if verbose and response.content:
                _trace(f"pensée : {response.content.strip()}")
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
                # Traçabilité (logs serveur, pas seulement le mode verbose CLI) :
                # un méta-outil route_* révèle l'intention détectée, les autres
                # sont les outils métier réellement appelés.
                if tc.function.name in _ROUTES:
                    logger.info("intention détectée : %s", tc.function.name)
                else:
                    logger.info(
                        "outil appelé : %s(%s)",
                        tc.function.name, _fmt_args(tc.function.arguments),
                    )
                if verbose:
                    _trace(f"appel : {tc.function.name}({_fmt_args(tc.function.arguments)})")
                try:
                    result = _call_tool(tc.function.name, tc.function.arguments)
                except IrisAPIError:
                    # API IRIS injoignable : on ne plante pas, on demande au modèle
                    # de le dire clairement plutôt que d'inventer des coordonnées.
                    result = {
                        "error": "annuaire_injoignable",
                        "consigne": (
                            "L'annuaire (API IRIS) est momentanément injoignable : tu ne "
                            "peux pas accéder aux informations enseignants ou salles. Dis-le "
                            "clairement à l'utilisateur, n'invente aucune donnée."
                        ),
                    }
                except LLMUnavailable:
                    raise  # tout le LLM est indisponible (ex. embedding RAG) → run()
                except Exception as exc:
                    result = {"error": str(exc)}
                if verbose:
                    _trace(f"résultat : {_fmt_result(result)}")

                messages.append({
                    "role": "tool",
                    "content": json.dumps(result, ensure_ascii=False),
                    "name": tc.function.name,
                })

            if verbose:
                _trace(f"outils exposés : {_tool_names(active_tools)}")
            response = chat(messages, tools=active_tools)
        return response

    try:
        response = _converse()
    except LLMUnavailable:
        # Ollama injoignable : impossible de générer quoi que ce soit. Le robot
        # parle quand même, avec un message de repli clair (roadmap Phase 6).
        logger.warning("LLM indisponible : réponse de repli renvoyée")
        return AgentResult(response=_LLM_DOWN_MESSAGE)

    logger.info(
        "issue : navigation=%s%s",
        navigation_triggered,
        f", destination={destination}" if navigation_triggered else "",
    )
    # On renvoie le markdown brut. Le nettoyage pour la voix est appliqué
    # en aval (clean_for_voice), uniquement pour la sortie vocale.
    return AgentResult(
        response=response.content or "",
        navigation_triggered=navigation_triggered,
        destination=destination,
    )
