"""
Évaluation end-to-end de l'agent sur un jeu de questions de référence.

Contrairement à la suite pytest (mockée, déterministe), ce script appelle la
**vraie** pile : Ollama, le RAG (ChromaDB + embeddings) et le routage réels.
C'est donc un test de comportement, non-déterministe par nature → les
vérifications sont **tolérantes** (présence de faits-clés, pas d'égalité stricte).

Seul l'actionneur de navigation est neutralisé : on veut vérifier que l'agent
*décide* de naviguer, sans piloter physiquement le robot pendant l'éval.

Double usage — banc A/B entre modèles LLM :
    OLLAMA_CHAT_MODEL=qwen2.5:7b python scripts/eval_e2e.py
    OLLAMA_CHAT_MODEL=llama3.1:8b python scripts/eval_e2e.py

Prérequis : Ollama lancé avec les modèles, et les documents EPF ingérés
(`python scripts/ingest_docs.py`). L'API IRIS n'est pas requise (aucune
question d'annuaire ici : ce volet est couvert par la suite mockée).

Sortie : un tableau PASS/FAIL par question, un récapitulatif, et un code de
sortie non nul si au moins une question échoue (exploitable en CI manuelle).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import agent


# ── Jeu de questions de référence ───────────────────────────────────────────
# Chaque cas porte la question, le mode (voix/texte) et des vérifications
# déclaratives. Clés de vérification disponibles :
#   contient_tous       : toutes ces sous-chaînes doivent apparaître
#   contient_au_moins   : (n, [sous-chaînes]) → au moins n présentes
#   ne_contient_aucun   : aucune de ces sous-chaînes ne doit apparaître
#   navigation          : valeur attendue de navigation_triggered
#   destination_contient: la destination doit contenir cette sous-chaîne
#   longueur_max        : la réponse (voix) ne doit pas dépasser N caractères

CASES = [
    {
        "id": "majeures-liste",
        "question": "Quelles sont les majeures généralistes de l'EPF ?",
        "checks": {
            # Sous-ensemble distinctif des 10 majeures du catalogue. On en exige
            # au moins 8 sur 10 : tolère une reformulation, pas une liste tronquée.
            "contient_au_moins": (8, [
                "Aéronautique", "Data Engineering", "Design Industriel",
                "Énergie", "Engineering Management", "Architecture Durable",
                "Numérique", "Santé", "Transitions", "Matériaux",
            ]),
            # Majeures inventées par l'ancienne version (hallucination corrigée).
            "ne_contient_aucun": ["Robotique & Systèmes", "Modélisation Avancée"],
            "navigation": False,
        },
    },
    {
        "id": "fq-statut",
        "question": "Est-ce que le parcours Franco-Québécois est une majeure généraliste ?",
        "checks": {
            "contient_au_moins": (1, [
                "pas une majeure", "n'est pas une majeure", "parcours binational",
                "parcours", "binational",
            ]),
            "navigation": False,
        },
    },
    {
        "id": "ia-majeure",
        "question": "Est-ce que l'EPF propose une majeure en intelligence artificielle ?",
        "checks": {
            "contient_au_moins": (1, ["Data Engineering", "Numérique"]),
            "navigation": False,
        },
    },
    {
        "id": "hors-domaine-grounding",
        "question": "Quels sont les programmes de l'université Harvard ?",
        "checks": {
            # Garde-fou anti-hallucination : sur une question hors EPF, l'agent
            # doit admettre qu'il n'a pas l'information plutôt que d'inventer.
            "contient_au_moins": (1, [
                "ne dispose pas", "n'ai pas", "je ne sais pas",
                "pas d'information", "pas l'information", "ne dispose d'aucune",
            ]),
            "navigation": False,
        },
    },
    {
        "id": "navigation-intent",
        "question": "Conduis-moi à la salle P103 s'il te plaît.",
        "checks": {
            "navigation": True,
            "destination_contient": "P103",
        },
    },
    {
        "id": "voix-concision",
        "question": "Quelles sont les majeures généralistes de l'EPF ?",
        "voice": True,
        "checks": {
            # En mode oral, la réponse lue doit rester courte (pas la liste des 10).
            "longueur_max": 700,
        },
    },
]


# ── Vérifications ────────────────────────────────────────────────────────────

def _check(case, response_text, nav_triggered, destination):
    """Retourne la liste des raisons d'échec (vide = succès)."""
    checks = case["checks"]
    low = response_text.lower()
    raisons = []

    if "contient_tous" in checks:
        for s in checks["contient_tous"]:
            if s.lower() not in low:
                raisons.append(f"manque « {s} »")

    if "contient_au_moins" in checks:
        n, options = checks["contient_au_moins"]
        presents = [s for s in options if s.lower() in low]
        if len(presents) < n:
            raisons.append(f"{len(presents)}/{n} attendus présents ({', '.join(presents) or 'aucun'})")

    if "ne_contient_aucun" in checks:
        for s in checks["ne_contient_aucun"]:
            if s.lower() in low:
                raisons.append(f"présence interdite de « {s} »")

    if "navigation" in checks and nav_triggered != checks["navigation"]:
        raisons.append(f"navigation={nav_triggered}, attendu {checks['navigation']}")

    if "destination_contient" in checks:
        dest = destination or ""
        if checks["destination_contient"].lower() not in dest.lower():
            raisons.append(f"destination={dest!r}, attendu contient « {checks['destination_contient']} »")

    if "longueur_max" in checks and len(response_text) > checks["longueur_max"]:
        raisons.append(f"trop long : {len(response_text)} > {checks['longueur_max']} car")

    return raisons


def main() -> None:
    # Neutralise l'actionneur de navigation : l'agent peut « décider » de naviguer
    # (on teste cette décision), mais aucun sous-processus moteur n'est lancé.
    moteur = {}

    def _fake_launch(room, stream_output=False):
        moteur["room"] = room
        return "launched"

    agent.launch_navigation = _fake_launch

    from config import settings  # résout le modèle réel (env > .env > défaut)
    print(f"Modèle de chat : {settings.ollama_chat_model}\n" + "=" * 72)

    echecs = 0
    for case in CASES:
        voice = case.get("voice", False)
        try:
            res = agent.run(case["question"], [], voice=voice)
            # En mode voix, on évalue le texte réellement lu à voix haute.
            texte = agent.clean_for_voice(res.response) if voice else res.response
            raisons = _check(case, texte, res.navigation_triggered, res.destination)
        except Exception as exc:  # une question ne doit jamais faire planter l'éval
            raisons = [f"exception : {exc}"]

        statut = "PASS" if not raisons else "FAIL"
        if raisons:
            echecs += 1
        mode = " [voix]" if voice else ""
        print(f"[{statut}] {case['id']}{mode}")
        print(f"        Q: {case['question']}")
        if raisons:
            for r in raisons:
                print(f"        ✗ {r}")
        print()

    total = len(CASES)
    reussis = total - echecs
    print("=" * 72)
    print(f"Résultat : {reussis}/{total} réussis, {echecs} échec(s).")
    sys.exit(1 if echecs else 0)


if __name__ == "__main__":
    main()
