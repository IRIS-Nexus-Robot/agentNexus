"""Nettoyage markdown → texte pour la synthèse vocale (clean_for_voice).

Régression : une bibliothèque générique vidait les phrases courtes (réponse
TTS vide) et laissait passer le gras `**`. On vérifie ici que la syntaxe est
retirée tout en préservant le texte, y compris sur les messages courts.
"""
from agent.agent import clean_for_voice


def test_phrase_courte_preservee():
    # Le bug d'origine : un salut court ressortait vide.
    assert clean_for_voice("Bonjour Quentin !") == "Bonjour Quentin !"


def test_gras_retire_mais_texte_garde():
    assert clean_for_voice("La majeure **MIN** forme des ingénieurs.") == (
        "La majeure MIN forme des ingénieurs."
    )


def test_italique_et_underscore():
    assert clean_for_voice("C'est *important* et __souligné__.") == (
        "C'est important et souligné."
    )


def test_emoji_supprime():
    assert clean_for_voice("Je vais bien, merci 😊") == "Je vais bien, merci"


def test_titres_listes_liens_code():
    texte = "## Titre\n- point un\n- point deux\nVoici [un lien](http://x) et `code`."
    nettoye = clean_for_voice(texte)
    assert "#" not in nettoye
    assert "- " not in nettoye
    assert "http://x" not in nettoye
    assert "`" not in nettoye
    assert "un lien" in nettoye and "code" in nettoye
    assert "point un" in nettoye and "point deux" in nettoye


def test_chaine_vide():
    assert clean_for_voice("") == ""


def test_texte_simple_inchange():
    phrase = "Les inscriptions ferment le 15 juin."
    assert clean_for_voice(phrase) == phrase
