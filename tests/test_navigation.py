"""Interface de navigation (agent/navigation.py).

On pointe la carte vers un fichier temporaire et on neutralise le lancement
réel du sous-processus : on teste la logique de décision, pas le déplacement.
"""
import json
import pytest

from agent import navigation


_CARTE = {
    "nodes": {
        "n1": {"type": "room_zone", "room": "B101"},
        "n2": {"type": "room_zone", "room": "A204"},
        "n3": {"type": "corridor"},  # pas une salle
        "n4": {"type": "room_zone"},  # room_zone sans clé "room" → ignoré
    }
}


@pytest.fixture
def carte_temp(tmp_path, monkeypatch):
    carte = tmp_path / "cartographie.json"
    carte.write_text(json.dumps(_CARTE), encoding="utf-8")
    monkeypatch.setattr(navigation, "_MAP_FILE", carte)
    return carte


def test_navigable_rooms_ne_garde_que_les_room_zone(carte_temp):
    assert navigation.navigable_rooms() == {"B101", "A204"}


def test_is_navigable(carte_temp):
    assert navigation.is_navigable("B101") is True
    assert navigation.is_navigable("Z999") is False


def test_carte_illisible_renvoie_ensemble_vide(tmp_path, monkeypatch):
    monkeypatch.setattr(navigation, "_MAP_FILE", tmp_path / "absent.json")
    assert navigation.navigable_rooms() == set()


def test_launch_indisponible_si_sous_module_absent(carte_temp, monkeypatch):
    monkeypatch.setattr(navigation, "_carto_available", lambda: False)
    assert navigation.launch_navigation("B101") == "indisponible"


def test_launch_hors_carte_pour_salle_inconnue(carte_temp, monkeypatch):
    monkeypatch.setattr(navigation, "_carto_available", lambda: True)
    assert navigation.launch_navigation("Z999") == "hors_carte"


def test_launch_demarre_la_mission_pour_salle_connue(carte_temp, monkeypatch):
    monkeypatch.setattr(navigation, "_carto_available", lambda: True)
    # On capture le lancement réel du sous-processus pour ne rien exécuter.
    appels = []
    monkeypatch.setattr(navigation, "_run_mission", lambda room, stream: appels.append(room))
    assert navigation.launch_navigation("B101") == "launched"
    # Le thread est daemon : on lui laisse le temps d'appeler la cible.
    import time
    for _ in range(50):
        if appels:
            break
        time.sleep(0.01)
    assert appels == ["B101"]
