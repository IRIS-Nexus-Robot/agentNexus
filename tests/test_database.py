"""Client HTTP de l'API IRIS (agent/database.py).

On remplace `requests.get` par un routeur qui répond selon le chemin appelé :
aucun vrai appel réseau, comportement déterministe.
"""
import pytest
import requests

from agent import database


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


# Annuaire factice : un professeur (id 1), un non-professeur (id 2).
_FIXTURE = {
    "/users/search": [
        {"id": 1, "name": "Jean Dupont", "email": "jean.dupont@epf.fr"},
        {"id": 2, "name": "Jean Martin", "email": "jean.martin@epf.fr"},
    ],
    "/users/1/roles": [{"name": "professeur"}],
    "/users/2/roles": [{"name": "etudiant"}],
    "/users/1/rooms": [{"code": "B101", "floor": 1, "description": "TP info"}],
    "/users/2/rooms": [],
    "/rooms/": [{"id": 7, "code": "B101", "floor": 1, "description": "TP info"}],
    "/rooms/7/professors": [{"name": "Jean Dupont", "email": "jean.dupont@epf.fr"}],
}


def _fake_get(url, params=None, timeout=None):
    path = url.replace(database.BASE_URL, "")
    if path in _FIXTURE:
        return FakeResponse(_FIXTURE[path])
    raise AssertionError(f"Chemin non prévu par la fixture : {path}")


@pytest.fixture
def mock_iris(monkeypatch):
    monkeypatch.setattr(database.requests, "get", _fake_get)


def test_find_teacher_ne_renvoie_que_les_professeurs(mock_iris):
    # Deux "Jean" correspondent, mais un seul est professeur.
    results = database.find_teacher("Jean")
    assert len(results) == 1
    assert results[0]["name"] == "Jean Dupont"
    assert results[0]["rooms"][0]["code"] == "B101"


def test_get_teacher_rooms_aplati_les_salles(mock_iris):
    rows = database.get_teacher_rooms("Jean")
    assert rows == [
        {"teacher": "Jean Dupont", "code": "B101", "floor": 1, "description": "TP info"}
    ]


def test_get_room_teachers_par_code_de_salle(mock_iris):
    rows = database.get_room_teachers("B101")
    assert len(rows) == 1
    assert rows[0]["teacher"] == "Jean Dupont"
    assert rows[0]["room"] == "B101"


def test_get_room_teachers_code_inconnu(mock_iris):
    assert database.get_room_teachers("ZZZ") == []


def test_api_injoignable_leve_iris_api_error(monkeypatch):
    # Toute erreur réseau doit devenir IrisAPIError (cas dégradable côté agent),
    # jamais une RequestException brute qui ferait planter.
    def _boom(url, params=None, timeout=None):
        raise requests.ConnectionError("connexion refusée")

    monkeypatch.setattr(database.requests, "get", _boom)
    with pytest.raises(database.IrisAPIError):
        database.find_teacher("Jean")
