"""
Client HTTP vers l'API IRIS — source des données enseignants et salles.

Remplace l'accès direct à MySQL (roadmap Phase 1) : l'API IRIS reste la seule
à connaître le schéma de la base, ce qui supprime la duplication d'ORM.

Endpoints utilisés :
  GET /users/search?name=     recherche d'utilisateurs par nom (LIKE insensible à la casse)
  GET /users/                 liste de tous les utilisateurs
  GET /users/{id}/roles       rôles d'un utilisateur
  GET /users/{id}/rooms       salles attribuées à un professeur
  GET /rooms/                 liste des salles
  GET /rooms/{id}/professors  professeurs affectés à une salle

Les noms de fonctions sont inchangés : agent.py n'a pas à être modifié.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import requests
from config import settings

BASE_URL = settings.iris_api_url.rstrip("/")
TIMEOUT = 10  # secondes
HEALTH_TIMEOUT = 3  # secondes — court pour ne pas bloquer /health

# Les routes /users, /rooms… sont protégées par une clé d'API (en-tête X-API-Key).
# Vide = pas d'en-tête (API ouverte ou dev local).
_HEADERS = {"X-API-Key": settings.iris_api_key} if settings.iris_api_key else None


class IrisAPIError(RuntimeError):
    """L'API IRIS est injoignable ou répond en erreur. Cas dégradable, pas un bug."""


def ping() -> None:
    """Vérifie la disponibilité de l'API IRIS. Lève une exception si injoignable."""
    response = requests.get(f"{BASE_URL}/", headers=_HEADERS, timeout=HEALTH_TIMEOUT)
    response.raise_for_status()


def _get(path: str, params: dict | None = None) -> list | dict:
    """Appel GET vers l'API IRIS. Convertit toute erreur réseau/HTTP en
    IrisAPIError pour que l'agent dégrade proprement au lieu de planter."""
    try:
        response = requests.get(
            f"{BASE_URL}{path}", params=params, headers=_HEADERS, timeout=TIMEOUT
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise IrisAPIError(str(exc)) from exc


def _is_professor(user_id: int) -> bool:
    roles = _get(f"/users/{user_id}/roles")
    return any(r.get("name") == "professeur" for r in roles)


def _room_dict(room: dict) -> dict:
    return {
        "code": room.get("code"),
        "floor": room.get("floor"),
        "description": room.get("description"),
    }


def find_teacher(name: str) -> list[dict]:
    """Recherche des enseignants par nom, avec leurs salles attribuées."""
    users = _get("/users/search", params={"name": name})
    results = []
    for u in users:
        if not _is_professor(u["id"]):
            continue
        rooms = _get(f"/users/{u['id']}/rooms")
        results.append({
            "id": u["id"],
            "name": u["name"],
            "email": u.get("email"),
            "rooms": [_room_dict(r) for r in rooms],
        })
    return results


def get_teacher_rooms(teacher_name: str) -> list[dict]:
    """Salles associées à un enseignant donné."""
    teachers = find_teacher(teacher_name)
    rows = []
    for teacher in teachers:
        for room in teacher["rooms"]:
            rows.append({"teacher": teacher["name"], **room})
    return rows


def get_room_teachers(room_code: str) -> list[dict]:
    """Enseignants affectés à une salle (recherche par code de salle)."""
    rooms = _get("/rooms/")
    rows = []
    for room in rooms:
        if room_code.lower() not in (room.get("code") or "").lower():
            continue
        professors = _get(f"/rooms/{room['id']}/professors")
        for prof in professors:
            rows.append({
                "room": room.get("code"),
                "floor": room.get("floor"),
                "description": room.get("description"),
                "teacher": prof["name"],
                "email": prof.get("email"),
            })
    return rows


def list_all_teachers() -> list[dict]:
    """
    Liste tous les enseignants avec leurs salles.

    Note : l'API ne propose pas de filtre par rôle, on parcourt donc tous
    les utilisateurs. Acceptable pour le volume de l'EPF ; un endpoint
    `GET /users/?role=professeur` permettrait d'optimiser plus tard.
    """
    users = _get("/users/")
    results = []
    for u in users:
        if not _is_professor(u["id"]):
            continue
        rooms = _get(f"/users/{u['id']}/rooms")
        results.append({
            "name": u["name"],
            "email": u.get("email"),
            "rooms": [r.get("code") for r in rooms],
        })
    return results
