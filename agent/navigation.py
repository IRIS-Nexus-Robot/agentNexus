"""
Interface entre l'agent et le programme de navigation (sous-module `cartography`).

Le robot ne sait se rendre que dans les salles présentes sur sa carte
(`cartography/cartographie.json`). Avant de lancer une mission, on vérifie que
la salle existe ; sinon l'agent répond qu'il ne peut pas y aller (dégradation
gracieuse, pas de plantage).

La mission elle-même est exécutée en **sous-processus** (`python main.py <salle>`
dans le repo cartography), dans un thread daemon : l'agent continue d'accepter
des requêtes pendant que le robot se déplace.
"""
import os
import sys
import json
import subprocess
import threading
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Sous-module vendoré à la racine du repo agent → chemin fixe, pas de config.
_REPO_ROOT = Path(__file__).resolve().parent.parent
CARTOGRAPHY_DIR = _REPO_ROOT / "cartography"
_MAP_FILE = CARTOGRAPHY_DIR / "cartographie.json"


def navigable_rooms() -> set[str]:
    """Salles réellement présentes sur la carte (nœuds de type `room_zone`)."""
    try:
        data = json.loads(_MAP_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(f"[navigation] carte illisible ({_MAP_FILE}) : {exc}")
        return set()
    return {
        node["room"]
        for node in data.get("nodes", {}).values()
        if node.get("type") == "room_zone" and "room" in node
    }


def is_navigable(room_code: str) -> bool:
    return room_code in navigable_rooms()


def _carto_available() -> bool:
    """Le sous-module de navigation est-il présent et exploitable ?
    (sous-module non initialisé, carte absente → navigation indisponible)."""
    return (CARTOGRAPHY_DIR / "main.py").is_file() and _MAP_FILE.is_file()


def _run_mission(room_code: str, stream_output: bool = False) -> None:
    """Exécute la mission de navigation en sous-processus (bloque ce thread,
    pas l'agent). L'interpréteur est surchargeable via CARTOGRAPHY_PYTHON si le
    sous-module a ses propres dépendances dans un venv distinct.

    stream_output : si True, la sortie de la mission s'affiche directement dans
    le terminal (debug CLI) ; sinon elle est capturée et seul un résumé est logué.
    """
    python_exe = os.environ.get("CARTOGRAPHY_PYTHON") or sys.executable
    try:
        result = subprocess.run(
            [python_exe, "main.py", room_code],
            cwd=str(CARTOGRAPHY_DIR),
            capture_output=not stream_output,
            text=True,
        )
        logger.info(f"[navigation] mission {room_code} terminée (code {result.returncode})")
        if result.returncode != 0 and not stream_output:
            logger.error(f"[navigation] échec mission {room_code} : {result.stderr[-500:]}")
    except Exception as exc:
        logger.error(f"[navigation] sous-processus impossible pour {room_code} : {exc}")


def launch_navigation(room_code: str, stream_output: bool = False) -> str:
    """Lance la navigation (fire-and-forget). Retourne un statut :

      "launched"     : le sous-processus de mission a démarré ;
      "hors_carte"   : la salle n'est pas sur la carte (rien n'est lancé) ;
      "indisponible" : le système de navigation lui-même est inexploitable
                       (sous-module absent, carte illisible).

    stream_output affiche le déroulé de la mission dans le terminal (debug),
    au lieu de le capturer.
    """
    if not _carto_available():
        logger.error(f"[navigation] système indisponible (sous-module/carte absent) : {CARTOGRAPHY_DIR}")
        return "indisponible"
    if not is_navigable(room_code):
        logger.info(f"[navigation] salle hors carte, non lancée : {room_code}")
        return "hors_carte"
    thread = threading.Thread(
        target=_run_mission,
        args=(room_code, stream_output),
        daemon=True,
        name=f"nav-{room_code}",
    )
    thread.start()
    logger.info(f"[navigation] mission lancée pour la salle {room_code}")
    return "launched"
