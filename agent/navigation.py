"""
Interface between the agent and the Dijkstra navigation algorithm.

The actual Dijkstra / robot control is NOT our responsibility.
We call `launch_navigation(room_code)` in a daemon thread so the agent
keeps accepting requests while the robot moves.
"""
import threading
import logging

logger = logging.getLogger(__name__)


def _dijkstra_stub(room_code: str) -> None:
    """
    Placeholder — replace with the real Dijkstra call.
    Expected signature: takes a room code string (e.g. "B101").
    """
    logger.info(f"[navigation] Dijkstra launched → destination: {room_code}")
    # e.g.: dijkstra_module.navigate_to(room_code)


def launch_navigation(room_code: str) -> None:
    """Fire-and-forget: runs Dijkstra in a background thread."""
    thread = threading.Thread(
        target=_dijkstra_stub,
        args=(room_code,),
        daemon=True,
        name=f"nav-{room_code}",
    )
    thread.start()
    logger.info(f"[navigation] Thread started for room {room_code}")
