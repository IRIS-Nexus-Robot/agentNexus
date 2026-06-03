"""
Ingest documents from data/documents/ into the ChromaDB vector store.
Run: python scripts/ingest_docs.py
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.rag import ingest_directory, reset_collection

DOCS_DIR = Path(__file__).parent.parent / "data" / "documents"


def _make_reporter():
    """Affiche l'avancement de l'ingestion. Chaque chunk = un appel d'embedding
    (lent), donc on montre quel document est traité et un compteur live."""
    state = {"file_index": 0, "started": time.monotonic()}

    def report(event: str, source: str, current: int, total: int) -> None:
        if event == "start":
            state["file_index"] += 1
            print(f"\n[{state['file_index']}] {source} — {total} chunk(s)")
        elif event == "chunk":
            bar_done = "█" * (current * 20 // total) if total else ""
            bar = f"{bar_done:<20}"
            end = "\n" if current == total else "\r"
            print(f"    [{bar}] {current}/{total} vectorisés", end=end, flush=True)
        elif event == "skip":
            state["file_index"] += 1
            print(f"\n[{state['file_index']}] {source} — ignoré (aucun texte extrait)")

    return report


def main() -> None:
    if not DOCS_DIR.exists():
        print(f"Documents directory not found: {DOCS_DIR}")
        return

    files = list(DOCS_DIR.rglob("*"))
    supported = [f for f in files if f.suffix.lower() in (".pdf", ".docx", ".doc", ".txt")]

    if not supported:
        print(f"No documents found in {DOCS_DIR}. Add PDF, Word, or TXT files and re-run.")
        return

    print(f"{len(supported)} document(s) trouvé(s). Reconstruction de la collection…")
    reset_collection()  # repart d'une collection vide (obligatoire si le modèle
                        # d'embedding a changé : la dimension des vecteurs diffère)
    started = time.monotonic()
    total = ingest_directory(DOCS_DIR, on_progress=_make_reporter())
    elapsed = time.monotonic() - started
    print(f"\nTerminé — {total} chunk(s) indexé(s) en {elapsed:.0f}s.")


if __name__ == "__main__":
    main()