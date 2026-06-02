"""
Ingest documents from data/documents/ into the ChromaDB vector store.
Run: python scripts/ingest_docs.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.rag import ingest_directory, reset_collection

DOCS_DIR = Path(__file__).parent.parent / "data" / "documents"


def main() -> None:
    if not DOCS_DIR.exists():
        print(f"Documents directory not found: {DOCS_DIR}")
        return

    files = list(DOCS_DIR.rglob("*"))
    supported = [f for f in files if f.suffix.lower() in (".pdf", ".docx", ".doc", ".txt")]

    if not supported:
        print(f"No documents found in {DOCS_DIR}. Add PDF, Word, or TXT files and re-run.")
        return

    print(f"Found {len(supported)} document(s). Rebuilding collection...")
    reset_collection()  # repart d'une collection vide (obligatoire si le modèle
                        # d'embedding a changé : la dimension des vecteurs diffère)
    total = ingest_directory(DOCS_DIR)
    print(f"Done — {total} chunk(s) indexed.")


if __name__ == "__main__":
    main()