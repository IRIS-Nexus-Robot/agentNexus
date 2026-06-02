"""
Quick CLI for testing the agent locally without starting FastAPI.
Run: python scripts/chat_cli.py          # normal
     python scripts/chat_cli.py true     # mode logs : trace le routage et les outils
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import agent


def main() -> None:
    verbose = len(sys.argv) > 1 and sys.argv[1].lower() in ("true", "1", "logs")
    print("AgentNexus — Assistant EPF (tape 'exit' pour quitter)")
    if verbose:
        print("Mode logs activé : routage, appels d'outils et résultats tracés.")
    print()
    history: list[dict] = []
    while True:
        try:
            user_input = input("Vous: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input or user_input.lower() in ("exit", "quit"):
            break

        result = agent.run(user_input, history, verbose=verbose)
        print(f"Agent: {result.response}")
        if result.navigation_triggered:
            print(f"[navigation] → salle {result.destination}")
        print()

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result.response})


if __name__ == "__main__":
    main()
