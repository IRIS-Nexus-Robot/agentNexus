"""
Quick CLI for testing the agent locally without starting FastAPI.
Run: python scripts/chat_cli.py            # normal
     python scripts/chat_cli.py true        # trace agent : routage, outils, résultats
     python scripts/chat_cli.py carto        # déroulé de la mission de navigation
     python scripts/chat_cli.py true carto   # les deux
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import agent


def main() -> None:
    flags = {a.lower() for a in sys.argv[1:]}
    verbose = bool(flags & {"true", "1", "logs", "verbose"})
    nav_stream = bool(flags & {"carto", "nav", "navigation"})
    print("AgentNexus — Assistant EPF (tape 'exit' pour quitter)")
    if verbose:
        print("Trace agent activée : routage, appels d'outils et résultats.")
    if nav_stream:
        print("Logs cartographie activés : déroulé de la mission de navigation.")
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

        result = agent.run(user_input, history, verbose=verbose, nav_stream=nav_stream)
        print(f"Agent: {result.response}")
        if result.navigation_triggered:
            print(f"[navigation] → salle {result.destination}")
        print()

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result.response})


if __name__ == "__main__":
    main()
