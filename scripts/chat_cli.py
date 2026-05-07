"""
Quick CLI for testing the agent locally without starting FastAPI.
Run: python scripts/chat_cli.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import agent


def main() -> None:
    print("AgentNexus — Assistant EPF (tape 'exit' pour quitter)\n")
    history: list[dict] = []
    while True:
        try:
            user_input = input("Vous: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input or user_input.lower() in ("exit", "quit"):
            break

        result = agent.run(user_input, history)
        print(f"Agent: {result.response}")
        if result.navigation_triggered:
            print(f"[navigation] → salle {result.destination}")
        print()

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result.response})


if __name__ == "__main__":
    main()
