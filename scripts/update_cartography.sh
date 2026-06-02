#!/usr/bin/env bash
# Met à jour le sous-module cartography vers le dernier commit de sa branche
# distante, puis affiche la nouvelle référence. Pense à committer le changement
# de pointeur dans le repo agent ensuite (git add cartography && git commit).
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Mise à jour du sous-module cartography..."
git submodule update --remote --merge cartography

echo "cartography pointe maintenant sur :"
git -C cartography log -1 --oneline
