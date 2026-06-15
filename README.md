# AgentNexus — Assistant IA de l'EPF

Agent IA embarqué du projet **IRIS**, le robot d'accueil de l'EPF (École
Polytechnique Féminine). Il comprend ce que lui demande une personne, répond aux
questions sur l'école, retrouve les enseignants et leurs salles, et déclenche la
navigation du robot vers une salle.

L'agent est une API FastAPI (port **8001**) pensée pour deux usages simultanés :
la **chaîne vocale** du robot (Voice-to-Text → `/chat` → Text-to-Speech) et des
**dashboards web** (admin et utilisateur).

## Ce qu'il sait faire

- **Répondre sur l'EPF** (majeures, parcours, vie associative…) via un RAG sur
  les documents officiels (ChromaDB + embeddings `bge-m3`, multilingue).
- **Renseigner l'annuaire** : trouver un enseignant, ses salles, ou qui occupe
  une salle — en interrogeant l'**API IRIS** (il ne touche jamais la base SQL
  directement).
- **Faire se déplacer le robot** vers une salle, en lançant le programme de
  navigation de l'équipe robot (sous-module `cartography`, planification
  Dijkstra).
- **Comprendre l'intention** par tool-calling : le LLM choisit d'abord un domaine
  (info / annuaire / navigation) puis les outils adaptés.
- **S'adapter à la sortie** : réponses courtes et sans markdown pour la voix
  (`voice: true`), markdown conservé pour les dashboards (`voice: false`).
- **Ne jamais planter** : si Ollama, l'API IRIS, Redis ou la navigation tombent,
  l'agent dégrade proprement et le dit à voix haute plutôt que de renvoyer une 500.

## Architecture

```
   Personne parle
        │
        ▼
  [ Voice-to-Text ]  ──texte──►  POST /chat  ──┐
                                                │
                                          ┌─────▼──────┐
                                          │ AgentNexus │
                                          │  - mémoire │  (Redis)
                                          │  - LLM     │  (Ollama)
                                          └──┬───┬───┬─┘
                                             │   │   │
                          API IRIS (données) │   │   │ Dijkstra (navigation)
                                  RAG (docs) ◄───┘   │
                                                     ▼
   texte réponse  ◄── /chat ◄────────────────  robot se déplace
        │
        ▼
  [ Text-to-Speech ]  ──►  Haut-parleur du robot
```

## Prérequis

- **Python 3.11+**
- **[Ollama](https://ollama.com/)** avec les modèles de chat et d'embedding :
  ```bash
  ollama pull bge-m3
  ollama pull ministral-3:14b-cloud   # ou le modèle de chat de votre choix
  ```
- **Redis** (mémoire de session) — local ou via le `docker-compose` fourni.
- **L'API IRIS** accessible (par défaut `http://localhost:8000`), source des
  données enseignants/salles.

## Installation

```bash
git clone --recurse-submodules <url>   # --recurse-submodules pour cartography
cd agentNexus
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # puis ajustez si besoin
```

Si le dépôt a déjà été cloné sans le sous-module :

```bash
git submodule update --init
# ou pour mettre à jour la navigation :
./scripts/update_cartography.sh
```

## Configuration

Tout est piloté par variables d'environnement (fichier `.env`). Valeurs par défaut :

| Variable             | Défaut                         | Rôle                                            |
| -------------------- | ------------------------------ | ----------------------------------------------- |
| `IRIS_API_URL`       | `http://localhost:8000`        | API IRIS (données enseignants/salles)           |
| `OLLAMA_CHAT_MODEL`  | `ministral-3:14b-cloud`        | modèle de génération / tool-calling             |
| `OLLAMA_EMBED_MODEL` | `bge-m3`                       | modèle d'embedding pour le RAG                  |
| `REDIS_URL`          | `redis://localhost:6379/0`     | mémoire de session partagée entre workers       |

(Les timeouts — `ollama_timeout`, `redis_timeout` — sont configurables dans
`config.py`.)

## Lancer l'agent

```bash
uvicorn main:app --port 8001 --reload
```

L'API est alors sur `http://localhost:8001` (doc interactive sur `/docs`).

### En local sans serveur (CLI de test)

```bash
python scripts/chat_cli.py            # conversation simple
python scripts/chat_cli.py true       # + trace du routage et des outils
python scripts/chat_cli.py carto      # + déroulé de la mission de navigation
python scripts/chat_cli.py true carto # les deux
```

### Avec Docker

```bash
docker compose up --build
```

Le compose démarre l'agent + Redis. Ollama et l'API IRIS sont attendus sur
l'hôte (`host.docker.internal`). L'index ChromaDB et les documents sont
persistés via le volume `./data`.

## Alimenter le RAG

Déposez les documents EPF (`.pdf`, `.docx`, `.txt`) dans `data/documents/`, puis :

```bash
python scripts/ingest_docs.py
```

Le script reconstruit la collection et affiche la progression document par
document. Le découpage se fait en fenêtres de **3000 caractères** (chevauchement
300) : un petit document curaté comme `catalogue_majeures_et_parcours.txt` tient
ainsi d'un seul tenant, ce qui évite qu'une liste soit coupée puis complétée de
mémoire par le modèle (hallucination).

On peut aussi ingérer à chaud via l'API (`POST /documents/upload`,
`POST /documents/ingest`).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

La suite (`tests/`) ne fait **aucun appel réseau** : Ollama, l'API IRIS et la
navigation sont mockés. Elle couvre le chunking du RAG, le client de l'API IRIS,
la logique de navigation, et l'orchestration de l'agent (routage d'intention,
déclenchement de la navigation, dégradations gracieuses, garde-fou anti-boucle).

### Évaluation end-to-end

```bash
python scripts/eval_e2e.py
```

Rejoue un jeu de questions de référence sur la **vraie** pile (Ollama + RAG +
routage réels ; seul l'actionneur de navigation est neutralisé) et affiche un
tableau PASS/FAIL. Nécessite Ollama lancé et les documents ingérés. Sert aussi
de **banc A/B entre modèles** : `OLLAMA_CHAT_MODEL=qwen2.5:7b python scripts/eval_e2e.py`.

## API

| Méthode & route             | Rôle                                                      |
| --------------------------- | --------------------------------------------------------- |
| `POST /chat`                | Point d'entrée principal de l'agent                       |
| `POST /documents/upload`    | Envoyer un document et l'indexer immédiatement            |
| `POST /documents/ingest`    | Ré-indexer tout `data/documents/`                         |
| `GET  /health`              | État d'Ollama, de l'API IRIS et de Redis (503 si dégradé) |
| `GET  /states`              | État courant du robot (instantané)                        |
| `POST /states`              | Pousser un état du robot                                  |
| `GET  /states/stream`       | Flux SSE des états du robot                               |

### `POST /chat`

Requête :

```json
{
  "message": "Quelles sont les majeures généralistes de l'EPF ?",
  "session_id": null,
  "voice": false
}
```

- `session_id` : optionnel. Absent → le serveur en génère un et le renvoie ;
  fourni → la conversation reprend (historique en Redis, fenêtre des 5 derniers
  échanges, TTL 30 min).
- `voice` : `true` → réponse nettoyée en texte brut pour la synthèse vocale ;
  `false` → markdown conservé pour les dashboards.

Réponse :

```json
{
  "session_id": "…",
  "response": "Voici les 10 majeures généralistes…",
  "navigation_triggered": false,
  "destination": null
}
```

Quand l'utilisateur demande à être conduit quelque part et que la salle est sur
la carte, `navigation_triggered` passe à `true` et `destination` indique la salle.

### États du robot (`/states`)

Le robot expose son **état courant** en temps réel pour qui veut l'afficher
(« visage », dashboard, debug). Cinq états : `idle` (éveillé, au repos),
`listening` (écoute/transcrit), `thinking` (l'agent réfléchit), `speaking`
(parle), `sleeping` (en veille, attend le mot d'éveil).

Un client **se branche et écoute** ; le serveur **émet dès qu'un état change**
(Server-Sent Events). L'agent ne pose lui-même que `thinking` (pendant `/chat`) ;
les autres sont **poussés par NexustheVoice** via `POST /states`.

```bash
# Écouter le flux (reçoit l'état courant à la connexion, puis chaque changement)
curl -N http://localhost:8001/states/stream
#   event: state
#   data: {"state": "listening", "ts": 1718...}

# Pousser un état
curl -X POST http://localhost:8001/states \
     -H 'Content-Type: application/json' -d '{"state": "speaking"}'

# Instantané
curl http://localhost:8001/states          # {"state": "idle"}
```

Un état inconnu renvoie `422`. La propagation est en mémoire (un seul worker
uvicorn, cas du robot).

> **CORS** : l'API autorise les origines **locales** (`localhost`/`127.0.0.1`,
> tout port) pour qu'un front JS servi sur un autre port puisse la consommer —
> notamment le flux SSE via `EventSource`. Aucune origine externe n'est ouverte.

## Structure du projet

```
agent/
  agent.py        orchestrateur : routage d'intention, tool-calling, garde-fous
  llm.py          client Ollama (chat + embeddings) + dégradation
  rag.py          ChromaDB : ingestion, chunking, recherche sémantique
  database.py     client HTTP de l'API IRIS (enseignants / salles)
  navigation.py   lancement de la mission de navigation (sous-module cartography)
  session.py      mémoire de conversation par session (Redis)
  states.py       hub des états du robot diffusés en SSE (/states)
config.py         configuration (variables d'environnement)
main.py           application FastAPI (endpoints)
scripts/          ingestion de documents, CLI de test, mise à jour du sous-module
cartography/      sous-module : programme de navigation de l'équipe robot
data/documents/   documents EPF à indexer (non versionnés)
docs/ROADMAP.md   feuille de route détaillée
```

## Robustesse

Chaque dépendance externe a un timeout et une voie de dégradation : Ollama
injoignable → message parlé de repli ; API IRIS injoignable → l'agent prévient
sans inventer ; navigation indisponible → l'agent le dit ; Redis KO →
conversation sans mémoire. `/chat` ne renvoie jamais de 500 brute vers la chaîne
vocale.

## Feuille de route

Voir [`docs/ROADMAP.md`](docs/ROADMAP.md). Reste notamment : intégrations de la
chaîne vocale et des dashboards (Phase 7), banc d'essai pour le choix du modèle
LLM, et le volet qualité (tests automatisés, démarrage au boot du robot).
