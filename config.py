from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # API IRIS (source des données enseignants/salles)
    iris_api_url: str = "http://localhost:8000"
    # Clé d'API IRIS (en-tête X-API-Key) : les routes /users, /rooms… sont
    # protégées. Vide = aucun en-tête envoyé (API ouverte ou dev local).
    iris_api_key: str = ""

    # Ollama
    ollama_chat_model: str = "llama3.2"
    ollama_embed_model: str = "bge-m3"  # multilingue, fort en français
    # Timeout (s) sur tous les appels Ollama : sans lui, si le serveur ne répond
    # plus, l'agent reste bloqué indéfiniment au lieu de dégrader proprement.
    # Généreux car la génération (gros modèle, premier chargement) peut être lente.
    ollama_timeout: float = 60.0
    # Jeton Bearer si Ollama est derrière un proxy authentifié (VPS distant).
    # Vide = pas d'en-tête Authorization (Ollama local, sans auth).
    ollama_token: str = ""
    # Hôte Ollama. Vide = défaut du paquet ollama (env OLLAMA_HOST ou localhost).
    # Champ déclaré pour que la valeur du .env soit honorée (CLI comme serveur).
    ollama_host: str = ""

    # Embeddings cloud (compatible OpenAI /v1/embeddings, ex. SiliconFlow).
    # Ollama Cloud ne sert PAS de modèles d'embedding ; pour décharger la RAM du
    # VPS on peut donc déporter uniquement l'embedding vers un fournisseur qui
    # héberge bge-m3. Vide = embeddings via Ollama (comportement historique).
    embed_api_url: str = ""   # base OpenAI-compat, ex. https://api.siliconflow.com/v1
    embed_api_key: str = ""   # clé Bearer du fournisseur d'embeddings
    # Nom du modèle côté fournisseur (SiliconFlow attend « BAAI/bge-m3 », pas
    # « bge-m3 »). Vide = on réutilise ollama_embed_model.
    embed_model: str = ""

    # Redis (mémoire de session partagée entre workers)
    redis_url: str = "redis://localhost:6379/0"
    redis_timeout: float = 3.0  # court : la mémoire est optionnelle, on dégrade vite

    # ChromaDB : si chroma_host est défini, l'index vit sur un serveur Chroma
    # distant (cas du Pi 32-bit : chromadb n'y est pas installable — onnxruntime
    # n'existe pas en armv7 —, on utilise le paquet léger chromadb-client).
    # Vide = index local sur disque (data/chroma), comportement historique.
    chroma_host: str = ""
    chroma_port: int = 8000
    chroma_token: str = ""  # jeton Bearer si le serveur distant exige une auth

    # extra="ignore" : une clé du .env sans champ correspondant est ignorée plutôt
    # que de faire planter le démarrage (ex. variables communes à d'autres services).
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()