from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # API IRIS (source des données enseignants/salles)
    iris_api_url: str = "http://localhost:8000"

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

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()