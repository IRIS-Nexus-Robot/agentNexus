from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # API IRIS (source des données enseignants/salles)
    iris_api_url: str = "http://localhost:8000"

    # Ollama
    ollama_chat_model: str = "llama3.2"
    ollama_embed_model: str = "bge-m3"  # multilingue, fort en français

    # Redis (mémoire de session partagée entre workers)
    redis_url: str = "redis://localhost:6379/0"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()