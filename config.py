from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # API IRIS (source des données enseignants/salles)
    iris_api_url: str = "http://localhost:8000"

    # Ollama
    ollama_chat_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()