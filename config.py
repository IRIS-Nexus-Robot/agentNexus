from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # MySQL
    db_host: str = "localhost"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = ""
    db_name: str = "iris_db"

    # Ollama
    ollama_chat_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()