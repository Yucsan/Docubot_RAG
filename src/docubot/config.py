from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Configuración. Cualquier campo se puede sobrescribir con DOCUBOT_<CAMPO> o en .env."""

    model_config = SettingsConfigDict(env_prefix="DOCUBOT_", env_file=ROOT / ".env", extra="ignore")

    pdf_dir: Path = ROOT / "data" / "pdfs"
    chroma_dir: Path = ROOT / "data" / "chroma"
    collection: str = "documentos"

    # Embeddings multilingües; corren en CPU para dejar la GPU al LLM.
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_device: str = "cpu"

    chunk_size: int = 1000  # caracteres
    chunk_overlap: int = 150
    top_k: int = 5

    llm_model: str = "qwen3.5:9b"
    ollama_host: str = "http://localhost:11434"
    # Ollama recorta en silencio si el prompt no cabe: fijamos el contexto explícitamente.
    num_ctx: int = 8192
    temperature: float = 0.0

    api_host: str = "127.0.0.1"
    api_port: int = 8001


settings = Settings()
