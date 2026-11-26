from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Configuración. Cualquier campo se puede sobrescribir con DOCUBOT_<CAMPO> o en .env."""

    model_config = SettingsConfigDict(env_prefix="DOCUBOT_", env_file=ROOT / ".env", extra="ignore")

    pdf_dir: Path = ROOT / "data" / "pdfs"
    chroma_dir: Path = ROOT / "data" / "chroma"
    collection: str = "documentos"
    doc_titles: dict[str, str] = {
        "convenio_tic_2025.pdf": "XIX Convenio de consultoría y TIC (2025)",
        "estatuto_trabajadores.pdf": "Estatuto de los Trabajadores",
    }

    # Embeddings multilingües; corren en CPU para dejar la GPU al LLM.
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_device: str = "cpu"

    chunk_size: int = 1000  # caracteres
    chunk_overlap: int = 150
    # Antepone a cada trozo "[documento · Artículo N. Título]" antes de calcular el embedding.
    # Valores elegidos con la evaluación de eval/results (ver README).
    chunk_headers: bool = True
    top_k: int = 5
    # "vector": solo similitud semántica; "hybrid": vectores + BM25 (palabras clave) fusionados con RRF.
    retrieval_mode: Literal["vector", "hybrid"] = "hybrid"

    llm_model: str = "qwen3.5:9b"
    ollama_host: str = "http://localhost:11434"
    # Ollama recorta en silencio si el prompt no cabe: fijamos el contexto explícitamente.
    num_ctx: int = 8192
    temperature: float = 0.0

    # Defensas contra inyección de prompts (ver guard.py). Desactivable solo para medir su efecto.
    guard_enabled: bool = True

    api_host: str = "127.0.0.1"
    api_port: int = 8001


settings = Settings()
