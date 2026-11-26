from functools import lru_cache

from sentence_transformers import SentenceTransformer

from .config import settings


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model, device=settings.embedding_device)


# Los modelos E5 esperan prefijos distintos para documentos y consultas.
def embed_passages(texts: list[str]) -> list[list[float]]:
    vectors = _model().encode(
        [f"passage: {t}" for t in texts],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return _model().encode(f"query: {text}", normalize_embeddings=True).tolist()
