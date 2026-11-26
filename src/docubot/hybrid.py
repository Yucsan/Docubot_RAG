"""Búsqueda híbrida: vectores (Chroma) + palabras clave (BM25), fusionados con Reciprocal Rank Fusion."""

import re
import threading
import unicodedata
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .store import get_collection

RRF_K = 60  # constante habitual de RRF: amortigua el peso de las primeras posiciones
CANDIDATES = 20  # resultados que aporta cada buscador antes de fusionar

_STOPWORDS = set(
    """a al algo como con cual cuales cuanto cuanta cuantos cuantas de del donde e el en entre era es esa ese eso esta
    este esto fue ha han hay la las le les lo los me mi mis mucho muy ni no nos o os para pero por que se segun ser si
    sin sobre son su sus tambien te tengo tiene tu un una uno unos unas y ya yo puedo debo""".split()
)


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"(\d)\.(\d)", r"\1\2", text)  # 1.800 -> 1800
    return [t for t in re.findall(r"\w+", text) if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


@dataclass
class _Index:
    ids: list[str]
    documents: list[str]
    metadatas: list[dict]
    embeddings: np.ndarray  # normalizados: el producto escalar es la similitud coseno
    bm25: BM25Okapi


_index: _Index | None = None
_lock = threading.Lock()


def invalidate() -> None:
    """Llamar tras modificar la colección (ingesta)."""
    global _index
    with _lock:
        _index = None


def _get_index() -> _Index:
    global _index
    with _lock:
        if _index is None:
            data = get_collection().get(include=["documents", "metadatas", "embeddings"])
            _index = _Index(
                ids=data["ids"],
                documents=data["documents"],
                metadatas=data["metadatas"],
                embeddings=np.asarray(data["embeddings"], dtype=np.float32),
                bm25=BM25Okapi([tokenize(d) for d in data["documents"]]),
            )
        return _index


def search(question: str, query_vector: list[float], k: int) -> list[tuple[str, dict, float]]:
    """Devuelve (documento, metadatos, similitud coseno) de los k mejores tras la fusión."""
    idx = _get_index()
    if not idx.ids:
        return []
    q = np.asarray(query_vector, dtype=np.float32)
    cosine = idx.embeddings @ q

    vector_rank = np.argsort(-cosine)[:CANDIDATES]
    bm25_scores = idx.bm25.get_scores(tokenize(question))
    bm25_rank = [i for i in np.argsort(-bm25_scores)[:CANDIDATES] if bm25_scores[i] > 0]

    fused: dict[int, float] = {}
    for ranking in (vector_rank, bm25_rank):
        for pos, i in enumerate(ranking, start=1):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + pos)

    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [(idx.documents[i], idx.metadatas[i], float(cosine[i])) for i in best]
