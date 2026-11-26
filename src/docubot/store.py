import chromadb
from chromadb.api.models.Collection import Collection

from .config import settings


def get_collection() -> Collection:
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(settings.collection, metadata={"hnsw:space": "cosine"})


def reset_collection() -> Collection:
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    try:
        client.delete_collection(settings.collection)
    except Exception:  # la colección aún no existe
        pass
    return client.get_or_create_collection(settings.collection, metadata={"hnsw:space": "cosine"})
