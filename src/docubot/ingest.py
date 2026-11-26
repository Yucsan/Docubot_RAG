"""Fase 1: PDF -> texto por página -> trozos -> embeddings -> Chroma."""

import re
from dataclasses import dataclass
from pathlib import Path

from chromadb.api.models.Collection import Collection
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import settings
from .embeddings import embed_passages
from .store import get_collection, reset_collection

# Cabeceras y pies que el BOE repite en cada página y que solo meten ruido.
_BOE_NOISE = [
    re.compile(r"^BOLET[ÍI]N OFICIAL DEL ESTADO\s*$", re.M),
    re.compile(r"^N[úu]m\.\s*\d+.*P[áa]g\.\s*\d+\s*$", re.M),
    re.compile(r"^Verificable en https?://www\.boe\.es.*$", re.M),
    re.compile(r"^cve:\s*BOE-[A-Z]-\d{4}-\d+.*$", re.M),
    re.compile(r"^ISSN:.*$", re.M),
    re.compile(r"^D\.\s*L\.:.*$", re.M),
]


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int  # página del PDF, empezando en 1


def clean_text(text: str) -> str:
    for pattern in _BOE_NOISE:
        text = pattern.sub("", text)
    text = re.sub(r"-\n(\w)", r"\1", text)  # palabras cortadas con guion al final de línea
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_chunks(pdf_path: Path) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    reader = PdfReader(pdf_path)
    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if len(text) < 50:  # páginas vacías o solo con cabecera
            continue
        for i, piece in enumerate(splitter.split_text(text)):
            chunks.append(
                Chunk(id=f"{pdf_path.stem}:p{page_number}:c{i}", text=piece, source=pdf_path.name, page=page_number)
            )
    return chunks


def _store(collection: Collection, chunks: list[Chunk]) -> None:
    if not chunks:
        return
    vectors = embed_passages([c.text for c in chunks])
    batch = 1000
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        collection.add(
            ids=[c.id for c in part],
            documents=[c.text for c in part],
            embeddings=vectors[start : start + batch],
            metadatas=[{"source": c.source, "page": c.page} for c in part],
        )


def ingest(pdf_dir: Path | None = None) -> int:
    """Reconstruye el índice completo con todos los PDF de la carpeta."""
    pdf_dir = pdf_dir or settings.pdf_dir
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No hay PDF en {pdf_dir}")

    all_chunks: list[Chunk] = []
    for pdf in pdfs:
        chunks = load_chunks(pdf)
        print(f"{pdf.name}: {len(chunks)} trozos")
        all_chunks.extend(chunks)

    _store(reset_collection(), all_chunks)
    return len(all_chunks)


def ingest_pdf(pdf_path: Path) -> int:
    """Añade (o reemplaza) un único PDF en el índice sin tocar el resto."""
    chunks = load_chunks(pdf_path)
    if not chunks:
        raise ValueError(f"{pdf_path.name} no contiene texto extraíble (¿es un PDF escaneado?)")
    collection = get_collection()
    collection.delete(where={"source": pdf_path.name})
    _store(collection, chunks)
    return len(chunks)


def list_documents() -> dict[str, int]:
    """Número de trozos indexados por documento."""
    metadatas = get_collection().get(include=["metadatas"])["metadatas"]
    counts: dict[str, int] = {}
    for meta in metadatas:
        counts[meta["source"]] = counts.get(meta["source"], 0) + 1
    return dict(sorted(counts.items()))
