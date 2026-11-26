"""Fase 1: PDF -> texto por página -> trozos -> embeddings -> Chroma."""

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import settings
from .embeddings import embed_passages
from .store import reset_collection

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


def ingest(pdf_dir: Path | None = None) -> int:
    pdf_dir = pdf_dir or settings.pdf_dir
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No hay PDF en {pdf_dir}")

    all_chunks: list[Chunk] = []
    for pdf in pdfs:
        chunks = load_chunks(pdf)
        print(f"{pdf.name}: {len(chunks)} trozos")
        all_chunks.extend(chunks)

    collection = reset_collection()
    vectors = embed_passages([c.text for c in all_chunks])
    batch = 1000
    for start in range(0, len(all_chunks), batch):
        part = all_chunks[start : start + batch]
        collection.add(
            ids=[c.id for c in part],
            documents=[c.text for c in part],
            embeddings=vectors[start : start + batch],
            metadatas=[{"source": c.source, "page": c.page} for c in part],
        )
    return len(all_chunks)
