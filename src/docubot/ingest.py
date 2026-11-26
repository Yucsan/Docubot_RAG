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


# "Artículo 20. Jornada laboral." (el BOE a veces separa con un espacio largo U+2003)
_ARTICLE = re.compile(r"^(Art[íi]culo\s+\d+(?:\s+bis)?\.\s*[^\n]{0,90})", re.M)
_TOC_LEADER = re.compile(r"\.{6,}")


def _is_table_of_contents(text: str) -> bool:
    return len(_TOC_LEADER.findall(text)) >= 2


def _article_title(line: str) -> str:
    # Nos quedamos con "Artículo N. Título." y descartamos lo que siga en la misma línea.
    m = re.match(r"(Art[íi]culo\s+\d+(?:\s+bis)?\.\s*[^.]{0,80}\.?)", line)
    return re.sub(r"\s+", " ", (m.group(1) if m else line)).strip()


def load_chunks(pdf_path: Path) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    doc_title = settings.doc_titles.get(pdf_path.name, pdf_path.stem)
    chunks: list[Chunk] = []
    current_article = ""  # el artículo vigente se arrastra de una página a la siguiente
    reader = PdfReader(pdf_path)
    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if len(text) < 50:  # páginas vacías o solo con cabecera
            continue

        headings = [
            (m.start(), _article_title(m.group(1)))
            for m in _ARTICLE.finditer(text)
            if not _TOC_LEADER.search(m.group(1))  # líneas del índice: "Artículo 31. ......... 30"
        ]
        cursor = 0
        for i, piece in enumerate(splitter.split_text(text)):
            pos = text.find(piece[:60], cursor)
            pos = cursor if pos < 0 else pos
            cursor = pos

            if settings.chunk_headers and _is_table_of_contents(piece):
                continue

            # Artículo en curso al empezar el trozo + los que empiezan dentro de él.
            article = next((h for p, h in reversed(headings) if p <= pos), current_article)
            inside = [h for p, h in headings if pos < p < pos + len(piece)]
            titles = list(dict.fromkeys(([article] if article else []) + inside))
            body = piece
            if settings.chunk_headers:
                header = " · ".join([doc_title, " | ".join(titles)]) if titles else doc_title
                body = f"[{header}]\n{piece}"
            chunks.append(Chunk(id=f"{pdf_path.stem}:p{page_number}:c{i}", text=body, source=pdf_path.name, page=page_number))

        if headings:
            current_article = headings[-1][1]
    return chunks


def _store(collection: Collection, chunks: list[Chunk]) -> None:
    from . import hybrid

    hybrid.invalidate()  # el índice BM25 en memoria debe reconstruirse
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


def suspicious_chunks(source: str) -> int:
    """Trozos de un documento que contienen posibles órdenes al modelo (se excluyen de las respuestas)."""
    from .guard import is_suspicious_fragment

    docs = get_collection().get(where={"source": source}, include=["documents"])["documents"]
    return sum(is_suspicious_fragment(d) for d in docs)


def delete_document(source: str) -> int:
    """Quita un documento del índice y su PDF de la carpeta. Devuelve los trozos borrados."""
    from . import hybrid

    collection = get_collection()
    n = len(collection.get(where={"source": source}, include=[])["ids"])
    if n:
        collection.delete(where={"source": source})
        hybrid.invalidate()
    (settings.pdf_dir / source).unlink(missing_ok=True)
    return n
