"""Fase 3: API REST de DocuBot.

Arranque:  python -m docubot serve   (documentación interactiva en http://localhost:8001/docs)
"""

import logging
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import ollama
from fastapi import FastAPI, HTTPException, UploadFile, status
from pydantic import BaseModel, Field, field_validator

from . import ingest as ingest_mod
from . import rag
from .config import settings
from .embeddings import embed_query

log = logging.getLogger("docubot.api")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
# Chroma no admite escrituras concurrentes seguras desde varios hilos del mismo proceso.
_index_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Cargamos el modelo de embeddings al arrancar para que la primera pregunta no pague ese coste.
    embed_query("calentamiento")
    yield


app = FastAPI(
    title="DocuBot API",
    description="RAG sobre normativa laboral española con citas a documento y página.",
    version="0.1.0",
    lifespan=lifespan,
)


# ---------- Modelos de entrada y salida ----------


class QuestionIn(BaseModel):
    pregunta: str = Field(min_length=3, max_length=500, examples=["¿Cuántos días de vacaciones tengo?"])
    k: int | None = Field(default=None, ge=1, le=20, description="Trozos a recuperar (por defecto, top_k)")

    @field_validator("pregunta")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("La pregunta está vacía")
        return v


class CitationOut(BaseModel):
    documento: str
    pagina: int
    similitud: float
    fragmento: str


class AnswerOut(BaseModel):
    pregunta: str
    respuesta: str
    encontrado: bool
    citas: list[CitationOut]
    tiempo_s: float
    bloqueada: bool = Field(default=False, description="Rechazada por parecer una inyección de prompt")


class DocumentOut(BaseModel):
    documento: str
    trozos: int
    base: bool = Field(default=False, description="Documento base del proyecto: no se puede borrar desde la API")


class UploadOut(BaseModel):
    documento: str
    trozos: int
    trozos_sospechosos: int = Field(
        default=0, description="Trozos con posibles órdenes al modelo; se excluyen de las respuestas"
    )


class HealthOut(BaseModel):
    estado: str
    ollama: bool
    modelo: str
    modelo_disponible: bool
    trozos_indexados: int


# ---------- Endpoints ----------


@app.get("/health", response_model=HealthOut, tags=["sistema"])
def health() -> HealthOut:
    ollama_ok, model_ok = False, False
    try:
        models = ollama.Client(host=settings.ollama_host, timeout=3).list().models
        ollama_ok = True
        model_ok = any(m.model == settings.llm_model for m in models)
    except (httpx.HTTPError, ConnectionError, ollama.ResponseError):
        pass

    total = sum(ingest_mod.list_documents().values())
    ok = ollama_ok and model_ok and total > 0
    return HealthOut(
        estado="ok" if ok else "degradado",
        ollama=ollama_ok,
        modelo=settings.llm_model,
        modelo_disponible=model_ok,
        trozos_indexados=total,
    )


@app.post("/preguntar", response_model=AnswerOut, tags=["consulta"])
def preguntar(body: QuestionIn) -> AnswerOut:
    try:
        result = rag.ask(body.pregunta, body.k)
    except (httpx.HTTPError, ConnectionError) as exc:
        log.warning("Ollama no responde: %s", exc)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "El modelo (Ollama) no está disponible") from exc
    except ollama.ResponseError as exc:
        log.warning("Error de Ollama: %s", exc)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Error del modelo: {exc.error}") from exc

    return AnswerOut(
        pregunta=result.question,
        respuesta=result.answer,
        encontrado=result.found,
        citas=[
            CitationOut(documento=c.source, pagina=c.page, similitud=c.score, fragmento=c.text)
            for c in result.citations
        ],
        tiempo_s=result.latency_s,
        bloqueada=result.blocked,
    )


class AgentAnswerOut(AnswerOut):
    pasos: int
    herramientas: list[str]


@app.post("/agente", response_model=AgentAnswerOut, tags=["consulta"])
def agente(body: QuestionIn) -> AgentAnswerOut:
    """Como /preguntar, pero con un agente que puede reformular la búsqueda y usar la calculadora de vacaciones."""
    from .agent import run_agent

    try:
        result = run_agent(body.pregunta)
    except (httpx.HTTPError, ConnectionError) as exc:
        log.warning("Ollama no responde: %s", exc)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "El modelo (Ollama) no está disponible") from exc
    except ollama.ResponseError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Error del modelo: {exc.error}") from exc

    return AgentAnswerOut(
        pregunta=result.question,
        respuesta=result.answer,
        encontrado=result.found,
        citas=[
            CitationOut(documento=c.source, pagina=c.page, similitud=c.score, fragmento=c.text)
            for c in result.citations
        ],
        tiempo_s=result.latency_s,
        bloqueada=result.blocked,
        pasos=result.steps,
        herramientas=result.tools_used,
    )


@app.get("/documentos", response_model=list[DocumentOut], tags=["documentos"])
def documentos() -> list[DocumentOut]:
    return [
        DocumentOut(documento=name, trozos=n, base=name in settings.doc_titles)
        for name, n in ingest_mod.list_documents().items()
    ]


def safe_filename(name: str | None) -> str:
    """Nombre seguro: sin rutas, solo caracteres simples y extensión .pdf."""
    stem = Path(name or "").stem
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")[:80]
    if not stem:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Nombre de archivo no válido")
    return f"{stem}.pdf"


@app.post("/documentos", response_model=UploadOut, status_code=status.HTTP_201_CREATED, tags=["documentos"])
def subir_documento(archivo: UploadFile) -> UploadOut:
    if not (archivo.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Solo se admiten archivos PDF")

    data = archivo.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "El PDF supera los 20 MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "El archivo no es un PDF válido")

    name = safe_filename(archivo.filename)
    if name in settings.doc_titles:
        raise HTTPException(status.HTTP_409_CONFLICT, f"{name} es un documento base y no se puede reemplazar")
    path = settings.pdf_dir / name
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    try:
        with _index_lock:
            chunks = ingest_mod.ingest_pdf(path)
    except ValueError as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except Exception as exc:  # PDF corrupto u otro fallo de lectura
        path.unlink(missing_ok=True)
        log.exception("Fallo al indexar %s", name)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "No se pudo leer el PDF") from exc

    suspicious = ingest_mod.suspicious_chunks(name)
    if suspicious:
        log.warning("%s: %d trozos con posibles inyecciones de prompt", name, suspicious)
    return UploadOut(documento=name, trozos=chunks, trozos_sospechosos=suspicious)


@app.delete("/documentos/{nombre}", status_code=status.HTTP_204_NO_CONTENT, tags=["documentos"])
def borrar_documento(nombre: str) -> None:
    if nombre != safe_filename(nombre):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Nombre de archivo no válido")
    if nombre in settings.doc_titles:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Los documentos base no se pueden borrar")
    with _index_lock:
        deleted = ingest_mod.delete_document(nombre)
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Documento no encontrado")
