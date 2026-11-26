# API de DocuBot. El LLM corre en el servicio "ollama" (ver docker-compose.yml).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    DOCUBOT_API_HOST=0.0.0.0

WORKDIR /app

# PyTorch solo CPU: los embeddings corren en CPU y la imagen pasa de ~6 GB a ~1,5 GB.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/pdfs ./data/pdfs
COPY eval ./eval
# Instalación editable: config.py localiza data/ y eval/ relativos al código.
RUN pip install --no-deps -e .

# Los volúmenes con nombre heredan el propietario de estas carpetas al crearse: así el usuario no root puede escribir.
RUN useradd --create-home docubot \
    && mkdir -p /app/data/chroma /cache/huggingface \
    && chown -R docubot /app/data /cache
USER docubot

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import httpx; httpx.get('http://127.0.0.1:8001/health', timeout=4).raise_for_status()"

# Indexa los PDF la primera vez (el índice vive en un volumen) y arranca la API.
CMD ["sh", "-c", "python -m docubot ingest --si-vacio && python -m docubot serve"]
