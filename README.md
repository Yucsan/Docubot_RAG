# DocuBot

Asistente RAG (Retrieval-Augmented Generation) que responde preguntas sobre normativa laboral española
citando **documento y página**. Si la respuesta no está en los documentos, lo dice.

> Prototipo con fines de aprendizaje. No es asesoría legal: los convenios tienen revisiones posteriores
> (por ejemplo, tablas salariales) que pueden no estar incluidas.

## Documentos

- XIX Convenio colectivo estatal de consultoría y tecnologías de la información (BOE-A-2025-7766)
- Estatuto de los Trabajadores, texto consolidado (BOE-A-2015-11430)

## Cómo funciona

1. **Ingesta** (`ingest.py`): lee cada página del PDF, quita cabeceras y pies del BOE y la divide en trozos
   de unos 1000 caracteres, con 150 de solapamiento.
2. **Embeddings** (`embeddings.py`): `intfloat/multilingual-e5-base` en CPU, para dejar la GPU al LLM.
3. **Base vectorial**: Chroma persistente en `data/chroma/` con similitud coseno.
4. **Recuperación y generación** (`rag.py`): recupera los k trozos más similares y se los pasa a un LLM local
   (Ollama, `qwen3.5:9b`). El LLM devuelve un **JSON validado con Pydantic**
   (`encontrado`, `respuesta`, `citas`).
5. **Control de alucinaciones**: solo se aceptan citas a trozos que de verdad se han recuperado.
   Si no hay citas válidas, la respuesta es "No encuentro esa información".

## Uso

Para instalar las dependencias:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
```

Para descargar el modelo:

```powershell
ollama pull qwen3.5:9b
```

Para indexar los PDF:

```powershell
.venv\Scripts\python -m docubot ingest
```

Para hacer una pregunta (`--debug` muestra los trozos recuperados):

```powershell
.venv\Scripts\python -m docubot ask "¿Cuántos días de vacaciones corresponden?" --debug
```

La configuración está en `src/docubot/config.py` y se puede cambiar con variables de entorno `DOCUBOT_*`,
por ejemplo `DOCUBOT_TOP_K=8`.

## Estado

| Fase | Estado |
|---|---|
| 1. Ingesta | ✅ 778 trozos de 2 PDF |
| 2. Consulta con citas | ✅ |
| 3. API FastAPI | pendiente |
| 4. Evaluación (20 preguntas) | pendiente |
| 5. Agente | pendiente |
| 6. Docker + interfaz | pendiente |

### Primeras observaciones (sin evaluación formal)

- Hardware: RTX 3060 Ti de 8 GB. La primera consulta tarda unos 80 s porque carga el modelo en la GPU;
  las siguientes, unos 7–8 s.
- Responde bien a las preguntas sobre vacaciones (distingue el Estatuto del convenio) y sobre el permiso por
  matrimonio, y rechaza correctamente una pregunta sin respuesta en los documentos (el salario del CEO).
- **Fallo detectado:** en la jornada anual y el periodo de prueba, el Estatuto queda por delante del convenio
  en la búsqueda, aunque la respuesta correcta está en el convenio (art. 20: 1.800 h/año; art. 10: periodo
  de prueba). Mejoras candidatas para la fase 4: añadir a cada trozo el título del artículo, búsqueda híbrida
  (BM25 más vectores) y un reranker.
