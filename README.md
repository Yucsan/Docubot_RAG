# DocuBot

Asistente RAG (Retrieval-Augmented Generation) que responde preguntas sobre normativa laboral española
citando **documento y página**. Si la respuesta no está en los documentos, lo dice.

> Prototipo con fines de aprendizaje. No es asesoría legal: los convenios tienen revisiones posteriores
> (por ejemplo, tablas salariales) que pueden no estar incluidas.

## Documentos

- XIX Convenio colectivo estatal de consultoría y tecnologías de la información (BOE-A-2025-7766)
- Estatuto de los Trabajadores, texto consolidado (BOE-A-2015-11430)

## Cómo funciona

1. **Ingesta** (`ingest.py`): lee cada página del PDF, quita cabeceras y pies del BOE y descarta el índice.
   Después divide el texto en trozos de unos 1000 caracteres, con 150 de solapamiento, y antepone a cada trozo
   el documento y el artículo al que pertenece.
2. **Embeddings** (`embeddings.py`): `intfloat/multilingual-e5-base` en CPU, para dejar la GPU al LLM.
3. **Base vectorial**: Chroma persistente en `data/chroma/` con similitud coseno.
4. **Recuperación y generación** (`rag.py`, `hybrid.py`): la búsqueda es híbrida. Combina la similitud por
   vectores con BM25 (palabras clave) mediante *Reciprocal Rank Fusion*. Los k mejores trozos se pasan a un LLM local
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

### API REST

Para arrancar la API:

```powershell
.venv\Scripts\python -m docubot serve
```

La documentación interactiva queda en http://localhost:8001/docs.

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/preguntar` | `{"pregunta": "...", "k": 5}` → respuesta, `encontrado`, citas (documento, página, similitud, fragmento) y tiempo |
| `GET` | `/documentos` | Documentos indexados y número de trozos de cada uno |
| `POST` | `/documentos` | Sube un PDF (`multipart`, campo `archivo`, máximo 20 MB) y lo indexa sin rehacer el resto |
| `POST` | `/agente` | Igual que `/preguntar`, pero con el agente LangGraph; añade `pasos` y `herramientas` |
| `GET` | `/health` | Estado de Ollama, del modelo y del índice |

Errores controlados:

- `422`: pregunta vacía, o PDF sin texto (escaneado).
- `415`: el archivo no es un PDF.
- `413`: el PDF es demasiado grande.
- `503`: Ollama está caído.

Los nombres de archivo se sanean para evitar rutas del tipo `../`.

Ejemplo:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8001/preguntar -ContentType "application/json; charset=utf-8" -Body '{"pregunta":"¿Cuántos días de permiso hay por matrimonio?"}'
```

### Tests

```powershell
.venv\Scripts\python -m pytest
```

Los tests de la API sustituyen Ollama y Chroma, así que funcionan sin GPU ni índice.

La configuración está en `src/docubot/config.py` y se puede cambiar con variables de entorno `DOCUBOT_*`,
por ejemplo `DOCUBOT_TOP_K=8`.

## Estado

| Fase | Estado |
|---|---|
| 1. Ingesta | ✅ 778 trozos de 2 PDF |
| 2. Consulta con citas | ✅ |
| 3. API FastAPI | ✅ 4 endpoints y 12 tests |
| 4. Evaluación (25 preguntas) | ✅ 92 % → **96 %** de aciertos con búsqueda híbrida + cabeceras |
| 5. Agente LangGraph | ✅ 100 % en el conjunto de evaluación, 0 falsos "no lo sé" (ver limitaciones) |
| 6. Docker + interfaz | pendiente |

## Evaluación (fase 4)

El conjunto de evaluación está en [`eval/preguntas.json`](eval/preguntas.json): **25 preguntas**. Hay 22 con
respuesta conocida, verificada a mano en el PDF con su página, y 3 sin respuesta en los documentos (el salario
del CEO, una empresa de Sevilla y una pregunta fuera de tema).

```powershell
.venv\Scripts\python -m docubot eval --name mi_prueba                   # completa (~2 min)
.venv\Scripts\python -m docubot eval --name mi_prueba --retrieval-only  # solo búsqueda, sin LLM (~10 s)
```

Se miden dos cosas por separado:

- **Búsqueda** (sin LLM): `hit@1` y `hit@5` indican si una página correcta sale en primera posición o entre
  las 5 primeras. `MRR@10` es la media de 1/posición de la primera página correcta.
- **Respuesta completa:**
  - *Acierto*: la respuesta contiene el dato clave (por ejemplo, "1.800"). Para las preguntas sin respuesta,
    debe responder que no lo sabe.
  - *Cita correcta*: al menos una cita apunta a una página esperada.
  - *Falsos "no lo sé"*: preguntas con respuesta en los documentos a las que respondió que no lo sabía.
  - *Latencia*.

### Resultados

Modelo `qwen3.5:9b` (Ollama, RTX 3060 Ti de 8 GB), embeddings `multilingual-e5-base`, trozos de
1000 caracteres y top-k = 5. Los resultados de cada prueba están en [`eval/results/`](eval/results/).

| Configuración | hit@1 | hit@5 | MRR@10 | **Acierto** | Cita correcta | Rechazo correcto | Latencia media |
|---|---|---|---|---|---|---|---|
| 01 · Vectores (línea base) | 63,6 % | 90,9 % | 0,747 | 92 % | 90,9 % | 3/3 | 4,7 s |
| 02 · Vectores + cabeceras | 54,5 % | 95,5 % | 0,713 | 92 % | 81,8 % | 3/3 | 4,5 s |
| 03 · Híbrida (BM25 + vectores) | 68,2 % | 90,9 % | 0,779 | 92 % | 90,9 % | 3/3 | 4,4 s |
| **04 · Híbrida + cabeceras** ✅ | **68,2 %** | **95,5 %** | **0,798** | **96 %** | **95,5 %** | 3/3 | 4,5 s |

**Configuración elegida (la que viene por defecto): búsqueda híbrida + cabeceras de artículo.**

### Qué se ha aprendido

- **Los fallos venían de la búsqueda, no del LLM.** En la línea base, las dos preguntas falladas
  ("jornada máxima anual" y "dimitir sin preaviso") tenían el trozo correcto en las posiciones 7 y 8, fuera
  del top 5. El modelo nunca se inventó una respuesta: cuando no tenía el dato, dijo que no lo sabía.
- **Cabeceras de artículo** (`[Convenio TIC · Artículo 20. Jornada laboral.]` delante de cada trozo):
  - Con búsqueda solo por vectores **empeoran** la primera posición (hit@1 del 64 % al 55 %), porque todos los
    trozos de un mismo artículo se parecen más entre sí.
  - Combinadas con BM25 **suman**: el título aporta palabras clave exactas ("Jornada", "Dimisión", "Permisos").
- **Fallo propio encontrado gracias a la evaluación:** al principio, la cabecera solo recogía el artículo con
  el que empezaba el trozo. Si el art. 22 "Permisos" empezaba a mitad de un trozo, este quedaba etiquetado como
  "Art. 21 Vacaciones". Ahora la cabecera incluye todos los artículos que aparecen en el trozo.
- **La búsqueda híbrida (RRF)** arregla la "jornada máxima anual": BM25 encuentra "1.800 horas anuales"
  por la palabra "anual", que los embeddings no destacaban.
- **También se eliminan los trozos del índice del Estatuto** (las líneas con "......"), que se colaban en los
  resultados.

## Agente con LangGraph (fase 5)

El pipeline de las fases 1–4 siempre hace lo mismo: busca una vez y responde. El agente ([`agent.py`](src/docubot/agent.py))
decide en cada paso qué hacer:

```text
agente ──(pide herramientas y quedan pasos)──▶ herramientas ──▶ agente
   │──(pide herramientas y no quedan pasos)──▶ final (responde sin herramientas) ──▶ FIN
   └──(responde)──▶ FIN
```

Tiene dos herramientas ([`tools.py`](src/docubot/tools.py)):

- **`buscar_documentos`**: la misma búsqueda híbrida. El agente puede **reformular la consulta** y buscar
  otra vez, por ejemplo usando el término legal "dimisión" en lugar de "dimito".
- **`calcular_vacaciones_proporcionales`**: un cálculo exacto y determinista, con años bisiestos y validación
  de fechas, para que el LLM no haga cuentas de cabeza.

**Límite de pasos:** se permiten como máximo 4 llamadas al modelo. Al llegar al límite, el nodo `final` le
obliga a responder sin herramientas. LangGraph tiene además su propio límite de recursión como seguridad.

**Citas:** el agente cita con etiquetas `[archivo.pdf p.N]`, y solo se aceptan si corresponden a fragmentos
recuperados de verdad en esa conversación.

```powershell
.venv\Scripts\python -m docubot agente "Empecé el 1 de septiembre de 2026, ¿cuántos días de vacaciones me tocan?"
.venv\Scripts\python -m docubot eval --name agente --agente
```

También está disponible en la API: `POST /agente` devuelve lo mismo que `/preguntar`, más los `pasos` y las
`herramientas` usadas.

### Pipeline frente a agente

| Configuración | **Acierto** | Cita correcta | Falsos "no lo sé" | Rechazo correcto | Latencia media |
|---|---|---|---|---|---|
| 04 · Pipeline (híbrida + cabeceras) | 96 % | 95,5 % | 1 | 3/3 | 4,5 s |
| **05 · Agente LangGraph** | **100 %** | 95,5 % | **0** | 3/3 | 3,3 s |

- El agente **resuelve "dimitir sin preaviso"**, la única pregunta que fallaba en todas las configuraciones
  anteriores. Al formular él mismo la consulta de búsqueda, usa los términos del convenio.
- **Rechaza sin buscar** lo que está fuera de tema (0,5 s), y aun así no rechazó ninguna pregunta que tuviera
  respuesta.
- Es **más rápido de media**. Responde en texto libre en lugar de JSON con esquema, y la mayoría de preguntas
  se resuelven con una sola búsqueda.

**Revisión manual** (la comprobación por palabras clave no detecta datos inventados ni imprecisiones):

- **Corregido con el prompt:** en las primeras pruebas, el agente atribuía al Estatuto un "preaviso de 15
  días para la dimisión" que no existe; ese dato venía del artículo sobre el despido objetivo. Se añadió al
  prompt "no atribuyas a un documento lo que dice otro" y desapareció.
- **Imprecisión pendiente:** sobre la antigüedad dice que "no es absorbible" como regla general. En el
  convenio, eso solo se aplica a las empresas que ya pagaban un porcentaje mayor.
- **Citas inconsistentes:** en los cálculos de vacaciones, unas veces cita la fuente de los 23 días y otras
  no, aunque el prompt lo pide. Ocurre lo mismo en la pregunta del descanso semanal.
- **Riesgo de sobreajuste:** el prompt del agente se ajustó viendo algunas preguntas del propio conjunto de
  evaluación (la de la dimisión). El 100 % hay que tomarlo con cautela: la siguiente prueba sería un conjunto de
  preguntas nuevas que no se haya visto antes.

### Limitaciones y siguientes pasos

- **Fallo que sigue sin resolver:** "¿Qué pasa si dimito sin dar el preaviso?". El texto del convenio dice
  "dimisión" y "no se realizase este preaviso". Ni los embeddings ni BM25 relacionan "dimito" con "dimisión"
  lo bastante como para que el trozo llegue al top 5. Mejoras candidatas: un *reranker* (cross-encoder),
  reformular la pregunta con el LLM antes de buscar, o *stemming* en BM25.
- **25 preguntas son pocas:** cada una vale 4 puntos, así que la diferencia entre el 92 % y el 96 % es una
  sola pregunta. Las métricas de búsqueda (MRR) son más estables y confirman la mejora.
- **El acierto se comprueba por palabras clave.** Es reproducible, pero no valora si la respuesta está
  completa. Un siguiente paso sería usar un LLM como juez.
- **Reproducir las configuraciones 01–03** requiere volver a indexar con esa configuración. Por ejemplo:
  `DOCUBOT_CHUNK_HEADERS=false`, `DOCUBOT_RETRIEVAL_MODE=vector` y `DOCUBOT_COLLECTION=base`. Cada colección
  se guarda por separado en Chroma.
- **La primera consulta tarda unos 15–80 s** mientras Ollama carga el modelo en la GPU.
