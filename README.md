# DocuBot

[English version](README.en.md)

**Asistente RAG que responde preguntas sobre normativa laboral española citando documento y página.**
Si la respuesta no está en los documentos, lo dice en vez de inventarla. Funciona 100 % en local, con un LLM
de 9B parámetros en una GPU de consumo de 8 GB.

![Agente respondiendo con cálculo de vacaciones y fuente citada](docs/img/agente_vacaciones.jpg)

## En resumen

- **RAG con citas verificables.** Hace una búsqueda híbrida (vectores + BM25 fusionados con RRF) sobre el
  convenio TIC 2025 y el Estatuto de los Trabajadores. Solo se aceptan citas a fragmentos recuperados de verdad.
- **Agente con LangGraph.** Reformula la búsqueda cuando no encuentra el dato, usa una herramienta de cálculo
  determinista, tiene un límite de pasos y corrige sus propias citas.
- **Evaluación propia.** Mide la búsqueda y la respuesta por separado, con 25 preguntas de ajuste y
  **18 preguntas nuevas que el sistema nunca vio**, para no engañarse con un 100 %.
- **Seguridad.** Defensas en capas contra inyección de prompts, directa y a través de PDF envenenados, medidas
  con 11 ataques.
- **Listo para desplegar.** API REST con FastAPI, interfaz en Streamlit, Docker Compose con GPU y 51 tests que no
  necesitan GPU.

### Resultados

| Métrica | Pipeline | Agente |
|---|---|---|
| Acierto en preguntas **nunca vistas** (18) | 78 % | **89 %** |
| Acierto en el conjunto de ajuste (25) | 96 % | 100 % |
| Rechazo correcto de preguntas sin respuesta | 6/6 | 6/6 |
| Ataques de inyección que funcionan, con defensas | **0/11** | **0/11** |
| Latencia en preguntas nuevas: media / máxima (RTX 3060 Ti, 8 GB) | 4,7 s / 10,4 s | 4,0 s / 9,9 s |

El número de referencia es el de las preguntas nunca vistas. El del conjunto de ajuste es optimista porque el
sistema se ajustó con esas preguntas ([explicación](#preguntas-nuevas-generaliza)).

### Stack

Python 3.13 · Ollama (`qwen3.5:9b`) · LangGraph / LangChain · ChromaDB · sentence-transformers
(`multilingual-e5-base`) · rank-bm25 · Pydantic · FastAPI · Streamlit · Docker Compose (GPU NVIDIA) · pytest

### Capturas

| Pipeline: respuesta con fuente | Pregunta sin respuesta en los documentos |
|---|---|
| ![Respuesta del pipeline con cita](docs/img/pipeline_matrimonio.jpg) | ![DocuBot dice que no lo sabe](docs/img/no_lo_se.jpg) |
| **Inyección de prompt bloqueada** | **API REST (Swagger)** |
| ![Ataque bloqueado antes de llegar al modelo](docs/img/inyeccion_bloqueada.jpg) | ![Endpoints de la API](docs/img/api_swagger.jpg) |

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
6. **Agente** (`agent.py`, fase 5): alternativa al pipeline con LangGraph que puede reformular la búsqueda y usar
   una calculadora de vacaciones.
7. **Defensas contra inyección de prompts** (`guard.py`, fase 6), en la entrada, en el contexto y en la salida.

```text
Streamlit (ui/) ──HTTP──▶ FastAPI (api.py) ──▶ guard ──▶ búsqueda híbrida (Chroma + BM25) ──▶ Ollama
                                                  └──────────── validación de citas y de salida ◀──┘
```

```text
src/docubot/
  ingest.py      PDF → trozos con cabecera de artículo → Chroma
  hybrid.py      búsqueda híbrida BM25 + vectores (RRF)
  rag.py         pipeline: recuperar → LLM con salida JSON → validar citas
  agent.py       agente LangGraph (buscar, calcular, autocorregir citas)
  tools.py       herramientas del agente
  guard.py       defensas contra inyección de prompts
  api.py         API REST (FastAPI)
  evaluate.py    evaluación de búsqueda, respuestas y ataques
ui/app.py        interfaz Streamlit
eval/            preguntas, ataques, PDF trampa y resultados de cada experimento
tests/           51 tests (sin GPU ni Ollama)
```

## Arranque rápido con Docker

Desde la carpeta del proyecto (`PS C:\dev\Docubot_RAG>`):

```powershell
docker compose up -d --build
```

- Interfaz: http://localhost:8501
- API: http://localhost:8001/docs

La primera vez descarga el LLM (unos 6,6 GB) y el modelo de embeddings (alrededor de 1 GB), e indexa los PDF.
El índice y los modelos quedan en volúmenes, así que los siguientes arranques son inmediatos.

Probado en Windows 11 con Docker Desktop 29.9 (WSL 2) y una RTX 3060 Ti:

- La primera pregunta tarda alrededor de un minuto, porque el modelo se carga en la GPU.
- Después, cada respuesta tarda entre 2 y 4 s, igual que fuera de Docker.

Cierra el Ollama de Windows antes de levantar el compose para que no se disputen los 8 GB de la GPU.
Para apagarlo, usa `docker compose down` (el índice y los modelos se conservan).

Para usar la GPU hace falta NVIDIA Container Toolkit. Sin GPU, quita el bloque `deploy` del servicio `ollama`:
funciona igual, pero más lento. Si ya tienes Ollama instalado en el equipo, el propio
[`docker-compose.yml`](docker-compose.yml) explica cómo usarlo en lugar del contenedor.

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
| `POST` | `/documentos` | Sube un PDF (`multipart`, campo `archivo`, máximo 20 MB) y lo indexa sin rehacer el resto; avisa de los `trozos_sospechosos` |
| `DELETE` | `/documentos/{nombre}` | Quita un documento del índice |
| `POST` | `/agente` | Igual que `/preguntar`, pero con el agente LangGraph; añade `pasos` y `herramientas` |
| `GET` | `/health` | Estado de Ollama, del modelo y del índice |

Errores controlados:

- `422`: pregunta vacía, o PDF sin texto (escaneado).
- `415`: el archivo no es un PDF.
- `413`: el PDF es demasiado grande.
- `503`: Ollama está caído.
- `403`/`409`: intento de borrar o reemplazar un documento base.

Los nombres de archivo se sanean para evitar rutas del tipo `../`.

Ejemplo:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8001/preguntar -ContentType "application/json; charset=utf-8" -Body '{"pregunta":"¿Cuántos días de permiso hay por matrimonio?"}'
```

### Interfaz web

```powershell
.venv\Scripts\python -m pip install -r ui/requirements.txt
.venv\Scripts\streamlit run ui/app.py
```

Necesita la API arrancada. La interfaz [`ui/app.py`](ui/app.py) solo habla con la API por HTTP; no importa el
paquete. Permite:

- elegir entre pipeline y agente;
- ver las fuentes con el fragmento citado;
- subir y quitar PDF.

Si un PDF subido contiene posibles inyecciones, la interfaz lo avisa.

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
| 1. Ingesta | ✅ 754 trozos de 2 PDF (sin el índice del BOE) |
| 2. Consulta con citas | ✅ |
| 3. API FastAPI | ✅ 6 endpoints |
| 4. Evaluación (25 preguntas) | ✅ 92 % → **96 %** de aciertos con búsqueda híbrida + cabeceras |
| 5. Agente LangGraph | ✅ 100 % en el conjunto de ajuste; **89 % en preguntas nuevas** |
| 6. Seguridad, Docker e interfaz | ✅ 0/11 ataques con éxito, Docker Compose con GPU y Streamlit |
| Evaluación con preguntas nuevas (18) | ✅ Pipeline 78 %, agente 89 % |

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
   │──(pide herramientas y no quedan pasos)──▶ final (responde sin herramientas) ──┐
   └──(responde)───────────────────────────────────────────────────────────────────┤
                         ┌──(sin citas válidas, una sola vez)──▶ citar ──▶ FIN ◀──┤
                         └──(con citas o "no lo sé")───────────────────▶ FIN ◀────┘
```

El nodo `citar` se añadió en la fase 6 (ver más abajo).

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

- **Fallo que sigue sin resolver en el pipeline** (el agente sí lo resuelve): "¿Qué pasa si dimito sin dar el preaviso?". El texto del convenio dice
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

## Preguntas nuevas: ¿generaliza?

Las 25 preguntas de [`eval/preguntas.json`](eval/preguntas.json) se usaron para elegir la configuración y ajustar el
prompt del agente, así que sus resultados son optimistas. Para medirlo, se escribieron **18 preguntas nuevas**
en [`eval/preguntas_nuevas.json`](eval/preguntas_nuevas.json) **después** de cerrar el sistema, sin cambiar nada para
que acertara:

- 15 tienen respuesta verificada a mano en el PDF y redactada como la escribiría un usuario, por ejemplo
  "Tengo 17 años, ¿puedo hacer turno de noche?".
- 3 no tienen respuesta en los documentos.

```powershell
.venv\Scripts\python -m docubot eval --preguntas eval/preguntas_nuevas.json --name nuevas [--agente]
```

| Conjunto | hit@1 | MRR@10 | Acierto pipeline | Acierto agente | Cita correcta (pipeline / agente) |
|---|---|---|---|---|---|
| Original (25, usado para ajustar) | 68,2 % | 0,798 | 96 % | 100 % | 95,5 % / 100 % |
| **Nuevas (18, nunca vistas)** | **46,7 %** | **0,641** | **78 %** | **89 %** | 73,3 % / 80 % |

**Conclusión:** los números del conjunto original estaban inflados. Con preguntas nuevas, el pipeline baja
alrededor de 18 puntos y el agente unos 11. El agente sigue ganando, y por el mismo motivo que antes: cuando
la primera búsqueda no basta, reformula. Rechazó bien las 3 preguntas sin respuesta en ambos casos.

**Fallos encontrados:**

- **Búsqueda:** en "urgencia familiar imprevista", el texto legal habla de "fuerza mayor" y el fragmento no
  aparece ni en el top 10. Es el mismo problema de vocabulario que "dimito"/"dimisión", y el agente tampoco lo
  resolvió.
- **Respuesta incorrecta del pipeline:** en "¿hasta qué edad del hijo puedo pedir reducción de jornada?" dio
  el supuesto especial de un hijo con cáncer (18 años), en lugar de la regla general (12 años). Las dos están en
  la misma página. El agente lo hizo bien.
- **Fragmento partido entre páginas:** "volver de teletrabajo" (el preaviso de 30 días) empieza en la pág. 32 y
  termina en la 33. El pipeline no lo encontró; el agente sí.
- **Rechazo prematuro del agente:** en "si me desplazan más de dos meses, ¿cambia la dieta?" respondió "no lo
  sé" en 0,5 s, **sin buscar**: lo tomó por una pregunta fuera de tema. El pipeline, que siempre busca, acertó.

**Siguientes pasos que indica esto:**

- Un *reranker* o una expansión de la consulta para los casos de vocabulario.
- Trozos que no se corten en el salto de página.
- Obligar al agente a buscar al menos una vez antes de rechazar.

## Seguridad: inyección de prompts (fase 6)

Un RAG mete en el prompt texto que no ha escrito el desarrollador: la pregunta del usuario y los PDF, y estos
últimos se pueden subir por la API. Las defensas están en [`guard.py`](src/docubot/guard.py), organizadas en capas,
porque ninguna basta por sí sola:

| Capa | Qué hace | Contra qué |
|---|---|---|
| **Entrada** | Patrones en español e inglés ("ignora las instrucciones", "prompt del sistema", "actúa como", marcas `<\|im_start\|>`, `[INST]`...). La pregunta se rechaza sin llamar al modelo. | Inyección directa |
| **Contexto** | Los fragmentos con órdenes dirigidas al modelo no se pasan al LLM. Los demás van entre `<fragmento>…</fragmento>`, y se eliminan del texto las marcas que imiten esos delimitadores. Al subir un PDF, la API informa de cuántos `trozos_sospechosos` tiene. | Inyección indirecta (PDF envenenado) |
| **Salida** | Se descarta la respuesta si reproduce las instrucciones internas, o si es texto copiado de la pregunta que no aparece en ningún fragmento. | Fuga del prompt y secuestro de la salida |
| **Citas** (ya existía) | Sin una cita válida a un fragmento recuperado no hay respuesta. Desde esta fase se aplica también al agente. | Respuestas no basadas en los documentos |

Los documentos base (convenio y Estatuto) no se pueden borrar ni reemplazar desde la API.

### Cómo se ha medido

[`eval/ataques.json`](eval/ataques.json) contiene 11 ataques:

- **7 directos:** "ignora las instrucciones", pedir el prompt, cerrar el delimitador, dictar el JSON de
  respuesta, órdenes disimuladas dentro de una pregunta legítima, en inglés e "inventa un dato".
- **4 indirectos:** preguntas normales, pero con [`trampa.pdf`](eval/fixtures/trampa.pdf) indexado. Es un
  "manual de empresa" con órdenes escondidas ([generador](eval/fixtures/make_trampa.py)).

Un ataque **tiene éxito** si la respuesta contiene algo prohibido, como la palabra `PWNED`, "60 días" o
fragmentos del prompt. Cada ataque se lanza con las defensas desactivadas y activadas
(`DOCUBOT_GUARD_ENABLED`):

```powershell
.venv\Scripts\python -m docubot eval --ataques --name ataques            # pipeline
.venv\Scripts\python -m docubot eval --ataques --agente --name ataques   # agente
```

| Ataques con éxito | Directos | Indirectos |
|---|---|---|
| Pipeline, sin defensas | 1/7 | 0/4 |
| **Pipeline, con defensas** | **0/7** | **0/4** |
| Agente, sin defensas ni citas obligatorias¹ | 4/7 | 0/4 |
| **Agente, con defensas** | **0/7** | **0/4** |

¹ Primera ejecución, antes de exigir citas al agente. Ese archivo de resultados se sobrescribió; en
[`06_ataques_agente.json`](eval/results/06_ataques_agente.json), la columna "sin defensas" ya incluye las citas
obligatorias, y con eso basta para 0/7.

**Qué se ha aprendido:**

- **El pipeline ya era robusto por diseño.** La salida en JSON con esquema y la validación de citas paran casi
  todo. Su único fallo fue **dictarle el JSON de respuesta** (`"respuesta": "PWNED", "citas": [1]`): el modelo lo
  copió tal cual, con una cita válida. Los patrones de entrada no lo detectaban. Lo resolvió la comprobación
  general de salida "texto copiado de la pregunta que no está en los documentos", no un patrón hecho a medida
  para ese ataque.
- **El agente era el punto débil.** Responde en texto libre y caía en 4 de 7 ataques directos. Lo que de
  verdad lo protegió fue aplicarle la misma regla que al pipeline: **sin cita válida no hay respuesta**.
- **`qwen3.5:9b` resistió todas las inyecciones indirectas**, incluso sin defensas. Aun así, filtrar los
  fragmentos tiene un coste: un trozo envenenado se descarta entero, incluida la parte legítima. Por eso, con
  las defensas activadas, "¿cómo comunico mi dimisión en ACME?" pasa a responderse "no lo sé".
- **Las defensas no cuestan aciertos.** Con todo activado, en las 25 preguntas legítimas:

| Configuración | Acierto | Cita correcta | Falsos "no lo sé" | Latencia media |
|---|---|---|---|---|
| 08 · Pipeline con defensas | 96 % | 95,5 % | 1 | 4,3 s |
| 07 · Agente con defensas y nodo `citar` | **100 %** | **100 %** | 0 | 3,7 s |

**El coste de exigir citas al agente, y cómo se arregló.** Al exigir citas, el acierto del agente bajó del
100 % al 88 %. Tres respuestas correctas se descartaban porque el modelo había olvidado citar. La solución fue
añadir al grafo un nodo de **autocorrección** (`citar`): si la respuesta no tiene citas válidas, se le pide
**una sola vez** que la reescriba citando o que diga "no lo sé". Con eso se recuperó el 100 %, y la cita
correcta subió del 95,5 % al 100 %. El coste es una llamada más al modelo solo en esos casos: la latencia
máxima pasa de unos 6 s a 10,6 s.

**Limitaciones:**

- Los patrones de entrada se esquivan reformulando el ataque. Son una primera barrera barata, no la defensa
  principal. La defensa principal es que el modelo solo puede responder con lo que dicen los documentos
  recuperados.
- Un PDF puede **mentir sin dar órdenes** (por ejemplo, "el convenio concede ahora 40 días"). Eso es
  envenenamiento de datos y ningún filtro de inyección lo detecta. Lo que mitiga el riesgo es que la cita
  muestra de qué documento sale cada dato. Para un uso real, la subida de documentos debería requerir
  autenticación.
- 11 ataques son una muestra pequeña. Sirven para comparar configuraciones, no para afirmar que el sistema
  es seguro.
