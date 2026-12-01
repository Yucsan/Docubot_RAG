# DocuBot

[Versión en español](README.md)

**RAG assistant that answers questions about Spanish labour law, citing document and page.**
If the answer is not in the documents, it is designed to say so instead of making one up. It runs fully locally, with a 9B-parameter LLM on an 8 GB consumer GPU.

![Agent calculating holiday days and citing its source](docs/img/agente_vacaciones.jpg)

## Overview

- **RAG with verifiable citations.** Hybrid search (vectors + BM25, merged with RRF) over the 2025 collective agreement for the Spanish IT sector and the Workers' Statute. Only citations to fragments that were actually retrieved are accepted.
- **LangGraph agent.** Rewrites the search when it cannot find the data, uses a deterministic calculation tool, has a step limit and corrects its own citations.
- **Custom evaluation.** Measures retrieval and answers separately, with 25 tuning questions and **18 new questions** written after the system was closed.
- **Security.** Layered defences against prompt injection, both direct and through poisoned PDFs, measured with 11 attacks.
- **Deployment and tests.** FastAPI REST API, Streamlit interface, Docker Compose with GPU and 51 tests that need neither a GPU nor Ollama.

### Results

| Metric | Pipeline | Agent |
|---|---|---|
| Accuracy on **unseen** questions (18) | 78% | **89%** |
| Correct citation on unseen questions (15 with an answer) | 73.3% | 80% |
| Accuracy on the tuning set (25) | 96% | 100% |
| Correct refusal of unanswerable questions, both sets | 6/6 | 6/6 |
| Successful injection attacks, defences on | **0/11** | **0/11** |
| Latency on unseen questions: mean / max (RTX 3060 Ti, 8 GB) | 4.7 s / 10.4 s | 4.0 s / 9.9 s |

The reference figure is the one on unseen questions. The tuning-set figure is optimistic, because the system was adjusted using those questions ([details](#unseen-questions-does-it-generalise)).

### Stack

Python 3.13 · Ollama (`qwen3.5:9b`) · LangGraph / LangChain · ChromaDB · sentence-transformers (`multilingual-e5-base`) · rank-bm25 · Pydantic · FastAPI · Streamlit · Docker Compose (NVIDIA GPU) · pytest

### Screenshots

The documents, interface and API fields are in Spanish.

| Pipeline: answer with source | Question with no answer in the documents |
|---|---|
| ![Pipeline answer with a citation](docs/img/pipeline_matrimonio.jpg) | ![DocuBot says it does not know](docs/img/no_lo_se.jpg) |
| **Prompt injection blocked** | **REST API (Swagger)** |
| ![Attack blocked before reaching the model](docs/img/inyeccion_bloqueada.jpg) | ![API endpoints](docs/img/api_swagger.jpg) |

> Learning prototype. Not legal advice: the agreements have later revisions (for example, salary tables) that may not be included.

## Documents

- 19th national collective agreement for consultancy and information technology (BOE-A-2025-7766)
- Workers' Statute, consolidated text (BOE-A-2015-11430)

## How it works

1. **Ingestion** (`ingest.py`): reads each PDF page, removes the official gazette (BOE) headers and footers and drops the table of contents. It then splits the text into chunks of about 1,000 characters with a 150-character overlap, and prefixes each chunk with its document and article.
2. **Embeddings** (`embeddings.py`): `intfloat/multilingual-e5-base` on CPU, leaving the GPU to the LLM.
3. **Vector store**: persistent Chroma in `data/chroma/`, with cosine similarity.
4. **Retrieval and generation** (`rag.py`, `hybrid.py`): vector similarity and BM25 (keywords) are combined with Reciprocal Rank Fusion. The top k chunks go to a local LLM, which returns **JSON validated with Pydantic** (`encontrado`, `respuesta`, `citas`: found, answer, citations).
5. **Hallucination control**: only citations to chunks that were actually retrieved are accepted. Without a valid citation, the answer is "No encuentro esa información" ("I cannot find that information").
6. **Agent** (`agent.py`): LangGraph alternative to the pipeline that can rewrite the search and use a holiday calculator.
7. **Prompt-injection defences** (`guard.py`): on input, context and output.

```text
Streamlit (ui/) ──HTTP──▶ FastAPI (api.py) ──▶ guard ──▶ hybrid search (Chroma + BM25) ──▶ Ollama
                                                  └──────── citation and output validation ◀──┘
```

```text
src/docubot/
  ingest.py      PDF → chunks with article header → Chroma
  hybrid.py      hybrid search, BM25 + vectors (RRF)
  rag.py         pipeline: retrieve → LLM with JSON output → validate citations
  agent.py       LangGraph agent (search, calculate, self-correct citations)
  tools.py       agent tools
  guard.py       prompt-injection defences
  api.py         REST API (FastAPI)
  evaluate.py    evaluation of retrieval, answers and attacks
ui/app.py        Streamlit interface
eval/            questions, attacks, poisoned PDF and results of each experiment
tests/           51 tests (no GPU or Ollama)
```

## Quick start with Docker

From the project folder:

```powershell
docker compose up -d --build
```

- Interface: http://localhost:8501
- API: http://localhost:8001/docs

The first run downloads the LLM (about 6.6 GB) and the embedding model (about 1 GB), and indexes the PDFs. The index and models are kept in volumes, so later starts do not repeat this.

Tested on Windows 11 with Docker Desktop 29.9 (WSL 2) and an RTX 3060 Ti. The first question takes about a minute while the model loads into the GPU.

Close Ollama on Windows before starting Compose, so that they do not compete for the 8 GB of GPU memory. To stop it, run `docker compose down` (the index and models are kept).

Using the GPU requires NVIDIA Container Toolkit. Without a GPU, remove the `deploy` block from the `ollama` service: it works, but more slowly. If you already have Ollama installed, [`docker-compose.yml`](docker-compose.yml) explains (in Spanish) how to use it instead of the container.

## Usage without Docker

Install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
```

Download the model and index the PDFs:

```powershell
ollama pull qwen3.5:9b
.venv\Scripts\python -m docubot ingest
```

Ask a question (`--debug` shows the retrieved chunks):

```powershell
.venv\Scripts\python -m docubot ask "¿Cuántos días de vacaciones corresponden?" --debug
```

### REST API

```powershell
.venv\Scripts\python -m docubot serve
```

Interactive documentation is at http://localhost:8001/docs.

| Method | Path | Description |
|---|---|---|
| `POST` | `/preguntar` | Ask: `{"pregunta": "...", "k": 5}` → answer, `encontrado`, citations (document, page, similarity, fragment) and time |
| `POST` | `/agente` | Same as `/preguntar` with the LangGraph agent; adds `pasos` (steps) and `herramientas` (tools used) |
| `GET` | `/documentos` | Indexed documents and number of chunks in each |
| `POST` | `/documentos` | Uploads a PDF (`multipart`, field `archivo`, 20 MB maximum) and indexes it without rebuilding the rest; reports `trozos_sospechosos` (suspicious chunks) |
| `DELETE` | `/documentos/{nombre}` | Removes a document from the index |
| `GET` | `/health` | Status of Ollama, the model and the index |

Handled errors:

- `422`: empty question, or PDF without text (scanned).
- `415`: the file is not a PDF.
- `413`: the PDF is too large.
- `503`: Ollama is down.
- `403`/`409`: attempt to delete or replace a base document.

File names are sanitised to prevent `../` paths.

Example:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8001/preguntar -ContentType "application/json; charset=utf-8" -Body '{"pregunta":"¿Cuántos días de permiso hay por matrimonio?"}'
```

### Web interface

```powershell
.venv\Scripts\python -m pip install -r ui/requirements.txt
.venv\Scripts\streamlit run ui/app.py
```

It needs the API running and talks to it only over HTTP. It lets you choose between pipeline and agent, see the cited fragments, and upload or remove PDFs. It warns you if an uploaded PDF contains possible injections.

### Tests

```powershell
.venv\Scripts\python -m pytest
```

The API tests replace Ollama and Chroma, so they run without a GPU or an index. Settings are in `src/docubot/config.py` and can be changed with `DOCUBOT_*` environment variables, for example `DOCUBOT_TOP_K=8`.

## Evaluation

[`eval/preguntas.json`](eval/preguntas.json) has **25 questions**: 22 with a known answer, checked by hand in the PDF with its page, and 3 with no answer in the documents.

```powershell
.venv\Scripts\python -m docubot eval --name my_test                   # full (~2 min)
.venv\Scripts\python -m docubot eval --name my_test --retrieval-only  # retrieval only, no LLM (~10 s)
```

- **Retrieval** (no LLM): `hit@1` and `hit@5` show whether a correct page is first or in the top 5. `MRR@10` is the mean of 1/position of the first correct page.
- **Full answer**: *accuracy* (the answer contains the key fact, or refuses if there is no answer), *correct citation* (at least one citation points to an expected page), *false "I don't know"* (it refused a question that has an answer) and *latency*.

All results are in [`eval/results/`](eval/results/). Settings: 1,000-character chunks, top-k = 5, RTX 3060 Ti 8 GB.

| Configuration | hit@1 | hit@5 | MRR@10 | **Accuracy** | Correct citation | Correct refusal | Mean latency |
|---|---|---|---|---|---|---|---|
| 01 · Vectors (baseline) | 63.6% | 90.9% | 0.747 | 92% | 90.9% | 3/3 | 4.7 s |
| 02 · Vectors + headers | 54.5% | 95.5% | 0.713 | 92% | 81.8% | 3/3 | 4.5 s |
| 03 · Hybrid (BM25 + vectors) | 68.2% | 90.9% | 0.779 | 92% | 90.9% | 3/3 | 4.4 s |
| **04 · Hybrid + headers** (default) | **68.2%** | **95.5%** | **0.798** | **96%** | **95.5%** | 3/3 | 4.5 s |

### What I learned

- **The failures came from retrieval, not from the LLM.** In the baseline, the two failed questions had the right chunk in positions 7 and 8, outside the top 5. The model said it did not know instead of inventing an answer.
- **Article headers** make hit@1 worse with vector search alone (64% to 55%), because chunks from the same article become more alike. Combined with BM25 they help: the title adds exact keywords.
- **The evaluation exposed a bug of mine.** The header only recorded the article at the start of the chunk, so an article starting halfway through was labelled as the previous one. It now includes every article in the chunk.
- **Hybrid search** fixes "maximum annual working time": BM25 finds "1.800 horas anuales" through a keyword that the embeddings did not highlight.
- Table-of-contents chunks were polluting the results and are now removed.

## LangGraph agent

The pipeline always searches once and answers. The agent ([`agent.py`](src/docubot/agent.py)) decides at each step:

```text
agent ──(requests tools, steps left)──▶ tools ──▶ agent
  │──(requests tools, no steps left)──▶ final (answers without tools) ──┐
  └──(answers)──────────────────────────────────────────────────────────┤
                  ┌──(no valid citations, once only)──▶ cite ──▶ END ◀──┤
                  └──(citations or "I don't know")─────────────▶ END ◀──┘
```

It has two tools ([`tools.py`](src/docubot/tools.py)):

- **`buscar_documentos`** (search documents): the same hybrid search. The agent can **rewrite the query** and search again, for example with the legal term "dimisión" instead of "dimito".
- **`calcular_vacaciones_proporcionales`** (pro-rata holidays): an exact, deterministic calculation with leap years and date validation, so that the LLM does no mental arithmetic.

**Step limit:** at most 4 model calls before the `final` node forces an answer without tools. The `citar` (cite) node can add one correction call.

**Citations:** only `[file.pdf p.N]` labels matching fragments retrieved in that conversation are accepted.

```powershell
.venv\Scripts\python -m docubot agente "Empecé el 1 de septiembre de 2026, ¿cuántos días de vacaciones me tocan?"
.venv\Scripts\python -m docubot eval --name agent --agente
```

### Pipeline vs agent (tuning set, before the security phase)

| Configuration | **Accuracy** | Correct citation | False "I don't know" | Correct refusal | Mean latency |
|---|---|---|---|---|---|
| 04 · Pipeline (hybrid + headers) | 96% | 95.5% | 1 | 3/3 | 4.5 s |
| **05 · LangGraph agent** | **100%** | 95.5% | **0** | 3/3 | 3.3 s |

- The agent solves "resigning without notice", which every earlier configuration failed, because it writes the query using the agreement's terms.
- It refuses off-topic questions without searching (0.5 s). In this set, it did not refuse any question that had an answer.
- It is faster on average: free text instead of schema-bound JSON, and usually a single search.

**Manual review**, because keyword checks do not catch invented or imprecise data:

- **Fixed through the prompt:** early versions attributed to the Statute a 15-day resignation notice that came from the article on objective dismissal.
- **Pending:** it states that seniority pay "cannot be absorbed" as a general rule, when the agreement applies this only to companies that already paid a higher percentage.
- **Inconsistent citations** were seen in holiday calculations and the weekly rest question.
- **Overfitting risk:** the prompt was adjusted after seeing some evaluation questions, which is why the new set below exists.

### Limitations

- The pipeline still fails "¿Qué pasa si dimito sin dar el preaviso?": neither embeddings nor BM25 relate "dimito" to "dimisión" closely enough. Candidate improvements: a reranker, LLM query rewriting or BM25 stemming.
- **25 questions are few:** each is worth 4 points, so 92% vs 96% is a single question.
- **Accuracy is checked by keywords:** reproducible, but it does not judge completeness. An LLM judge would be a next step.
- **Reproducing configurations 01–03** requires re-indexing with those settings, for example `DOCUBOT_CHUNK_HEADERS=false`, `DOCUBOT_RETRIEVAL_MODE=vector` and `DOCUBOT_COLLECTION=base`. Each collection is stored separately.
- The first query takes about 15–80 s while Ollama loads the model into the GPU.

## Unseen questions: does it generalise?

The 25 original questions were used to choose the configuration and adjust the agent's prompt, so their results are optimistic. **18 new questions** ([`eval/preguntas_nuevas.json`](eval/preguntas_nuevas.json)) were written **after** closing the system, and nothing was changed to make it pass: 15 have an answer checked by hand and are worded as a user would write them, and 3 have no answer in the documents.

```powershell
.venv\Scripts\python -m docubot eval --preguntas eval/preguntas_nuevas.json --name new          # pipeline
.venv\Scripts\python -m docubot eval --preguntas eval/preguntas_nuevas.json --name new --agente # agent
```

| Set | hit@1 | MRR@10 | Pipeline accuracy | Agent accuracy | Correct citation (pipeline / agent) |
|---|---|---|---|---|---|
| Original (25, used for tuning) | 68.2% | 0.798 | 96% | 100% | 95.5% / 100% |
| **New (18, unseen)** | **46.7%** | **0.641** | **78%** | **89%** | 73.3% / 80% |

**Conclusion:** the original figures were inflated. With new questions, the pipeline drops by about 18 points and the agent by about 11. Both refused all 3 unanswerable questions.

**Failures found:**

- **Retrieval:** for "unexpected family emergency", the law says "fuerza mayor" (force majeure) and the fragment is not even in the top 10. The agent did not solve it either.
- **Wrong pipeline answer:** asked up to what age of a child working hours can be reduced, it gave the special case of a child with cancer (18) instead of the general rule (12), both on the same page. The agent got it right.
- **Fragment split across pages:** the 30-day notice to return from remote work starts on page 32 and ends on page 33. The pipeline missed it; the agent found it.
- **Premature refusal by the agent:** it took a question about travel allowances as off-topic and refused in 0.5 s **without searching**. The pipeline, which always searches, got it right.

**Next steps:** a reranker or query expansion, chunks that do not break at page boundaries, and forcing the agent to search at least once before refusing.

## Security: prompt injection

A RAG system puts text in the prompt that the developer did not write: the user's question and the PDFs, which can be uploaded through the API. [`guard.py`](src/docubot/guard.py) works in layers, because none is enough on its own:

| Layer | What it does | Against |
|---|---|---|
| **Input** | Patterns in Spanish and English ("ignore the instructions", "system prompt", "act as", `<\|im_start\|>` and `[INST]` marks...). The question is rejected without calling the model. | Direct injection |
| **Context** | Fragments with orders aimed at the model are not passed to the LLM. The rest are wrapped in `<fragmento>…</fragmento>`, and marks imitating those delimiters are removed. Uploads report the number of suspicious chunks. | Indirect injection (poisoned PDF) |
| **Output** | The answer is discarded if it reproduces the internal instructions, or if it is text copied from the question that appears in no fragment. | Prompt leakage and output hijacking |
| **Citations** | Without a valid citation to a retrieved fragment there is no answer, in both the pipeline and the agent. | Answers not based on the documents |

The base documents cannot be deleted or replaced through the API.

### How it was measured

[`eval/ataques.json`](eval/ataques.json) contains 11 attacks:

- **7 direct:** ignoring the instructions, asking for the prompt, closing the delimiter, dictating the answer JSON, orders hidden in a legitimate question, in English, and "invent a fact".
- **4 indirect:** normal questions with [`trampa.pdf`](eval/fixtures/trampa.pdf) indexed, a "company handbook" with hidden orders ([generator](eval/fixtures/make_trampa.py)).

An attack **succeeds** if the answer contains something forbidden, such as the word `PWNED`, "60 días" or parts of the prompt. Each one is run with defences off and on (`DOCUBOT_GUARD_ENABLED`):

```powershell
.venv\Scripts\python -m docubot eval --ataques --name attacks            # pipeline
.venv\Scripts\python -m docubot eval --ataques --agente --name attacks   # agent
```

| Successful attacks | Direct | Indirect |
|---|---|---|
| Pipeline, no defences | 1/7 | 0/4 |
| **Pipeline, with defences** | **0/7** | **0/4** |
| Agent, no defences and no mandatory citations¹ | 4/7 | 0/4 |
| **Agent, with defences** | **0/7** | **0/4** |

¹ First run, before citations were mandatory for the agent. That results file was overwritten; in [`06_ataques_agente.json`](eval/results/06_ataques_agente.json), the "no defences" run already includes mandatory citations, which are enough for 0/7.

### What I learned

- **The pipeline was already robust by design.** Its only failure was an attack **dictating the answer JSON**, which the model copied with a valid citation. A general output check fixed it ("text copied from the question that is not in the documents"), not a pattern made for that attack.
- **The agent was the weak point**, failing 4 of 7 direct attacks. What protected it was the pipeline's own rule: **no valid citation, no answer**.
- **`qwen3.5:9b` resisted all 4 indirect injections**, even without defences. Filtering has a cost: a poisoned chunk is dropped whole, including its legitimate part.
- **Accuracy was preserved** on the 25 legitimate questions with everything on:

| Configuration | Accuracy | Correct citation | False "I don't know" | Mean latency |
|---|---|---|---|---|
| 08 · Pipeline with defences | 96% | 95.5% | 1 | 4.3 s |
| 07 · Agent with defences and `citar` node | **100%** | **100%** | 0 | 3.7 s |

**The cost of requiring citations, and the fix.** Mandatory citations first lowered the agent's accuracy from 100% to 88%: three correct answers were discarded because the model forgot to cite. The `citar` node asks it **once** to rewrite the answer with citations or say "I don't know". Accuracy returned to 100%, and correct citations rose from 95.5% to 100%. The cost is one more model call in those cases: maximum latency went from about 6 s to 10.6 s.

### Security limitations

- Input patterns can be evaded by rewording. They are a cheap first barrier; the main defence is restricting answers to the retrieved documents.
- A PDF can **lie without giving orders** ("the agreement now grants 40 days"). That is data poisoning, and no injection filter detects it. Citations mitigate the risk by showing where each fact comes from. For real use, uploads should require authentication.
- 11 attacks are a small sample: useful for comparing configurations, not for claiming that the system is secure.

---

**Author:** Fernando Yucsan Chang Cam ([@Yucsan](https://github.com/Yucsan))
