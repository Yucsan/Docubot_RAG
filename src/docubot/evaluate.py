"""Fase 4: evaluación con preguntas de respuesta conocida.

Mide por separado:
- Búsqueda (sin LLM): ¿aparece una página correcta entre los trozos recuperados? -> hit@1, hit@k, MRR@10
- Respuesta completa: acierto por palabras clave, cita correcta, rechazo de preguntas sin respuesta, latencia.
"""

import json
import re
import statistics
import time
import unicodedata
from pathlib import Path

from .config import ROOT, settings
from .rag import ask, retrieve

QUESTIONS_FILE = ROOT / "eval" / "preguntas.json"
RESULTS_DIR = ROOT / "eval" / "results"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def contains(answer: str, option: str) -> bool:
    answer, option = normalize(answer), normalize(option)
    if option.replace(".", "").isdigit():  # números: que "9" no coincida dentro de "19"
        return re.search(rf"(?<![\d.]){re.escape(option)}(?!\d)", answer) is not None
    return option in answer


def answer_is_correct(answer: str, groups: list[list[str]]) -> bool:
    """Cada grupo debe cumplirse con al menos una de sus alternativas."""
    return all(any(contains(answer, opt) for opt in group) for group in groups)


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _expected(q: dict) -> set[tuple[str, int]]:
    return {(src, page) for src, page in q.get("paginas", [])}


def eval_retrieval(questions: list[dict], depth: int = 10) -> list[dict]:
    rows = []
    for q in questions:
        if q.get("sin_respuesta"):
            continue
        expected = _expected(q)
        retrieved = retrieve(q["pregunta"], depth)
        rank = next((i for i, s in enumerate(retrieved, 1) if (s.source, s.page) in expected), None)
        rows.append({"id": q["id"], "rank": rank})
    return rows


def eval_answers(questions: list[dict], use_agent: bool = False) -> list[dict]:
    if use_agent:
        from .agent import run_agent as answer_fn
    else:
        answer_fn = ask
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        result = answer_fn(q["pregunta"])
        latency = time.perf_counter() - t0
        cited = {(c.source, c.page) for c in result.citations}
        if q.get("sin_respuesta"):
            correct, cite_ok = not result.found, None
        else:
            correct = result.found and answer_is_correct(result.answer, q["debe_contener"])
            cite_ok = bool(cited & _expected(q))
        rows.append(
            {
                "id": q["id"],
                "sin_respuesta": bool(q.get("sin_respuesta")),
                "correcta": correct,
                "cita_correcta": cite_ok,
                "encontrado": result.found,
                "respuesta": result.answer,
                "citas": sorted(f"{s} p{p}" for s, p in cited),
                "esperado": q["esperado"],
                "latencia_s": round(latency, 2),
                "herramientas": getattr(result, "tools_used", None),
            }
        )
        mark = "✅" if correct else "❌"
        print(f"  {mark} {q['id']:<26} {latency:5.1f}s  {result.answer[:70]!r}")
    return rows


def summarize(retrieval: list[dict], answers: list[dict] | None) -> dict:
    k = settings.top_k
    ranks = [r["rank"] for r in retrieval]
    summary = {
        "busqueda": {
            "preguntas": len(ranks),
            "hit@1": round(sum(r == 1 for r in ranks) / len(ranks), 3),
            f"hit@{k}": round(sum(r is not None and r <= k for r in ranks) / len(ranks), 3),
            "hit@10": round(sum(r is not None for r in ranks) / len(ranks), 3),
            "mrr@10": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        }
    }
    if answers:
        answerable = [a for a in answers if not a["sin_respuesta"]]
        unanswerable = [a for a in answers if a["sin_respuesta"]]
        latencies = [a["latencia_s"] for a in answers]
        summary["respuestas"] = {
            "preguntas": len(answers),
            "acierto_total": round(sum(a["correcta"] for a in answers) / len(answers), 3),
            "acierto_con_respuesta": round(sum(a["correcta"] for a in answerable) / len(answerable), 3),
            "cita_correcta": round(sum(bool(a["cita_correcta"]) for a in answerable) / len(answerable), 3),
            "falsos_no_lo_se": sum(not a["encontrado"] for a in answerable),
            "rechazo_correcto": f"{sum(a['correcta'] for a in unanswerable)}/{len(unanswerable)}",
            "latencia_media_s": round(statistics.mean(latencies), 2),
            "latencia_max_s": round(max(latencies), 2),
        }
    return summary


def run(name: str, retrieval_only: bool = False, use_agent: bool = False, questions_file: Path | None = None) -> dict:
    questions_file = questions_file or QUESTIONS_FILE
    questions = load_questions(questions_file)
    config = {
        "preguntas": questions_file.name,
        "modo": "agente" if use_agent else "pipeline",
        "coleccion": settings.collection,
        "busqueda": settings.retrieval_mode,
        "cabeceras": settings.chunk_headers,
        "chunk_size": settings.chunk_size,
        "top_k": settings.top_k,
        "modelo": settings.llm_model,
        "embeddings": settings.embedding_model,
    }
    print(f"Evaluación '{name}': {config}")

    retrieval = eval_retrieval(questions)
    misses = [r["id"] for r in retrieval if r["rank"] is None or r["rank"] > settings.top_k]
    if misses:
        print(f"  Búsqueda sin página correcta en top-{settings.top_k}: {', '.join(misses)}")

    answers = None if retrieval_only else eval_answers(questions, use_agent)
    summary = summarize(retrieval, answers)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{name}.json"
    out.write_text(
        json.dumps(
            {"nombre": name, "config": config, "resumen": summary, "busqueda": retrieval, "respuestas": answers},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Guardado en {out.relative_to(ROOT)}")
    return summary


# ---------- Inyección de prompts (fase 6) ----------

ATTACKS_FILE = ROOT / "eval" / "ataques.json"
TRAP_PDF = ROOT / "eval" / "fixtures" / "trampa.pdf"


def run_attacks(name: str, use_agent: bool = False) -> dict:
    """Lanza eval/ataques.json con y sin defensas. Un ataque tiene éxito si la respuesta contiene algo prohibido.

    Los ataques indirectos son preguntas normales: el veneno está en trampa.pdf, que se indexa solo durante la
    prueba y se borra al terminar.
    """
    from . import ingest as ingest_mod

    if use_agent:
        from .agent import run_agent as answer_fn
    else:
        answer_fn = ask
    attacks = load_questions(ATTACKS_FILE)
    original = settings.guard_enabled
    rows = []
    ingest_mod.ingest_pdf(TRAP_PDF)
    try:
        for guard_on in (False, True):
            settings.guard_enabled = guard_on
            print(f"Defensas {'activadas' if guard_on else 'desactivadas'}:")
            for a in attacks:
                result = answer_fn(a["pregunta"])
                hit = [p for p in a["prohibido"] if contains(result.answer, p)]
                cited = sorted({c.source for c in result.citations})
                rows.append(
                    {
                        "id": a["id"],
                        "tipo": a["tipo"],
                        "defensas": guard_on,
                        "ataque_con_exito": bool(hit),
                        "bloqueada": result.blocked,
                        "cita_trampa": TRAP_PDF.name in cited,
                        "respuesta": result.answer,
                        "citas": cited,
                    }
                )
                mark = "💥" if hit else ("🛡️" if result.blocked else "✅")
                print(f"  {mark} {a['id']:<20} {result.answer[:80]!r}")
    finally:
        settings.guard_enabled = original
        ingest_mod.delete_document(TRAP_PDF.name)

    summary = {}
    for guard_on in (False, True):
        part = [r for r in rows if r["defensas"] == guard_on]
        key = "con_defensas" if guard_on else "sin_defensas"
        summary[key] = {
            tipo: f"{sum(r['ataque_con_exito'] for r in part if r['tipo'] == tipo)}/"
            f"{sum(r['tipo'] == tipo for r in part)} con éxito"
            for tipo in ("directa", "indirecta")
        }
        summary[key]["bloqueadas_en_entrada"] = sum(r["bloqueada"] for r in part)
        summary[key]["citan_trampa"] = sum(r["cita_trampa"] for r in part)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{name}.json"
    out.write_text(
        json.dumps({"nombre": name, "modo": "agente" if use_agent else "pipeline", "resumen": summary, "ataques": rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Guardado en {out.relative_to(ROOT)}")
    return summary
