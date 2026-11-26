import argparse
import sys

from .config import settings


def main() -> None:
    # La consola de Windows no siempre usa UTF-8 por defecto.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="docubot", description="RAG sobre documentos laborales")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help=f"Indexa los PDF de {settings.pdf_dir}")
    ingest_p.add_argument("--si-vacio", action="store_true", help="Solo si el índice está vacío (arranque en Docker)")

    ask_p = sub.add_parser("ask", help="Haz una pregunta")
    ask_p.add_argument("question")
    ask_p.add_argument("-k", type=int, default=None, help="Número de trozos a recuperar")
    ask_p.add_argument("--debug", action="store_true", help="Muestra los trozos recuperados")

    eval_p = sub.add_parser("eval", help="Evalúa con eval/preguntas.json")
    eval_p.add_argument("--name", default="actual", help="Nombre del resultado en eval/results/")
    eval_p.add_argument("--retrieval-only", action="store_true", help="Solo la búsqueda, sin LLM (rápido)")
    eval_p.add_argument("--agente", action="store_true", help="Responde con el agente en vez del pipeline")
    eval_p.add_argument("--preguntas", default=None, help="Archivo de preguntas (por defecto eval/preguntas.json)")
    eval_p.add_argument("--ataques", action="store_true", help="Prueba de inyección de prompts (eval/ataques.json)")

    agent_p = sub.add_parser("agente", help="Pregunta al agente (puede buscar varias veces y calcular)")
    agent_p.add_argument("question")

    serve_p = sub.add_parser("serve", help="Arranca la API REST")
    serve_p.add_argument("--port", type=int, default=settings.api_port)
    serve_p.add_argument("--reload", action="store_true", help="Recarga al cambiar el código")

    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        uvicorn.run("docubot.api:app", host=settings.api_host, port=args.port, reload=args.reload)
        return

    if args.command == "eval":
        from .evaluate import run, run_attacks

        if args.ataques:
            run_attacks(args.name, args.agente)
        else:
            from pathlib import Path

            run(args.name, args.retrieval_only, args.agente, Path(args.preguntas) if args.preguntas else None)
        return

    if args.command == "agente":
        from .agent import run_agent

        result = run_agent(args.question)
        print(f"\n{result.answer}\n")
        for c in result.citations:
            print(f"  · {c.source}, pág. {c.page}")
        print(f"\nHerramientas: {', '.join(result.tools_used) or 'ninguna'} · {result.steps} pasos · {result.latency_s} s")
        return

    if args.command == "ingest":
        from .ingest import ingest, list_documents

        if args.si_vacio and list_documents():
            print("El índice ya tiene documentos; no se reindexa.")
            return
        total = ingest()
        print(f"Indexados {total} trozos en {settings.chroma_dir}")

    elif args.command == "ask":
        from .rag import ask

        result = ask(args.question, args.k)
        print(f"\n{result.answer}\n")
        for c in result.citations:
            print(f"  · {c.source}, pág. {c.page} (similitud {c.score})")
        print(f"\n({result.latency_s} s)")
        if args.debug:
            print("\nTrozos recuperados:")
            for i, s in enumerate(result.retrieved, start=1):
                preview = s.text[:160].replace("\n", " ")
                print(f"  [{i}] {s.source} p.{s.page} ({s.score}): {preview}…")


if __name__ == "__main__":
    main()
