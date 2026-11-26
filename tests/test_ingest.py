from docubot.ingest import clean_text
from docubot.rag import Source, build_prompt


def test_clean_text_removes_boe_headers_and_joins_hyphens():
    raw = (
        "BOLETÍN OFICIAL DEL ESTADO\n"
        "Núm. 92 Miércoles 16 de abril de 2025 Sec. III. Pág. 51234\n"
        "Artículo 25. Vacaciones. El personal disfrutará de vacacio-\nnes anuales.\n"
        "Verificable en https://www.boe.es\n"
        "cve: BOE-A-2025-7766\n"
    )
    text = clean_text(raw)
    assert "BOLETÍN" not in text
    assert "Pág." not in text
    assert "cve:" not in text
    assert "vacaciones anuales" in text


def test_build_prompt_numbers_fragments_with_source_and_page():
    sources = [
        Source(source="a.pdf", page=3, score=0.9, text="uno"),
        Source(source="b.pdf", page=7, score=0.8, text="dos"),
    ]
    prompt = build_prompt("¿pregunta?", sources)
    assert '<fragmento n=1 documento="a.pdf" pagina=3>' in prompt
    assert '<fragmento n=2 documento="b.pdf" pagina=7>' in prompt
    assert prompt.endswith("Pregunta: ¿pregunta?")
