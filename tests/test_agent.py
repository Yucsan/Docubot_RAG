"""Tests del agente sin Ollama: herramientas deterministas, enrutado del grafo y validación de citas."""

from langchain_core.messages import AIMessage
from langgraph.graph import END

from docubot import agent
from docubot.rag import Source
from docubot.tools import calcular_vacaciones_proporcionales as calc


def test_vacaciones_proporcionales_desde_septiembre():
    out = calc.invoke({"dias_anuales": 23, "fecha_inicio": "2026-09-01"})
    assert "122 de 365" in out
    assert "7.69" in out


def test_vacaciones_anio_bisiesto():
    out = calc.invoke({"dias_anuales": 23, "fecha_inicio": "2028-01-01", "fecha_fin": "2028-12-31"})
    assert "366 de 366" in out and "23.00" in out


def test_vacaciones_errores_controlados():
    assert calc.invoke({"dias_anuales": 23, "fecha_inicio": "01/09/2026"}).startswith("Error")
    assert calc.invoke({"dias_anuales": 23, "fecha_inicio": "2026-09-01", "fecha_fin": "2026-01-01"}).startswith("Error")
    assert calc.invoke({"dias_anuales": 23, "fecha_inicio": "2026-09-01", "fecha_fin": "2027-01-31"}).startswith("Error")


def _tool_call_msg():
    return AIMessage(content="", tool_calls=[{"name": "buscar_documentos", "args": {"consulta": "x"}, "id": "1"}])


def test_route_va_a_herramientas_si_quedan_pasos():
    assert agent.route({"messages": [_tool_call_msg()], "steps": 1}) == "herramientas"


def test_route_fuerza_respuesta_al_llegar_al_limite():
    assert agent.route({"messages": [_tool_call_msg()], "steps": agent.MAX_STEPS}) == "final"


_SRC = {"source": "convenio_tic_2025.pdf", "page": 14, "score": 0.8, "text": "23 días"}


def test_route_termina_si_responde_con_cita_valida():
    msg = AIMessage(content="Son 23 días [convenio_tic_2025.pdf p.14]")
    assert agent.route({"messages": [msg], "steps": 1, "sources": [_SRC]}) == END


def test_route_termina_si_no_lo_sabe():
    assert agent.route({"messages": [AIMessage(content=agent.NOT_FOUND)], "steps": 1, "sources": []}) == END


def test_route_pide_citas_una_sola_vez():
    state = {"messages": [AIMessage(content="Son 23 días")], "steps": 1, "sources": [_SRC]}
    assert agent.route(state) == "citar"
    assert agent.route({**state, "cite_retry": True}) == END


def test_solo_se_aceptan_citas_a_fragmentos_recuperados():
    sources = [Source(source="convenio_tic_2025.pdf", page=14, score=0.8, text="23 días")]
    text = "Son 23 días [convenio_tic_2025.pdf p.14] [convenio_tic_2025.pdf p.14] [inventado.pdf p.3] [estatuto_trabajadores.pdf p.40]"
    cited = agent.parse_citations(text, sources)
    assert [(c.source, c.page) for c in cited] == [("convenio_tic_2025.pdf", 14)]
