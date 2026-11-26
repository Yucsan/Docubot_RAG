"""Herramientas del agente (fase 5)."""

from datetime import date

from langchain_core.tools import tool

from .guard import neutralize
from .rag import retrieve


def format_fragment(source: str, page: int, text: str) -> str:
    # Delimitadores explícitos; neutralize() impide que el texto del PDF los imite o cierre antes de tiempo.
    return f"<fragmento>\n[{source} p.{page}]\n{neutralize(text)}\n</fragmento>"


@tool(response_format="content_and_artifact")
def buscar_documentos(consulta: str) -> tuple[str, list[dict]]:
    """Busca en el XIX Convenio de consultoría y TIC (2025) y en el Estatuto de los Trabajadores.

    Úsala para cualquier dato sobre derechos laborales: vacaciones, jornada, permisos, salarios, despidos, etc.
    Si los resultados no responden a la pregunta, vuelve a llamarla reformulando la consulta con otras palabras
    (por ejemplo, con el término legal: "dimisión" en vez de "dejar el trabajo").

    Args:
        consulta: qué buscar, en español.
    """
    sources = retrieve(consulta)
    if not sources:
        return "No se encontraron fragmentos.", []
    content = "\n\n".join(format_fragment(s.source, s.page, s.text) for s in sources)
    return content, [s.model_dump() for s in sources]


@tool
def calcular_vacaciones_proporcionales(dias_anuales: float, fecha_inicio: str, fecha_fin: str = "") -> str:
    """Calcula los días de vacaciones que corresponden por haber trabajado solo una parte del año natural.

    Úsala cuando alguien empieza o termina de trabajar a mitad de año. Busca antes en los documentos cuántos
    días anuales corresponden y pásalos en `dias_anuales`. No hagas este cálculo de cabeza.

    Args:
        dias_anuales: días de vacaciones de un año completo según el convenio (por ejemplo, 23).
        fecha_inicio: primer día trabajado en ese año, formato AAAA-MM-DD.
        fecha_fin: último día trabajado, formato AAAA-MM-DD. Si se omite, el 31 de diciembre de ese año.
    """
    try:
        start = date.fromisoformat(fecha_inicio)
        end = date.fromisoformat(fecha_fin) if fecha_fin else date(start.year, 12, 31)
    except ValueError:
        return "Error: las fechas deben tener formato AAAA-MM-DD."
    if end < start:
        return "Error: la fecha de fin es anterior a la de inicio."
    if end.year != start.year:
        return "Error: ambas fechas deben estar en el mismo año natural; calcula cada año por separado."
    if not 0 < dias_anuales <= 60:
        return "Error: dias_anuales debe estar entre 1 y 60."

    year_days = (date(start.year, 12, 31) - date(start.year, 1, 1)).days + 1
    worked = (end - start).days + 1
    result = dias_anuales * worked / year_days
    return (
        f"Días trabajados: {worked} de {year_days}. "
        f"Vacaciones proporcionales: {dias_anuales:g} × {worked}/{year_days} = {result:.2f} días. "
        "La norma no fija cómo redondear: depende de la empresa (muchas redondean al alza)."
    )


TOOLS = [buscar_documentos, calcular_vacaciones_proporcionales]
