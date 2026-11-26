import json

from docubot.evaluate import QUESTIONS_FILE, answer_is_correct, contains


def test_contains_ignora_tildes_y_mayusculas():
    assert contains("Un DÍA laborable", "un dia")


def test_numeros_no_coinciden_dentro_de_otros():
    assert contains("son 9 horas", "9")
    assert not contains("son 19 horas", "9")
    assert not contains("1.800 horas", "800")
    assert contains("1.800 horas", "1.800")


def test_todos_los_grupos_deben_cumplirse():
    groups = [["julio"], ["diciembre"]]
    assert answer_is_correct("En julio y diciembre", groups)
    assert not answer_is_correct("En julio", groups)


def test_conjunto_de_preguntas_bien_formado():
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        if q.get("sin_respuesta"):
            continue
        assert q["debe_contener"] and q["paginas"], q["id"]
