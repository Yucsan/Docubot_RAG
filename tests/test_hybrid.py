from docubot.hybrid import tokenize


def test_tokenize_normaliza_tildes_numeros_y_quita_vacias():
    assert tokenize("¿Cuál es la jornada máxima de 1.800 horas?") == ["jornada", "maxima", "1800", "horas"]


def test_tokenize_conserva_digitos_sueltos():
    assert "9" in tokenize("máximo 9 horas")
