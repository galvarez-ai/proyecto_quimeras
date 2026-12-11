"""Tablas LaTeX y figuras del informe (sin abrir ventanas: backend Agg)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quimeras.informe import (  # noqa: E402
    figura_curva_alfa,
    rejilla_parejas,
    seleccionar_rejilla,
    tabla_latex,
    tablas_informe,
    ultimas_metricas,
)

METRICAS = pd.DataFrame(
    {
        "variante": ["pixeles", "collage", "b_final"],
        "particion": ["test"] * 3,
        "F": [0.31, 0.52, 0.71],
        "F_ic_bajo": [0.29, 0.50, 0.69],
        "F_ic_alto": [0.33, 0.54, 0.73],
        "KID": [0.050, 0.020, 0.010],
    }
)


def test_tabla_booktabs_coma_decimal_y_mejor_en_negrita(tmp_path):
    ruta = tmp_path / "tabla.tex"
    tex = tabla_latex(
        METRICAS,
        "variante",
        {"F": ("F", "max"), "KID": ("KID", "min")},
        "Test, 1.500 parejas, 128 px.",
        ruta=ruta,
    )
    assert ruta.read_text(encoding="utf-8") == tex
    assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex and "|" not in tex
    assert "\\textbf{0{,}710}" in tex and "\\textbf{0{,}010}" in tex
    assert "[0{,}690; 0{,}730]" in tex  # intervalo bootstrap de F
    assert "$\\uparrow$" in tex and "$\\downarrow$" in tex
    assert "b\\_final" in tex  # guiones bajos escapados


def test_seleccionar_rejilla_es_fija_y_equilibrada():
    parejas = pd.DataFrame(
        {"combinacion": ["cat-dog"] * 10 + ["cat-wild"] * 10 + ["dog-wild"] * 10}
    )
    indices = seleccionar_rejilla(parejas, 16)
    assert len(indices) == 16 and len(set(indices)) == 16
    assert parejas.loc[indices, "combinacion"].value_counts().tolist() == [6, 5, 5]
    assert indices == seleccionar_rejilla(parejas, 16)


def test_rejilla_y_curva_se_guardan_en_pdf(tmp_path):
    imagenes = np.zeros((4, 8, 8, 3), dtype=np.uint8)
    figura = rejilla_parejas(imagenes, imagenes, {"Collage": imagenes}, tmp_path / "rejilla.pdf")
    assert (tmp_path / "rejilla.pdf").exists() and len(figura.axes) == 12
    curva = pd.DataFrame({"alfa": [0, 0.5, 1], "p_B": [0.9, 0.5, 0.1]})
    figura_curva_alfa({"B": curva}, tmp_path / "curva.pdf")
    assert (tmp_path / "curva.pdf").exists()


def test_ultimas_metricas_se_queda_con_la_ultima_fila():
    tabla = pd.DataFrame(
        {
            "experimento": ["e2", "e2", "e2"],
            "variante": ["b1", "b1", "b2"],
            "semilla": [42, 42, 42],
            "particion": ["validacion"] * 3,
            "F": [0.1, 0.2, 0.3],
        }
    )
    resultado = ultimas_metricas(tabla)
    assert resultado["F"].tolist() == [0.2, 0.3]


def test_tablas_informe_separa_test_y_validacion(tmp_path):
    tabla = pd.DataFrame(
        {
            "experimento": ["e0", "e6", "e2", "e2", "e4"],
            "variante": ["collage", "final_alfa", "b1", "b3", "alfa"],
            "particion": ["test", "test", "validacion", "validacion", "validacion"],
            "F": [0.5, 0.7, 0.3, 0.6, 0.6],
            "KID": [0.02, 0.01, 0.05, 0.02, 0.02],
            "LPIPS_A": [0.4, 0.3, 0.5, 0.4, 0.4],
            "LPIPS_B": [0.4, 0.3, 0.5, 0.4, 0.4],
            "L1_rec": [None, 0.1, 0.2, 0.1, 0.1],
            "horas_gpu": [None, 1.0, 0.2, 0.3, 1.0],
        }
    )
    tablas = tablas_informe(tabla, tmp_path)
    assert set(tablas) == {"comparacion", "ablacion_perdidas", "modos_fusion", "aumento"}
    assert "collage" in tablas["comparacion"] and "b1" not in tablas["comparacion"]
    assert "Test" in tablas["comparacion"] and "Validación (E2)" in tablas["ablacion_perdidas"]
    assert (tmp_path / "comparacion.tex").exists()


def test_tabla_de_e3_con_los_tres_lados_del_latente():
    tabla = pd.DataFrame(
        {
            "experimento": ["e2", "e3", "e3", "e3"],
            "variante": ["b3", "latente4", "latente8", "latente16"],
            "particion": ["validacion"] * 4,
            "F": [0.1, 0.2, 0.1, 0.3],
            "KID": [0.1, 0.2, 0.1, 0.05],
            "L1_rec": [0.1, 0.2, 0.1, 0.05],
        }
    )
    tablas = tablas_informe(tabla)
    assert "Validación (E3)" in tablas["latente"]
    assert all(f"latente{lado}" in tablas["latente"] for lado in (4, 8, 16))
    assert "latente" not in tablas["ablacion_perdidas"]
