"""Tablas LaTeX y figuras del informe, generadas siempre desde results/metricas.csv.

- tabla_latex: tabla booktabs con coma decimal, mejor valor en negrita y pie con la partición.
- rejilla_parejas: figura con las 16 parejas fijas de evaluación para cada método.
- figura_curva_alfa: figura de p_B(α).
Ninguna cifra del PDF se escribe a mano: sale de estas funciones.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quimeras.config import PAREJAS_REJILLA


def ultimas_metricas(metricas: pd.DataFrame) -> pd.DataFrame:
    """Se queda con la última fila de cada (experimento, variante, semilla, partición).

    Volver a ejecutar una celda de evaluación añade filas nuevas al CSV; las tablas usan
    siempre la medición más reciente.
    """
    claves = ["experimento", "variante", "semilla", "particion"]
    return metricas.drop_duplicates(subset=claves, keep="last").reset_index(drop=True)


def _numero(valor: float, decimales: int) -> str:
    return f"{valor:.{decimales}f}".replace(".", "{,}")


def _escapar(texto: str) -> str:
    for caracter in ("\\", "&", "%", "$", "#", "_", "{", "}"):
        texto = texto.replace(caracter, f"\\{caracter}")
    return texto


def tabla_latex(
    metricas: pd.DataFrame,
    filas: str,
    columnas: dict[str, tuple[str, str | None]],
    pie: str,
    decimales: int = 3,
    ruta: Path | None = None,
) -> str:
    """Convierte métricas en una tabla LaTeX con booktabs, coma decimal y el mejor valor de cada columna en negrita.

    `filas` es la columna que da nombre a cada fila (p. ej. `variante`). `columnas` asocia cada
    métrica a (título, "max" | "min" | None): con ↑ o ↓ en la cabecera según si mejor es
    mayor o menor. Si existen `F_ic_bajo` y `F_ic_alto`, F se muestra con su intervalo
    bootstrap del 95 %. El pie debe decir la partición, el número de parejas y la resolución.
    """
    flechas = {"max": " $\\uparrow$", "min": " $\\downarrow$", None: ""}
    cabecera = [""] + [f"{titulo}{flechas[mejor]}" for titulo, mejor in columnas.values()]
    mejores = {
        col: (metricas[col].max() if mejor == "max" else metricas[col].min())
        for col, (_, mejor) in columnas.items()
        if mejor is not None
    }
    lineas = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\begin{{tabular}}{{l{'r' * len(columnas)}}}",
        "\\toprule",
        " & ".join(cabecera) + " \\\\",
        "\\midrule",
    ]
    for _, fila in metricas.iterrows():
        celdas = [_escapar(str(fila[filas]))]
        for col in columnas:
            valor = fila[col]
            if pd.isna(valor):
                celdas.append("--")
                continue
            texto = _numero(valor, decimales)
            if col in mejores and np.isclose(valor, mejores[col]):
                texto = f"\\textbf{{{texto}}}"
            if f"{col}_ic_bajo" in fila and pd.notna(fila[f"{col}_ic_bajo"]):
                bajo, alto = (
                    _numero(fila[f"{col}_ic_bajo"], decimales),
                    _numero(fila[f"{col}_ic_alto"], decimales),
                )
                texto += f" [{bajo}; {alto}]"
            celdas.append(texto)
        lineas.append(" & ".join(celdas) + " \\\\")
    lineas += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{pie}}}", "\\end{table}"]
    tex = "\n".join(lineas) + "\n"
    if ruta is not None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        Path(ruta).write_text(tex, encoding="utf-8")
    return tex


def tablas_informe(metricas: pd.DataFrame, directorio: Path | None = None) -> dict[str, str]:
    """Genera las tablas previstas del PDF a partir de `results/metricas.csv` (ya filtrado con `ultimas_metricas`).

    - comparacion: baselines y modelo B final en **test** (E0, E6).
    - ablacion_perdidas: B1, B2 y B3 en validación (E2).
    - latente: lado del latente 4×4, 8×8 y 16×16 en validación (E3).
    - modos_fusion: α, máscara dura y máscara suave en validación (E4).
    - aumento: con y sin volteo en validación (E5).
    Cada pie dice la partición, para que nunca se mezclen cifras de validación y de test.
    """
    test = metricas["particion"] == "test"
    validacion = metricas["particion"] == "validacion"
    pie = (
        "{}: 1.500 parejas, 128 px. F: puntuación de fusión con IC bootstrap del 95 \\%; "
        "KID: realismo; LPIPS: distancia perceptual a cada padre; L1 rec.: error de reconstrucción."
    )
    fusion = {"F": ("F", "max"), "KID": ("KID", "min")}
    definiciones = {
        "comparacion": (
            metricas[test],
            {
                **fusion,
                "LPIPS_A": ("LPIPS A", None),
                "LPIPS_B": ("LPIPS B", None),
                "horas_gpu": ("Horas GPU", None),
            },
            pie.format("Test"),
        ),
        "ablacion_perdidas": (
            metricas[validacion & (metricas["experimento"] == "e2")],
            {**fusion, "L1_rec": ("L1 rec.", "min")},
            pie.format("Validación (E2)"),
        ),
        "latente": (
            metricas[validacion & (metricas["experimento"] == "e3")],
            {**fusion, "L1_rec": ("L1 rec.", "min")},
            pie.format("Validación (E3)"),
        ),
        "modos_fusion": (
            metricas[validacion & (metricas["experimento"] == "e4")],
            fusion,
            pie.format("Validación (E4)"),
        ),
        "aumento": (
            metricas[validacion & metricas["variante"].isin(["b3", "sin_volteo"])],
            {**fusion, "L1_rec": ("L1 rec.", "min")},
            pie.format("Validación (E5)"),
        ),
    }
    tablas = {}
    for nombre, (filas, columnas, texto_pie) in definiciones.items():
        if filas.empty:
            continue
        ruta = Path(directorio) / f"{nombre}.tex" if directorio is not None else None
        tablas[nombre] = tabla_latex(filas, "variante", columnas, texto_pie, ruta=ruta)
    return tablas


def seleccionar_rejilla(parejas: pd.DataFrame, n: int = PAREJAS_REJILLA) -> list[int]:
    """Índices de las n parejas fijas de las figuras: las primeras de cada combinación, repartidas por igual.

    Son siempre las mismas para todos los modelos, así que las figuras se pueden comparar
    columna a columna y sirven también para la encuesta humana.
    """
    combinaciones = list(dict.fromkeys(parejas["combinacion"]))
    cupos = [
        n // len(combinaciones) + (i < n % len(combinaciones)) for i in range(len(combinaciones))
    ]
    indices = []
    for combinacion, cupo in zip(combinaciones, cupos, strict=True):
        indices += parejas.index[parejas["combinacion"] == combinacion][:cupo].tolist()
    return indices


def rejilla_parejas(
    imagenes_a: np.ndarray,
    imagenes_b: np.ndarray,
    quimeras: dict[str, np.ndarray],
    ruta: Path | None = None,
) -> plt.Figure:
    """Figura con una columna por pareja: arriba A y B, y debajo la quimera de cada método.

    Todas las imágenes en `uint8` (N, H, W, 3). Se guarda en PDF vectorial si se da `ruta`.
    """
    filas = {"A": imagenes_a, "B": imagenes_b, **quimeras}
    n = len(imagenes_a)
    figura, ejes = plt.subplots(len(filas), n, figsize=(n * 1.1, len(filas) * 1.1), squeeze=False)
    for fila, (nombre, imagenes) in enumerate(filas.items()):
        for columna in range(n):
            eje = ejes[fila, columna]
            eje.imshow(imagenes[columna])
            eje.set_xticks([])
            eje.set_yticks([])
            if columna == 0:
                eje.set_ylabel(nombre, rotation=0, ha="right", va="center")
    figura.tight_layout(pad=0.2)
    if ruta is not None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(ruta, bbox_inches="tight")
    return figura


def figura_curva_alfa(resultados: dict[str, pd.DataFrame], ruta: Path | None = None) -> plt.Figure:
    """Figura de p_B(α) para cada método: cuánto «se ve» el animal B a medida que α pasa de 0 a 1.

    `resultados` asocia el nombre del método a la tabla de `calcular_curva_alfa`.
    """
    figura, eje = plt.subplots(figsize=(4.5, 3.2))
    for nombre, curva in resultados.items():
        eje.plot(curva["alfa"], curva["p_B"], marker="o", label=nombre)
    eje.set_xlabel("α (peso de A en la mezcla)")
    eje.set_ylabel("$p_B$ media")
    eje.set_ylim(0, 1)
    eje.grid(alpha=0.3)
    eje.legend()
    figura.tight_layout()
    if ruta is not None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(ruta, bbox_inches="tight")
    return figura
