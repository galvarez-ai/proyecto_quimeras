"""Genera notebooks/quimeras.ipynb, el notebook de entrega, a partir del código del repositorio.

El notebook es autocontenido: no instala el paquete `quimeras` ni depende de GitHub. Junta,
en el orden de SECCIONES:

- Los módulos de src/quimeras/: cada uno se convierte en una sección. Por defecto se parte en
  una celda por clase o función, precedida de una celda de texto con el primer párrafo de su
  docstring. Si el módulo tiene marcadores `# %%`, se respetan esos cortes.
- Los archivos de cuaderno/: celdas de ejecución escritas en formato «percent»
  (`# %%` para código y `# %% [markdown]` para texto). Las órdenes de IPython se escriben
  comentadas (`# !pip install ...`) para que el archivo siga siendo Python válido.
- Las configuraciones de configs/*.yaml, que el notebook vuelve a escribir en disco.

Al copiar el código se eliminan los imports internos (`from quimeras.x import y`), porque en el
notebook todo comparte el mismo espacio de nombres, y los bloques `if __name__ == "__main__":`.

Uso:
    python herramientas/construir_notebook.py              # escribe el notebook
    python herramientas/construir_notebook.py --comprobar  # sale con error si no está al día
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "notebooks" / "quimeras.ipynb"
CONFIGS = "configs"

# (ruta relativa a la raíz, título de la sección o None). Una ruta de src/ añade una sección de
# definiciones con su título; una de cuaderno/ añade sus celdas tal cual; CONFIGS añade las YAML.
SECCIONES: list[tuple[str, str | None]] = [
    ("cuaderno/00_portada.py", None),
    ("cuaderno/01_entorno.py", None),
    ("src/quimeras/config.py", "1. Configuración"),
    ("cuaderno/02_drive.py", None),  # tras config.py: redirige checkpoints, results y outputs a Drive
    (CONFIGS, "2. Configuraciones de los experimentos"),
    ("src/quimeras/utilidades.py", "3. Utilidades: semillas y normalización"),
    ("src/quimeras/datos.py", "4. Datos: descarga, particiones y caché"),
    ("cuaderno/10_datos.py", None),
    ("src/quimeras/modelos.py", "5. Modelos: codificador, mezcla, decodificador y discriminador"),
    ("cuaderno/20_modelos.py", None),
    ("src/quimeras/perdidas.py", "6. Pérdidas"),
    ("src/quimeras/entrenamiento.py", "7. Entrenamiento"),
    ("cuaderno/30_entrenamiento.py", None),
    ("src/quimeras/metricas.py", "8. Evaluación"),
    ("cuaderno/40_evaluacion.py", None),
    ("src/quimeras/informe.py", "9. Resultados: tablas y figuras"),
    ("cuaderno/50_resultados.py", None),
    ("cuaderno/90_conclusiones.py", None),
]

IMPORT_INTERNO = re.compile(r"^(from\s+quimeras(\.\w+)*\s+import\b|import\s+quimeras\b)")
IMPORT_FUTURE = re.compile(r"^from\s+__future__\s+import\b")
MARCADOR = re.compile(r"^# %%(.*)$")
MAGIA_COMENTADA = re.compile(r"^(\s*)# ([!%])(?!%)")


@dataclass
class Celda:
    tipo: str  # "code" o "markdown"
    texto: str
    fuente: str = ""
    extra: dict = field(default_factory=dict)

    def a_json(self) -> dict:
        lineas = self.texto.splitlines(keepends=True)
        metadatos = {"fuente": self.fuente} if self.fuente else {}
        if self.tipo == "markdown":
            return {"cell_type": "markdown", "metadata": metadatos, "source": lineas}
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": metadatos,
            "outputs": [],
            "source": lineas,
        }


# --------------------------------------------------------------------------- limpieza del código


def limpiar_codigo(texto: str) -> str:
    """Quita imports internos, `from __future__` y el bloque `if __name__ == "__main__":`."""
    salida: list[str] = []
    lineas = texto.splitlines()
    i = 0
    while i < len(lineas):
        linea = lineas[i]
        if IMPORT_INTERNO.match(linea) or IMPORT_FUTURE.match(linea):
            # Import entre paréntesis en varias líneas: saltar hasta el cierre
            if "(" in linea and ")" not in linea:
                while i < len(lineas) and ")" not in lineas[i]:
                    i += 1
            i += 1
            continue
        if re.match(r"^if\s+__name__\s*==\s*['\"]__main__['\"]\s*:", linea):
            i += 1
            while i < len(lineas) and (not lineas[i].strip() or lineas[i][:1].isspace()):
                i += 1
            continue
        salida.append(linea)
        i += 1
    return "\n".join(salida).strip("\n") + "\n"


def _recortar(lineas: list[str]) -> str:
    while lineas and not lineas[0].strip():
        lineas = lineas[1:]
    while lineas and not lineas[-1].strip():
        lineas = lineas[:-1]
    return "\n".join(lineas)


# --------------------------------------------------------------------------- formato «percent»


def celdas_percent(texto: str, fuente: str) -> list[Celda]:
    """Parte un archivo en celdas por los marcadores `# %%` y `# %% [markdown]`."""
    celdas: list[Celda] = []
    tipo: str | None = None
    acumuladas: list[str] = []

    def cerrar() -> None:
        if tipo is None:
            return
        if tipo == "markdown":
            lineas = [re.sub(r"^# ?", "", linea) for linea in acumuladas]
        else:
            lineas = [MAGIA_COMENTADA.sub(r"\1\2", linea) for linea in acumuladas]
        contenido = _recortar(lineas)
        if contenido:
            celdas.append(Celda(tipo, contenido, fuente))

    for linea in texto.splitlines():
        marcador = MARCADOR.match(linea)
        if marcador:
            cerrar()
            tipo = "markdown" if "[markdown]" in marcador.group(1) else "code"
            acumuladas = []
            continue
        if tipo is None:
            tipo = "code"
        acumuladas.append(linea)
    cerrar()
    return celdas


# --------------------------------------------------------------------------- módulos de src/


def _primer_parrafo(docstring: str | None) -> str:
    if not docstring:
        return ""
    return docstring.strip().split("\n\n")[0].replace("\n", " ").strip()


def celdas_modulo(ruta: Path, titulo: str) -> list[Celda]:
    relativa = ruta.relative_to(RAIZ).as_posix()
    texto = limpiar_codigo(ruta.read_text(encoding="utf-8"))
    arbol = ast.parse(texto)

    cabecera = f"## {titulo}\n\n*Código de `{relativa}`.*"
    doc_modulo = ast.get_docstring(arbol)
    if doc_modulo:
        cabecera += "\n\n" + doc_modulo.strip()
    celdas = [Celda("markdown", cabecera, relativa)]

    if any(MARCADOR.match(linea) for linea in texto.splitlines()):
        return celdas + celdas_percent(_sin_docstring(texto, arbol), relativa)

    lineas = texto.splitlines()
    cuerpo = [n for n in arbol.body if not _es_docstring(n)]
    grupo_simple: list[tuple[int, int]] = []
    limite_superior = _fin_docstring(arbol)

    def vaciar_grupo() -> None:
        if grupo_simple:
            inicio, fin = grupo_simple[0][0], grupo_simple[-1][1]
            celdas.append(Celda("code", _recortar(lineas[inicio - 1 : fin]), relativa))
            grupo_simple.clear()

    for nodo in cuerpo:
        inicio = min([nodo.lineno] + [d.lineno for d in getattr(nodo, "decorator_list", [])])
        # Incluir los comentarios pegados justo encima del nodo
        while inicio - 1 > limite_superior and lineas[inicio - 2].lstrip().startswith("#"):
            inicio -= 1
        fin = nodo.end_lineno or nodo.lineno
        limite_superior = fin

        if isinstance(nodo, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            vaciar_grupo()
            resumen = _primer_parrafo(ast.get_docstring(nodo))
            if resumen:
                celdas.append(Celda("markdown", f"**`{nodo.name}`**: {resumen}", relativa))
            celdas.append(Celda("code", _recortar(lineas[inicio - 1 : fin]), relativa))
        else:
            grupo_simple.append((inicio, fin))
    vaciar_grupo()
    return celdas


def _es_docstring(nodo: ast.stmt) -> bool:
    return (
        isinstance(nodo, ast.Expr)
        and isinstance(nodo.value, ast.Constant)
        and isinstance(nodo.value.value, str)
    )


def _fin_docstring(arbol: ast.Module) -> int:
    if arbol.body and _es_docstring(arbol.body[0]):
        return arbol.body[0].end_lineno or 0
    return 0


def _sin_docstring(texto: str, arbol: ast.Module) -> str:
    fin = _fin_docstring(arbol)
    return "\n".join(texto.splitlines()[fin:])


# --------------------------------------------------------------------------- configuraciones


def celdas_configs(titulo: str) -> list[Celda]:
    archivos = sorted((RAIZ / CONFIGS).glob("*.yaml"))
    texto = (
        f"## {titulo}\n\n*Contenido de `configs/`.* Cada experimento del plan parte de "
        "`base.yaml` y cambia un solo factor. Esta celda escribe los archivos en disco para que "
        "el entrenamiento los lea igual que en el repositorio."
    )
    codigo = ["from pathlib import Path", "", "CONFIGURACIONES = {"]
    for archivo in archivos:
        contenido = archivo.read_text(encoding="utf-8").rstrip("\n")
        if '"""' in contenido:
            raise ValueError(f"{archivo.name} contiene comillas triples y no se puede incrustar")
        codigo.append(f'    "{archivo.name}": """\\\n{contenido}\n""",')
    codigo += [
        "}",
        "",
        'Path("configs").mkdir(exist_ok=True)',
        "for nombre, contenido in CONFIGURACIONES.items():",
        '    (Path("configs") / nombre).write_text(contenido, encoding="utf-8")',
        'print("Configuraciones escritas:", ", ".join(CONFIGURACIONES))',
    ]
    return [Celda("markdown", texto, CONFIGS), Celda("code", "\n".join(codigo), CONFIGS)]


# --------------------------------------------------------------------------- montaje


def construir() -> dict:
    celdas: list[Celda] = []
    for ruta_relativa, titulo in SECCIONES:
        if ruta_relativa == CONFIGS:
            celdas += celdas_configs(titulo or "Configuraciones")
            continue
        ruta = RAIZ / ruta_relativa
        if not ruta.exists():
            raise FileNotFoundError(f"Falta {ruta_relativa}, que está en SECCIONES")
        if titulo is None:
            celdas += celdas_percent(ruta.read_text(encoding="utf-8"), ruta_relativa)
        else:
            celdas += celdas_modulo(ruta, titulo)

    return {
        "cells": [c.a_json() for c in celdas],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def serializar(notebook: dict) -> str:
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--comprobar",
        action="store_true",
        help="No escribe nada; sale con código 1 si el notebook no coincide con el código actual",
    )
    args = parser.parse_args()

    contenido = serializar(construir())
    if args.comprobar:
        actual = SALIDA.read_text(encoding="utf-8") if SALIDA.exists() else ""
        if actual != contenido:
            print(
                f"{SALIDA.relative_to(RAIZ)} no está al día. Ejecuta: python herramientas/construir_notebook.py"
            )
            return 1
        print(f"{SALIDA.relative_to(RAIZ)} está al día.")
        return 0

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(contenido, encoding="utf-8")
    num = len(json.loads(contenido)["cells"])
    print(f"Escrito {SALIDA.relative_to(RAIZ)} ({num} celdas).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
