"""El notebook generado es válido, autocontenido y ejecuta las definiciones sin el paquete."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _cargar_constructor():
    spec = importlib.util.spec_from_file_location(
        "construir_notebook", RAIZ / "herramientas" / "construir_notebook.py"
    )
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo  # dataclasses necesita el módulo registrado
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(scope="module")
def constructor():
    return _cargar_constructor()


@pytest.fixture(scope="module")
def notebook(constructor):
    return json.loads(constructor.serializar(constructor.construir()))


def _codigo(celda: dict) -> str:
    return "".join(celda["source"])


def test_es_nbformat_4_con_gpu(notebook):
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert all(c["cell_type"] in {"code", "markdown"} for c in notebook["cells"])


def test_todas_las_secciones_existen(constructor):
    for ruta, _ in constructor.SECCIONES:
        if ruta != constructor.CONFIGS:
            assert (RAIZ / ruta).exists(), ruta


def test_no_quedan_imports_internos(notebook):
    patron = re.compile(r"^\s*(from\s+quimeras\b|import\s+quimeras\b)", re.MULTILINE)
    for celda in notebook["cells"]:
        if celda["cell_type"] == "code":
            assert not patron.search(_codigo(celda)), _codigo(celda)[:200]


def test_no_depende_de_github(notebook):
    texto = json.dumps(notebook)
    assert "git+https" not in texto and "pip install -e" not in texto


def test_las_celdas_de_codigo_compilan(notebook):
    for i, celda in enumerate(notebook["cells"]):
        if celda["cell_type"] != "code":
            continue
        # Las órdenes de IPython (!pip, %magic) no son Python
        codigo = "\n".join(
            linea
            for linea in _codigo(celda).splitlines()
            if not linea.lstrip().startswith(("!", "%"))
        )
        compile(codigo, f"celda_{i}", "exec")


def test_las_definiciones_se_ejecutan_sin_el_paquete(notebook):
    """Las celdas que vienen de src/ se ejecutan juntas en un espacio de nombres limpio."""
    espacio: dict = {}
    for celda in notebook["cells"]:
        if celda["cell_type"] == "code" and celda["metadata"].get("fuente", "").startswith("src/"):
            exec(compile(_codigo(celda), "notebook", "exec"), espacio)
    for nombre in (
        "SEMILLA",
        "fijar_semilla",
        "normalizar",
        "Codificador",
        "mezclar",
        "descargar",
        "DatasetParejas",
        "PerdidaPerceptual",
        "entrenar",
        "evaluar_metodo",
        "tabla_latex",
    ):
        assert nombre in espacio, f"Falta {nombre} en el notebook"


def test_incluye_las_configuraciones(notebook):
    texto = json.dumps(notebook)
    for archivo in (RAIZ / "configs").glob("*.yaml"):
        assert archivo.name in texto


def test_src_solo_usa_imports_de_nombres():
    """En src/ los imports internos deben ser `from quimeras.modulo import nombre`.

    `import quimeras.x` o `from quimeras import modulo` dejarían nombres como `config.SEMILLA`
    que no existen en el notebook, donde todo comparte el mismo espacio de nombres.
    """
    prohibido = re.compile(r"^\s*(import\s+quimeras\b|from\s+quimeras\s+import\b)", re.MULTILINE)
    for archivo in (RAIZ / "src" / "quimeras").glob("*.py"):
        assert not prohibido.search(archivo.read_text(encoding="utf-8")), archivo.name


def test_no_hay_nombres_repetidos_entre_modulos():
    """En el notebook todos los módulos comparten espacio de nombres: un nombre repetido pisaría al otro."""
    import ast

    vistos: dict[str, str] = {}
    for archivo in sorted((RAIZ / "src" / "quimeras").glob("*.py")):
        for nodo in ast.parse(archivo.read_text(encoding="utf-8")).body:
            nombres = []
            if isinstance(nodo, ast.FunctionDef | ast.ClassDef):
                nombres = [nodo.name]
            elif isinstance(nodo, ast.Assign):
                nombres = [t.id for t in nodo.targets if isinstance(t, ast.Name)]
            elif isinstance(nodo, ast.AnnAssign) and isinstance(nodo.target, ast.Name):
                nombres = [nodo.target.id]
            for nombre in nombres:
                if nombre.startswith("__"):
                    continue
                assert nombre not in vistos, (
                    f"{nombre} está en {vistos.get(nombre)} y en {archivo.name}"
                )
                vistos[nombre] = archivo.name
