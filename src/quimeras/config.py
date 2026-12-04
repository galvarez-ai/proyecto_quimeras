"""Constantes compartidas del proyecto.

Todo lo que deba ser igual en el notebook, en los tests y en los scripts vive aquí.
"""

from pathlib import Path

# Reproducibilidad
SEMILLA = 42

# Datos
DATASET_KAGGLE = "andrewmvd/animal-faces"
CLASES = ("cat", "dog", "wild")
RESOLUCION_ORIGINAL = 512
RESOLUCION = 128  # única resolución: entrada 128×128×3, latente 8×8×256
VALIDACION_POR_CLASE = 500  # sacadas de la carpeta train de Kaggle, estratificado
PAREJAS_TEST_POR_COMBINACION = 500  # gato-perro, gato-salvaje, perro-salvaje → 1.500

# Arquitectura (ver docs/arquitectura.md)
CANALES_LATENTE = 256
LADO_LATENTE = 8  # a 128 px
LADO_SALIDA_DISCRIMINADOR = 15  # a 128 px

# Rutas relativas a la raíz del repositorio. En el notebook no existe __file__ y la raíz es
# el directorio de trabajo (/content en Colab).
RAIZ = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
DIR_DATOS = RAIZ / "data"
DIR_CHECKPOINTS = RAIZ / "checkpoints"
DIR_SALIDAS = RAIZ / "outputs"
DIR_RESULTADOS = RAIZ / "results"
CSV_METRICAS = DIR_RESULTADOS / "metricas.csv"
CSV_PAREJAS_TEST = DIR_RESULTADOS / "parejas_test.csv"
