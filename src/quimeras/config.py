"""Constantes compartidas del proyecto.

Todo lo que deba ser igual en el notebook, en los tests y en los scripts vive aquí.
"""

from pathlib import Path

# Reproducibilidad
SEMILLA = 42

# Datos
DATASET_KAGGLE = "andrewmvd/animal-faces"
CLASES = ("cat", "dog", "wild")
# Las tres combinaciones de clases distintas; el orden fija qué animal es A y cuál B
COMBINACIONES = (("cat", "dog"), ("cat", "wild"), ("dog", "wild"))
RESOLUCION_ORIGINAL = 512
RESOLUCION = 128  # única resolución: entrada 128×128×3
VALIDACION_POR_CLASE = 500  # sacadas de la carpeta train de Kaggle, estratificado
PAREJAS_TEST_POR_COMBINACION = 500  # gato-perro, gato-salvaje, perro-salvaje → 1.500
# Imágenes por carpeta de Kaggle (partición, clase). Si el dataset cambia, inventario() falla.
RECUENTOS_ESPERADOS = {
    ("train", "cat"): 5153,
    ("train", "dog"): 4739,
    ("train", "wild"): 4738,
    ("val", "cat"): 500,
    ("val", "dog"): 500,
    ("val", "wild"): 500,
}

# Arquitectura (ver docs/arquitectura.md)
CANALES_LATENTE = 256
LADO_LATENTE = 8  # modelo de referencia a 128 px: latente 8×8×256
LADOS_LATENTE = (4, 8, 16)  # los que prueba E3; la configuración lo elige con modelo.lado_latente
LADO_SALIDA_DISCRIMINADOR = 15  # a 128 px

# Evaluación
ALFAS_CURVA = (0.0, 0.25, 0.5, 0.75, 1.0)
PAREJAS_REJILLA = 16  # parejas fijas de las figuras y de la encuesta humana
REPETICIONES_BOOTSTRAP = 1000

# Pesos publicados para ejecutar con ENTRENAR = False: ruta dentro de DIR_CHECKPOINTS →
# (URL pública, SHA-256). Por ejemplo "e6_final_s42/mejor.pt", "e6_final_s42/resumen.json" y
# "clasificador.pt", más el mejor.pt y el resumen.json de cada experimento de E2 y E5.
# Se rellena al publicar los pesos entrenados (GitHub Releases o un Drive público).
PESOS_PUBLICADOS: dict[str, tuple[str, str]] = {}

# Rutas relativas a la raíz del repositorio. En el notebook no existe __file__ y la raíz es
# el directorio de trabajo (/content en Colab).
RAIZ = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
DIR_DATOS = RAIZ / "data"
DIR_CHECKPOINTS = RAIZ / "checkpoints"
DIR_SALIDAS = RAIZ / "outputs"
DIR_RESULTADOS = RAIZ / "results"
CSV_METRICAS = DIR_RESULTADOS / "metricas.csv"
CSV_PAREJAS_TEST = DIR_RESULTADOS / "parejas_test.csv"
CSV_PAREJAS_VALIDACION = DIR_RESULTADOS / "parejas_validacion.csv"
