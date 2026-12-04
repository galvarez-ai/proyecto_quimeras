"""Descarga, particiones, caché y DataLoader de parejas de AFHQ.

Orden del procesado (docs/plan_experimentos.md y CLAUDE.md):
1. descargar()             kagglehub, sin credenciales
2. inventario()            recuentos por partición y clase, con assert
3. crear_particiones()     train / validación (500 por clase de train) / test (carpeta val de Kaggle)
4. construir_cache()       512 → 128 px, bicúbico con antialias, uint8 en .npy
5. DatasetParejas          parejas (A, B) de clases distintas, combinaciones equilibradas, solo volteo
6. sortear_parejas_test()  1.500 parejas fijas → results/parejas_test.csv
Todavía sin implementar.
"""


def descargar():
    raise NotImplementedError


def inventario(ruta_dataset):
    raise NotImplementedError


def crear_particiones(ruta_dataset, semilla):
    raise NotImplementedError


def construir_cache(particiones, resolucion):
    raise NotImplementedError


def sortear_parejas_test(test, semilla):
    raise NotImplementedError
