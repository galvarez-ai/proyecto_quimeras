"""Utilidades generales: semillas y normalización de imágenes."""

import os
import random

import numpy as np
import torch


def fijar_semilla(semilla: int, determinista: bool = False) -> torch.Generator:
    """Fija la semilla de Python, NumPy y PyTorch (CPU y CUDA).

    Devuelve un `torch.Generator` sembrado para pasarlo a los `DataLoader` y a los
    sorteos de parejas y máscaras, de modo que no dependan del estado global.
    Con `determinista=True` se fuerzan algoritmos deterministas (más lento en GPU).
    """
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    # Python solo lee PYTHONHASHSEED al arrancar: aquí solo afecta a los procesos que se lancen
    # después. En este proceso el orden de un `set` de cadenas puede cambiar entre ejecuciones,
    # por eso las listas de archivos se ordenan siempre con sorted().
    os.environ["PYTHONHASHSEED"] = str(semilla)
    if determinista:
        # cuBLAS necesita esta variable para dar resultados deterministas en GPU; sin ella,
        # use_deterministic_algorithms(warn_only=True) solo avisa.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    generador = torch.Generator()
    generador.manual_seed(semilla)
    return generador


def semilla_trabajador(id_trabajador: int) -> None:
    """`worker_init_fn` para los DataLoader: cada trabajador hereda una semilla distinta pero fija."""
    # El módulo va después de sumar: NumPy solo acepta semillas en [0, 2³² − 1]
    semilla = (torch.initial_seed() + id_trabajador) % 2**32
    np.random.seed(semilla)
    random.seed(semilla)


def normalizar(imagen_uint8: torch.Tensor) -> torch.Tensor:
    """Pasa una imagen de [0, 255] (uint8) a [−1, 1] (float32), el rango de la salida `tanh`."""
    return imagen_uint8.float() / 127.5 - 1.0


def desnormalizar(imagen: torch.Tensor) -> torch.Tensor:
    """Pasa una imagen de [−1, 1] a [0, 255] (uint8) para guardarla o mostrarla."""
    return ((imagen.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
