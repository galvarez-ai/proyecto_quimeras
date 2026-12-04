"""Utilidades generales: semillas, estado de los RNG, normalización de imágenes y descarga de pesos."""

import hashlib
import os
import random
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch

# Media y desviación de ImageNet: solo se usan a la entrada de VGG, ResNet e Inception
MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESVIACION_IMAGENET = (0.229, 0.224, 0.225)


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


def a_imagenet(imagen: torch.Tensor) -> torch.Tensor:
    """Pasa un lote (N, 3, H, W) de [−1, 1] a la normalización de ImageNet.

    Las redes preentrenadas (VGG de la pérdida perceptual, ResNet del clasificador) se
    entrenaron con imágenes en [0, 1] normalizadas con la media y la desviación de ImageNet;
    nuestro generador trabaja en [−1, 1]. Esta conversión solo se aplica a su entrada.
    """
    media = imagen.new_tensor(MEDIA_IMAGENET).view(1, 3, 1, 1)
    desviacion = imagen.new_tensor(DESVIACION_IMAGENET).view(1, 3, 1, 1)
    return ((imagen + 1.0) / 2.0 - media) / desviacion


def estado_rng() -> dict:
    """Guarda el estado de todos los generadores aleatorios para meterlo en un checkpoint.

    Al reanudar un entrenamiento cortado, restaurar este estado hace que los sorteos
    posteriores sean los mismos que si no se hubiera cortado.
    """
    estado = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        estado["cuda"] = torch.cuda.get_rng_state_all()
    return estado


def restaurar_rng(estado: dict) -> None:
    """Restaura el estado guardado con `estado_rng`."""
    random.setstate(estado["python"])
    np.random.set_state(estado["numpy"])
    torch.set_rng_state(estado["torch"])
    if "cuda" in estado and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(estado["cuda"])


def sha256(ruta: Path) -> str:
    """Calcula el SHA-256 de un archivo, para comprobar que unos pesos descargados son los publicados."""
    resumen = hashlib.sha256()
    with open(ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            resumen.update(bloque)
    return resumen.hexdigest()


def descargar_pesos(url: str, sha256_esperado: str, destino: Path) -> Path:
    """Descarga unos pesos publicados y comprueba su hash antes de usarlos.

    Con `ENTRENAR = False` el notebook no reentrena: usa estos pesos. Comprobar el SHA-256
    garantiza que el profesorado evalúa exactamente el modelo del PDF. Si el archivo ya
    existe con el hash correcto, no se vuelve a descargar.
    """
    destino = Path(destino)
    if not (destino.exists() and sha256(destino) == sha256_esperado):
        destino.parent.mkdir(parents=True, exist_ok=True)
        temporal = destino.with_suffix(destino.suffix + ".parcial")
        with urllib.request.urlopen(url) as respuesta, open(temporal, "wb") as archivo:
            shutil.copyfileobj(respuesta, archivo)
        temporal.replace(destino)
    obtenido = sha256(destino)
    if obtenido != sha256_esperado:
        raise ValueError(f"Hash de {destino.name} incorrecto: {obtenido} ≠ {sha256_esperado}")
    return destino
