"""Descarga, particiones, caché y DataLoader de parejas de AFHQ.

Orden del procesado (docs/plan_experimentos.md y CLAUDE.md):
1. descargar()             kagglehub, sin credenciales
2. inventario()            recuentos por partición y clase, con assert
3. crear_particiones()     train / validación (500 por clase de train) / test (carpeta val de Kaggle)
4. construir_cache()       512 → 128 px, bicúbico con antialias, uint8 en .npy
5. DatasetParejas          parejas (A, B) de clases distintas, combinaciones equilibradas, solo volteo
6. sortear_parejas_test()  1.500 parejas fijas → results/parejas_test.csv
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from quimeras.config import (
    CLASES,
    COMBINACIONES,
    CSV_PAREJAS_TEST,
    DATASET_KAGGLE,
    DIR_DATOS,
    PAREJAS_TEST_POR_COMBINACION,
    RECUENTOS_ESPERADOS,
    SEMILLA,
    VALIDACION_POR_CLASE,
)
from quimeras.utilidades import normalizar, semilla_trabajador

EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png"}


def descargar() -> Path:
    """Descarga AFHQ de Kaggle con `kagglehub` y devuelve la carpeta `afhq` (con `train/` y `val/`).

    `kagglehub` descarga los datasets públicos sin credenciales ni `kaggle.json`, así que el
    notebook funciona en cualquier cuenta de Colab. La descarga se guarda en caché: si ya
    está, no se repite.
    """
    import kagglehub  # solo hace falta aquí; Colab lo instala en la sección 0

    return buscar_raiz_afhq(Path(kagglehub.dataset_download(DATASET_KAGGLE)))


def buscar_raiz_afhq(ruta: Path) -> Path:
    """Busca, dentro de la descarga, la carpeta que contiene `train/` y `val/`."""
    ruta = Path(ruta)
    candidatas = [ruta] + sorted(p.parent for p in ruta.rglob("train") if p.is_dir())
    for candidata in candidatas:
        if (candidata / "train").is_dir() and (candidata / "val").is_dir():
            return candidata
    raise FileNotFoundError(f"No hay carpetas train/ y val/ dentro de {ruta}")


def listar_imagenes(ruta_dataset: Path) -> pd.DataFrame:
    """Tabla con todas las imágenes de AFHQ: ruta, archivo relativo, carpeta de Kaggle, clase y etiqueta.

    Los archivos se ordenan con `sorted()` para que el orden, y con él las particiones y las
    parejas, sea el mismo en cualquier ordenador.
    """
    ruta_dataset = Path(ruta_dataset)
    filas = []
    for carpeta in ("train", "val"):
        for etiqueta, clase in enumerate(CLASES):
            for ruta in sorted((ruta_dataset / carpeta / clase).iterdir()):
                if ruta.suffix.lower() in EXTENSIONES_IMAGEN:
                    filas.append(
                        {
                            "ruta": str(ruta),
                            "archivo": ruta.relative_to(ruta_dataset).as_posix(),
                            "carpeta": carpeta,
                            "clase": clase,
                            "etiqueta": etiqueta,
                        }
                    )
    return pd.DataFrame(filas)


def inventario(ruta_dataset: Path, esperados: dict | None = RECUENTOS_ESPERADOS) -> pd.DataFrame:
    """Cuenta las imágenes por carpeta y clase y comprueba que coinciden con las esperadas.

    Si Kaggle publicara otra versión del dataset, los números del PDF dejarían de ser
    reproducibles; este assert lo detecta en la primera celda en vez de al final.
    """
    imagenes = listar_imagenes(ruta_dataset)
    recuentos = imagenes.pivot_table(
        index="clase", columns="carpeta", values="archivo", aggfunc="count", fill_value=0
    )
    if esperados is not None:
        for (carpeta, clase), esperado in esperados.items():
            obtenido = int(recuentos.loc[clase, carpeta])
            assert obtenido == esperado, (
                f"{carpeta}/{clase}: {obtenido} imágenes, esperadas {esperado}"
            )
    return recuentos


def crear_particiones(
    ruta_dataset: Path, semilla: int, por_clase: int = VALIDACION_POR_CLASE
) -> dict[str, pd.DataFrame]:
    """Crea las tres particiones: train, validación (sacada de train) y test (la carpeta `val` de Kaggle).

    El test es intocable hasta las tablas finales, así que todas las decisiones (pesos de las
    pérdidas, parada temprana, elección del modelo) se toman con una validación propia:
    `por_clase` imágenes de cada clase de la carpeta `train`, elegidas al azar con `semilla`.
    Así las tres clases quedan igual de representadas y ninguna imagen está en dos particiones.
    """
    imagenes = listar_imagenes(ruta_dataset)
    rng = np.random.default_rng(semilla)
    entrenamiento = imagenes[imagenes["carpeta"] == "train"]
    elegidas = []
    for clase in CLASES:
        indices = entrenamiento.index[entrenamiento["clase"] == clase].to_numpy()
        elegidas.extend(rng.permutation(indices)[:por_clase])
    en_validacion = entrenamiento.index.isin(elegidas)

    def ordenar(tabla: pd.DataFrame) -> pd.DataFrame:
        tabla = tabla.sort_values(["etiqueta", "archivo"]).drop(columns="carpeta")
        return tabla.reset_index(drop=True)

    return {
        "train": ordenar(entrenamiento[~en_validacion]),
        "validacion": ordenar(entrenamiento[en_validacion]),
        "test": ordenar(imagenes[imagenes["carpeta"] == "val"]),
    }


def _cargar_imagen(ruta: str, resolucion: int) -> np.ndarray:
    with Image.open(ruta) as imagen:
        # El bicúbico de PIL filtra al reducir (antialias): 512 → 128 sin aliasing
        imagen = imagen.convert("RGB").resize((resolucion, resolucion), Image.Resampling.BICUBIC)
        return np.asarray(imagen, dtype=np.uint8)


def construir_cache(
    particiones: dict[str, pd.DataFrame], resolucion: int, directorio: Path | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """Redimensiona todas las imágenes una sola vez (512 → 128 px, bicúbico) y las guarda como `uint8` en `.npy`.

    Decodificar y redimensionar un JPEG de 512 px en cada época sería el cuello de botella en
    Colab; con la caché, cada época solo lee un array de memoria. Se guarda en `uint8`
    (4 veces menos que `float32`) y se normaliza a [−1, 1] al servir cada imagen. Si la caché
    ya existe y corresponde a las mismas particiones, se reutiliza.
    """
    directorio = Path(directorio) if directorio else DIR_DATOS / f"cache_{resolucion}"
    directorio.mkdir(parents=True, exist_ok=True)
    cache = {}
    for nombre, tabla in particiones.items():
        ruta_imagenes = directorio / f"{nombre}_imagenes.npy"
        ruta_archivos = directorio / f"{nombre}_archivos.txt"
        archivos = "\n".join(tabla["archivo"])
        vigente = ruta_imagenes.exists() and ruta_archivos.exists()
        if not (vigente and ruta_archivos.read_text(encoding="utf-8") == archivos):
            imagenes = np.lib.format.open_memmap(
                ruta_imagenes,
                mode="w+",
                dtype=np.uint8,
                shape=(len(tabla), resolucion, resolucion, 3),
            )
            with ThreadPoolExecutor(max_workers=os.cpu_count()) as hilos:
                cargadas = hilos.map(lambda ruta: _cargar_imagen(ruta, resolucion), tabla["ruta"])
                for i, imagen in enumerate(
                    tqdm(cargadas, total=len(tabla), desc=f"Caché {nombre}")
                ):
                    imagenes[i] = imagen
            imagenes.flush()
            del imagenes
            # El índice de archivos se escribe al final: si se corta a medias, se rehace
            ruta_archivos.write_text(archivos, encoding="utf-8")
        cache[nombre] = {
            "imagenes": np.load(ruta_imagenes, mmap_mode="r"),
            "etiquetas": tabla["etiqueta"].to_numpy(dtype=np.int64),
        }
    return cache


def _a_tensor(imagen: np.ndarray, voltear: bool) -> torch.Tensor:
    if voltear:
        imagen = imagen[:, ::-1]
    # Copia: la caché se abre en solo lectura (memmap) y PyTorch quiere memoria escribible
    return normalizar(torch.from_numpy(np.array(imagen)).permute(2, 0, 1))


class DatasetImagenes(Dataset):
    """Sirve imágenes sueltas de la caché en [−1, 1] con su etiqueta (para validar y para el clasificador).

    El único aumento posible es el volteo horizontal (p = 0,5): rotaciones, recortes o cambios
    de color romperían la alineación de las caras, de la que depende la mezcla por regiones.
    El sorteo del volteo depende solo de (semilla, época, índice), así que es reproducible
    aunque cambie el número de trabajadores del DataLoader.
    """

    def __init__(
        self,
        imagenes: np.ndarray,
        etiquetas: np.ndarray,
        aumento: str = "ninguno",
        semilla: int = SEMILLA,
    ) -> None:
        if aumento not in ("volteo", "ninguno"):
            raise ValueError(f"Aumento no permitido: {aumento} (solo «volteo» o «ninguno»)")
        self.imagenes, self.etiquetas = imagenes, etiquetas
        self.aumento, self.semilla, self.epoca = aumento, semilla, 0

    def fijar_epoca(self, epoca: int) -> None:
        self.epoca = epoca

    def _voltear(self, rng: np.random.Generator) -> bool:
        return self.aumento == "volteo" and rng.random() < 0.5

    def __len__(self) -> int:
        return len(self.imagenes)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng([self.semilla, self.epoca, i])
        return _a_tensor(self.imagenes[i], self._voltear(rng)), int(self.etiquetas[i])


class DatasetParejas(DatasetImagenes):
    """Sirve parejas (A, B) de caras de clases distintas para entrenar el modelo B.

    En cada elemento se sortea una de las tres combinaciones (gato-perro, gato-salvaje,
    perro-salvaje) con la misma probabilidad y el orden (quién es A), y después una imagen al
    azar de cada clase. Así las tres combinaciones están equilibradas aunque las clases no
    tengan el mismo número de imágenes. Devuelve (A, B, clase_A, clase_B).
    """

    def __init__(
        self,
        imagenes: np.ndarray,
        etiquetas: np.ndarray,
        aumento: str = "volteo",
        semilla: int = SEMILLA,
    ) -> None:
        super().__init__(imagenes, etiquetas, aumento, semilla)
        self.por_clase = [np.flatnonzero(etiquetas == k) for k in range(len(CLASES))]
        self.combinaciones = [(CLASES.index(a), CLASES.index(b)) for a, b in COMBINACIONES]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        rng = np.random.default_rng([self.semilla, self.epoca, i])
        clase_a, clase_b = self.combinaciones[rng.integers(len(self.combinaciones))]
        if rng.random() < 0.5:
            clase_a, clase_b = clase_b, clase_a
        indice_a = rng.choice(self.por_clase[clase_a])
        indice_b = rng.choice(self.por_clase[clase_b])
        a = _a_tensor(self.imagenes[indice_a], self._voltear(rng))
        b = _a_tensor(self.imagenes[indice_b], self._voltear(rng))
        return a, b, clase_a, clase_b


def crear_cargador(
    datos: Dataset,
    lote: int,
    barajar: bool,
    semilla: int = SEMILLA,
    trabajadores: int = 2,
    descartar_ultimo: bool = False,
) -> DataLoader:
    """DataLoader reproducible: generador propio sembrado y semilla fija en cada trabajador.

    Colab gratuito tiene 2 CPU, de ahí los 2 trabajadores por defecto.
    """
    return DataLoader(
        datos,
        batch_size=lote,
        shuffle=barajar,
        num_workers=trabajadores,
        worker_init_fn=semilla_trabajador,
        generator=torch.Generator().manual_seed(semilla),
        pin_memory=torch.cuda.is_available(),
        drop_last=descartar_ultimo,
    )


def sortear_parejas(
    particion: pd.DataFrame,
    semilla: int,
    por_combinacion: int = PAREJAS_TEST_POR_COMBINACION,
    ruta_csv: Path | None = None,
) -> pd.DataFrame:
    """Sortea las parejas fijas de evaluación: `por_combinacion` por cada combinación de clases.

    Para cada combinación (gato-perro, gato-salvaje, perro-salvaje) se barajan las imágenes de
    cada clase con `semilla` y se emparejan en orden, así que cada imagen sale una vez como A y
    una vez como B en cada combinación. Si `ruta_csv` ya existe, se leen de ahí y no se
    vuelven a sortear: todos los modelos se evalúan con exactamente las mismas parejas.
    El CSV guarda rutas relativas a la carpeta `afhq`, nunca rutas de un ordenador concreto.
    """
    if ruta_csv is not None and Path(ruta_csv).exists():
        parejas = pd.read_csv(ruta_csv)
        for lado in ("a", "b"):
            coinciden = (
                particion["archivo"].to_numpy()[parejas[f"indice_{lado}"]]
                == parejas[f"archivo_{lado}"]
            )
            if not coinciden.all():
                raise ValueError(f"{ruta_csv} no corresponde a esta partición: ¿cambió el dataset?")
        return parejas

    rng = np.random.default_rng(semilla)
    filas = []
    for clase_a, clase_b in COMBINACIONES:
        indices_a = rng.permutation(particion.index[particion["clase"] == clase_a].to_numpy())
        indices_b = rng.permutation(particion.index[particion["clase"] == clase_b].to_numpy())
        if min(len(indices_a), len(indices_b)) < por_combinacion:
            raise ValueError(f"No hay {por_combinacion} imágenes de {clase_a} y {clase_b}")
        for ia, ib in zip(indices_a[:por_combinacion], indices_b[:por_combinacion], strict=True):
            filas.append(
                {
                    "combinacion": f"{clase_a}-{clase_b}",
                    "indice_a": int(ia),
                    "archivo_a": particion.at[ia, "archivo"],
                    "clase_a": clase_a,
                    "indice_b": int(ib),
                    "archivo_b": particion.at[ib, "archivo"],
                    "clase_b": clase_b,
                }
            )
    parejas = pd.DataFrame(filas)
    if ruta_csv is not None:
        Path(ruta_csv).parent.mkdir(parents=True, exist_ok=True)
        parejas.to_csv(ruta_csv, index=False)
    return parejas


def sortear_parejas_test(
    test: pd.DataFrame, semilla: int, ruta_csv: Path = CSV_PAREJAS_TEST
) -> pd.DataFrame:
    """Las 1.500 parejas de test (500 por combinación), guardadas en `results/parejas_test.csv`.

    Es la lista que usan todos los modelos y baselines en las tablas finales.
    """
    return sortear_parejas(test, semilla, PAREJAS_TEST_POR_COMBINACION, ruta_csv)


def cache_sintetica(
    por_clase: int, resolucion: int, semilla: int = SEMILLA
) -> dict[str, dict[str, np.ndarray]]:
    """Caché con imágenes aleatorias y la misma estructura que `construir_cache`, sin descargar nada.

    Solo sirve para la prueba de humo del entrenamiento y para los tests: comprueba que el
    código funciona de principio a fin, no que aprenda algo.
    """
    rng = np.random.default_rng(semilla)
    etiquetas = np.repeat(np.arange(len(CLASES), dtype=np.int64), por_clase)
    return {
        nombre: {
            "imagenes": rng.integers(
                0, 256, (len(etiquetas), resolucion, resolucion, 3), dtype=np.uint8
            ),
            "etiquetas": etiquetas,
        }
        for nombre in ("train", "validacion", "test")
    }
