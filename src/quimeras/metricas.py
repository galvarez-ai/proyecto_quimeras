"""Métricas de evaluación: fusión (F), curva p_B(α), realismo (KID/FID), parecido a los padres (LPIPS) y bootstrap.

- puntuacion_fusion: F = 2 · min(p_A, p_B) con un clasificador ResNet-18 entrenado solo con train.
- calcular_curva_alfa: p_B(α) para α en {0, 0.25, 0.5, 0.75, 1}.
- calcular_kid: torchmetrics KernelInceptionDistance frente a caras reales (FID solo como referencia).
- lpips_padres: distancia LPIPS a cada padre.
- bootstrap: intervalos del 95 % sobre las 1.500 parejas.
Todos los métodos (baselines y modelos) se evalúan con las mismas parejas fijas.
"""

import subprocess
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from tqdm.auto import tqdm

from quimeras.config import (
    ALFAS_CURVA,
    CLASES,
    CSV_METRICAS,
    DIR_CHECKPOINTS,
    RAIZ,
    REPETICIONES_BOOTSTRAP,
    SEMILLA,
)
from quimeras.datos import DatasetImagenes, crear_cargador
from quimeras.entrenamiento import (
    cargar_config,
    cargar_modelo,
    evaluar_reconstruccion,
    leer_resumen,
    nombre_experimento,
)
from quimeras.modelos import metodo_fusion
from quimeras.utilidades import a_imagenet, desnormalizar, fijar_semilla, normalizar

COLUMNAS_METRICAS = [
    "experimento",
    "variante",
    "semilla",
    "resolucion",
    "epocas",
    "particion",
    "F",
    "F_ic_bajo",
    "F_ic_alto",
    "KID",
    "KID_std",
    "FID",
    "LPIPS_A",
    "LPIPS_B",
    "L1_rec",
    "horas_gpu",
    "fecha",
    "commit",
]


def crear_clasificador(preentrenada: bool = True) -> nn.Module:
    """ResNet-18 preentrenada en ImageNet con la última capa cambiada por una de 3 clases (gato, perro, salvaje).

    Es el «juez» de la métrica de fusión: si en una quimera reconoce a la vez el animal A y
    el B, la fusión ha funcionado. `preentrenada=False` solo sirve para los tests.
    """
    modelo = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if preentrenada else None)
    modelo.fc = nn.Linear(modelo.fc.in_features, len(CLASES))
    return modelo


def entrenar_clasificador(
    cache: dict,
    dispositivo: torch.device,
    directorio: Path = DIR_CHECKPOINTS,
    epocas: int = 3,
    lote: int = 64,
    lr: float = 1e-4,
    semilla: int = SEMILLA,
    preentrenada: bool = True,
    trabajadores: int = 2,
) -> tuple[nn.Module, float]:
    """Ajuste fino del clasificador **solo con train** y su precisión en validación.

    Si el clasificador viera imágenes de test, las reconocería mejor de lo normal y la
    puntuación de fusión saldría inflada; por eso nunca toca el test, y la validación solo se
    usa para comprobar que clasifica bien. Si ya existe `clasificador.pt`, se carga.
    """
    ruta = Path(directorio) / "clasificador.pt"
    modelo = crear_clasificador(preentrenada).to(dispositivo)
    if ruta.exists():
        estado = torch.load(ruta, map_location="cpu", weights_only=False)
        modelo.load_state_dict(estado["modelo"])
        return modelo.eval(), estado["precision_val"]

    fijar_semilla(semilla)
    entrenamiento = DatasetImagenes(
        cache["train"]["imagenes"], cache["train"]["etiquetas"], "volteo", semilla
    )
    cargador = crear_cargador(entrenamiento, lote, True, semilla, trabajadores)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
    escalador = torch.amp.GradScaler("cuda", enabled=dispositivo.type == "cuda")
    for epoca in range(epocas):
        modelo.train()
        entrenamiento.fijar_epoca(epoca)
        for x, y in tqdm(cargador, desc=f"Clasificador, época {epoca}"):
            x, y = x.to(dispositivo), y.to(dispositivo)
            with torch.autocast(
                dispositivo.type, dtype=torch.float16, enabled=dispositivo.type == "cuda"
            ):
                perdida = F.cross_entropy(modelo(a_imagenet(x)), y)
            optimizador.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.step(optimizador)
            escalador.update()

    validacion = DatasetImagenes(cache["validacion"]["imagenes"], cache["validacion"]["etiquetas"])
    aciertos = 0
    for x, y in crear_cargador(validacion, lote, False, semilla, trabajadores):
        aciertos += int((probabilidades(modelo, x, dispositivo).argmax(1) == y).sum())
    precision = aciertos / len(validacion)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"modelo": modelo.state_dict(), "precision_val": precision}, ruta)
    print(f"Precisión del clasificador en validación: {precision:.3f}")
    return modelo.eval(), precision


@torch.no_grad()
def probabilidades(
    clasificador: nn.Module, imagenes: torch.Tensor, dispositivo: torch.device
) -> torch.Tensor:
    """Probabilidad de cada clase para un lote de imágenes en [−1, 1] (se pasan a ImageNet dentro)."""
    clasificador.eval()
    logits = clasificador(a_imagenet(imagenes.to(dispositivo)))
    return logits.float().softmax(dim=1).cpu()


def puntuacion_fusion(
    p: torch.Tensor, clase_a: torch.Tensor, clase_b: torch.Tensor
) -> torch.Tensor:
    """F = 2 · min(p_A, p_B) para cada quimera: 1 si el clasificador duda al 50 % entre A y B, 0 si solo ve uno.

    Premia que estén los dos animales a la vez: una copia de A (p_A = 1, p_B = 0) da 0, igual
    que una imagen que no parece ni A ni B.
    """
    filas = torch.arange(len(p))
    return 2 * torch.minimum(p[filas, clase_a], p[filas, clase_b])


def bootstrap(
    valores: np.ndarray, repeticiones: int = REPETICIONES_BOOTSTRAP, semilla: int = SEMILLA
) -> tuple[float, float, float]:
    """Media e intervalo de confianza del 95 % por bootstrap (remuestreo con reemplazo de las parejas).

    Permite decir si la diferencia entre dos modelos es mayor que el ruido de haber elegido
    estas 1.500 parejas y no otras.
    """
    valores = np.asarray(valores, dtype=np.float64)
    rng = np.random.default_rng(semilla)
    medias = valores[rng.integers(0, len(valores), (repeticiones, len(valores)))].mean(axis=1)
    bajo, alto = np.percentile(medias, [2.5, 97.5])
    return float(valores.mean()), float(bajo), float(alto)


def _parejas_en_lotes(parejas: pd.DataFrame, imagenes: np.ndarray, lote: int):
    for inicio in range(0, len(parejas), lote):
        tramo = parejas.iloc[inicio : inicio + lote]
        a = normalizar(torch.from_numpy(imagenes[tramo["indice_a"].to_numpy()]).permute(0, 3, 1, 2))
        b = normalizar(torch.from_numpy(imagenes[tramo["indice_b"].to_numpy()]).permute(0, 3, 1, 2))
        yield tramo, a, b


@torch.no_grad()
def generar_quimeras(
    metodo: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    parejas: pd.DataFrame,
    imagenes: np.ndarray,
    dispositivo: torch.device,
    lote: int = 64,
) -> np.ndarray:
    """Aplica un método de fusión a todas las parejas y devuelve las quimeras en `uint8` (N, H, W, 3).

    `metodo(a, b)` recibe lotes en [−1, 1] y devuelve las quimeras en [−1, 1]: vale igual un
    baseline (`mezcla_pixeles`, `collage`) que el modelo B con una máscara fija.
    """
    salidas = []
    for _, a, b in _parejas_en_lotes(parejas, imagenes, lote):
        quimeras = metodo(a.to(dispositivo), b.to(dispositivo)).float()
        salidas.append(desnormalizar(quimeras).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(salidas)


def _a_lotes_uint8(imagenes: np.ndarray, lote: int):
    for inicio in range(0, len(imagenes), lote):
        yield torch.from_numpy(np.array(imagenes[inicio : inicio + lote])).permute(0, 3, 1, 2)


@torch.no_grad()
def calcular_curva_alfa(
    metodo_alfa: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    parejas: pd.DataFrame,
    imagenes: np.ndarray,
    clasificador: nn.Module,
    dispositivo: torch.device,
    alfas: tuple[float, ...] = ALFAS_CURVA,
    lote: int = 64,
) -> pd.DataFrame:
    """Probabilidad media de la clase B según α, de α = 0 (todo B) a α = 1 (todo A).

    Una buena fusión da una curva que baja de forma gradual; un salto brusco indica que el
    decodificador no sabe representar mezclas intermedias.
    """
    clase_b = torch.tensor([CLASES.index(c) for c in parejas["clase_b"]])
    filas = []
    for alfa in alfas:
        quimeras = generar_quimeras(
            lambda a, b, alfa=alfa: metodo_alfa(a, b, alfa), parejas, imagenes, dispositivo, lote
        )
        p = torch.cat(
            [
                probabilidades(clasificador, normalizar(x), dispositivo)
                for x in _a_lotes_uint8(quimeras, lote)
            ]
        )
        filas.append({"alfa": alfa, "p_B": float(p[torch.arange(len(p)), clase_b].mean())})
    return pd.DataFrame(filas)


@torch.no_grad()
def calcular_kid(
    quimeras: np.ndarray, reales: np.ndarray, dispositivo: torch.device, lote: int = 64
) -> dict[str, float]:
    """KID (y FID como referencia) entre las quimeras y caras reales, con las características de Inception.

    Miden si la distribución de las quimeras se parece a la de caras reales: cuanto menor,
    más realistas. Usamos KID como métrica principal porque, a diferencia del FID, no está
    sesgada con pocas imágenes (aquí 1.500).
    """
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    kid = KernelInceptionDistance(subset_size=min(1000, len(quimeras), len(reales))).to(dispositivo)
    fid = FrechetInceptionDistance(feature=2048).to(dispositivo)
    for metrica in (kid, fid):
        for x in _a_lotes_uint8(reales, lote):
            metrica.update(x.to(dispositivo), real=True)
        for x in _a_lotes_uint8(quimeras, lote):
            metrica.update(x.to(dispositivo), real=False)
    media, desviacion = kid.compute()
    return {"KID": float(media), "KID_std": float(desviacion), "FID": float(fid.compute())}


@torch.no_grad()
def lpips_padres(
    quimeras: np.ndarray,
    parejas: pd.DataFrame,
    imagenes: np.ndarray,
    dispositivo: torch.device,
    lote: int = 64,
) -> dict[str, float]:
    """Distancia perceptual LPIPS media de cada quimera a su padre A y a su padre B.

    Complementa a F: una quimera equilibrada queda a una distancia parecida de los dos;
    si LPIPS_A es mucho menor que LPIPS_B, la mezcla se parece casi solo a A.
    """
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    lpips = {
        lado: LearnedPerceptualImagePatchSimilarity(net_type="alex").to(dispositivo)
        for lado in "AB"
    }
    for (_, a, b), q in zip(
        _parejas_en_lotes(parejas, imagenes, lote), _a_lotes_uint8(quimeras, lote), strict=True
    ):
        q = normalizar(q).to(dispositivo)
        lpips["A"].update(q, a.to(dispositivo))
        lpips["B"].update(q, b.to(dispositivo))
    return {f"LPIPS_{lado}": float(metrica.compute()) for lado, metrica in lpips.items()}


def evaluar_metodo(
    metodo: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    parejas: pd.DataFrame,
    particion: dict[str, np.ndarray],
    clasificador: nn.Module,
    dispositivo: torch.device,
    lote: int = 64,
) -> tuple[dict[str, float], np.ndarray]:
    """Evalúa un método de fusión sobre las parejas fijas: F con su intervalo, KID, FID y LPIPS a cada padre.

    `particion` es la caché de la partición de las parejas (validación para decidir, test
    solo para las tablas finales). Devuelve las métricas y las quimeras, para las figuras.
    """
    imagenes = particion["imagenes"]
    quimeras = generar_quimeras(metodo, parejas, imagenes, dispositivo, lote)
    p = torch.cat(
        [
            probabilidades(clasificador, normalizar(x), dispositivo)
            for x in _a_lotes_uint8(quimeras, lote)
        ]
    )
    clase_a = torch.tensor([CLASES.index(c) for c in parejas["clase_a"]])
    clase_b = torch.tensor([CLASES.index(c) for c in parejas["clase_b"]])
    media, bajo, alto = bootstrap(puntuacion_fusion(p, clase_a, clase_b).numpy())
    metricas = {"F": media, "F_ic_bajo": bajo, "F_ic_alto": alto}
    metricas.update(calcular_kid(quimeras, imagenes, dispositivo, lote))
    metricas.update(lpips_padres(quimeras, parejas, imagenes, dispositivo, lote))
    return metricas, quimeras


def _commit_actual() -> str:
    try:
        salida = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=RAIZ,
            capture_output=True,
            text=True,
            check=True,
        )
        return salida.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "sin-git"  # en Colab el notebook no es un repositorio


def anadir_fila_metricas(fila: dict, ruta: Path = CSV_METRICAS) -> None:
    """Añade una fila a `results/metricas.csv`, con la fecha y el commit, en el orden de columnas fijo.

    Todas las cifras del PDF salen de este CSV, generado por código. Las columnas que no se
    midan en un experimento quedan vacías.
    """
    desconocidas = set(fila) - set(COLUMNAS_METRICAS)
    if desconocidas:
        raise ValueError(f"Columnas desconocidas en metricas.csv: {desconocidas}")
    fila = {"fecha": date.today().isoformat(), "commit": _commit_actual(), **fila}
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    nueva = pd.DataFrame([fila], columns=COLUMNAS_METRICAS)
    nueva.to_csv(ruta, mode="a", header=not ruta.exists() or ruta.stat().st_size == 0, index=False)


def registrar_evaluacion(
    experimento: str,
    variante: str,
    metodo: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    parejas: pd.DataFrame,
    cache: dict,
    nombre_particion: str,
    clasificador: nn.Module,
    dispositivo: torch.device,
    ruta_csv: Path = CSV_METRICAS,
    **extra,
) -> tuple[dict[str, float], np.ndarray]:
    """Evalúa un método sobre las parejas de una partición y añade la fila a `results/metricas.csv`.

    `nombre_particion` es «validacion» para las decisiones (E2, E4, E5) y «test» solo para
    las tablas finales. `extra` admite columnas como `semilla`, `epocas`, `L1_rec` u `horas_gpu`.
    """
    if nombre_particion not in ("validacion", "test"):
        raise ValueError(f"Partición desconocida: {nombre_particion}")
    particion = cache[nombre_particion]
    metricas, quimeras = evaluar_metodo(metodo, parejas, particion, clasificador, dispositivo)
    fila = {
        "experimento": experimento,
        "variante": variante,
        "resolucion": particion["imagenes"].shape[1],
        "particion": nombre_particion,
        **metricas,
        **extra,
    }
    anadir_fila_metricas(fila, ruta_csv)
    print(
        ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in fila.items())
    )
    return metricas, quimeras


def evaluar_experimento(
    nombre_config: str,
    modo: str,
    parejas: pd.DataFrame,
    cache: dict,
    nombre_particion: str,
    clasificador: nn.Module,
    dispositivo: torch.device,
    experimento: str | None = None,
    variante: str | None = None,
    directorio: Path = DIR_CHECKPOINTS,
) -> tuple[dict[str, float], np.ndarray]:
    """Carga el mejor modelo de un experimento entrenado, lo evalúa con un modo de fusión y registra la fila.

    Además de las métricas de fusión, mide la L1 de reconstrucción en la misma partición y
    copia las épocas y horas de GPU de `resumen.json`.
    """
    config = cargar_config(RAIZ / "configs" / f"{nombre_config}.yaml")
    carpeta = Path(directorio) / nombre_experimento(config)
    modelo = cargar_modelo(carpeta / "mejor.pt", dispositivo)
    resumen = leer_resumen(carpeta)
    particion = cache[nombre_particion]
    imagenes = DatasetImagenes(particion["imagenes"], particion["etiquetas"])
    l1 = evaluar_reconstruccion(modelo, crear_cargador(imagenes, 64, False), dispositivo)
    modelo.eval()
    return registrar_evaluacion(
        experimento or config["experimento"],
        variante or config["variante"],
        metodo_fusion(modelo, modo),
        parejas,
        cache,
        nombre_particion,
        clasificador,
        dispositivo,
        semilla=config["semilla"],
        epocas=resumen["epocas"],
        horas_gpu=resumen["horas_gpu"],
        L1_rec=l1,
    )
