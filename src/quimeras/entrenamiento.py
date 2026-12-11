"""Bucle de entrenamiento reanudable del modelo B (B1, B2 y B3 según los pesos de las pérdidas).

Uso desde la terminal:
    python -m quimeras.entrenamiento --config configs/base.yaml --epocas 1 \
        [--max-lotes 2] [--desde-cero] [--prueba]

- Checkpoint por época (`ultimo.pt`) con pesos, optimizadores, escalador de AMP, época,
  historial y estado de los RNG; al volver a lanzar el mismo experimento continúa desde ahí.
- `mejor.pt` guarda el modelo con menor L1 de reconstrucción en validación: la selección
  nunca mira el test.
- Las métricas de fusión (F, KID, LPIPS) se calculan después, en la evaluación (metricas.py).
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Subset
from tqdm.auto import tqdm

from quimeras.config import DIR_CHECKPOINTS, LADO_LATENTE, RAIZ, SEMILLA
from quimeras.datos import (
    DatasetImagenes,
    DatasetParejas,
    cache_sintetica,
    construir_cache,
    crear_cargador,
    crear_particiones,
    descargar,
    inventario,
)
from quimeras.modelos import AutoencoderMezcla, DiscriminadorPatchGAN, mezclar, sortear_mascaras
from quimeras.perdidas import (
    PerdidaPerceptual,
    perdida_discriminador,
    perdida_generador_adversarial,
    perdida_l1,
)
from quimeras.utilidades import estado_rng, fijar_semilla, restaurar_rng


def cargar_config(ruta: Path) -> dict:
    """Lee la configuración YAML de un experimento (`configs/*.yaml`)."""
    with open(ruta, encoding="utf-8") as archivo:
        return yaml.safe_load(archivo)


def nombre_experimento(config: dict) -> str:
    """Nombre de la carpeta de un experimento: `<experimento>_<variante>_s<semilla>`."""
    return f"{config['experimento']}_{config['variante']}_s{config['semilla']}"


def crear_piezas(config: dict, dispositivo: torch.device, preentrenada: bool = True) -> dict:
    """Crea las redes, las pérdidas y los optimizadores que pide la configuración.

    Con peso adversarial 0 no se crea discriminador (B1 y B2); con peso perceptual 0, tampoco
    la VGG (B1). Generador y discriminador tienen optimizadores Adam separados.
    El escalador de AMP solo se activa en GPU: la T4 va mucho más rápida en float16.
    El lado del latente sale de `modelo.lado_latente` (8 si la configuración no lo dice; E3
    prueba 4 y 16).
    """
    canales, pesos, opt = (
        config["modelo"]["canales_base"],
        config["perdidas"],
        config["optimizador"],
    )
    lado = config["modelo"].get("lado_latente", LADO_LATENTE)
    modelo = AutoencoderMezcla(canales, lado).to(dispositivo)
    discriminador = (
        DiscriminadorPatchGAN(canales).to(dispositivo) if pesos["adversarial"] > 0 else None
    )
    perceptual = (
        PerdidaPerceptual(preentrenada).to(dispositivo) if pesos["perceptual"] > 0 else None
    )

    def adam(red: torch.nn.Module) -> torch.optim.Adam:
        return torch.optim.Adam(red.parameters(), lr=opt["lr"], betas=(opt["beta1"], opt["beta2"]))

    return {
        "modelo": modelo,
        "discriminador": discriminador,
        "perceptual": perceptual,
        "opt_g": adam(modelo),
        "opt_d": adam(discriminador) if discriminador is not None else None,
        "escalador": torch.amp.GradScaler("cuda", enabled=dispositivo.type == "cuda"),
    }


def paso_entrenamiento(
    piezas: dict, a: torch.Tensor, b: torch.Tensor, config: dict, generador: torch.Generator
) -> dict[str, float]:
    """Un paso de entrenamiento con un lote de parejas (A, B).

    1. Codifica A y B y reconstruye las dos: L1 (y perceptual en B2/B3) contra las originales.
    2. Solo en B3: sortea una máscara M por pareja, decodifica la mezcla de los latentes y
       actualiza el discriminador con caras reales (A) frente a quimeras. Las quimeras van con
       `detach()` para que este paso no toque el generador.
    3. Actualiza el generador con la suma ponderada de pérdidas; en B3 incluye la adversarial,
       que pide que el discriminador tome las quimeras por reales.
    """
    modelo, discriminador, perceptual = (
        piezas["modelo"],
        piezas["discriminador"],
        piezas["perceptual"],
    )
    escalador, pesos = piezas["escalador"], config["perdidas"]
    tipo = a.device.type
    perdidas = {}
    with torch.autocast(tipo, dtype=torch.float16, enabled=tipo == "cuda"):
        z_a, z_b = modelo.codificador(a), modelo.codificador(b)
        originales = torch.cat([a, b])
        reconstrucciones = modelo.decodificador(torch.cat([z_a, z_b]))
        perdidas["l1"] = perdida_l1(reconstrucciones.float(), originales)
        total = pesos["l1"] * perdidas["l1"]
        if perceptual is not None:
            perdidas["perceptual"] = perceptual(reconstrucciones.float(), originales)
            total = total + pesos["perceptual"] * perdidas["perceptual"]
        if discriminador is not None:
            m = sortear_mascaras(len(a), config["mezcla"]["modos"], z_a.shape[-1], generador)
            quimeras = modelo.decodificador(mezclar(z_a, z_b, m.to(a.device, z_a.dtype)))

    if discriminador is not None:
        with torch.autocast(tipo, dtype=torch.float16, enabled=tipo == "cuda"):
            perdidas["discriminador"] = perdida_discriminador(
                discriminador(a), discriminador(quimeras.detach())
            )
        piezas["opt_d"].zero_grad(set_to_none=True)
        escalador.scale(perdidas["discriminador"]).backward()
        escalador.step(piezas["opt_d"])
        with torch.autocast(tipo, dtype=torch.float16, enabled=tipo == "cuda"):
            perdidas["adversarial_g"] = perdida_generador_adversarial(discriminador(quimeras))
        total = total + pesos["adversarial"] * perdidas["adversarial_g"]

    piezas["opt_g"].zero_grad(set_to_none=True)
    escalador.scale(total).backward()
    escalador.step(piezas["opt_g"])
    escalador.update()
    perdidas["total"] = total
    return {nombre: float(valor.detach()) for nombre, valor in perdidas.items()}


@torch.no_grad()
def evaluar_reconstruccion(
    modelo: AutoencoderMezcla, cargador, dispositivo: torch.device, max_lotes: int | None = None
) -> float:
    """L1 media de reconstrucción sobre un cargador (sin aumento), con el modelo en modo eval.

    En validación es el criterio para guardar el mejor modelo; comparada con la de train,
    mide el sobreajuste del autoencoder.
    """
    modelo.eval()
    suma, n = 0.0, 0
    for i, (x, _) in enumerate(cargador):
        if max_lotes is not None and i >= max_lotes:
            break
        x = x.to(dispositivo, non_blocking=True)
        suma += float(perdida_l1(modelo.reconstruir(x).float(), x)) * len(x)
        n += len(x)
    modelo.train()
    return suma / max(n, 1)


def _guardar(estado: dict, ruta: Path) -> None:
    # Escritura atómica: si Colab corta la sesión a mitad, el checkpoint anterior sigue sano
    temporal = ruta.with_suffix(".tmp")
    torch.save(estado, temporal)
    temporal.replace(ruta)


def guardar_checkpoint(ruta: Path, piezas: dict, config: dict, progreso: dict) -> None:
    """Guarda todo lo necesario para reanudar: pesos, optimizadores, escalador, RNG, época e historial."""

    def estado(nombre: str) -> dict | None:
        return piezas[nombre].state_dict() if piezas[nombre] is not None else None

    _guardar(
        {
            "config": config,
            "modelo": estado("modelo"),
            "discriminador": estado("discriminador"),
            "opt_g": estado("opt_g"),
            "opt_d": estado("opt_d"),
            "escalador": piezas["escalador"].state_dict(),
            "rng": estado_rng(),
            **progreso,
        },
        ruta,
    )


def cargar_checkpoint(ruta: Path, piezas: dict) -> dict:
    """Restaura un checkpoint de `guardar_checkpoint` en las piezas y devuelve el progreso guardado."""
    estado = torch.load(ruta, map_location="cpu", weights_only=False)
    for nombre in ("modelo", "discriminador", "opt_g", "opt_d", "escalador"):
        if piezas[nombre] is not None:
            piezas[nombre].load_state_dict(estado[nombre])
    restaurar_rng(estado["rng"])
    return {clave: estado[clave] for clave in ("epoca", "historial", "horas_gpu", "mejor_l1_val")}


def cargar_modelo(ruta: Path, dispositivo: torch.device) -> AutoencoderMezcla:
    """Carga el generador (codificador + decodificador) de un checkpoint, listo para generar quimeras.

    Reconstruye la red con la configuración guardada en el checkpoint; los checkpoints
    anteriores a E3 no guardan `lado_latente` y son de 8×8.
    """
    estado = torch.load(ruta, map_location="cpu", weights_only=False)
    config_modelo = estado["config"]["modelo"]
    modelo = AutoencoderMezcla(
        config_modelo["canales_base"], config_modelo.get("lado_latente", LADO_LATENTE)
    )
    modelo.load_state_dict(estado["modelo"])
    return modelo.to(dispositivo).eval()


def entrenar(
    config: dict,
    cache: dict,
    dispositivo: torch.device,
    directorio: Path = DIR_CHECKPOINTS,
    epocas: int | None = None,
    max_lotes: int | None = None,
    reanudar: bool = True,
    preentrenada: bool = True,
    trabajadores: int = 2,
) -> dict:
    """Entrena un experimento del plan y devuelve un resumen (carpeta, épocas, mejor L1 en validación, horas).

    Si en `directorio/<experimento>_<variante>_s<semilla>/` hay un `ultimo.pt`, continúa desde
    él: basta con volver a ejecutar la celda cuando Colab corta la sesión. Cada época se
    siembra con (semilla, época) —parejas, volteos, orden de los lotes y máscaras—, de modo
    que reanudar da exactamente lo mismo que no haber cortado.
    """
    datos = config["datos"]
    lado = cache["train"]["imagenes"].shape[1]
    if lado != datos["resolucion"]:
        raise ValueError(
            f"La caché es de {lado} px y la configuración pide resolución {datos['resolucion']}"
        )
    epocas = epocas if epocas is not None else config["entrenamiento"]["epocas"]
    semilla = config["semilla"]
    carpeta = Path(directorio) / nombre_experimento(config)
    carpeta.mkdir(parents=True, exist_ok=True)

    fijar_semilla(semilla)
    piezas = crear_piezas(config, dispositivo, preentrenada)
    parejas = DatasetParejas(
        cache["train"]["imagenes"], cache["train"]["etiquetas"], datos["aumento"], semilla
    )
    cargador = crear_cargador(
        parejas, datos["lote"], True, semilla, trabajadores, descartar_ultimo=True
    )
    validacion = DatasetImagenes(cache["validacion"]["imagenes"], cache["validacion"]["etiquetas"])
    # Para medir el sobreajuste: tantas imágenes de train (sin aumento) como de validación
    muestra_train = Subset(
        DatasetImagenes(cache["train"]["imagenes"], cache["train"]["etiquetas"]),
        np.linspace(0, len(parejas) - 1, len(validacion)).astype(int).tolist(),
    )
    cargadores_eval = {
        nombre: crear_cargador(d, datos["lote"], False, semilla, trabajadores)
        for nombre, d in (("val", validacion), ("train", muestra_train))
    }

    progreso = {"epoca": 0, "historial": [], "horas_gpu": 0.0, "mejor_l1_val": float("inf")}
    if reanudar and (carpeta / "ultimo.pt").exists():
        progreso = cargar_checkpoint(carpeta / "ultimo.pt", piezas)
        print(f"Reanudando {carpeta.name} desde la época {progreso['epoca']}")

    piezas["modelo"].train()
    for epoca in range(progreso["epoca"], epocas):
        inicio = time.perf_counter()
        parejas.fijar_epoca(epoca)
        cargador.generator.manual_seed(semilla * 10_000 + epoca)
        generador_mascaras = torch.Generator().manual_seed(semilla * 10_000 + epoca)
        if piezas["discriminador"] is not None:
            piezas["discriminador"].train()

        acumuladas: dict[str, list[float]] = {}
        total_lotes = len(cargador) if max_lotes is None else min(max_lotes, len(cargador))
        for i, (a, b, _, _) in enumerate(tqdm(cargador, total=total_lotes, desc=f"Época {epoca}")):
            if i >= total_lotes:
                break
            a, b = a.to(dispositivo, non_blocking=True), b.to(dispositivo, non_blocking=True)
            for nombre, valor in paso_entrenamiento(
                piezas, a, b, config, generador_mascaras
            ).items():
                acumuladas.setdefault(nombre, []).append(valor)
            if not np.isfinite(acumuladas["total"][-1]):
                raise FloatingPointError(f"Pérdida no finita en la época {epoca}, lote {i}")

        fila = {"epoca": epoca, **{nombre: float(np.mean(v)) for nombre, v in acumuladas.items()}}
        for nombre, cargador_eval in cargadores_eval.items():
            fila[f"l1_{nombre}"] = evaluar_reconstruccion(
                piezas["modelo"], cargador_eval, dispositivo, max_lotes
            )
        fila["segundos"] = time.perf_counter() - inicio
        progreso["historial"].append(fila)
        progreso["horas_gpu"] += fila["segundos"] / 3600
        progreso["epoca"] = epoca + 1
        if fila["l1_val"] < progreso["mejor_l1_val"]:
            progreso["mejor_l1_val"] = fila["l1_val"]
            _guardar(
                {"config": config, "modelo": piezas["modelo"].state_dict(), "epoca": epoca},
                carpeta / "mejor.pt",
            )
        guardar_checkpoint(carpeta / "ultimo.pt", piezas, config, progreso)
        pd.DataFrame(progreso["historial"]).to_csv(carpeta / "historial.csv", index=False)
        resumen = {clave: progreso[clave] for clave in ("epoca", "mejor_l1_val", "horas_gpu")}
        (carpeta / "resumen.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")
        print(
            ", ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in fila.items()
            )
        )

    return {"carpeta": carpeta, **leer_resumen(carpeta)}


def leer_resumen(carpeta: Path) -> dict:
    """Lee `resumen.json` de un experimento: épocas entrenadas, mejor L1 en validación y horas de GPU.

    Es un archivo pequeño que se publica junto a `mejor.pt`; con `ENTRENAR = False` permite
    registrar las horas de GPU medidas sin tener que publicar el checkpoint completo.
    """
    resumen = json.loads((Path(carpeta) / "resumen.json").read_text(encoding="utf-8"))
    return {
        "epocas": resumen["epoca"],
        "mejor_l1_val": resumen["mejor_l1_val"],
        "horas_gpu": resumen["horas_gpu"],
    }


def main() -> None:
    """Entrena desde la terminal. `--prueba` usa datos sintéticos y una VGG sin preentrenar (sin red)."""
    parser = argparse.ArgumentParser(description="Entrena un experimento del modelo B")
    parser.add_argument("--config", type=Path, default=RAIZ / "configs" / "base.yaml")
    parser.add_argument("--epocas", type=int, default=None)
    parser.add_argument("--max-lotes", type=int, default=None)
    parser.add_argument("--desde-cero", action="store_true", help="ignora checkpoints anteriores")
    parser.add_argument(
        "--prueba", action="store_true", help="prueba de humo sin dataset ni descargas"
    )
    args = parser.parse_args()

    config = cargar_config(args.config)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.prueba:
        config = copy.deepcopy(config)
        config["experimento"] = f"prueba_{config['experimento']}"
        cache = cache_sintetica(
            por_clase=4 * config["datos"]["lote"], resolucion=config["datos"]["resolucion"]
        )
    else:
        ruta = descargar()
        inventario(ruta)
        cache = construir_cache(crear_particiones(ruta, SEMILLA), config["datos"]["resolucion"])
    resumen = entrenar(
        config,
        cache,
        dispositivo,
        epocas=args.epocas,
        max_lotes=args.max_lotes,
        reanudar=not args.desde_cero,
        preentrenada=not args.prueba,
    )
    print(resumen)


if __name__ == "__main__":
    main()
