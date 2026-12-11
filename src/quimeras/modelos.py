"""Modelo B (codificador, mezcla, decodificador y discriminador PatchGAN) y baselines.

Especificación completa en docs/arquitectura.md. Los tests de tests/test_modelos.py y
tests/test_parametros.py comprueban las formas, los rangos y el número de parámetros.
"""

import torch
from torch import nn

from quimeras.config import CANALES_LATENTE, LADO_LATENTE, LADOS_LATENTE, RESOLUCION

MODOS_MEZCLA = ("alfa", "mascara_dura", "mascara_suave")


def canales_ocultos(canales_base: int, lado_latente: int) -> list[int]:
    """Filtros de las capas ocultas del codificador para un lado del latente: 64, 128 y después 256.

    Cada convolución con stride 2 divide el lado entre 2, así que un latente de lado L a
    128 px necesita log2(128 / L) reducciones: 5 para 4×4, 4 para 8×8 y 3 para 16×16 (E3).
    La última capa da siempre los 256 canales del latente; las anteriores duplican los filtros
    hasta 4·`canales_base`. El decodificador usa la misma lista al revés.
    """
    if lado_latente not in LADOS_LATENTE:
        raise ValueError(
            f"Lado del latente {lado_latente} no previsto; los de E3 son {LADOS_LATENTE}"
        )
    reducciones = (RESOLUCION // lado_latente).bit_length() - 1
    return [canales_base * 2 ** min(i, 2) for i in range(reducciones - 1)]


class Codificador(nn.Module):
    """CNN sin pooling que comprime una cara de 128×128×3 en un latente espacial 8×8×256 (4 capas).

    Cada conv 4×4 con stride 2 divide el lado entre 2 (128 → 64 → 32 → 16 → 8), así que
    reduce sin pooling y aprende cómo hacerlo. El latente conserva la disposición espacial:
    cada una de las 8×8 celdas describe una zona de la cara, y eso permite mezclar por regiones.
    Los mismos pesos codifican A y B. BatchNorm tras cada conv salvo la primera y LeakyReLU(0,2).
    En E3, `lado_latente` = 4 o 16 añade o quita una reducción (latente 4×4×256 o 16×16×256).
    """

    def __init__(self, canales_base: int = 64, lado_latente: int = LADO_LATENTE) -> None:
        super().__init__()
        canales = [3, *canales_ocultos(canales_base, lado_latente), CANALES_LATENTE]
        capas: list[nn.Module] = []
        for i, (entrada, salida) in enumerate(zip(canales[:-1], canales[1:], strict=True)):
            capas.append(nn.Conv2d(entrada, salida, kernel_size=4, stride=2, padding=1))
            if i > 0:
                capas.append(nn.BatchNorm2d(salida))
            capas.append(nn.LeakyReLU(0.2, inplace=True))
        self.red = nn.Sequential(*capas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.red(x)


class Decodificador(nn.Module):
    """Reconstruye la imagen 128×128×3 a partir del latente 8×8×256 con 4 bloques de upsampling + conv 3×3.

    Cada bloque duplica el lado con upsampling de vecino más cercano y después aplica una
    conv 3×3: así se evitan los artefactos en rejilla de la convolución transpuesta.
    ReLU (con BatchNorm) en los bloques ocultos y `tanh` al final, para devolver valores
    en [−1, 1], el mismo rango que las imágenes de entrada. Es el espejo del codificador:
    con `lado_latente` = 4 o 16 (E3) tiene un bloque más o uno menos.
    """

    def __init__(self, canales_base: int = 64, lado_latente: int = LADO_LATENTE) -> None:
        super().__init__()
        ocultos = canales_ocultos(canales_base, lado_latente)
        c = ocultos[0]
        canales = [CANALES_LATENTE, *reversed(ocultos)]
        capas: list[nn.Module] = []
        for entrada, salida in zip(canales[:-1], canales[1:], strict=True):
            capas += [
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(entrada, salida, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(salida),
                nn.ReLU(inplace=True),
            ]
        capas += [
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c, 3, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        ]
        self.red = nn.Sequential(*capas)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.red(z)


class DiscriminadorPatchGAN(nn.Module):
    """Discriminador PatchGAN: devuelve una matriz 15×15 de logits, uno por parche de 46×46 px.

    En vez de una sola nota para toda la imagen, juzga si cada parche parece de una cara
    real; eso obliga al generador a cuidar la textura en todas las zonas, también en las
    costuras de la mezcla. Cuatro conv 4×4 (strides 2, 2, 2, 1), LeakyReLU(0,2) y BatchNorm
    tras la segunda y la tercera (ni en la primera ni en la de los logits). Sin activación
    final: la sigmoide va dentro de la pérdida. Solo ve caras reales y quimeras.
    """

    def __init__(self, canales_base: int = 64) -> None:
        super().__init__()
        c = canales_base
        self.red = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, 2 * c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(2 * c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(2 * c, 4 * c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(4 * c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(4 * c, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.red(x)


def mezclar(z_a: torch.Tensor, z_b: torch.Tensor, m: torch.Tensor | float) -> torch.Tensor:
    """Mezcla dos latentes celda a celda: z = M·zA + (1 − M)·zB.

    `m` es un escalar α o un tensor (N, 1, H, W) con valores en [0, 1] que se difunde a los canales.
    M = 1 toma la celda de A; M = 0, la de B. No tiene parámetros: lo que aprende a convertir
    la mezcla en una cara creíble es el decodificador.
    """
    if not isinstance(m, torch.Tensor) and not 0.0 <= m <= 1.0:
        raise ValueError(f"α debe estar en [0, 1] y vale {m}")
    return m * z_a + (1 - m) * z_b


def mascara_por_filas(valores_fila: list[float], lado: int = 8) -> torch.Tensor:
    """Construye una máscara (1, 1, lado, lado) con un valor por fila (de arriba abajo).

    Ejemplo: [1, 1, 1, 1, 1, 0.5, 0.5, 0] → ojos de A, hocico mezclado, barbilla de B.
    """
    if len(valores_fila) != lado:
        raise ValueError(f"Hacen falta {lado} valores, uno por fila, y hay {len(valores_fila)}")
    filas = torch.tensor(valores_fila, dtype=torch.float32).clamp(0.0, 1.0)
    return filas.view(1, 1, lado, 1).expand(1, 1, lado, lado).contiguous()


def sortear_mascaras(
    n: int, modos: dict[str, float], lado: int, generador: torch.Generator
) -> torch.Tensor:
    """Sortea n máscaras (n, 1, lado, lado) para entrenar, mezclando los tres modos de fusión.

    `modos` da la probabilidad de cada modo (`configs/*.yaml`, sección `mezcla`):
    - alfa: el mismo α ~ U(0, 1) en todas las celdas.
    - mascara_dura: las filas de arriba de un animal y las de abajo del otro (solo 0 y 1),
      con el corte en una fila al azar.
    - mascara_suave: como la dura, pero con una transición lineal de 1 a 3 filas de ancho,
      para que el decodificador también vea valores intermedios.
    En las máscaras por filas, la mitad de las veces se invierte qué animal va arriba.
    Todo sale de `generador`, así que es reproducible y se puede reanudar.
    """
    desconocidos = set(modos) - set(MODOS_MEZCLA)
    if desconocidos:
        raise ValueError(f"Modos de mezcla desconocidos: {desconocidos}")
    probabilidades = torch.tensor([float(modos.get(modo, 0.0)) for modo in MODOS_MEZCLA])
    modo = torch.multinomial(probabilidades, n, replacement=True, generator=generador)

    def uniforme(bajo: float, alto: float) -> torch.Tensor:
        return bajo + (alto - bajo) * torch.rand(n, generator=generador)

    centro_fila = (torch.arange(lado, dtype=torch.float32) + 0.5).view(1, lado)
    alfa = uniforme(0.0, 1.0).view(n, 1).expand(n, lado)
    corte_duro = torch.randint(1, lado, (n, 1), generator=generador).float()
    dura = (centro_fila < corte_duro).float()
    corte_suave = uniforme(1.0, lado - 1.0).view(n, 1)
    ancho = uniforme(1.0, 3.0).view(n, 1)
    suave = ((corte_suave - centro_fila) / ancho + 0.5).clamp(0.0, 1.0)
    invertir = torch.rand(n, 1, generator=generador) < 0.5
    dura = torch.where(invertir, 1 - dura, dura)
    suave = torch.where(invertir, 1 - suave, suave)

    filas = torch.stack([alfa, dura, suave], dim=1)[torch.arange(n), modo]  # (n, lado)
    return filas.view(n, 1, lado, 1).expand(n, 1, lado, lado).contiguous()


def mascara_evaluacion(modo: str, lado: int = 8) -> torch.Tensor | float:
    """Máscara fija de cada modo de fusión para evaluar (E4): la misma para todas las parejas.

    - alfa: α = 0,5 en todo el latente.
    - mascara_dura: las 5 filas de arriba de A (orejas, frente y ojos) y las 3 de abajo de B
      (hocico y barbilla).
    - mascara_suave: A arriba y una transición lineal desde la mitad hasta abajo.
    """
    centro = (torch.arange(lado, dtype=torch.float32) + 0.5) / lado
    if modo == "alfa":
        return 0.5
    if modo == "mascara_dura":
        return mascara_por_filas((centro < 0.625).float().tolist(), lado)
    if modo == "mascara_suave":
        return mascara_por_filas(((1.0 - centro) / 0.5).clamp(0.0, 1.0).tolist(), lado)
    raise ValueError(f"Modo desconocido: {modo}")


class AutoencoderMezcla(nn.Module):
    """Generador del modelo B: codificador y decodificador con la mezcla en el latente entre medias.

    Al generar solo intervienen estas dos redes: se codifican A y B con los mismos pesos, se
    mezclan los latentes con M y se decodifica la mezcla. `reconstruir` pasa una sola imagen
    por el autoencoder, que es lo que se compara con la original en las pérdidas L1 y perceptual.
    """

    def __init__(self, canales_base: int = 64, lado_latente: int = LADO_LATENTE) -> None:
        super().__init__()
        self.codificador = Codificador(canales_base, lado_latente)
        self.decodificador = Decodificador(canales_base, lado_latente)

    def reconstruir(self, x: torch.Tensor) -> torch.Tensor:
        return self.decodificador(self.codificador(x))

    def forward(self, a: torch.Tensor, b: torch.Tensor, m: torch.Tensor | float) -> torch.Tensor:
        return self.decodificador(mezclar(self.codificador(a), self.codificador(b), m))


def metodo_fusion(modelo: AutoencoderMezcla, modo: str):
    """Convierte el modelo B en un método de fusión `metodo(a, b)` con la máscara fija de un modo (E4).

    Así el modelo se evalúa con la misma interfaz que los baselines. La máscara se construye
    con el lado del latente que devuelve el codificador.
    """

    def fusionar(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        z_a, z_b = modelo.codificador(a), modelo.codificador(b)
        m = mascara_evaluacion(modo, z_a.shape[-1])
        if isinstance(m, torch.Tensor):
            m = m.to(z_a.device, z_a.dtype)
        return modelo.decodificador(mezclar(z_a, z_b, m))

    return fusionar


def mezcla_pixeles(a: torch.Tensor, b: torch.Tensor, alfa: float = 0.5) -> torch.Tensor:
    """Baseline 1: media de píxeles α·A + (1 − α)·B, el «fantasma» que el modelo B debe superar."""
    return alfa * a + (1 - alfa) * b


def collage(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Baseline 2: mitad superior de A y mitad inferior de B, pegadas sin más.

    Es la mezcla por regiones sin red: tiene los dos animales pero una costura visible.
    """
    mitad = a.shape[-2] // 2
    return torch.cat([a[..., :mitad, :], b[..., mitad:, :]], dim=-2)
