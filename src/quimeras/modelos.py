"""Modelo B: codificador, mezcla, decodificador y discriminador PatchGAN.

Especificación completa en docs/arquitectura.md. Los tests de tests/test_modelos.py
comprueban las formas y rangos fijos. Todavía sin implementar.
"""

import torch
from torch import nn


class Codificador(nn.Module):
    """CNN de 4 capas sin pooling: (N, 3, 128, 128) → (N, 256, 8, 8).

    Propuesta: conv 4×4, stride 2, padding 1, LeakyReLU(0,2); canales 64-128-256-256.
    Los mismos pesos codifican A y B.
    """

    def __init__(self, canales_base: int = 64) -> None:
        super().__init__()
        raise NotImplementedError("Implementar según docs/arquitectura.md")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Decodificador(nn.Module):
    """4 bloques de upsampling ×2 (vecino más cercano) + conv 3×3: (N, 256, 8, 8) → (N, 3, 128, 128).

    ReLU en los bloques ocultos y `tanh` al final, para devolver valores en [−1, 1].
    """

    def __init__(self, canales_base: int = 64) -> None:
        super().__init__()
        raise NotImplementedError("Implementar según docs/arquitectura.md")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class DiscriminadorPatchGAN(nn.Module):
    """PatchGAN de 4 conv 4×4 (strides 2, 2, 2, 1): (N, 3, 128, 128) → (N, 1, 15, 15) logits.

    Sin activación final: la sigmoide va dentro de la pérdida. Cada salida juzga un parche de 46×46 px.
    BatchNorm tras la segunda y la tercera conv (ni en la primera ni en la de los logits).
    """

    def __init__(self, canales_base: int = 64) -> None:
        super().__init__()
        raise NotImplementedError("Implementar según docs/arquitectura.md")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def mezclar(z_a: torch.Tensor, z_b: torch.Tensor, m: torch.Tensor | float) -> torch.Tensor:
    """Mezcla dos latentes celda a celda: z = M·zA + (1 − M)·zB.

    `m` es un escalar α o un tensor (N, 1, H, W) con valores en [0, 1] que se difunde a los canales.
    M = 1 toma la celda de A; M = 0, la de B.
    """
    raise NotImplementedError


def mascara_por_filas(valores_fila: list[float], lado: int = 8) -> torch.Tensor:
    """Construye una máscara (1, 1, lado, lado) con un valor por fila (de arriba abajo).

    Ejemplo: [1, 1, 1, 1, 1, 0.5, 0.5, 0] → ojos de A, hocico mezclado, barbilla de B.
    """
    raise NotImplementedError
