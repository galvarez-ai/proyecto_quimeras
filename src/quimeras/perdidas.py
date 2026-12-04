"""Pérdidas del modelo B: L1 y perceptual sobre las reconstrucciones, adversarial solo sobre las mezclas.

- L1 sobre las reconstrucciones de A y B (sin mezclar).
- Perceptual: distancia entre activaciones de una VGG-16 preentrenada y congelada,
  con la entrada pasada de [−1, 1] a la normalización de ImageNet.
- Adversarial (PatchGAN): solo sobre las mezclas. Objetivo 1 para reales y 0 para quimeras
  en el discriminador; 1 para quimeras en el generador. BCEWithLogitsLoss.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import VGG16_Weights, vgg16

from quimeras.utilidades import a_imagenet


def perdida_l1(reconstruccion: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    """Error absoluto medio píxel a píxel entre la reconstrucción y la imagen original (B1).

    Obliga al autoencoder a conservar la información de la cara. Sola produce imágenes algo
    borrosas, porque la media de varias respuestas posibles es una respuesta «promedio».
    """
    return F.l1_loss(reconstruccion, original)


class PerdidaPerceptual(nn.Module):
    """Compara reconstrucción y original en el espacio de características de una VGG-16 congelada (B2).

    En vez de exigir los mismos píxeles, pide que las activaciones de relu1_2, relu2_2 y
    relu3_3 se parezcan: bordes, texturas de pelo y formas. Eso reduce la borrosidad de la L1.
    La VGG no se entrena (pesos de ImageNet congelados y siempre en modo eval) y recibe la
    entrada normalizada como ImageNet. `preentrenada=False` solo sirve para los tests.
    """

    CAPAS = (3, 8, 15)  # índices de relu1_2, relu2_2 y relu3_3 en vgg16().features

    def __init__(self, preentrenada: bool = True) -> None:
        super().__init__()
        pesos = VGG16_Weights.IMAGENET1K_V1 if preentrenada else None
        self.vgg = vgg16(weights=pesos).features[: max(self.CAPAS) + 1].eval()
        for parametro in self.vgg.parameters():
            parametro.requires_grad_(False)

    def train(self, modo: bool = True) -> "PerdidaPerceptual":
        # La VGG se queda siempre en eval, aunque el bucle llame a .train() sobre todo
        super().train(modo)
        self.vgg.eval()
        return self

    def _activaciones(self, x: torch.Tensor) -> list[torch.Tensor]:
        activaciones = []
        x = a_imagenet(x)
        for i, capa in enumerate(self.vgg):
            x = capa(x)
            if i in self.CAPAS:
                activaciones.append(x)
        return activaciones

    def forward(self, reconstruccion: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        pares = zip(self._activaciones(reconstruccion), self._activaciones(original), strict=True)
        return sum(F.l1_loss(r, o) for r, o in pares) / len(self.CAPAS)


def perdida_discriminador(
    logits_reales: torch.Tensor, logits_quimeras: torch.Tensor
) -> torch.Tensor:
    """Pérdida del discriminador: cada parche real debe dar 1 y cada parche de quimera, 0.

    Se usa `binary_cross_entropy_with_logits`, que aplica la sigmoide dentro de forma estable
    numéricamente (por eso el discriminador no tiene sigmoide final).
    """
    reales = F.binary_cross_entropy_with_logits(logits_reales, torch.ones_like(logits_reales))
    quimeras = F.binary_cross_entropy_with_logits(
        logits_quimeras, torch.zeros_like(logits_quimeras)
    )
    return (reales + quimeras) / 2


def perdida_generador_adversarial(logits_quimeras: torch.Tensor) -> torch.Tensor:
    """Pérdida adversarial del generador (B3): quiere que el discriminador diga 1 en las quimeras.

    Solo se calcula sobre las mezclas: es lo que empuja al decodificador a convertir un
    latente mezclado en una cara que parezca real, en vez de en una superposición borrosa.
    """
    return F.binary_cross_entropy_with_logits(logits_quimeras, torch.ones_like(logits_quimeras))
