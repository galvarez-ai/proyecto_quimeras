"""Especificación fija del modelo B escrita como tests (docs/arquitectura.md).

No cambiar estos tests para que pasen: si la especificación cambia, se cambia
primero docs/arquitectura.md y se anota en docs/decisiones.md.
"""

import pytest
import torch
from torch import nn

from quimeras.modelos import Codificador, Decodificador, DiscriminadorPatchGAN

LOTE = 2


@pytest.fixture(scope="module")
def codificador():
    return Codificador().eval()


@pytest.fixture(scope="module")
def decodificador():
    return Decodificador().eval()


@pytest.fixture(scope="module")
def discriminador():
    return DiscriminadorPatchGAN().eval()


def _entrada(lado: int) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(LOTE, 3, lado, lado) * 2 - 1


class TestCodificador:
    def test_latente_espacial_8x8x256_a_128px(self, codificador):
        with torch.no_grad():
            z = codificador(_entrada(128))
        assert z.shape == (LOTE, 256, 8, 8)

    def test_latente_4x4_a_64px(self, codificador):
        with torch.no_grad():
            z = codificador(_entrada(64))
        assert z.shape == (LOTE, 256, 4, 4)

    def test_sin_pooling(self, codificador):
        capas_pooling = [
            m
            for m in codificador.modules()
            if isinstance(m, nn.modules.pooling._MaxPoolNd | nn.modules.pooling._AvgPoolNd)
        ]
        assert capas_pooling == [], "La reducción se hace con stride 2, no con pooling"


class TestDecodificador:
    def test_forma_de_salida(self, decodificador):
        with torch.no_grad():
            x = decodificador(torch.randn(LOTE, 256, 8, 8))
        assert x.shape == (LOTE, 3, 128, 128)

    def test_salida_en_rango_menos1_1(self, decodificador):
        with torch.no_grad():
            x = decodificador(torch.randn(LOTE, 256, 8, 8) * 10)
        assert x.min() >= -1.0 and x.max() <= 1.0

    def test_sin_convolucion_transpuesta(self, decodificador):
        transpuestas = [
            m for m in decodificador.modules() if isinstance(m, nn.modules.conv._ConvTransposeNd)
        ]
        assert transpuestas == [], "Se usa upsampling + conv 3×3 para evitar artefactos en rejilla"


class TestDiscriminador:
    def test_matriz_15x15_a_128px(self, discriminador):
        with torch.no_grad():
            d = discriminador(_entrada(128))
        assert d.shape == (LOTE, 1, 15, 15)

    def test_matriz_7x7_a_64px(self, discriminador):
        with torch.no_grad():
            d = discriminador(_entrada(64))
        assert d.shape == (LOTE, 1, 7, 7)

    def test_devuelve_logits_sin_acotar(self, discriminador):
        """Sin sigmoide final: la sigmoide va dentro de la pérdida."""
        sigmoides = [m for m in discriminador.modules() if isinstance(m, nn.Sigmoid)]
        assert sigmoides == []


def test_autoencoder_completo_conserva_forma(codificador, decodificador):
    x = _entrada(128)
    with torch.no_grad():
        reconstruccion = decodificador(codificador(x))
    assert reconstruccion.shape == x.shape
