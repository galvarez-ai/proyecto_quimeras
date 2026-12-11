"""Número de parámetros de las convoluciones, igual que las tablas de docs/arquitectura.md.

Se cuentan solo pesos y sesgos de las convoluciones (la tabla es «sin normalización»).
"""

import pytest
import torch
from torch import nn

from quimeras.modelos import (
    AutoencoderMezcla,
    Codificador,
    Decodificador,
    DiscriminadorPatchGAN,
)


def _parametros_conv(red: nn.Module) -> int:
    return sum(p.numel() for m in red.modules() if isinstance(m, nn.Conv2d) for p in m.parameters())


@pytest.mark.parametrize(
    ("clase", "esperado"),
    [(Codificador, 1_707_712), (Decodificador, 960_643), (DiscriminadorPatchGAN, 662_977)],
)
def test_parametros_como_en_la_especificacion(clase, esperado):
    assert _parametros_conv(clase()) == esperado


@pytest.mark.parametrize(
    ("lado", "codificador", "decodificador"),
    [(4, 2_756_544, 1_550_723), (8, 1_707_712, 960_643), (16, 658_880, 370_563)],
)
def test_parametros_de_las_variantes_de_e3(lado, codificador, decodificador):
    assert _parametros_conv(Codificador(lado_latente=lado)) == codificador
    assert _parametros_conv(Decodificador(lado_latente=lado)) == decodificador


@pytest.mark.parametrize(("lado", "esperado"), [(4, [128, 256, 256, 256]), (16, [128, 256])])
def test_variantes_de_e3_con_batchnorm_salvo_en_la_primera(lado, esperado):
    normas = [m for m in Codificador(lado_latente=lado).modules() if isinstance(m, nn.BatchNorm2d)]
    assert [n.num_features for n in normas] == esperado


def test_discriminador_con_batchnorm_en_conv2_y_conv3():
    normas = [m for m in DiscriminadorPatchGAN().modules() if isinstance(m, nn.BatchNorm2d)]
    assert [n.num_features for n in normas] == [128, 256]


def test_codificador_con_batchnorm_salvo_en_la_primera():
    normas = [m for m in Codificador().modules() if isinstance(m, nn.BatchNorm2d)]
    assert [n.num_features for n in normas] == [128, 256, 256]


def test_canales_base_32_conserva_el_latente_de_256():
    with torch.no_grad():
        z = Codificador(canales_base=32).eval()(torch.zeros(1, 3, 128, 128))
        x = Decodificador(canales_base=32).eval()(z)
    assert z.shape == (1, 256, 8, 8) and x.shape == (1, 3, 128, 128)


def test_autoencoder_mezcla_con_m_1_es_la_reconstruccion_de_a():
    torch.manual_seed(0)
    modelo = AutoencoderMezcla().eval()
    a, b = torch.rand(2, 3, 128, 128) * 2 - 1, torch.rand(2, 3, 128, 128) * 2 - 1
    with torch.no_grad():
        assert torch.allclose(modelo(a, b, 1.0), modelo.reconstruir(a), atol=1e-6)
