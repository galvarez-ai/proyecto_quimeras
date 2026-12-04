"""Pérdidas del modelo B. La VGG se crea sin pesos preentrenados para no descargar nada."""

import pytest
import torch

from quimeras.perdidas import (
    PerdidaPerceptual,
    perdida_discriminador,
    perdida_generador_adversarial,
    perdida_l1,
)


@pytest.fixture(scope="module")
def perceptual():
    torch.manual_seed(0)
    return PerdidaPerceptual(preentrenada=False)


def test_l1():
    assert perdida_l1(torch.zeros(2, 3, 4, 4), torch.ones(2, 3, 4, 4)).item() == pytest.approx(1.0)


def test_perceptual_cero_entre_imagenes_iguales_y_positiva_entre_distintas(perceptual):
    torch.manual_seed(1)
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    assert perceptual(x, x).item() == pytest.approx(0.0, abs=1e-6)
    assert perceptual(x, -x).item() > 0


def test_vgg_congelada_y_siempre_en_eval(perceptual):
    perceptual.train()
    assert not perceptual.vgg.training
    assert all(not p.requires_grad for p in perceptual.parameters())


def test_perceptual_propaga_gradiente_a_la_imagen(perceptual):
    x = (torch.rand(1, 3, 32, 32) * 2 - 1).requires_grad_()
    perceptual(x, torch.zeros_like(x)).backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_adversarial_bce():
    seguros_reales = torch.full((2, 1, 15, 15), 20.0)
    seguros_falsos = torch.full((2, 1, 15, 15), -20.0)
    # Discriminador perfecto: pérdida ~0. El generador, con quimeras descubiertas, pérdida alta
    assert perdida_discriminador(seguros_reales, seguros_falsos).item() < 1e-6
    assert perdida_generador_adversarial(seguros_falsos).item() > 10
    assert perdida_generador_adversarial(seguros_reales).item() < 1e-6
