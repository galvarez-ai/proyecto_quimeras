"""Comportamiento fijo de la mezcla z = M·zA + (1 − M)·zB."""

import torch

from quimeras.modelos import mascara_por_filas, mezclar


def _latentes():
    torch.manual_seed(0)
    return torch.randn(2, 256, 8, 8), torch.randn(2, 256, 8, 8)


def test_m_igual_1_devuelve_a():
    z_a, z_b = _latentes()
    assert torch.allclose(mezclar(z_a, z_b, 1.0), z_a)


def test_m_igual_0_devuelve_b():
    z_a, z_b = _latentes()
    assert torch.allclose(mezclar(z_a, z_b, 0.0), z_b)


def test_alfa_medio_es_la_media():
    z_a, z_b = _latentes()
    assert torch.allclose(mezclar(z_a, z_b, 0.5), (z_a + z_b) / 2)


def test_ejemplo_de_una_celda():
    """El ejemplo de la presentación: [2, −1, 4] y [0, 3, −1] con M = 0,5 dan [1, 1, 1,5]."""
    z_a = torch.tensor([2.0, -1.0, 4.0]).view(1, 3, 1, 1)
    z_b = torch.tensor([0.0, 3.0, -1.0]).view(1, 3, 1, 1)
    m = torch.full((1, 1, 1, 1), 0.5)
    assert torch.allclose(mezclar(z_a, z_b, m), torch.tensor([1.0, 1.0, 1.5]).view(1, 3, 1, 1))


def test_mascara_por_regiones_se_difunde_a_los_canales():
    z_a, z_b = _latentes()
    m = mascara_por_filas([1, 1, 1, 1, 1, 0, 0, 0])
    z = mezclar(z_a, z_b, m)
    assert torch.allclose(z[:, :, :5], z_a[:, :, :5])
    assert torch.allclose(z[:, :, 5:], z_b[:, :, 5:])


def test_mascara_por_filas_forma_y_valores():
    m = mascara_por_filas([1, 1, 1, 1, 1, 0.5, 0.5, 0])
    assert m.shape == (1, 1, 8, 8)
    assert torch.allclose(m[0, 0, 5], torch.full((8,), 0.5))
    assert m.min() >= 0 and m.max() <= 1
