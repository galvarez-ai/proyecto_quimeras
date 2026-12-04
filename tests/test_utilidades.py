"""Normalización y semillas."""

import torch

from quimeras.utilidades import desnormalizar, fijar_semilla, normalizar


def test_normalizar_lleva_0_255_a_menos1_1():
    x = torch.tensor([0, 255], dtype=torch.uint8)
    assert torch.allclose(normalizar(x), torch.tensor([-1.0, 1.0]))


def test_ida_y_vuelta_sin_perdida():
    x = torch.arange(256, dtype=torch.uint8)
    assert torch.equal(desnormalizar(normalizar(x)), x)


def test_semilla_reproduce_los_sorteos():
    fijar_semilla(42)
    a = torch.rand(5)
    fijar_semilla(42)
    b = torch.rand(5)
    assert torch.equal(a, b)


def test_generador_devuelto_es_determinista():
    g1 = fijar_semilla(7)
    g2 = fijar_semilla(7)
    assert torch.equal(torch.rand(3, generator=g1), torch.rand(3, generator=g2))
