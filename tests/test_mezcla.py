"""Comportamiento fijo de la mezcla z = M·zA + (1 − M)·zB."""

import pytest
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


def test_sortear_mascaras_forma_rango_y_modos():
    from quimeras.modelos import sortear_mascaras

    g = torch.Generator().manual_seed(0)
    m = sortear_mascaras(300, {"alfa": 0.4, "mascara_dura": 0.3, "mascara_suave": 0.3}, 8, g)
    assert m.shape == (300, 1, 8, 8)
    assert m.min() >= 0 and m.max() <= 1
    # Hay máscaras con valores intermedios (α y suaves) y máscaras solo de 0 y 1 (duras)
    intermedias = ((m > 0) & (m < 1)).flatten(1).any(1)
    assert intermedias.any() and (~intermedias).any()


def test_sortear_mascaras_es_reproducible_con_el_generador():
    from quimeras.modelos import sortear_mascaras

    modos = {"alfa": 0.4, "mascara_dura": 0.3, "mascara_suave": 0.3}
    m1 = sortear_mascaras(16, modos, 8, torch.Generator().manual_seed(5))
    m2 = sortear_mascaras(16, modos, 8, torch.Generator().manual_seed(5))
    assert torch.equal(m1, m2)


def test_sortear_mascaras_un_solo_modo():
    from quimeras.modelos import sortear_mascaras

    g = torch.Generator().manual_seed(1)
    dura = sortear_mascaras(50, {"mascara_dura": 1.0}, 8, g)
    assert set(dura.unique().tolist()) <= {0.0, 1.0}
    alfa = sortear_mascaras(50, {"alfa": 1.0}, 8, g)
    # α global: el mismo valor en todas las celdas de cada máscara
    assert torch.allclose(alfa, alfa[:, :, :1, :1].expand_as(alfa))


def test_mascaras_de_evaluacion():
    from quimeras.modelos import mascara_evaluacion

    assert mascara_evaluacion("alfa", 8) == 0.5
    dura = mascara_evaluacion("mascara_dura", 8)
    assert dura.shape == (1, 1, 8, 8) and set(dura.unique().tolist()) == {0.0, 1.0}
    suave = mascara_evaluacion("mascara_suave", 8)
    assert ((suave > 0) & (suave < 1)).any()


@pytest.mark.parametrize("lado", [4, 16])
def test_mascaras_con_los_lados_de_e3(lado):
    """E3: las máscaras de entrenamiento y de evaluación se adaptan al lado del latente."""
    from quimeras.modelos import mascara_evaluacion, sortear_mascaras

    modos = {"alfa": 0.4, "mascara_dura": 0.3, "mascara_suave": 0.3}
    m = sortear_mascaras(100, modos, lado, torch.Generator().manual_seed(0))
    assert m.shape == (100, 1, lado, lado) and m.min() >= 0 and m.max() <= 1
    dura = mascara_evaluacion("mascara_dura", lado)
    assert dura.shape == (1, 1, lado, lado) and set(dura.unique().tolist()) == {0.0, 1.0}
    suave = mascara_evaluacion("mascara_suave", lado)
    assert suave[0, 0, 0, 0] == 1 and suave[0, 0, -1, 0] < 0.5


def test_baselines():
    from quimeras.modelos import collage, mezcla_pixeles

    a, b = torch.ones(1, 3, 8, 8), -torch.ones(1, 3, 8, 8)
    assert torch.allclose(mezcla_pixeles(a, b), torch.zeros(1, 3, 8, 8))
    c = collage(a, b)
    assert torch.equal(c[:, :, :4], a[:, :, :4]) and torch.equal(c[:, :, 4:], b[:, :, 4:])


def test_metodo_fusion_con_mascara_dura_respeta_las_filas_del_latente():
    from quimeras.modelos import AutoencoderMezcla, mascara_evaluacion, metodo_fusion

    torch.manual_seed(0)
    modelo = AutoencoderMezcla().eval()
    a, b = torch.rand(1, 3, 128, 128) * 2 - 1, torch.rand(1, 3, 128, 128) * 2 - 1
    with torch.no_grad():
        esperado = modelo(a, b, mascara_evaluacion("mascara_dura", 8))
        assert torch.allclose(metodo_fusion(modelo, "mascara_dura")(a, b), esperado)
        assert torch.allclose(metodo_fusion(modelo, "alfa")(a, b), modelo(a, b, 0.5))
