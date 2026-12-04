"""Métricas que no necesitan descargar pesos (F, bootstrap, curva α, generación y registro en CSV).

KID, FID y LPIPS usan redes preentrenadas que se descargan; se prueban en Colab, no aquí.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from quimeras.datos import cache_sintetica, sortear_parejas
from quimeras.metricas import (
    COLUMNAS_METRICAS,
    anadir_fila_metricas,
    bootstrap,
    calcular_curva_alfa,
    crear_clasificador,
    entrenar_clasificador,
    generar_quimeras,
    probabilidades,
    puntuacion_fusion,
)
from quimeras.modelos import mezcla_pixeles


class ClasificadorFijo(nn.Module):
    """Siempre dice lo mismo: 70 % gato, 20 % perro, 10 % salvaje."""

    def forward(self, x):
        return torch.log(torch.tensor([[0.7, 0.2, 0.1]])).expand(len(x), 3)


def test_puntuacion_fusion():
    p = torch.tensor([[0.5, 0.5, 0.0], [0.9, 0.1, 0.0], [0.2, 0.3, 0.5]])
    f = puntuacion_fusion(p, torch.tensor([0, 0, 0]), torch.tensor([1, 1, 2]))
    assert torch.allclose(f, torch.tensor([1.0, 0.2, 0.4]))


def test_bootstrap_contiene_la_media():
    valores = np.random.default_rng(0).normal(0.5, 0.1, 1500)
    media, bajo, alto = bootstrap(valores, repeticiones=200, semilla=0)
    assert bajo < media < alto and alto - bajo < 0.05
    assert bootstrap(valores, 200, 0) == bootstrap(valores, 200, 0)


def test_probabilidades_suman_uno():
    p = probabilidades(ClasificadorFijo(), torch.zeros(4, 3, 8, 8), torch.device("cpu"))
    assert torch.allclose(p.sum(1), torch.ones(4)) and torch.allclose(p[0, 0], torch.tensor(0.7))


@pytest.fixture(scope="module")
def datos():
    cache = cache_sintetica(por_clase=4, resolucion=16)
    tabla = pd.DataFrame(
        {
            "archivo": [f"x{i}" for i in range(12)],
            "clase": np.array(["cat", "dog", "wild"])[cache["test"]["etiquetas"]],
        }
    )
    return cache["test"], sortear_parejas(tabla, semilla=0, por_combinacion=4)


def test_generar_quimeras_con_baseline(datos):
    particion, parejas = datos
    quimeras = generar_quimeras(
        mezcla_pixeles, parejas, particion["imagenes"], torch.device("cpu"), lote=5
    )
    assert quimeras.shape == (12, 16, 16, 3) and quimeras.dtype == np.uint8
    a = particion["imagenes"][parejas["indice_a"][0]].astype(float)
    b = particion["imagenes"][parejas["indice_b"][0]].astype(float)
    assert np.abs(quimeras[0] - (a + b) / 2).max() <= 1


def test_curva_alfa(datos):
    particion, parejas = datos
    curva = calcular_curva_alfa(
        mezcla_pixeles, parejas, particion["imagenes"], ClasificadorFijo(), torch.device("cpu")
    )
    assert curva["alfa"].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert curva["p_B"].between(0, 1).all()


def test_anadir_fila_respeta_las_columnas(tmp_path):
    ruta = tmp_path / "metricas.csv"
    anadir_fila_metricas({"experimento": "E0", "variante": "collage", "F": 0.5}, ruta)
    anadir_fila_metricas({"experimento": "E0", "variante": "pixeles", "KID": 0.01}, ruta)
    tabla = pd.read_csv(ruta)
    assert list(tabla.columns) == COLUMNAS_METRICAS
    assert tabla["variante"].tolist() == ["collage", "pixeles"]
    assert tabla["fecha"].notna().all() and tabla["commit"].notna().all()
    with pytest.raises(ValueError):
        anadir_fila_metricas({"columna_inventada": 1}, ruta)


def test_csv_del_repositorio_tiene_las_columnas_esperadas():
    from quimeras.config import CSV_METRICAS

    assert list(pd.read_csv(CSV_METRICAS).columns) == COLUMNAS_METRICAS


def test_clasificador_solo_con_train(tmp_path):
    cache = cache_sintetica(por_clase=4, resolucion=32)
    modelo, precision = entrenar_clasificador(
        cache,
        torch.device("cpu"),
        directorio=tmp_path,
        epocas=1,
        lote=4,
        preentrenada=False,
        trabajadores=0,
    )
    assert 0.0 <= precision <= 1.0 and (tmp_path / "clasificador.pt").exists()
    assert modelo.fc.out_features == 3 and not modelo.training
    assert crear_clasificador(preentrenada=False).fc.out_features == 3
