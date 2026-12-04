"""Particiones, caché, parejas y Dataset sobre un AFHQ falso y diminuto (sin descargar nada)."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from quimeras.config import CLASES
from quimeras.datos import (
    DatasetImagenes,
    DatasetParejas,
    buscar_raiz_afhq,
    construir_cache,
    crear_cargador,
    crear_particiones,
    inventario,
    sortear_parejas,
)

TRAIN_POR_CLASE, VAL_POR_CLASE, LADO = 12, 4, 16
ESPERADOS = {
    **{("train", c): TRAIN_POR_CLASE for c in CLASES},
    **{("val", c): VAL_POR_CLASE for c in CLASES},
}


@pytest.fixture(scope="module")
def afhq(tmp_path_factory):
    """Estructura de Kaggle: <descarga>/afhq/{train,val}/{cat,dog,wild}/*.jpg, a 32 px."""
    raiz = tmp_path_factory.mktemp("descarga") / "afhq"
    rng = np.random.default_rng(0)
    for carpeta, n in (("train", TRAIN_POR_CLASE), ("val", VAL_POR_CLASE)):
        for clase in CLASES:
            (raiz / carpeta / clase).mkdir(parents=True)
            for i in range(n):
                pixeles = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(pixeles).save(raiz / carpeta / clase / f"{clase}_{i:03d}.png")
    return raiz


@pytest.fixture(scope="module")
def particiones(afhq):
    return crear_particiones(afhq, semilla=0, por_clase=3)


@pytest.fixture(scope="module")
def cache(particiones, tmp_path_factory):
    return construir_cache(particiones, LADO, tmp_path_factory.mktemp("cache"))


def test_buscar_raiz_afhq_dentro_de_la_descarga(afhq):
    assert buscar_raiz_afhq(afhq.parent) == afhq
    assert buscar_raiz_afhq(afhq) == afhq


def test_inventario_comprueba_los_recuentos(afhq):
    recuentos = inventario(afhq, ESPERADOS)
    assert recuentos.loc["cat", "train"] == TRAIN_POR_CLASE
    with pytest.raises(AssertionError):
        inventario(afhq, {**ESPERADOS, ("val", "cat"): 500})


def test_particiones_tamanos_y_disjuntas(particiones):
    train, validacion, test = particiones["train"], particiones["validacion"], particiones["test"]
    assert (validacion["clase"].value_counts() == 3).all()
    assert (train["clase"].value_counts() == TRAIN_POR_CLASE - 3).all()
    assert len(test) == 3 * VAL_POR_CLASE
    rutas = [set(p["archivo"]) for p in (train, validacion, test)]
    assert not (rutas[0] & rutas[1]) and not (rutas[0] & rutas[2]) and not (rutas[1] & rutas[2])


def test_test_es_la_carpeta_val_y_validacion_sale_de_train(particiones):
    assert particiones["test"]["archivo"].str.startswith("val/").all()
    assert particiones["validacion"]["archivo"].str.startswith("train/").all()
    assert particiones["train"]["archivo"].str.startswith("train/").all()


def test_particiones_reproducibles(afhq, particiones):
    otra = crear_particiones(afhq, semilla=0, por_clase=3)
    for nombre in particiones:
        pd.testing.assert_frame_equal(particiones[nombre], otra[nombre])
    distinta = crear_particiones(afhq, semilla=1, por_clase=3)
    assert set(distinta["validacion"]["archivo"]) != set(particiones["validacion"]["archivo"])


def test_cache_forma_tipo_y_etiquetas(cache, particiones):
    imagenes, etiquetas = cache["train"]["imagenes"], cache["train"]["etiquetas"]
    assert imagenes.shape == (len(particiones["train"]), LADO, LADO, 3)
    assert imagenes.dtype == np.uint8
    assert np.array_equal(etiquetas, particiones["train"]["etiqueta"].to_numpy())


def test_cache_se_reutiliza_y_se_rehace_si_cambian_las_particiones(particiones, afhq, tmp_path):
    construir_cache(particiones, LADO, tmp_path)
    archivo = tmp_path / "train_imagenes.npy"
    instante = archivo.stat().st_mtime_ns
    construir_cache(particiones, LADO, tmp_path)
    assert archivo.stat().st_mtime_ns == instante
    otras = crear_particiones(afhq, semilla=1, por_clase=3)
    nueva = construir_cache(otras, LADO, tmp_path)
    assert np.array_equal(nueva["train"]["etiquetas"], otras["train"]["etiqueta"].to_numpy())


def test_dataset_parejas_clases_distintas_y_rango(cache):
    datos = DatasetParejas(cache["train"]["imagenes"], cache["train"]["etiquetas"], semilla=0)
    for i in range(30):
        a, b, clase_a, clase_b = datos[i]
        assert clase_a != clase_b
        assert a.shape == (3, LADO, LADO) and a.dtype == torch.float32
        assert a.min() >= -1 and b.max() <= 1


def test_dataset_parejas_combinaciones_equilibradas(cache):
    datos = DatasetParejas(cache["train"]["imagenes"], cache["train"]["etiquetas"], semilla=0)
    combinaciones = pd.Series(
        [tuple(sorted((int(datos[i][2]), int(datos[i][3])))) for i in range(len(datos))] * 1
    )
    for epoca in range(1, 20):
        datos.fijar_epoca(epoca)
        combinaciones = pd.concat(
            [
                combinaciones,
                pd.Series([tuple(sorted((int(datos[i][2]), int(datos[i][3])))) for i in range(27)]),
            ]
        )
    frecuencias = combinaciones.value_counts(normalize=True)
    assert len(frecuencias) == 3 and (frecuencias - 1 / 3).abs().max() < 0.08


def test_dataset_parejas_reproducible_y_cambia_con_la_epoca(cache):
    imagenes, etiquetas = cache["train"]["imagenes"], cache["train"]["etiquetas"]
    d1, d2 = (
        DatasetParejas(imagenes, etiquetas, semilla=3),
        DatasetParejas(imagenes, etiquetas, semilla=3),
    )
    assert all(torch.equal(x, y) for x, y in zip(d1[5][:2], d2[5][:2], strict=True))
    d2.fijar_epoca(1)
    assert not all(torch.equal(d1[i][0], d2[i][0]) for i in range(10))


def _como_uint8(x: torch.Tensor) -> np.ndarray:
    return ((x + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()


def test_aumento_solo_volteo_horizontal(cache):
    imagenes, etiquetas = cache["train"]["imagenes"], cache["train"]["etiquetas"]
    candidatas = {imagenes[i].tobytes() for i in range(len(imagenes))}
    volteadas = {imagenes[i][:, ::-1].tobytes() for i in range(len(imagenes))}
    con_volteo = DatasetParejas(imagenes, etiquetas, aumento="volteo", semilla=0)
    sin_volteo = DatasetParejas(imagenes, etiquetas, aumento="ninguno", semilla=0)
    vistas_volteadas = 0
    for i in range(40):
        a = _como_uint8(con_volteo[i][0]).tobytes()
        assert a in candidatas or a in volteadas
        vistas_volteadas += a in volteadas and a not in candidatas
        assert _como_uint8(sin_volteo[i][0]).tobytes() in candidatas
    assert vistas_volteadas > 0


def test_dataset_imagenes(cache):
    datos = DatasetImagenes(cache["validacion"]["imagenes"], cache["validacion"]["etiquetas"])
    x, etiqueta = datos[0]
    assert x.shape == (3, LADO, LADO) and etiqueta == cache["validacion"]["etiquetas"][0]
    assert np.array_equal(_como_uint8(x), cache["validacion"]["imagenes"][0])


def test_cargador_reproducible(cache):
    datos = DatasetImagenes(cache["train"]["imagenes"], cache["train"]["etiquetas"])
    lotes = [
        next(iter(crear_cargador(datos, 4, barajar=True, semilla=9, trabajadores=0)))[1]
        for _ in range(2)
    ]
    assert torch.equal(lotes[0], lotes[1])


def test_parejas_equilibradas_reproducibles_y_guardadas(particiones, tmp_path):
    ruta = tmp_path / "parejas.csv"
    parejas = sortear_parejas(particiones["test"], semilla=0, por_combinacion=4, ruta_csv=ruta)
    assert len(parejas) == 12
    assert parejas["combinacion"].value_counts().tolist() == [4, 4, 4]
    test = particiones["test"]
    assert (test["clase"].to_numpy()[parejas["indice_a"]] == parejas["clase_a"]).all()
    assert (parejas["clase_a"] != parejas["clase_b"]).all()
    # Rutas relativas en el CSV: nada del ordenador donde se generó
    guardadas = pd.read_csv(ruta)
    assert not guardadas["archivo_a"].str.startswith("/").any()
    pd.testing.assert_frame_equal(sortear_parejas(particiones["test"], 0, 4, ruta), guardadas)


def test_parejas_existentes_se_reutilizan_aunque_cambie_la_semilla(particiones, tmp_path):
    ruta = tmp_path / "parejas.csv"
    primeras = sortear_parejas(particiones["test"], semilla=0, por_combinacion=4, ruta_csv=ruta)
    otra_vez = sortear_parejas(particiones["test"], semilla=99, por_combinacion=4, ruta_csv=ruta)
    pd.testing.assert_frame_equal(primeras, otra_vez)
