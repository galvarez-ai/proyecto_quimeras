"""Bucle de entrenamiento: checkpoints, reanudación exacta y variantes B1/B3, en CPU y a 32 px."""

import copy

import pandas as pd
import pytest
import torch

from quimeras.datos import cache_sintetica
from quimeras.entrenamiento import cargar_modelo, entrenar, leer_resumen, nombre_experimento
from quimeras.modelos import AutoencoderMezcla

CONFIG = {
    "experimento": "prueba",
    "variante": "b3",
    "semilla": 0,
    "datos": {"resolucion": 32, "aumento": "volteo", "lote": 4},
    "modelo": {"canales_base": 8},
    "mezcla": {"modos": {"alfa": 0.4, "mascara_dura": 0.3, "mascara_suave": 0.3}},
    "perdidas": {"l1": 1.0, "perceptual": 0.1, "adversarial": 0.1},
    "optimizador": {"lr": 2.0e-4, "beta1": 0.5, "beta2": 0.999},
    "entrenamiento": {"epocas": 2},
}
OPCIONES = {
    "dispositivo": torch.device("cpu"),
    "max_lotes": 2,
    "preentrenada": False,
    "trabajadores": 0,
}


@pytest.fixture(scope="module")
def cache():
    return cache_sintetica(por_clase=6, resolucion=32)


def test_nombre_experimento():
    assert nombre_experimento(CONFIG) == "prueba_b3_s0"


def test_entrena_guarda_checkpoints_e_historial(cache, tmp_path):
    resumen = entrenar(CONFIG, cache, directorio=tmp_path, epocas=1, **OPCIONES)
    carpeta = tmp_path / "prueba_b3_s0"
    assert (carpeta / "ultimo.pt").exists() and (carpeta / "mejor.pt").exists()
    historial = pd.read_csv(carpeta / "historial.csv")
    assert len(historial) == 1
    assert {"l1", "perceptual", "adversarial_g", "discriminador", "l1_val", "l1_train"} <= set(
        historial
    )
    assert resumen["epocas"] == 1 and resumen["horas_gpu"] > 0
    assert leer_resumen(carpeta) == {k: resumen[k] for k in ("epocas", "mejor_l1_val", "horas_gpu")}


def test_reanudar_da_lo_mismo_que_no_cortar(cache, tmp_path):
    seguido = tmp_path / "seguido"
    cortado = tmp_path / "cortado"
    entrenar(CONFIG, cache, directorio=seguido, epocas=2, **OPCIONES)
    entrenar(CONFIG, cache, directorio=cortado, epocas=1, **OPCIONES)
    resumen = entrenar(CONFIG, cache, directorio=cortado, epocas=2, **OPCIONES)
    assert resumen["epocas"] == 2
    a = torch.load(seguido / "prueba_b3_s0" / "ultimo.pt", weights_only=False)
    b = torch.load(cortado / "prueba_b3_s0" / "ultimo.pt", weights_only=False)
    for clave in a["modelo"]:
        assert torch.allclose(a["modelo"][clave].float(), b["modelo"][clave].float(), atol=1e-6), (
            clave
        )
    historial = pd.read_csv(cortado / "prueba_b3_s0" / "historial.csv")
    assert historial["epoca"].tolist() == [0, 1]


def test_b1_sin_discriminador_ni_perceptual(cache, tmp_path):
    config = copy.deepcopy(CONFIG)
    config["variante"] = "b1"
    config["perdidas"].update(perceptual=0.0, adversarial=0.0)
    entrenar(config, cache, directorio=tmp_path, epocas=1, **OPCIONES)
    estado = torch.load(tmp_path / "prueba_b1_s0" / "ultimo.pt", weights_only=False)
    assert estado["discriminador"] is None


def test_cargar_modelo_desde_el_mejor_checkpoint(cache, tmp_path):
    entrenar(CONFIG, cache, directorio=tmp_path, epocas=1, **OPCIONES)
    modelo = cargar_modelo(tmp_path / "prueba_b3_s0" / "mejor.pt", torch.device("cpu"))
    assert isinstance(modelo, AutoencoderMezcla) and not modelo.training
    with torch.no_grad():
        x = torch.zeros(2, 3, 32, 32)
        assert modelo(x, x, 0.5).shape == x.shape


def test_resolucion_de_la_config_debe_coincidir_con_la_cache(cache, tmp_path):
    config = copy.deepcopy(CONFIG)
    config["datos"]["resolucion"] = 128
    with pytest.raises(ValueError, match="resolución"):
        entrenar(config, cache, directorio=tmp_path, epocas=1, **OPCIONES)
