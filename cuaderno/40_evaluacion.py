# %% [markdown]
# ### Ejecución: decidir con la validación (E2, E3, E4 y E5)
#
# Las ablaciones se evalúan con las parejas de **validación**: el test no se mira para
# decidir nada. E2 compara las pérdidas, E3 el lado del latente y E5 el volteo, con la
# máscara suave. E4 prueba los tres modos de fusión con los pesos del modelo final y elige
# el de mayor F. Antes se ajusta el clasificador ResNet-18 de la métrica F, solo con train.

# %%
# Clasificador de la métrica F: si ya existe clasificador.pt (entrenado o descargado) se
# carga; si no, se ajusta solo con train
clasificador, precision_clasificador = entrenar_clasificador(cache, DISPOSITIVO, DIR_CHECKPOINTS)
print(f"Precisión del clasificador en validación: {precision_clasificador:.3f}")

# %%
ABLACIONES = {"e2_b1": "b1", "e2_b2": "b2", "e2_b3": "b3", "e5_sin_volteo": "sin_volteo"}
for nombre, variante in ABLACIONES.items():
    evaluar_experimento(
        nombre,
        "mascara_suave",
        parejas_validacion,
        cache,
        "validacion",
        clasificador,
        DISPOSITIVO,
        variante=variante,
    )

# E3: el latente de 8×8 es el de e2_b3, que se vuelve a registrar con el nombre de E3
LATENTES = {"e3_latente4": "latente4", "e2_b3": "latente8", "e3_latente16": "latente16"}
for nombre, variante in LATENTES.items():
    evaluar_experimento(
        nombre,
        "mascara_suave",
        parejas_validacion,
        cache,
        "validacion",
        clasificador,
        DISPOSITIVO,
        experimento="e3",
        variante=variante,
    )

fusion_por_modo = {}
for modo in MODOS_MEZCLA:
    metricas_modo, _ = evaluar_experimento(
        "e6_final",
        modo,
        parejas_validacion,
        cache,
        "validacion",
        clasificador,
        DISPOSITIVO,
        experimento="e4",
        variante=modo,
    )
    fusion_por_modo[modo] = metricas_modo["F"]
MODO_FINAL = max(fusion_por_modo, key=fusion_por_modo.get)
print(f"Modo de fusión elegido en validación: {MODO_FINAL}")

# %% [markdown]
# ### Ejecución: evaluación final en test
#
# Una sola vez, con las 1.500 parejas de test: los dos baselines y el modelo B final con el
# modo de fusión elegido en validación. Las métricas se añaden a `results/metricas.csv`.

# %%
quimeras_test = {}
for nombre, metodo in {"pixeles": mezcla_pixeles, "collage": collage}.items():
    _, quimeras_test[nombre] = registrar_evaluacion(
        "e0", nombre, metodo, parejas_test, cache, "test", clasificador, DISPOSITIVO
    )
_, quimeras_test["modelo_b"] = evaluar_experimento(
    "e6_final",
    MODO_FINAL,
    parejas_test,
    cache,
    "test",
    clasificador,
    DISPOSITIVO,
    variante=f"final_{MODO_FINAL}",
)

# Curva p_B(α) en test: el modelo B mezcla en el latente; el baseline, en los píxeles
carpeta_final = DIR_CHECKPOINTS / nombre_experimento(
    cargar_config(Path("configs") / "e6_final.yaml")
)
modelo_final = cargar_modelo(carpeta_final / "mejor.pt", DISPOSITIVO)
curvas = {
    "Modelo B": calcular_curva_alfa(
        modelo_final, parejas_test, cache["test"]["imagenes"], clasificador, DISPOSITIVO
    ),
    "Mezcla de píxeles": calcular_curva_alfa(
        mezcla_pixeles, parejas_test, cache["test"]["imagenes"], clasificador, DISPOSITIVO
    ),
}
