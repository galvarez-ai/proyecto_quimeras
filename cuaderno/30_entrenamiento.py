# %% [markdown]
# ### Ejecución: entrenar o cargar los pesos
#
# Con `ENTRENAR = True` se entrenan los experimentos del plan con las configuraciones de la
# sección 2 (E2: B1, B2 y B3; E3: latente 4×4 y 16×16; E5: sin volteo; E6: modelo final).
# Cada experimento guarda un checkpoint por época y, si se corta la sesión, al volver a
# ejecutar esta celda continúa desde el último. Los experimentos ya terminados se saltan. El clasificador de la métrica F se ajusta en la sección 8.
#
# Con `ENTRENAR = False` se descargan los pesos publicados y se comprueba su hash.

# %%
EXPERIMENTOS = [
    "e2_b1",
    "e2_b2",
    "e2_b3",
    "e3_latente4",
    "e3_latente16",
    "e5_sin_volteo",
    "e6_final",
]

if ENTRENAR:
    for nombre in EXPERIMENTOS:
        config = cargar_config(Path("configs") / f"{nombre}.yaml")
        print(nombre, entrenar(config, cache, DISPOSITIVO, DIR_CHECKPOINTS))
else:
    if not PESOS_PUBLICADOS:
        raise RuntimeError("Aún no hay pesos publicados: ejecuta el notebook con ENTRENAR = True")
    for archivo, (url, hash_esperado) in PESOS_PUBLICADOS.items():
        descargar_pesos(url, hash_esperado, DIR_CHECKPOINTS / archivo)
