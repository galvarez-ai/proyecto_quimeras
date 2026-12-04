# %% [markdown]
# ### Ejecución: preparar los datos
#
# Descarga AFHQ, comprueba los recuentos, crea train / validación / test y guarda las
# imágenes en caché a 128 px. Se sortean dos listas de parejas fijas con semilla: las de
# validación (para decidir) y las 1.500 de test (solo para las tablas finales). Si los CSV de
# `results/` ya existen, se reutilizan: todos los modelos se evalúan con las mismas parejas.

# %%
ruta_dataset = descargar()
print(inventario(ruta_dataset))

particiones = crear_particiones(ruta_dataset, SEMILLA)
for nombre, tabla in particiones.items():
    print(f"{nombre}: {len(tabla)} imágenes", tabla["clase"].value_counts().to_dict())

# La primera vez tarda unos minutos (16.000 JPEG de 512 px); después se lee de disco
cache = construir_cache(particiones, RESOLUCION)

parejas_test = sortear_parejas_test(particiones["test"], SEMILLA)
parejas_validacion = sortear_parejas(
    particiones["validacion"], SEMILLA, PAREJAS_TEST_POR_COMBINACION, CSV_PAREJAS_VALIDACION
)
print(parejas_test["combinacion"].value_counts().to_dict())
