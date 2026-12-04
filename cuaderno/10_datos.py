# %% [markdown]
# ### Ejecución: preparar los datos
#
# Descarga AFHQ, comprueba los recuentos, crea train / validación / test y guarda las
# imágenes en caché a 128 px. Las 1.500 parejas de test se sortean con semilla fija y son
# las mismas para todos los modelos.

# %%
# TODO: ajustar a las firmas definitivas cuando datos.py esté implementado
ruta_dataset = descargar()
recuentos = inventario(ruta_dataset)
particiones = crear_particiones(ruta_dataset, SEMILLA)
cache = construir_cache(particiones, RESOLUCION)
parejas_test = sortear_parejas_test(particiones["test"], SEMILLA)
