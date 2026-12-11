# %% [markdown]
# ### Ejecución: dónde se guardan checkpoints y resultados
#
# El disco de Colab se borra al cortarse la sesión. Con `USAR_DRIVE = True`, los checkpoints,
# los CSV de `results/` (métricas y parejas) y las tablas y figuras de `outputs/` se guardan en
# Google Drive (montado en la sección 0). Así el entrenamiento puede reanudarse desde el último
# checkpoint y las métricas no se pierden si la sesión se corta durante la evaluación. Sin Drive
# todo se queda en `checkpoints/`, `results/` y `outputs/`, dentro del entorno.
#
# Esta celda va justo después de la configuración: las funciones que se definen más abajo toman
# estas rutas como valores por defecto.

# %%
# Esta es la única ruta absoluta del notebook: el punto de montaje estándar de Drive en Colab
if USAR_DRIVE:
    RAIZ_DRIVE = Path("/content/drive/MyDrive/quimeras")
    DIR_CHECKPOINTS = RAIZ_DRIVE / "checkpoints"
    DIR_SALIDAS = RAIZ_DRIVE / "outputs"
    DIR_RESULTADOS = RAIZ_DRIVE / "results"
    CSV_METRICAS = DIR_RESULTADOS / "metricas.csv"
    CSV_PAREJAS_TEST = DIR_RESULTADOS / "parejas_test.csv"
    CSV_PAREJAS_VALIDACION = DIR_RESULTADOS / "parejas_validacion.csv"
for directorio in (DIR_CHECKPOINTS, DIR_SALIDAS, DIR_RESULTADOS):
    directorio.mkdir(parents=True, exist_ok=True)
print(f"Checkpoints en: {DIR_CHECKPOINTS}")
print(f"Resultados en:  {DIR_RESULTADOS}")
print(f"Tablas y figuras en: {DIR_SALIDAS}")
