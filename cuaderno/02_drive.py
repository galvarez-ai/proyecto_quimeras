# %% [markdown]
# ### Ejecución: dónde se guardan los checkpoints
#
# El disco de Colab se borra al cortarse la sesión. Con `USAR_DRIVE = True`, los checkpoints
# se guardan en Google Drive (montado en la sección 0) para que el entrenamiento pueda
# reanudarse desde el último. Sin Drive se quedan en `checkpoints/`, dentro del entorno.

# %%
# Esta es la única ruta absoluta del notebook: el punto de montaje estándar de Drive en Colab
if USAR_DRIVE:
    DIR_CHECKPOINTS = Path("/content/drive/MyDrive/quimeras/checkpoints")
DIR_CHECKPOINTS.mkdir(parents=True, exist_ok=True)
print(f"Checkpoints en: {DIR_CHECKPOINTS}")
