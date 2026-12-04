# %% [markdown]
# ## 0. Entorno
#
# Colab ya trae PyTorch, torchvision, NumPy, pandas y matplotlib. Instalamos solo lo que falta.

# %%
# !pip install -q kagglehub imagehash "torchmetrics[image]" lpips

# %%
import torch

DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo: {DISPOSITIVO}")
if DISPOSITIVO.type == "cpu":
    print("Aviso: no hay GPU. Activa una T4 en «Entorno de ejecución → Cambiar tipo de entorno».")

# %%
# Checkpoints en Drive: si Colab corta la sesión, el entrenamiento se reanuda desde el último
if USAR_DRIVE:
    try:
        from google.colab import drive

        drive.mount("/content/drive")
    except ImportError:  # fuera de Colab
        USAR_DRIVE = False
