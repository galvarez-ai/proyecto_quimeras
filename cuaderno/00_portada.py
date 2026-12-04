# %% [markdown]
# # Quimeras: fusión de caras de animales con deep learning
#
# **Autores:** [Nombre 1], [Nombre 2], [Nombre 3]
#
# **Asignatura:** Redes Neuronales / Deep Learning
#
# **Informe:** [enlace al PDF]
#
# Este notebook contiene todo el código del proyecto y reproduce los resultados del informe,
# desde la descarga de los datos hasta las tablas finales. Se genera automáticamente a partir
# del repositorio del grupo con `herramientas/construir_notebook.py`.
#
# ## Cómo ejecutarlo
#
# 1. *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4.*
# 2. Elige el modo en la celda siguiente:
#    - `ENTRENAR = False` (por defecto): descarga nuestros pesos y regenera las tablas y figuras sin reentrenar.
#    - `ENTRENAR = True`: reentrena los modelos desde cero (varias horas de GPU).
# 3. *Entorno de ejecución → Ejecutar todas.*

# %%
# Modo de ejecución
ENTRENAR = False  # True: reentrena desde cero (horas de GPU). False: usa los pesos publicados.
RESOLUCION_EJECUCION = 128  # 64 para una ejecución rápida de prueba
USAR_DRIVE = True  # guarda los checkpoints en Google Drive para reanudar si se corta la sesión
