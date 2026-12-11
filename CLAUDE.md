# Quimeras: fusión de caras de animales con deep learning

Proyecto de la asignatura de Redes Neuronales / Deep Learning. Generamos «quimeras»: a partir de dos caras de animales de clases distintas del dataset AFHQ, una imagen que contenga a las dos y parezca real.

Responde siempre en castellano de España. El código, los comentarios y los docstrings también van en castellano (identificadores sin tildes: `codificador`, `mezclar`).

## Entrega y fechas

- **21 de enero:** PDF (plantilla LaTeX de la asignatura) + notebook de Colab comentado.
- El profesorado tiene que poder **ejecutar el notebook de principio a fin y reproducir los resultados del PDF**, incluida la descarga de los datos y su procesamiento. Esta es la restricción que manda sobre todas las demás.
- La guía exige que **el notebook contenga todo el código**. Por eso no instala el paquete desde ningún sitio: `herramientas/construir_notebook.py` copia el código de `src/quimeras/` y `cuaderno/` dentro de sus celdas.
- Entorno de ejecución: **Google Colab gratuito** (una T4, sesiones que se cortan, ~12 h máximo). Todo tiene que caber ahí.

## Diseño (no cambiar sin preguntar)

La especificación completa, con capas, formas y parámetros, está en @docs/arquitectura.md. Lo esencial:

- **Modelo principal B:** autoencoder convolucional con latente espacial **8×8×256** (sin aplanar), mezcla en el latente `z = M·zA + (1−M)·zB` y discriminador **PatchGAN** que solo juzga las mezclas.
- **Fijo:** entrada 128×128×3 (única resolución, sin copias a 64 px), latente espacial de 256 canales (8×8 en todo salvo E3, que prueba 4×4 y 16×16), mezcla en el latente con matriz M, discriminador solo sobre mezclas, sin pooling (reducción con stride 2).
- **Propuesta ajustable:** kernels, canales, activaciones, normalización, máscaras concretas. Si cambias algo de esto, apúntalo en `docs/decisiones.md`.
- **Modelos de comparación:** A (transferencia de estilo con VGG-19, sin entrenar) y C (contenido/estilo con AdaIN, solo si sobra tiempo). Baselines: mezcla de píxeles 0,5·A + 0,5·B y collage.
- El modelo B se construye por pasos: **B1** (L1), **B2** (+ perceptual), **B3** (+ adversarial). Si B3 no converge, B2 es el resultado.

Plan de experimentos E0–E8 (E3 varía el lado del latente; el resto usa 8×8): `docs/plan_experimentos.md`.

## Reglas que no se rompen

1. **El test es la carpeta `val` de Kaggle y no se toca** hasta las tablas finales. Hiperparámetros, parada temprana y selección de modelos se deciden con nuestra validación (500 por clase sacadas de `train`).
2. **El clasificador que usamos como métrica se entrena solo con train.** Si viera test, la puntuación de fusión saldría inflada.
3. **Semilla fija en todo** (`quimeras.config.SEMILLA`): Python, NumPy, PyTorch, DataLoader y el sorteo de parejas. Las listas de archivos se ordenan siempre con `sorted()`. Las 1.500 parejas de evaluación se guardan en `results/parejas_test.csv` y se reutilizan en todos los modelos.
4. **Aumento de datos: solo volteo horizontal.** Nada de rotaciones, recortes ni cambios de color: rompen la alineación de las caras de la que depende la mezcla por regiones.
5. **Rango [−1, 1]** en todas las imágenes que entran o salen del generador y del discriminador. ImageNet mean/std solo a la entrada de VGG, ResNet e Inception.
6. **Nada de rutas absolutas ni credenciales** en el código. La descarga usa `kagglehub` sin `kaggle.json`. Única excepción: el punto de montaje de Drive en `cuaderno/02_drive.py`.
7. Cualquier número que vaya al PDF tiene que salir de un CSV en `results/` generado por código, nunca copiado a mano.
8. **`notebooks/quimeras.ipynb` no se edita a mano.** Se cambia el código en `src/quimeras/` o `cuaderno/` y se regenera con `python herramientas/construir_notebook.py`.
9. **En `src/quimeras/`, los imports internos son siempre `from quimeras.modulo import nombre`**, al principio del módulo. Nunca `import quimeras.x` ni `from quimeras import modulo`: en el notebook todo comparte el mismo espacio de nombres y `config.SEMILLA` no existiría. Tampoco uses `__file__` sin comprobar que existe.

## Estructura

```
src/quimeras/      paquete: config, datos, modelos, perdidas, metricas, entrenamiento, utilidades, informe
                   (cada módulo será una sección del notebook; una celda por clase o función)
cuaderno/          celdas de ejecución del notebook en formato «percent» (# %% y # %% [markdown])
herramientas/      construir_notebook.py: genera el notebook de entrega
tests/             tests rápidos en CPU (formas, rangos, mezcla, notebook generado)
configs/           un YAML por experimento (base.yaml + variantes); también se copian al notebook
notebooks/         quimeras.ipynb: el notebook de entrega, GENERADO
results/           CSV de métricas y parejas de test (sí se versionan)
docs/              arquitectura, plan de experimentos, registro de decisiones
data/, checkpoints/, outputs/   ignorados por git
```

## Comandos

```bash
pip install -e ".[dev]"        # instalar el paquete en modo editable
pytest -q                      # tests (CPU, deben tardar < 30 s)
pytest -q tests/test_modelos.py
ruff check src tests           # lint
ruff format src tests          # formato (el hook lo hace solo al editar)
python -m quimeras.entrenamiento --config configs/base.yaml --epocas 1 --max-lotes 2 --prueba   # prueba de humo (datos sintéticos, sin descargas)
python herramientas/construir_notebook.py               # regenerar el notebook de entrega
python herramientas/construir_notebook.py --comprobar   # ¿está al día con el código?
```

## Cómo se genera el notebook

- El orden de las secciones está en `SECCIONES`, dentro de `herramientas/construir_notebook.py`. Un módulo nuevo de `src/` o un archivo nuevo de `cuaderno/` hay que añadirlo ahí.
- Los módulos de `src/` se parten solos: una celda por clase o función, con una celda de texto antes hecha con el primer párrafo de su docstring. Por eso **el primer párrafo de cada docstring debe explicar qué hace y por qué**, porque es lo que leerá el profesorado. Si quieres cortes a mano, pon marcadores `# %%` en el módulo.
- Las llamadas que ejecutan el proceso (descargar, entrenar, evaluar) van en `cuaderno/`, no en `src/`. En esos archivos, las órdenes de IPython se escriben comentadas: `# !pip install ...`.
- Después de cambiar código que acaba en el notebook, regenera el notebook y ejecuta `pytest -q tests/test_construir_notebook.py`.

## Cómo trabajar en este repo

- **Antes de implementar algo de la arquitectura, lee `docs/arquitectura.md`.** Los tests de `tests/test_modelos.py` codifican esa especificación: no los cambies para que pasen; si la especificación cambia, cambia primero el documento.
- Escribe o amplía los tests antes que el código cuando toque formas, rangos o particiones.
- Todo lo que entrena debe poder reanudarse: checkpoint por época (pesos, optimizadores, época, estado del RNG) y una función que reanude desde el último.
- Mantén los tests en CPU y con tensores pequeños. Nada de descargar el dataset en los tests.
- Las tareas largas de GPU se ejecutan en Colab, no aquí. Aquí se desarrolla y se prueba con `--epocas 1 --max-lotes 2 --prueba` (datos sintéticos y VGG sin preentrenar, porque desde aquí no se puede descargar AFHQ ni los pesos de `download.pytorch.org`).
- Cuando añadas una dependencia, añádela a `pyproject.toml` y, si Colab no la trae, también a la línea `# !pip install` de `cuaderno/01_entorno.py`.
- Los tiempos de GPU del plan son estimaciones. Cuando midáis uno real, actualiza `docs/plan_experimentos.md`.

## Skills y agentes del proyecto

- `/nuevo-experimento`: crear y lanzar un experimento del plan (config, entrenamiento, CSV de resultados).
- `/notebook-colab`: regenerar, ampliar o revisar el notebook de entrega.
- `/tablas-resultados`: convertir los CSV de `results/` en tablas LaTeX para el PDF.
- `/preparar-entrega`: lista de comprobación final antes del 21 de enero.
- Agente `revisor-reproducibilidad`: revisa fugas de información, semillas y que el notebook se pueda ejecutar de cero.
- Agente `depurador-entrenamiento`: diagnostica entrenamientos que fallan (GAN inestable, salidas borrosas, NaN, sobreajuste).
- Agente `tutor`: explica conceptos y código sin tocar archivos. Úsalo para preparar presentaciones y entender lo que se ha hecho.
