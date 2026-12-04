# Quimeras

Fusión de caras de animales (AFHQ) con un autoencoder de mezcla en el latente y un discriminador PatchGAN. Proyecto de la asignatura de Redes Neuronales / Deep Learning.

## Puesta en marcha

```bash
git clone <url-del-repo> quimeras && cd quimeras
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

Los tests de `tests/test_modelos.py` son la especificación de `docs/arquitectura.md` escrita como tests. Ningún test descarga datos ni pesos.

Prueba de humo del entrenamiento, con datos sintéticos:

```bash
python -m quimeras.entrenamiento --config configs/base.yaml --epocas 1 --max-lotes 2 --prueba
```

## El notebook de entrega

`notebooks/quimeras.ipynb` se genera a partir del código y contiene todo el código del proyecto, sin instalar nada de este repositorio:

```bash
python herramientas/construir_notebook.py              # regenerarlo
python herramientas/construir_notebook.py --comprobar  # ¿está al día con el código?
```

No lo editéis a mano: cambiad `src/quimeras/` (definiciones) o `cuaderno/` (celdas que ejecutan el proceso) y regeneradlo.

## Con Claude Code

Abre la carpeta y ejecuta `claude`. El archivo `CLAUDE.md` le da el contexto del proyecto. Skills disponibles: `/nuevo-experimento`, `/notebook-colab`, `/tablas-resultados`, `/preparar-entrega`. Agentes: `revisor-reproducibilidad`, `depurador-entrenamiento`, `tutor`.

## Documentación

- `docs/arquitectura.md`: especificación del modelo.
- `docs/plan_experimentos.md`: experimentos E0–E8 y métricas.
- `docs/decisiones.md`: registro de decisiones.

## Datos

AFHQ ([Animal Faces en Kaggle](https://www.kaggle.com/datasets/andrewmvd/animal-faces)), licencia CC BY-NC 4.0. Se descarga desde el código con `kagglehub`; no se versiona.
