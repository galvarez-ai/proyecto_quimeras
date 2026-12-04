---
name: notebook-colab
description: Regenerar, ampliar o revisar notebooks/quimeras.ipynb, el notebook de entrega que el profesorado ejecutará en Google Colab. Úsalo cuando se pida crear, actualizar, ordenar o comentar el notebook, añadir una sección o preparar algo para ejecutar en Colab.
---

# Notebook de entrega para Colab

El notebook es la mitad de la nota práctica. El profesorado tiene que poder ejecutarlo **de principio a fin en Colab gratuito** y obtener los números del PDF, incluida la descarga y el procesamiento de los datos. La guía exige además que **contenga todo el código**: no puede instalar el paquete desde GitHub ni importar nada nuestro de fuera.

## Cómo se construye

**El notebook no se edita a mano.** Lo genera `herramientas/construir_notebook.py` a partir de tres fuentes, en el orden de la lista `SECCIONES` del script:

| Fuente | Qué aporta | Cómo se parte en celdas |
| --- | --- | --- |
| `src/quimeras/*.py` | Las definiciones (clases y funciones) | Una celda por clase o función, con una celda de texto antes hecha con el primer párrafo del docstring. Con marcadores `# %%`, se respetan esos cortes |
| `cuaderno/*.py` | Texto y llamadas que ejecutan el proceso | Formato «percent»: `# %%` para código, `# %% [markdown]` para texto |
| `configs/*.yaml` | Las configuraciones | Una celda que las vuelve a escribir en disco |

Al copiar el código se quitan los imports internos (`from quimeras.x import y`) y los bloques `if __name__ == "__main__":`.

## Pasos para cualquier cambio

1. Cambia el código donde corresponda:
   - Una clase o función nueva → en su módulo de `src/quimeras/`, con un primer párrafo de docstring que explique qué hace y por qué (es lo que lee el profesorado).
   - Una llamada, una tabla o una explicación del proceso → en `cuaderno/`.
   - Un módulo o archivo nuevo → añádelo a `SECCIONES` en el lugar que le toque.
2. Regenera: `python herramientas/construir_notebook.py`.
3. Comprueba: `pytest -q tests/test_construir_notebook.py`. Verifica que el notebook es válido, que no quedan imports internos, que todas las celdas compilan y que las definiciones se ejecutan juntas sin el paquete.
4. Si la lógica ya está implementada, ejecútalo en local con `jupyter nbconvert --to notebook --execute --output /tmp/prueba.ipynb notebooks/quimeras.ipynb`, con `RESOLUCION_EJECUCION = 64` y `ENTRENAR = False`. Si no se puede (falta GPU, datos o pesos), di qué parte no se ha probado.

## Estructura que debe tener el notebook

Sigue el esquema del PDF para que se puedan cruzar:

1. Portada: título, autores, enlace al PDF y cómo ejecutarlo (`cuaderno/00_portada.py`).
2. Banderas `ENTRENAR`, `RESOLUCION_EJECUCION` y `USAR_DRIVE`.
3. Entorno: instalación de lo que no trae Colab, GPU y Drive.
4. Una sección por módulo, cada una seguida de su celda de ejecución: configuración, datos, modelos, pérdidas, entrenamiento, evaluación y resultados.
5. Conclusiones.

## Reglas

- **Ninguna celda depende de un estado manual.** Nada de «sube este archivo a mano» ni rutas de un ordenador concreto.
- **Con `ENTRENAR = False` el notebook entero tiene que tardar menos de unos 20 minutos** en una T4: descarga, procesado, carga de pesos y evaluación.
- Los pesos publicados se descargan desde una URL pública fija (GitHub Releases o un Drive público) y se comprueba su hash.
- Las celdas de código llevan comentarios en castellano que explican el *porqué*, no el *qué*.
- Ninguna celda de `cuaderno/` contiene lógica de más de unas 30 líneas: lo largo va en `src/quimeras/`.
- El notebook generado no lleva salidas. La versión con salidas es la que se ejecute en Colab para la entrega.

## Al terminar

Lanza el agente `revisor-reproducibilidad` sobre el notebook y resuelve lo que encuentre.
