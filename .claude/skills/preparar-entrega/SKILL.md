---
name: preparar-entrega
description: Lista de comprobación final antes de entregar el PDF y el notebook (21 de enero). Úsalo cuando se pida revisar si el proyecto está listo para entregar o qué falta.
disable-model-invocation: true
---

# Preparar la entrega

Recorre la lista y marca cada punto como ✅, ⚠️ (con qué falta) o ❌. Al final, da un resumen de lo pendiente ordenado por gravedad.

## Notebook

- [ ] `python herramientas/construir_notebook.py --comprobar` dice que el notebook está al día con el código.
- [ ] El notebook contiene todo el código: no instala el paquete ni lo descarga de GitHub (lo comprueba `tests/test_construir_notebook.py`).
- [ ] `notebooks/quimeras.ipynb` se ejecuta de cero con `ENTRENAR = False` (comprobado en Colab o, en su defecto, con `nbconvert --execute` en local a 64 px).
- [ ] La portada tiene los nombres de los autores y el enlace al PDF (no quedan `[Nombre 1]` ni `[enlace al PDF]`).
- [ ] No quedan `TODO` ni `pass` provisionales en `cuaderno/`.
- [ ] La primera celda de datos descarga AFHQ sin credenciales y comprueba los recuentos.
- [ ] Los pesos se descargan de una URL pública que funciona y su hash coincide.
- [ ] Todas las celdas de código tienen comentarios en castellano.
- [ ] No hay rutas absolutas, tokens ni salidas de error guardadas.
- [ ] El enlace de Colab abre el notebook sin pedir permisos.

## Resultados

- [ ] Cada cifra del PDF está en un CSV de `results/` y la tabla se genera con `/tablas-resultados`.
- [ ] El test solo se ha usado para las tablas finales (revisar `results/metricas.csv` por fechas y particiones).
- [ ] Las 16 parejas de las figuras son las mismas para todos los modelos.
- [ ] Los tiempos de GPU del PDF son medidos, no estimados.

## PDF

- [ ] Secciones de la plantilla: título, autores, resumen, problema, datos, diseño e implementación, análisis de resultados con tablas, conclusiones y enlace al notebook.
- [ ] La sección de diseño refleja `docs/arquitectura.md` y las decisiones de `docs/decisiones.md`.
- [ ] No explica teoría vista en clase (CNN, dropout, descenso del gradiente…), solo cómo se aplica.
- [ ] Se citan AFHQ/StarGAN v2 y la licencia CC BY-NC 4.0.

## Código

- [ ] `pytest -q` pasa.
- [ ] `ruff check src tests` sin errores.

Para la parte de notebook y resultados, lanza el agente `revisor-reproducibilidad` y usa su informe.
