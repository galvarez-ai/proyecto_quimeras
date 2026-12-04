# Registro de decisiones

Una entrada por cada decisión que cambie la especificación o el plan. La más reciente arriba. Sirve para la sección «Diseño e implementación» del PDF.

Formato:

```
## AAAA-MM-DD · Título corto
- Contexto: qué problema había.
- Decisión: qué se hizo.
- Alternativas descartadas: y por qué.
- Evidencia: experimento o fila de results/metricas.csv, si la hay.
```

---

## 2026-12-04 · Detalles concretados al implementar el modelo B y la evaluación
- Contexto: la especificación dejaba como *propuesta* o sin decir varios detalles que el código necesita.
- Decisión:
  - Decodificador con BatchNorm tras la conv de los bloques 1–3. El codificador lleva LeakyReLU también tras la última conv, y su última capa da siempre 256 canales, aunque `canales_base` sea 32.
  - Máscaras de entrenamiento por filas del latente: α global U(0, 1); dura, con un corte en una fila al azar; suave, con una transición lineal de 1 a 3 filas. En la mitad de los casos se invierte qué animal va arriba.
  - Máscaras de evaluación fijas (E4): α = 0,5; dura, con las 5 filas de arriba de A; suave, con A arriba y una rampa desde la mitad.
  - Discriminador: una actualización por paso del generador, con las caras A del lote como reales. Las reales y las quimeras pasan por separado (BatchNorm ve lotes de un solo tipo, como en pix2pix).
  - AMP (float16) en GPU. Como «mejor modelo» se guarda el de menor L1 de reconstrucción en validación.
  - La aleatoriedad de cada época se siembra con (semilla, época): reanudar da exactamente lo mismo que no cortar (lo comprueba un test).
  - El clasificador ResNet-18 recibe las caras a 128 px, sin reescalar a 224. Ajuste fino de 3 épocas, Adam con lr 1e-4, solo con train.
  - `results/metricas.csv` gana las columnas `F_ic_bajo` y `F_ic_alto` (intervalo bootstrap de F).
- Alternativas descartadas: elegir el mejor modelo por F o KID en validación (cuesta una evaluación con Inception en cada época); ConvTranspose (lo prohíbe la especificación).
- Evidencia: tests en CPU y una ejecución completa del notebook con datos sintéticos. Ningún número real todavía.

## 2026-12-04 · BatchNorm en el discriminador
- Contexto: `docs/arquitectura.md` no decía qué normalización lleva el PatchGAN.
- Decisión: BatchNorm tras Conv 2 y Conv 3. La primera no lo lleva (igual que en el codificador) y la última tampoco, porque devuelve los logits.
- Alternativas descartadas: sin normalización (entrenamiento menos estable); normalización espectral o por instancias (no se ven en clase y añaden piezas que explicar).
- Evidencia: ninguna todavía. Si el discriminador se vuelve inestable, revisar que BatchNorm no vea lotes solo de reales o solo de quimeras.

## 2026-12-04 · Sin comprobación de duplicados
- Contexto: el plan pedía quitar duplicados con pHash antes de partir.
- Decisión: se elimina el paso. Se confía en que AFHQ no tiene duplicados entre la carpeta `train` y la `val` de Kaggle. Se quita también la dependencia `imagehash`.
- Alternativas descartadas: calcular el pHash de las ~16.000 imágenes solo para comprobarlo (minutos de Colab y una dependencia más).
- Evidencia: ninguna medida; es una suposición sobre el dataset. Si en el PDF se afirma que no hay duplicados, hay que decir que no se ha comprobado.

## 2026-12-04 · Solo 128 px y latente fijo de 8×8; se elimina E3
- Contexto: el plan hacía los barridos a 64 px y E3 variaba el latente (4×4, 8×8, 16×16), mientras que la arquitectura fija entrada de 128×128×3 y latente de 8×8×256.
- Decisión: se sigue al pie de la letra `docs/arquitectura.md` con entrada de 128×128×3: todos los experimentos a 128 px, sin copia a 64 px, latente siempre 8×8×256. Se elimina E3 y se conserva la numeración del resto.
- Alternativas descartadas: barridos a 64 px (cambian el tamaño del latente a 4×4 y ya no es el modelo diseñado); E3 a 128 px (contradice el latente fijo).
- Evidencia: ninguna todavía. Coste: E2 y E5 pasan de unos 15 min a ~1 h por variante (estimación sin medir).

## 2026-11-23 · Diseño inicial presentado
- Contexto: presentación del enfoque del 23 de noviembre.
- Decisión: modelo B (autoencoder con latente 8×8×256, mezcla en el latente, PatchGAN sobre las mezclas) como principal; A y C como comparación; baselines de mezcla de píxeles y collage.
- Alternativas descartadas: GAN pura (sin codificador, no puede recibir dos caras reales), difusión desde cero (no cabe en Colab gratuito).
- Evidencia: ninguna todavía; todos los tiempos de GPU son estimaciones.
