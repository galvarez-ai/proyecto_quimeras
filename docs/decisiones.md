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

## 2026-12-11 · Barridos de validación a 20 épocas
- Contexto: en la primera ejecución (5 épocas), la L1 de validación de B1 y B2 seguía bajando en la última época, así que las ablaciones comparaban modelos sin converger.
- Decisión: E2 (B1, B2 y B3), E3 (latente 4×4 y 16×16) y E5 (sin volteo) pasan a 20 épocas, también en `base.yaml`. Todos a la vez, porque E3 y E5 se comparan con `e2_b3`: si solo cambiara E2, cada comparación mezclaría el factor estudiado con las épocas. Los experimentos ya entrenados se reanudan desde la época 5 con el mismo resultado que entrenar desde cero (cada época se siembra con (semilla, época)). E6 sigue en 40.
- Alternativas descartadas: 10 épocas (probablemente aún sin converger); 25 épocas (unas 4 h, casi el doble de coste para una ganancia pequeña).
- Evidencia: `historial.csv` de la ejecución del 4 de diciembre (`docs/memoria.docx`). Coste estimado: unas 3 h 10 min de T4.

## 2026-12-04 · Se recupera E3: lado del latente 4×4, 8×8 y 16×16
- Contexto: tras la primera ejecución en Colab, el grupo decide recuperar el barrido del tamaño del latente, que se había eliminado al fijar el latente en 8×8×256. Los entrenamientos resultaron mucho más baratos de lo estimado (unos 11 min por variante B3 a 5 épocas), así que caben en el presupuesto.
- Decisión: E3 varía el lado espacial del latente (4×4, 8×8 y 16×16) a 128 px, siempre con 256 canales, añadiendo o quitando convoluciones con stride 2 (5, 4 o 3) en el codificador y bloques de upsampling en el decodificador. Se entrena con la configuración B3 de `base.yaml`, así que la variante de 8×8 es `e2_b3`, ya entrenada. Se evalúa en validación con la máscara suave, como E2 y E5. El modelo de referencia y todos los demás experimentos siguen con 8×8×256. Sustituye a la parte de E3 de la entrada «Solo 128 px y latente fijo de 8×8».
- Alternativas descartadas: variar los canales con la rejilla 8×8 fija (cambia menos el diseño, pero no responde a la pregunta original de E3 sobre la granularidad espacial de la mezcla); barrer espacial y canales a la vez (el doble de entrenamientos).
- Evidencia: pendiente de ejecutar `e3_latente4` y `e3_latente16`.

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
