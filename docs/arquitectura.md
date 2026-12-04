# Especificación de la arquitectura (modelo B)

Fuente de verdad para implementar. Los tests de `tests/test_modelos.py` comprueban lo marcado como **fijo**. Lo marcado como *propuesta* se puede cambiar, registrándolo en `docs/decisiones.md`.

## Flujo

```
A (128×128×3) ─┐                                   ┌─> Quimera (128×128×3) ──> Discriminador PatchGAN (15×15)
               ├─> Codificador (pesos compartidos) ┤
B (128×128×3) ─┘      zA, zB (8×8×256)             └── Mezcla z = M·zA + (1−M)·zB ──> Decodificador
```

Al **generar**, solo intervienen codificador, mezcla y decodificador. El discriminador solo existe durante el entrenamiento.

## Preprocesado (fuera de la red)

| Paso | Qué | Estado |
| --- | --- | --- |
| Redimensionado | 512 → 128 px, bicúbico con antialiasing, una sola vez, caché `uint8`. Es la única resolución: no hay copia a 64 px | **fijo** |
| Normalización | `x / 127.5 − 1` → [−1, 1]; inversa `(x + 1) · 127.5` | **fijo** |
| Aumento | Volteo horizontal, p = 0,5. Nada más | **fijo** |

## Codificador (pesos compartidos entre A y B)

Sin pooling. *Propuesta:* kernel 4×4, stride 2, padding 1, LeakyReLU(0,2). BatchNorm tras cada conv salvo la primera.

| Capa | Filtros | Salida | Parámetros (sin norma) |
| --- | --- | --- | --- |
| Conv 1 | 64 de 4×4×3 | 64×64×64 | 3.136 |
| Conv 2 | 128 de 4×4×64 | 32×32×128 | 131.200 |
| Conv 3 | 256 de 4×4×128 | 16×16×256 | 524.544 |
| Conv 4 | 256 de 4×4×256 | **8×8×256** | 1.048.832 |

**Fijo:** entrada `(N, 3, 128, 128)` y salida `(N, 256, 8, 8)`. El tamaño del latente no se varía en ningún experimento.

## Mezcla

```
z = M ⊙ zA + (1 − M) ⊙ zB
```

- **Fijo:** `M` tiene forma `(N, 1, H, W)` (se difunde a los 256 canales) o es un escalar α. Valores en [0, 1]. M = 1 → celda de A; M = 0 → celda de B. Sin parámetros.
- Tres modos: α global, máscara dura (solo 0 y 1), máscara suave (con valores intermedios).
- En entrenamiento se sortean los tres modos. Las máscaras deben incluir valores intermedios o el decodificador nunca los verá.
- Filas del latente a 128 px (aproximado, a verificar sobre caras reales): 1–3 orejas y frente, 4–5 ojos (el centro de AFHQ es el píxel 64), 6–8 hocico y barbilla.

## Decodificador

Cada bloque: upsampling ×2 de vecino más cercano + conv 3×3, stride 1, padding 1. Sin convolución transpuesta (artefactos en rejilla). *Propuesta:* BatchNorm tras la conv de los bloques 1–3 (no en el último, que va a `tanh`).

| Bloque | Tras upsampling | Filtros | Salida | Activación | Parámetros |
| --- | --- | --- | --- | --- | --- |
| 1 | 16×16×256 | 256 de 3×3×256 | 16×16×256 | ReLU | 590.080 |
| 2 | 32×32×256 | 128 de 3×3×256 | 32×32×128 | ReLU | 295.040 |
| 3 | 64×64×128 | 64 de 3×3×128 | 64×64×64 | ReLU | 73.792 |
| 4 | 128×128×64 | 3 de 3×3×64 | 128×128×3 | `tanh` | 1.731 |

**Fijo:** salida `(N, 3, 128, 128)` con valores en [−1, 1] (`tanh` final).

## Discriminador PatchGAN

*Propuesta:* kernel 4×4, padding 1, LeakyReLU(0,2), sin activación final (la sigmoide va dentro de la pérdida, `BCEWithLogitsLoss` o hinge). BatchNorm tras Conv 2 y Conv 3: ni en la primera (como en el codificador) ni en la última, que devuelve los logits.

| Capa | Filtros | Stride | Salida | Parámetros |
| --- | --- | --- | --- | --- |
| Conv 1 | 64 de 4×4×3 | 2 | 64×64×64 | 3.136 |
| Conv 2 | 128 de 4×4×64 | 2 | 32×32×128 | 131.200 |
| Conv 3 | 256 de 4×4×128 | 2 | 16×16×256 | 524.544 |
| Conv 4 | 1 de 4×4×256 | 1 | **15×15×1** | 4.097 |

**Fijo:** salida `(N, 1, 15, 15)` para entrada de 128 px. Campo receptivo de cada salida: 46×46 px. Recibe caras reales y quimeras, **nunca reconstrucciones**.

## Pérdidas

| Pérdida | Sobre qué | Versión |
| --- | --- | --- |
| L1 | Reconstrucciones de A y B (sin mezclar) | B1, B2, B3 |
| Perceptual (VGG-16 preentrenada y congelada, entrada normalizada con ImageNet) | Reconstrucciones | B2, B3 |
| Adversarial | **Solo mezclas** | B3 |

## Entrenamiento (propuesta)

Adam, lr 2e-4, β = (0,5, 0,999), lote 64. Todo a 128 px: barridos de 5 épocas y modelo final. Checkpoint por época en Drive. AMP (float16) en GPU. El discriminador se actualiza una vez por cada paso del generador, con caras reales (las A del lote) frente a quimeras con `detach()`. Se guarda como mejor modelo el de menor L1 de reconstrucción en validación.

## Totales (sin normalización)

| Parte | Parámetros |
| --- | --- |
| Codificador | 1.707.712 |
| Decodificador | 960.643 |
| Discriminador | 662.977 |
