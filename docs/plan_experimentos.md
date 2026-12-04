# Plan de experimentos

Todos los modelos se evalúan con las **mismas 1.500 parejas de test** (500 por combinación de clases), guardadas en `results/parejas_test.csv`. Las decisiones se toman con la validación; el test se usa una sola vez, al final.

Los tiempos son **estimaciones para una T4 sin medir**. Cuando se mida uno, sustituid la estimación por el valor real y la fecha.

| ID | Qué comparamos | Variantes | Resolución | Coste T4 | Pregunta | Config |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | Baselines | Mezcla de píxeles, collage (mitad superior de A, inferior de B) | 128 | 0 | ¿Cuál es el suelo? | `configs/e0_baselines.yaml` |
| E1 | Modelo A, transferencia de estilo | VGG-19 sobre 300 parejas | 128 | ~1 h | ¿Basta con cambiar la textura? | `configs/e1_estilo.yaml` |
| E2 | Modelo B, pérdidas | B1 (L1), B2 (+ perceptual), B3 (+ adversarial) | 128 | 3 × ~1 h | ¿Qué aporta cada pérdida? | `configs/e2_*.yaml` |
| E4 | Modelo B, modo de fusión | α global, máscara dura, máscara suave | 128 | 0 (mismos pesos) | ¿Qué fusión se parece más a una quimera? | — |
| E5 | Modelo B, aumento | Con y sin volteo | 128 | 2 × ~1 h | ¿Ayuda el volteo? | `configs/e5_*.yaml` |
| E6 | Modelo B final | Mejor configuración | 128 | 1–2 h | Resultado principal del PDF | `configs/e6_final.yaml` |
| E7 | Modelo C, contenido/estilo | Desde cero | 128 | 6–10 h | ¿Compensa el coste? Solo si E6 está cerrado antes del 20 de diciembre | `configs/e7_adain.yaml` |
| E8 | Referencia preentrenada | StarGAN v2 oficial, solo inferencia | 256 → 128 | ~10 min | ¿A qué distancia estamos del techo? | — |

No hay E3: el antiguo barrido del tamaño del latente se eliminó porque el latente es fijo (8×8×256 con entrada de 128×128×3). Se conserva la numeración para no romper referencias; ver `docs/decisiones.md`.

## Hiperparámetros a explorar (a 128 px, 5 épocas, un factor cada vez)

| Hiperparámetro | Valores |
| --- | --- |
| Peso de la perceptual | 0, 0,1, 1 |
| Peso de la adversarial | 0, 0,1, 0,5 |
| Canales base | 32, 64 |

Fijos: Adam lr 2e-4, β₁ = 0,5, lote 64. Intervalos por bootstrap sobre las 1.500 parejas; el modelo final se repite con 3 semillas a 128 px.

## Métricas

| Métrica | Qué mide | Implementación |
| --- | --- | --- |
| F = 2 · min(p_A, p_B) | Fusión: están los dos animales | Clasificador ResNet-18 (ajuste fino 2–3 épocas, solo train) |
| Curva p_B(α) | Transición gradual | α = 0; 0,25; 0,5; 0,75; 1 |
| KID (y FID de referencia) | Realismo frente a caras reales de test | `torchmetrics.image.kid.KernelInceptionDistance` |
| LPIPS a cada padre | Parecido perceptual | `torchmetrics` o `lpips` |
| L1 / LPIPS de reconstrucción train vs val | Sobreajuste | Propio |
| Encuesta humana | Calidad global | Rejilla fija de 16 parejas, ciega, escala 1–5 |

## Formato de resultados

Cada ejecución añade una fila a `results/metricas.csv` con: `experimento, variante, semilla, resolucion, epocas, particion, F, F_ic_bajo, F_ic_alto, KID, KID_std, FID, LPIPS_A, LPIPS_B, L1_rec, horas_gpu, fecha, commit`. `F_ic_bajo` y `F_ic_alto` son el intervalo bootstrap del 95 % de F. La escribe `quimeras.metricas.anadir_fila_metricas`; si una celda se repite, las tablas usan la última fila (`ultimas_metricas`).

En las ablaciones (E2, E5) el modelo B se evalúa con la máscara suave; E4 elige en validación el modo de mayor F, y ese modo es el que se usa en test (E6). La variante «con volteo» de E5 es `e2_b3`, que ya está entrenada.
