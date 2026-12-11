# Plan de experimentos

Todos los modelos se evalúan con las **mismas 1.500 parejas de test** (500 por combinación de clases), guardadas en `results/parejas_test.csv`. Las decisiones se toman con la validación; el test se usa una sola vez, al final.

Los tiempos marcados como **medido** salen de los `historial.csv` de la ejecución del 4 de diciembre de 2026 en Colab (T4, lote 64, 13.130 imágenes de train). Los tiempos por época medidos con 5 épocas sirven de referencia para los barridos actuales de 20 épocas (E2, E3 y E5 se alargaron el 11 de diciembre). Los demás son estimaciones sin medir: cuando se mida uno, sustituid la estimación por el valor real y la fecha. El detalle de cada ejecución está en `docs/memoria.docx`.

| ID | Qué comparamos | Variantes | Resolución | Coste T4 | Pregunta | Config |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | Baselines | Mezcla de píxeles, collage (mitad superior de A, inferior de B) | 128 | 0 | ¿Cuál es el suelo? | `configs/e0_baselines.yaml` |
| E1 | Modelo A, transferencia de estilo | VGG-19 sobre 300 parejas | 128 | ~1 h | ¿Basta con cambiar la textura? | `configs/e1_estilo.yaml` |
| E2 | Modelo B, pérdidas | B1 (L1), B2 (+ perceptual), B3 (+ adversarial) | 128 | 20 épocas: B1 ~12 min, B2 ~37 min, B3 ~43 min (medido: 34, 111 y 130 s/época) | ¿Qué aporta cada pérdida? | `configs/e2_*.yaml` |
| E3 | Modelo B, tamaño del latente | Lado 4×4, 8×8 y 16×16, siempre con 256 canales; configuración B3 (la de 8×8 es `e2_b3`) | 128 | 2 × ~43 min a 20 épocas (estimado a partir de B3) | ¿Cuánta resolución espacial necesita la mezcla por regiones? | `configs/e3_*.yaml` |
| E4 | Modelo B, modo de fusión | α global, máscara dura, máscara suave | 128 | 0 (mismos pesos) | ¿Qué fusión se parece más a una quimera? | — |
| E5 | Modelo B, aumento | Con y sin volteo | 128 | ~43 min sin volteo a 20 épocas (medido: 130 s/época); con volteo = `e2_b3` | ¿Ayuda el volteo? | `configs/e5_*.yaml` |
| E6 | Modelo B final | Mejor configuración | 128 | Medido: 86 min (40 épocas, 129 s/época) | Resultado principal del PDF | `configs/e6_final.yaml` |
| E7 | Modelo C, contenido/estilo | Desde cero | 128 | 6–10 h | ¿Compensa el coste? Solo si E6 está cerrado antes del 20 de diciembre | `configs/e7_adain.yaml` |
| E8 | Referencia preentrenada | StarGAN v2 oficial, solo inferencia | 256 → 128 | ~10 min | ¿A qué distancia estamos del techo? | — |

E3 se eliminó al fijar el latente en 8×8×256 y se recuperó tras la primera ejecución (ver `docs/decisiones.md`). El modelo de referencia y el resto de experimentos siguen con 8×8. E3 se evalúa en validación con la máscara suave, como E2 y E5.

## Hiperparámetros a explorar (a 128 px, 20 épocas, un factor cada vez)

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
