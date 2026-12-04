# Plan de experimentos

Todos los modelos se evalúan con las **mismas 1.500 parejas de test** (500 por combinación de clases), guardadas en `results/parejas_test.csv`. Las decisiones se toman con la validación; el test se usa una sola vez, al final.

Los tiempos son **estimaciones para una T4 sin medir**. Cuando se mida uno, sustituid la estimación por el valor real y la fecha.

| ID | Qué comparamos | Variantes | Resolución | Coste T4 | Pregunta | Config |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | Baselines | Mezcla de píxeles, collage (mitad superior de A, inferior de B) | 128 | 0 | ¿Cuál es el suelo? | `configs/e0_baselines.yaml` |
| E1 | Modelo A, transferencia de estilo | VGG-19 sobre 300 parejas | 128 | ~1 h | ¿Basta con cambiar la textura? | `configs/e1_estilo.yaml` |
| E2 | Modelo B, pérdidas | B1 (L1), B2 (+ perceptual), B3 (+ adversarial) | 64 | 3 × 15 min | ¿Qué aporta cada pérdida? | `configs/e2_*.yaml` |
| E3 | Modelo B, latente | 4×4, 8×8, 16×16 | 64 | 3 × 10 min | ¿Equilibrio entre reconstruir y fusionar? | `configs/e3_*.yaml` |
| E4 | Modelo B, modo de fusión | α global, máscara dura, máscara suave | 128 | 0 (mismos pesos) | ¿Qué fusión se parece más a una quimera? | — |
| E5 | Modelo B, aumento | Con y sin volteo | 64 | 2 × 15 min | ¿Ayuda el volteo? | `configs/e5_*.yaml` |
| E6 | Modelo B final | Mejor configuración | 128 | 1–2 h | Resultado principal del PDF | `configs/e6_final.yaml` |
| E7 | Modelo C, contenido/estilo | Desde cero | 128 | 6–10 h | ¿Compensa el coste? Solo si E6 está cerrado antes del 20 de diciembre | `configs/e7_adain.yaml` |
| E8 | Referencia preentrenada | StarGAN v2 oficial, solo inferencia | 256 → 128 | ~10 min | ¿A qué distancia estamos del techo? | — |

## Hiperparámetros a explorar (a 64 px, 5 épocas, un factor cada vez)

| Hiperparámetro | Valores |
| --- | --- |
| Tamaño del latente | 4×4, 8×8, 16×16 |
| Peso de la perceptual | 0, 0,1, 1 |
| Peso de la adversarial | 0, 0,1, 0,5 |
| Canales base | 32, 64 |

Fijos: Adam lr 2e-4, β₁ = 0,5, lote 64. Intervalos por bootstrap sobre las 1.500 parejas; el modelo final se repite con 3 semillas a 64 px.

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

Cada ejecución añade una fila a `results/metricas.csv` con: `experimento, variante, semilla, resolucion, epocas, particion, F, KID, KID_std, FID, LPIPS_A, LPIPS_B, L1_rec, horas_gpu, fecha, commit`.
