---
name: tablas-resultados
description: Generar tablas LaTeX (booktabs) y figuras para el PDF a partir de los CSV de results/. Úsalo cuando se pidan tablas de resultados, comparativas entre modelos, la ablación de pérdidas o figuras para el informe.
---

# Tablas y figuras para el PDF

Los números del PDF salen **siempre** de `results/*.csv` mediante código. Nunca escribas a mano una cifra en LaTeX.

## Pasos

1. Lee `results/metricas.csv`. Filtra por la partición que corresponda: las tablas finales usan `particion == "test"`; las de ablación (E2, E3, E5) pueden usar validación, y se indica en el pie.
2. Genera el `.tex` con un script en `src/quimeras/informe.py` (créalo si no existe), no a mano. Salida en `outputs/tablas/<nombre>.tex`.
3. Formato:
   - `booktabs` (`\toprule`, `\midrule`, `\bottomrule`), sin líneas verticales.
   - Coma decimal como en castellano (`\usepackage[spanish,es-decimalpoint]{babel}` o `siunitx` con `output-decimal-marker={,}`).
   - Media ± intervalo bootstrap del 95 % cuando haya varias semillas o bootstrap.
   - El mejor valor de cada columna en negrita, indicando con ↑ o ↓ si mejor es mayor o menor.
   - Pie de tabla con: partición, número de parejas, resolución y qué es cada métrica.
4. Figuras con matplotlib, en PDF vectorial, en `outputs/figuras/`. Rejillas de imágenes con las 16 parejas fijas, siempre las mismas para todos los modelos.

## Tablas previstas

| Tabla | Filas | Columnas |
| --- | --- | --- |
| Comparación principal | Mezcla de píxeles, collage, A, B final, (C), StarGAN v2 | F ↑, KID ↓, LPIPS_A, LPIPS_B, horas GPU |
| Ablación de pérdidas (E2) | B1, B2, B3 | F, KID, L1 rec |
| Tamaño del latente (E3) | 4×4, 8×8, 16×16 | F, KID, L1 rec |
| Modos de fusión (E4) | α, máscara dura, máscara suave | F, KID |
| Aumento (E5) | Con y sin volteo | KID, brecha L1 train–val |

## Comprobación final

Abre cada `.tex` generado y comprueba que compila en un documento mínimo (`pdflatex`) si está disponible. Comprueba que ninguna cifra de test aparece en una tabla que diga validación ni al revés.
