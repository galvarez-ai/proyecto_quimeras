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

## 2026-11-23 · Diseño inicial presentado
- Contexto: presentación del enfoque del 23 de noviembre.
- Decisión: modelo B (autoencoder con latente 8×8×256, mezcla en el latente, PatchGAN sobre las mezclas) como principal; A y C como comparación; baselines de mezcla de píxeles y collage.
- Alternativas descartadas: GAN pura (sin codificador, no puede recibir dos caras reales), difusión desde cero (no cabe en Colab gratuito).
- Evidencia: ninguna todavía; todos los tiempos de GPU son estimaciones.
