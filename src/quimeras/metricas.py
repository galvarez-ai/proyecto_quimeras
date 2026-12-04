"""Métricas de evaluación.

- puntuacion_fusion: F = 2 · min(p_A, p_B) con un clasificador ResNet-18 entrenado solo con train.
- curva_alfa: p_B(α) para α en {0, 0.25, 0.5, 0.75, 1}.
- kid: torchmetrics KernelInceptionDistance frente a caras reales (FID solo como referencia).
- lpips_padres: distancia LPIPS a cada padre.
- bootstrap: intervalos del 95 % sobre las 1.500 parejas.
Todavía sin implementar.
"""
