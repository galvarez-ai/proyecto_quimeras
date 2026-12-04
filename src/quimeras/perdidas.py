"""Pérdidas del modelo B.

- L1 sobre las reconstrucciones de A y B (sin mezclar).
- Perceptual: distancia entre activaciones de una VGG-16 preentrenada y congelada,
  con la entrada pasada de [−1, 1] a la normalización de ImageNet.
- Adversarial (PatchGAN): solo sobre las mezclas. Objetivo 1 para reales y 0 para quimeras
  en el discriminador; 1 para quimeras en el generador. BCEWithLogitsLoss o hinge.
Todavía sin implementar.
"""
