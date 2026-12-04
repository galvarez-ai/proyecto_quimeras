"""Bucle de entrenamiento reanudable del modelo B.

Uso previsto:
    python -m quimeras.entrenamiento --config configs/base.yaml --resolucion 64 --epocas 1 \
        [--max-lotes 5] [--reanudar]

Requisitos:
- Checkpoint por época con pesos, optimizadores, época y estado de los RNG.
- --reanudar continúa desde el último checkpoint del directorio de salida.
- Selección y parada temprana con la validación, nunca con test.
- Al terminar, añade una fila a results/metricas.csv.
Todavía sin implementar.
"""


def main() -> None:
    raise NotImplementedError("Implementar el bucle de entrenamiento")


if __name__ == "__main__":
    main()
