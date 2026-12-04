---
name: nuevo-experimento
description: Crear, ejecutar o registrar un experimento del plan E0–E8 (config YAML, entrenamiento reanudable y fila en results/metricas.csv). Úsalo cuando se pida lanzar, preparar o añadir un experimento, una variante o un barrido de hiperparámetros.
argument-hint: "[ID del experimento, p. ej. E3, y variante]"
---

# Nuevo experimento

Sigue estos pasos en orden. Si el experimento pedido no está en `docs/plan_experimentos.md`, pregunta antes de inventarlo.

## 1. Situar el experimento

- Lee la fila correspondiente de `docs/plan_experimentos.md`: variantes, resolución, coste y pregunta que responde.
- Comprueba en `results/metricas.csv` si ya existe una ejecución con el mismo `experimento`, `variante` y `semilla`. Si existe, pregunta si se repite o se reutiliza.

## 2. Config

- Crea `configs/<id>_<variante>.yaml` partiendo de `configs/base.yaml`. **Cambia un solo factor** respecto a la base (salvo E6, que combina los ganadores).
- Campos obligatorios: `experimento`, `variante`, `semilla`, `resolucion`, `epocas`, `lote`, `perdidas` (pesos de l1, perceptual, adversarial), `latente`, `canales_base`, `aumento`, `modo_mezcla`.
- Nombre del directorio de salida: `outputs/<experimento>_<variante>_s<semilla>/`.

## 3. Prueba de humo local (CPU)

Antes de mandar nada a Colab:

```bash
python -m quimeras.entrenamiento --config configs/<archivo>.yaml --resolucion 64 --epocas 1 --max-lotes 5
```

Debe terminar sin errores, escribir un checkpoint y poder reanudarse (`--reanudar`). Si falla, arréglalo aquí.

## 4. Ejecución en Colab

- La ejecución real va en Colab. Indica al usuario la celda exacta que tiene que ejecutar y el tiempo estimado del plan.
- El checkpoint se guarda en Drive cada época. Si la sesión se corta, se relanza la misma celda con `--reanudar`.

## 5. Registro de resultados

- Evalúa **sobre validación** salvo que el usuario diga explícitamente que es la evaluación final sobre test (E6, E8 y las tablas definitivas).
- Añade una fila a `results/metricas.csv` con las columnas definidas en `docs/plan_experimentos.md`, incluidas `horas_gpu` medidas y el `commit` (`git rev-parse --short HEAD`).
- Si el tiempo medido difiere de la estimación del plan, actualiza el plan con el valor real.
- Si el resultado cambia una decisión de diseño, añade una entrada a `docs/decisiones.md`.

## Comprobaciones que no se saltan

- Semilla fijada con `quimeras.utilidades.fijar_semilla`.
- Ningún acceso a la partición de test durante el entrenamiento ni la selección.
- Aumento de datos: solo volteo horizontal (o ninguno, en la variante «sin volteo» de E5).
