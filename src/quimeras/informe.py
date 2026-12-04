"""Tablas LaTeX y figuras del informe, generadas siempre desde results/metricas.csv.

- tabla_latex: tabla booktabs con coma decimal, mejor valor en negrita y pie con la partición.
- rejilla_parejas: figura con las 16 parejas fijas de evaluación para un modelo.
- curva_alfa: figura de p_B(α).
Todavía sin implementar.
"""


def tabla_latex(metricas, filas, columnas, pie):
    raise NotImplementedError


def rejilla_parejas(quimeras, parejas):
    raise NotImplementedError


def curva_alfa(resultados):
    raise NotImplementedError
