# %% [markdown]
# ### Ejecución: tablas y figuras del informe
#
# Las tablas y figuras se generan desde `results/metricas.csv`, igual que en el PDF:
# ninguna cifra se copia a mano. Se guardan en `outputs/tablas/` y `outputs/figuras/`.

# %%
import pandas as pd

metricas = ultimas_metricas(pd.read_csv(CSV_METRICAS))
for nombre, tex in tablas_informe(metricas, DIR_SALIDAS / "tablas").items():
    print(f"% {nombre}\n{tex}")

# %%
# Las mismas 16 parejas de test para todos los métodos
rejilla = seleccionar_rejilla(parejas_test)
imagenes_test = cache["test"]["imagenes"]
rejilla_parejas(
    imagenes_test[parejas_test.loc[rejilla, "indice_a"]],
    imagenes_test[parejas_test.loc[rejilla, "indice_b"]],
    {nombre: quimeras[rejilla] for nombre, quimeras in quimeras_test.items()},
    DIR_SALIDAS / "figuras" / "rejilla_test.pdf",
)
figura_curva_alfa(curvas, DIR_SALIDAS / "figuras" / "curva_alfa.pdf")
