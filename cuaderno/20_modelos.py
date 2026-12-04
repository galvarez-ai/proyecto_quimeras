# %% [markdown]
# ### Ejecución: comprobar los modelos
#
# Instanciamos las tres redes y comprobamos las formas y el número de parámetros
# frente a la especificación.

# %%
codificador = Codificador().to(DISPOSITIVO)
decodificador = Decodificador().to(DISPOSITIVO)
discriminador = DiscriminadorPatchGAN().to(DISPOSITIVO)

for nombre, red in [
    ("Codificador", codificador),
    ("Decodificador", decodificador),
    ("Discriminador", discriminador),
]:
    print(f"{nombre}: {sum(p.numel() for p in red.parameters()):,} parámetros")

with torch.no_grad():
    x = torch.zeros(1, 3, RESOLUCION_EJECUCION, RESOLUCION_EJECUCION, device=DISPOSITIVO)
    z = codificador(x)
    print("Latente:", tuple(z.shape), "· Reconstrucción:", tuple(decodificador(z).shape))
    print("Salida del discriminador:", tuple(discriminador(x).shape))
