## La idea general

Para el PDF tenéis que responder a dos preguntas:

1. **¿Funciona nuestro modelo B?** Para eso hay que compararlo con algo: con métodos más tontos (baselines) y con otros enfoques (modelos A y C).
2. **¿Por qué está hecho así?** Cada decisión de diseño (qué pérdidas usar, qué mezcla, si voltear las imágenes) se justifica con un experimento que la compara con la alternativa.

Cada experimento cambia **un solo factor** y deja el resto igual. Así, si el resultado cambia, sabéis qué lo ha causado.

## Cada experimento

**E0 · Baselines (el suelo)**
- Son dos formas de hacer quimeras sin deep learning:
  - **Mezcla de píxeles:** se superponen las dos fotos al 50 %.
  - **Collage:** la mitad de arriba de un animal y la de abajo del otro.
- Si el modelo B no supera esto, no aporta nada.
- No cuesta GPU.

**E1 · Modelo A, transferencia de estilo (sin entrenar)**
- Se coge la forma de un animal y se le «pinta» la textura del otro (pelaje, colores) con VGG-19.
- Responde a esta pregunta: ¿basta con cambiar la textura para que parezca una quimera, o hace falta mezclar la estructura de la cara, como hace B?

**E2 · Modelo B, qué aporta cada pérdida (ablación)**
- Se entrena el mismo modelo tres veces, añadiendo una pérdida cada vez:
  - **B1:** solo L1, que reconstruye píxel a píxel y suele dar imágenes borrosas.
  - **B2:** + perceptual, que compara rasgos de alto nivel con VGG para mejorar texturas.
  - **B3:** + adversarial, donde un discriminador intenta distinguir mezclas de caras reales.
- Sirve para justificar en el PDF por qué usáis cada pérdida.
- *Vuestro resultado a 5 épocas:* la adversarial empeoró todo. Se repite a 20 épocas, porque B1 y B2 seguían mejorando.

**E3 · Tamaño del latente (4×4, 8×8, 16×16)**
- Se entrena el mismo B3 cambiando solo el lado del latente, siempre con 256 canales. El codificador tiene una convolución con stride 2 de más (4×4) o de menos (16×16), y el decodificador es su espejo.
- Pregunta: ¿cuánta resolución espacial necesita la mezcla por regiones?
  - Con **4×4**, cada celda cubre 32×32 px y solo hay 4 filas para repartir entre los dos animales.
  - Con **16×16**, el latente (65.536 números) es mayor que la imagen (49.152): el autoencoder puede limitarse a copiar, y la mezcla se parecería a la de píxeles.
- El 8×8 es `e2_b3`, que ya está entrenado. Se compara en validación con F y KID, con la máscara suave, como E2 y E5.
- Pendiente: entrenar `e3_latente4` y `e3_latente16` (20 épocas cada uno, unos 43 min).

**E4 · Modo de fusión (no hay que entrenar)**
- Con el modelo ya entrenado se prueban tres formas de mezclar los latentes:
  - **α global:** 50 % de cada animal en todas partes.
  - **Máscara dura:** unas regiones de A y otras de B, con corte brusco.
  - **Máscara suave:** igual, pero con transición gradual.
- Se elige la que da la F más alta en validación. *Ganó α global.*

**E5 · Aumento de datos: con o sin volteo horizontal**
- ¿Ayuda voltear las fotos durante el entrenamiento? Normalmente reduce el sobreajuste.
- La versión con volteo es B3, así que solo hay que entrenar la versión sin volteo.
- *Vuestro resultado:* no es concluyente, porque no hay sobreajuste y solo hay una semilla.

**E6 · Modelo B final**
- Se entrena la mejor combinación que salga de E2, E4 y E5, durante más épocas, y es el resultado principal del PDF.
- Es el único modelo B que se evalúa en **test**, contra los baselines.
- El plan pide repetirlo con 3 semillas para ver si el resultado es estable o fue suerte.

**E7 · Modelo C, AdaIN (opcional)**
- Es otro enfoque, que separa el contenido (la forma de la cara) del estilo (textura y color) de cada animal y los combina.
- Es caro (6–10 h), así que solo se hace si E6 está cerrado antes del 20 de diciembre.

**E8 · Referencia preentrenada, el techo**
- Se usa StarGAN v2, un modelo profesional ya entrenado con este mismo dataset, solo para generar imágenes.
- Sirve para decir «estamos a esta distancia de un modelo de investigación».
- Cuesta unos 10 minutos.

## Validación y test

- **Validación** (500 imágenes por clase, sacadas de train): aquí se toman todas las decisiones de E2, E3, E4 y E5. Se puede consultar las veces que haga falta.
- **Test** (la carpeta `val` de Kaggle): se usa **una sola vez**, al final, para la tabla comparativa (E0, E6 y, si se hacen, E1, E7 y E8).
- **Por qué:** si eligierais el modelo mirando el test, la cifra final estaría inflada, porque habríais elegido justo lo que mejor sale en ese conjunto concreto.

## Qué mide cada métrica

| Métrica | Pregunta que responde | ¿Mejor alto o bajo? |
| --- | --- | --- |
| **F** | ¿Se ven los dos animales en la quimera? Un clasificador tiene que reconocer a ambos. | Alto |
| **KID / FID** | ¿Parece una foto real? | Bajo |
| **LPIPS a cada padre** | ¿A cuál de los dos se parece más? Si los dos valores son parecidos, la quimera está equilibrada. | Equilibrado |
| **Curva p_B(α)** | Al pasar α de 0 a 1, ¿la transición es gradual o da un salto? | Gradual |
| **L1 de reconstrucción** | ¿El autoencoder sabe reconstruir? Comparando train y val, ¿hay sobreajuste? | Bajo |

## Qué pasa en un paso de entrenamiento
Cogemos un lote de parejas (A, B), por ejemplo un gato y un perro:

1. El codificador convierte A en zA y B en zB (latentes de 8×8×256).
2. El decodificador reconstruye cada una por separado: zA → A' y zB → B'.
3. Se compara A' con A y B' con B. Aquí entran las pérdidas.

Hay una respuesta correcta con la que comparar (la imagen original), así que se puede medir el error. Para una quimera no existe esa respuesta correcta: no hay ninguna foto real de un «gato-perro». Este es el problema de fondo del proyecto.

La duda viene de mezclar dos cosas distintas, así que separo primero esas dos ideas y luego te explico el E2 paso a paso.

## 1. Pérdidas y métricas no son lo mismo

| | **Pérdidas** (L1, perceptual, adversarial) | **Métricas** (F, KID, LPIPS) |
| --- | --- | --- |
| Cuándo | **Durante el entrenamiento**, en cada lote | **Después**, con el modelo ya entrenado |
| Para qué | Decirle a la red *cuánto se ha equivocado* para que ajuste sus pesos (backpropagation) | *Juzgar* las quimeras y comparar modelos |
| Quién las usa | El optimizador (Adam) | Vosotros, en las tablas del PDF |

Las pérdidas no miden lo buena que es la quimera: son la «nota» que recibe la red para aprender. Lo buena que es la quimera lo miden las métricas al final.


---
---
---


## 2. Qué pasa en un paso de entrenamiento
Cogemos un lote de parejas (A, B), por ejemplo un gato y un perro:

1. El codificador convierte A en `zA` y B en `zB` (latentes de 8×8×256).
2. El decodificador reconstruye cada una **por separado**: `zA → A'` y `zB → B'`.
3. Se compara A' con A y B' con B. **Aquí entran las pérdidas.**

Hay una respuesta correcta con la que comparar (la imagen original), así que se puede medir el error. Para una quimera no existe esa respuesta correcta: no hay ninguna foto real de un «gato-perro». Este es el problema de fondo del proyecto.

## 3. Las tres pérdidas del E2

**L1 (B1): diferencia de píxeles**
- Es la media de |A' − A| en todos los píxeles: si un píxel debería valer 0,8 y sale 0,6, el error es 0,2.
- Obliga a reconstruir la cara, pero da **imágenes borrosas**. Cuando la red duda entre varias texturas de pelo posibles, la que minimiza el error medio es su promedio, y el promedio sale borroso.

**Perceptual (B2): diferencia de «lo que se ve»**
- A' y A pasan por una VGG-16 ya entrenada con ImageNet y congelada (no aprende nada; solo sirve de «ojo»). Se comparan sus activaciones internas, que detectan bordes, texturas y formas.
- Dos imágenes pueden diferir en píxeles y aun así «verse» igual. Esta pérdida premia lo segundo y reduce la borrosidad.

**Un detalle clave de B1 y B2:** en el entrenamiento **nunca ven una mezcla**. Solo aprenden a reconstruir. Cuando al evaluar mezclas los latentes, el decodificador recibe algo que nunca ha visto, y por eso sale la superposición «fantasma».

**Adversarial (B3): el discriminador**
- Es una **segunda red** (la PatchGAN), que hace de juez. Mira una imagen y, para cada uno de sus 15×15 trozos, da una nota: «parece real» o «parece falsa».
- Se entrenan las dos redes a la vez, como un juego:
  - **Turno del discriminador:** le enseñamos caras reales (con etiqueta 1) y quimeras generadas mezclando `zA` y `zB` con una máscara M (con etiqueta 0). Aprende a distinguirlas.
  - **Turno del generador** (codificador + decodificador): recibe la **pérdida adversarial**, que es alta cuando el juez detecta sus quimeras. Así aprende a hacer quimeras que el juez tome por reales.
- **Es la única pérdida que mira las quimeras.** Como no hay una «quimera correcta» con la que comparar, el discriminador sustituye esa respuesta por un criterio: que *parezca una cara real*.

**En B3 se suman las tres:** `total = 1·L1 + 0,1·perceptual + 0,1·adversarial`.
- L1 y perceptual hacen que el codificador conserve la información de cada animal.
- La adversarial hace que las mezclas parezcan reales.

## 4. Entonces, ¿qué es el E2?
Se entrena el mismo autoencoder tres veces, cada vez con una pérdida más, y se comparan las quimeras con las métricas:
- **F**: ¿se ven los dos animales?
- **KID**: ¿parece una foto real?
