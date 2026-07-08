# Sistema de moderación de imágenes con overlay promocional — Reporte técnico

Autor: Mateo García.

Este documento describe, de punta a punta, cómo abordé el problema de detectar imágenes de publicaciones
cuyo vendedor **superpuso** texto o badges promocionales sobre la foto del producto: descuentos, promesas
de envío, badges de campaña, o sellos que imitan etiquetas oficiales del marketplace. El sistema que hoy
resuelve esto en producción usa **OCR + reglas (regex/keywords)**, tiene una tasa alta de falsos positivos
y depende de una API de OCR externa.

Lo escribo en el orden en el que trabajé, porque buena parte del valor está en el **proceso**: qué miré en
los datos, qué problemas fueron apareciendo mientras construía cada pieza, y qué decisiones tomé en
consecuencia. Adelanto también, para ser honesto, que este es un PoC de una primera iteración: mejora de
forma clara el problema principal (la precisión) pero **no llega todavía a los objetivos de 95% de
precisión y 95% de recall**, y dejo explícito qué faltaría para llegar.

---

## 1. Análisis de los datos para entender el problema

El problema en sí ya estaba planteado; mi primer paso fue **analizar los datos para entender en profundidad
qué reflejaban**. El dataset tiene **546.909 filas** con cuatro columnas: `picture_url`,
`infraction_detected`, `labels_detected` y `ocr_text`.

Un punto que quise dejar claro desde el principio, porque condiciona todo lo demás: **las etiquetas del
dataset no son una verdad de referencia independiente, son la salida del propio sistema actual** (OCR +
reglas). Es un dato de partida, no algo a descubrir; lo que me interesó fue **cuantificar cuán mecánica es
esa etiqueta**. Armé una regla trivial —"aparece alguna keyword del vocabulario de etiquetas dentro del
OCR"— y medí que **reproduce `infraction_detected` con 98,8% de accuracy**, con solo **61 de 500.000**
negativos matcheando. En otras palabras, la etiqueta es prácticamente reconstruible desde el OCR con un
diccionario.

La consecuencia metodológica es directa: si evaluara cualquier modelo contra estas etiquetas, estaría
midiendo cuánto se parece al sistema que quiero reemplazar, no cuánto acierta contra la realidad. Y como
los falsos positivos que busco eliminar (un "gratis" impreso en el packaging, un "SALE" que es el estampado
de una remera) están etiquetados como infracción, optimizar contra estas etiquetas empujaría hacia el
mismo error. Por eso decidí que necesitaba **construir un conjunto de evaluación re-etiquetado de forma
independiente** (el golden set de la sección 3).

Otra cosa que hice en esta etapa fue recuperar el **país/marketplace**, que no venía como columna pero se
puede parsear de la URL (MLA, MLM, MLC, etc.). Al segmentar por sitio vi que la prevalencia varía mucho
entre mercados, lo que después me obligó a estratificar y a reponderar las métricas.

---

## 2. Lo que encontré: dos familias de casos

Al mirar imágenes concretas —sobre todo mientras armaba el golden set— entendí que los casos problemáticos
se agrupan en **dos familias**, y que cada una necesita un tratamiento distinto:

- **Parches / badges superpuestos.** Acá hay una distinción fina que es la que genera los errores: por un
  lado están los badges tipo Mercado Libre / Hot Sale, que **sí** son infracción cuando el vendedor los
  pega sobre la foto; por otro, hay **etiquetas propias del producto o del packaging** (un sello impreso de
  fábrica, el diseño de la caja) que **no** son infracción aunque visualmente se parezcan. El sistema de
  reglas no distingue estos dos casos.
- **Texto promocional puro** sobre la imagen ("50% OFF", "ENVÍO GRATIS", "MISMO DÍA").

Esta separación en dos familias es la que después estructura la solución (sección 6). El criterio de fondo
que define qué es infracción no es *que aparezca una palabra promocional* sino *que el vendedor haya
superpuesto* un elemento ajeno al producto (overlay vs. intrínseco) — que es justo lo que la regla de
keywords no puede evaluar.

---

## 3. Construcción del golden set (y los problemas que surgieron)

Mi objetivo pasó a ser construir un **golden set**: un conjunto de evaluación chico pero con verdad
verificada, congelado y versionado, sobre el que medir precisión y recall. Nunca se entrena sobre él. Los
objetivos que me fijé son **precisión ≥ 95% y recall ≥ 95%**, reponderados a la prevalencia real.

**Alcance.** Lo acoté a los **mercados domésticos de habla hispana** (Argentina, México, Chile, Uruguay,
Colombia, Venezuela). Dejé afuera, documentado como primera extensión y no como datos descartados, el
**tráfico cross-border** (OCR multilingüe y no latino, un sub-problema aparte) y **Brasil** (portugués).
Prefiero demostrar la metodología sobre un slice bien definido y declararlo, antes que diluirla en idiomas
que requieren su propio tratamiento. Después de deduplicar y filtrar quedé con una población de **119.715
imágenes**.

**Muestreo estratificado.** Muestrear al azar habría dado casi puros negativos triviales. Armé estratos
pensados para medir cada tipo de error: **positivos por subtipo** (`promo`, `sello`, `entrega`, `campana`);
**negativos "duros"** (negativos cuyo OCR tiene una keyword genérica, los candidatos a falso positivo);
**negativos "región B"** (negativos con OCR vacío, que el sistema pasa automáticamente, para buscar falsos
negativos ocultos); y **negativos fáciles** (con texto en el OCR pero sin ninguna keyword promocional, para
que la muestra no sea solo casos límite).

**Un problema que apareció: imágenes duplicadas con distinta metadata.** Mi primera deduplicación era por
URL exacta, pero al empezar a descargar las imágenes noté que había **fotos visualmente idénticas con URLs
y nombres de archivo diferentes** (la misma imagen reencodeada o reescalada por la plataforma). La dedup
por URL no las agarraba, y eso habría metido duplicados en el golden, inflando el peso de esos casos. Lo
resolví con deduplicación en **dos frentes**:

1. **Por metadata** (URL exacta), como venía haciendo.
2. **Por similitud de imagen**: calculo un **hash perceptual (pHash)** de cada candidato y descarto los que
   están a una **distancia de Hamming ≤ 5** de una imagen ya aceptada. Es un método rápido y suficiente
   para detectar "es la misma foto". Consideré usar embeddings visuales para la comparación, pero es más
   costoso y lento y el resultado no difiere mucho de este método más tradicional, así que me quedé con el
   pHash.

Como validación indirecta: durante la revisión manual posterior **no encontré ni una imagen repetida**, lo
que me dio confianza en que el muestreo y la dedup habían funcionado.

**Etiquetado con un LLM, y por qué quedó en 500 imágenes.** Para etiquetar de forma escalable usé un modelo
de lenguaje con visión, **Gemini** (Google AI Studio), con salida estructurada: definí un esquema y un
*rubric* que codifica explícitamente qué es y qué no es infracción, y elegí de antemano los **aspectos
positivos y negativos** de cada clase que me importaban (por ejemplo, que un badge pegado en una esquina
suma a favor de infracción, y que un texto impreso de fábrica no). Elegí Gemini por su **costo cero** en el
free tier; la contrapartida es que ese free tier tiene **límites de tasa**, y por eso el golden quedó en
**500 imágenes** —el volumen que pude anotar de forma responsable con esa cuota—. Este uso del LLM es
**offline y por única vez** (construir el golden): no está en el camino de inferencia, así que no
contradice el objetivo de minimizar dependencias externas en producción.

Además del booleano, al LLM le pedí que razone primero y decida después, y que devuelva **etiquetas
granulares** separadas en las dos familias que había identificado: **badges** (conjunto cerrado de sellos
conocidos) y **promo_keywords** (texto libre). Esas etiquetas me sirvieron luego como verdad de detalle
para cada especialista.

---

## 4. Verificación humana con una interfaz propia

Etiquetar con un LLM tiene un riesgo: si en producción se usara también un modelo de visión, el etiquetador
y el sistema podrían compartir el mismo punto ciego. Para controlarlo agregué una **verificación humana**,
concentrada donde más aporta.

En vez de re-mirar las 500 imágenes, comparé la etiqueta del LLM contra la del sistema actual y aislé los
**163 casos en los que difieren** —por definición, los candidatos a falso positivo y falso negativo—.
Para revisarlos rápido **me armé una pequeña interfaz web local** (un script de Python con un servidor
mínimo, sin dependencias extra): muestra la imagen con las etiquetas del sistema y del LLM como contexto, y
con dos botones marco *infracción / no infracción*; cada decisión se guarda al instante como una columna
nueva en el CSV. Restringí la cola a los desacuerdos, así el esfuerzo humano se gasta donde importa.

![Interfaz de adjudicación](interfaz_adjudicacion.png)

**Resultado de la verificación:**

- Coincidí con el LLM en **155 de 163 casos = 95,1%**. Este número es lo que me da la confianza para usar
  las etiquetas del LLM en el resto del golden: si en el slice difícil (los desacuerdos) el acuerdo ya es
  del 95%, en el slice fácil (donde el sistema y el LLM coinciden) es mayor todavía.
- Coincidí con el sistema actual en solo **8 de 163**, lo que confirma que en estos casos el sistema está
  sistemáticamente equivocado. De 156 candidatos a falso positivo, **confirmé 154 como falsos positivos
  reales**.
- Sobre los **8 casos donde no coincidí con el LLM**: son en su mayoría cuestiones de *prompting* y de
  *edge cases* límite. Sin el contexto completo del negocio, a mí mismo me costaba asignar una etiqueta en
  esos casos, así que es lógico que el modelo también dudara; no los leo como una falla del método sino
  como zonas de definición que habría que acordar con Producto.

La etiqueta de verdad final quedó así: **mi anotación humana** en los 163 desacuerdos y la **del LLM** en
los 337 acuerdos. El golden congelado tiene **500 imágenes con 111 infracciones reales y 389 no
infracciones**. Es deliberadamente chico (lo limitó la cuota de etiquetado, no el método); crecerlo es
repetir el mismo proceso con más volumen, sumando positivos sintéticos para los subtipos raros.

---

## 5. Diagnóstico del sistema actual (línea de base)

Con el golden congelado medí la precisión y el recall del sistema actual contra datos verificados. Como el
golden está estratificado, reponderé cada imagen por `población_del_estrato / muestra_del_estrato` para
recuperar la distribución de producción, con intervalos de confianza por **bootstrap estratificado**.

**Sistema actual (reponderado a producción):**

| Métrica | Valor | IC 95% |
|---|---|---|
| Precisión | **29,0%** | [23,5 – 34,7] |
| Recall | **99,0%** | [96,8 – 100] |
| F1 | 44,9% | — |

El sistema es un detector de **alto recall y baja precisión**: casi no se le escapa una infracción, pero
**alrededor del 71% de lo que marca no lo es**. El peso del problema está en la precisión, y los falsos
positivos no están repartidos parejo:

| Subtipo que declara el sistema | Precisión real |
|---|---|
| `sello` (badges) | **12,8%** (~82 de cada 94 son falsos positivos) |
| `promo` (texto) | 46,8% |
| `campana` | 63,2% |
| `entrega` | 78,9% |

Esto me confirmó con números que convenía atacar el problema por las **dos familias** de la sección 2: los
badges (el foco de falsos positivos) y el texto.

---

## 6. El enfoque: descomponer en especialistas

Para resolverlo elegí **descomponer** el problema en varios detectores especialistas en vez de entrenar un
único clasificador monolítico. Un monolito sería una caja negra, poco explicable y hambriento de datos; y
como las infracciones no son un fenómeno homogéneo sino unos pocos tipos, tiene más sentido un detector por
tipo. Importante: **estos especialistas no tienen por qué ser agentes ni LLMs**; alcanzan modelos de ML
tradicionales, que además son los que puedo poner en el camino de inferencia sin disparar costo ni
latencia (la verificación ya mostró que un LLM clasifica muy bien, pero ponerlo sobre el 100% del tráfico
—decenas de miles de requests por minuto— es inviable por costo).

En el tiempo de esta primera iteración implementé y medí **dos frentes**.

### 6.1. Clasificador de parches / badges

Los sellos son un conjunto finito, conocido y visualmente repetitivo, así que el problema es "reconocer
este badge" más que "aprender qué es una infracción". El detector:

1. Localiza regiones candidatas de texto/gráfico con un detector de texto (CRAFT).
2. Recorta la región y la describe con un **embedding visual (CLIP)** más **features de geometría** (cuántas
   cajas, qué área ocupan, si tocan los bordes — señales de que algo está "pegado" encima).
3. Un clasificador liviano decide si es un badge superpuesto.

Lo entrené con la **verdad humana**, de modo que los ~86 "sellos" que el sistema marcaba pero que no son
infracción entran como **negativos duros** y el detector aprende a rechazarlos.

**Resultado (validación cruzada 5-fold sobre el golden): P = 0,41, R = 0,42.** Es un resultado limitado, y
la razón es clara: al usar la verdad humana la clase positiva quedó muy chica (**36 ejemplos**, porque
justamente se descartaron los falsos sellos). Es poca señal para un detector visual. El paso siguiente ya identificado es **aumentar los
positivos de forma sintética** (pegar badges oficiales sobre fotos limpias, que da miles de ejemplos con
etiqueta garantizada), que es exactamente lo que le falta a esta pieza.

### 6.2. Detección y clasificación de texto

Acá trabajé en dos partes: mejorar *cuánto texto se lee* y decidir *cómo clasificarlo*.

- **Mejorar la extracción.** Probé si un preprocesamiento de imagen (contraste, autocontrast, sharpen,
  upscaling) mejora el OCR en texto estilizado. Como base uso el OCR que ya viene en el dataset (el de la
  imagen original) y le sumo el **OCR sobre la imagen contrastada**, para medir si el preproceso aporta
  lectura por encima de lo que ya había.
- **Clasificar el texto en contexto.** El texto no se puede clasificar por la mera presencia de una palabra
  (eso es volver a la regla rota). Uso **TF-IDF** sobre n-gramas de caracteres —un procesamiento de
  lenguaje simple y barato— para representar el texto, y un clasificador que combina esa representación con
  la **señal del detector de badges** y features simples (largo del texto, si el OCR quedó vacío). Así la
  decisión pasa a ser **de contexto** y no de diccionario.

**Resultado (validación cruzada sobre el golden): P = 0,81, R = 0,73** para la clase infracción.

---

## 7. Resultado integrado (honesto)

Combinando los dos frentes y **reponderando a producción** (comparable de frente con el sistema actual):

| | Sistema actual | **Pipeline propuesto** | Objetivo |
|---|---|---|---|
| Precisión | 29,0% [23,5 – 34,7] | **70,9%** [59,1 – 82,3] | ≥ 95% |
| Recall | 99,0% [96,8 – 100] | **64,0%** [52,6 – 76,0] | ≥ 95% |
| F1 | 44,9% | **67,3%** | — |

La lectura honesta: **la precisión sube de 29% a 71%** (2,4×), que es el problema que importaba, y el F1
pasa de 45% a 67%. Pero **a costa del recall (99% → 64%)**, y **no alcanzo el 95/95**. En otras palabras,
esta primera iteración se parece a lo que había pero **un poco mejor**, con el problema principal (los
falsos positivos) claramente atacado y una regresión en recall que hay que recuperar. El recall lo arrastra
sobre todo el detector de badges, que está subalimentado de ejemplos positivos.

No presento esto como un sistema terminado, sino como la evidencia de que **la descomposición funciona y la
palanca de precisión existe**, con un camino concreto para cerrar la brecha.

---

## 8. Próximos pasos

Lo que dejaría para la siguiente iteración, en orden:

1. **Cerrar el recall de los especialistas.** Positivos sintéticos para el detector de badges (el cuello de
   botella), mejores features de texto, y **ajuste del umbral** de decisión para mover el punto
   precisión/recall según lo que priorice el negocio.
2. **Una cascada con un LLM como tier de excepción**, para los casos que los dos especialistas no resuelven
   bien. La clave es **cuándo derivar**: gobernarlo por **niveles de confianza**. Un caso con confianza
   alta se acepta directo; los casos en la **zona gris** (incluida la salida dudosa del clasificador de
   texto) se pasan al LLM, que es caro pero solo se usa sobre esa minoría, no sobre todo el tráfico.
3. **Monitoreo con muestreo aleatorio.** Tomar muestras al azar del tráfico y validarlas contra las
   etiquetas que va generando el sistema, para detectar deriva y alimentar el reentrenamiento; y capturar y
   priorizar los falsos positivos/negativos que aparezcan.
4. **Lo operativo:** la función de entrada por `picture_url` (con su robustez ante URL caída, imagen
   corrupta u OCR vacío) y la medición de **latencia** (objetivo p99 ≤ 5 s por imagen).

La ventaja de haber descompuesto el problema es que todo esto es **incremental**: cada especialista es
independiente e interpretable (cada uno dice qué disparó, lo que da el campo de evidencia), y un tipo de
infracción nuevo se agrega como un especialista más sin tocar el resto del pipeline.
