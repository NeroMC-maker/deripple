# Diseño: quitar la textura moteada

Este documento explica cómo `deripple` ataca la textura "moteada", "granulosa" o "de telaraña" que aparece en imágenes de IA, sobre todo tras varias ediciones seguidas. Está pensado para que cualquiera pueda entenderlo, criticarlo y mejorarlo, e incluye lo que se probó y no funcionó.

## 1. Qué es exactamente el problema

En las imágenes afectadas, las zonas que deberían ser lisas (fondos, piel, superficies brillantes, cielos) tienen una textura fina e irregular superpuesta. Lo que se sabe de ella:

| Propiedad | Observación | Consecuencia para el algoritmo |
|---|---|---|
| Amplitud baja | unos pocos niveles de 255; crece con cada edición | mucho más débil que las líneas y bordes reales: esa es la diferencia que más sirve |
| Escala media | manchas de 2 a 20 px, no un solo píxel | un quitarruido normal (pensado para grano de 1 px) no basta |
| Forma | manchas redondeadas o una red de crestas finas | las crestas se parecen a trazos finos si solo se mira la forma |
| Repartida por igual | aparece en toda la imagen con fuerza parecida | se puede medir en la propia imagen y calibrar con eso |
| A veces periódica | cuadrículas de 4, 8 o 16 px | esa parte la quita el filtro periódico (`periodic.py`) |

La causa no está confirmada (marca de agua, restos de imágenes previas del mismo chat, el decodificador del modelo o el entrenamiento: ver el README). El diseño no depende de la causa: trata la textura como lo que se ve, una capa débil de "ruido estructurado" encima de la imagen.

## 2. Algoritmo (`demottle`)

1. **Medir el nivel de textura de la imagen.** Se resta a la luminancia una versión desenfocada (σ = 4 px) y se toma la mediana del valor absoluto (dividida por 0,6745 para que equivalga a una desviación típica). Como la textura cubre toda la imagen y las líneas reales son pocas, la mediana mide sobre todo la textura. Una ilustración limpia da casi 0.
2. **Filtro bilateral calibrado, repetido 3 veces.** Cada píxel se promedia con sus vecinos en un radio amplio (σ espacial = 12 px por cada 1000 px de lado), pero solo con los que tienen un color parecido: la tolerancia de color es `fuerza × nivel medido`. Las manchas quedan dentro de esa tolerancia y se promedian; las líneas, los trazos de sombreado y los bordes de sombra superan la tolerancia de lejos y se conservan nítidos.
3. **Salida segura.** Si el nivel medido es casi cero (imagen limpia), no se toca nada.

Un solo parámetro para el usuario: la fuerza (`--demottle`, 3 suave, 5 por defecto en `--preset anime`, 7 fuerte).

## 3. Cómo se midió

Banco sintético (`synthetic.illustration` + `synthetic.add_mottle`): ilustración con colores planos, degradados, contornos y trazos finos de sombreado, más textura moteada simulada (ruido filtrado a 1,2, 2,5 y 5 px, con un componente de crestas tipo telaraña y algo de color). Se mide el error (PSNR, más alto es mejor) en toda la imagen, solo en zonas lisas y solo en líneas. Promedio de 4 imágenes de 512 px, textura fuerte (1,5):

| Método | Total | Zonas lisas | Líneas |
|---|---|---|---|
| Sin limpiar | 32,6 | 32,6 | 32,5 |
| `--flatten 6` (filtro guiado, versión anterior) | 36,2 | 39,0 | **26,4** (daña líneas) |
| Bandas + coherencia (descartado, ver 4) | 36,4 | 37,0 | 32,7 |
| `--demottle 3` | 36,5 | 36,6 | 35,4 |
| `--demottle 5` | 41,0 | 41,4 | 38,5 |
| `--demottle 7` | **43,1** | **43,7** | **40,1** |

Con textura suave (0,5): sin limpiar 42,2; `--demottle 5` 48,0. En imágenes limpias, `demottle` no cambia nada (el nivel medido es ~0).

En una imagen real de anime con textura en piel y armadura, `--demottle 5` limpia la piel y las superficies lisas y conserva ojos, contornos y trazos finos. El efecto secundario visible: con fuerza alta, los brillos y degradados muy suaves (resplandores, niebla) pueden quedar escalonados.

## 4. Lo que se probó y se descartó

- **Filtro guiado global (`--flatten`).** Limpia bien las zonas lisas, pero dentro de su ventana una línea fina de 1 px pesa poco, así que la borra. Se mantiene como opción, no por defecto.
- **Bandas por escala + coherencia del tensor de estructura.** La idea era separar textura (sin dirección) de líneas (con dirección). No discriminó bien: las crestas de la textura tipo telaraña tienen una coherencia parecida a la de los trazos reales (percentil 90 de 0,6 a 0,8 frente a 0,7 a 0,8 en líneas). Limpia poco las zonas lisas. La diferencia útil resultó ser la **amplitud**, no la dirección.
- **Híbrido** (filtro guiado lejos de los bordes, bandas cerca). Mejor que cada uno por separado, pero claramente peor que el bilateral calibrado.

## 5. Fotos: las crestas tipo gusano (`--deridge`)

Una cadena real de 6 ediciones de una foto de una persona en ChatGPT mostró algo distinto a lo de las ilustraciones: sobre la piel aparecen **crestas finas y curvas, como gusanitos**, que se multiplican con cada edición. La energía de esa textura en la frente sube en todas las versiones (1,88 → 1,91 → 2,02 → 2,21 → 2,27 → 2,43, banda de 1,5 a 5 px). La foto original, antes de pasar por la IA, no la tiene.

`--demottle` no sirve aquí: en una foto, la tolerancia de color que borra los gusanos también aplana la piel en parches lisos. Por eso hay un filtro aparte:

1. **Detectar crestas y puntos finos** con la matriz Hessiana a dos escalas (0,8 y 1,4 px), quedándose con lo que está claramente por encima del nivel típico de la imagen.
2. **No tocar bordes fuertes** (gafas, contornos) ni **zonas con detalle fino real** (pelo, tela, estrellas). Estas se reconocen porque su energía de detalle a 1-2 px pesa mucho frente a la de 2-8 px. En la foto de prueba, la piel da una proporción de 2,1 a 2,6 y el pelo de 1,2 a 1,3.
3. **Rellenar** los píxeles marcados con el promedio de sus vecinos no marcados. Se hace 2 veces.

Resultado: los gusanos más marcados desaparecen de la frente, la nariz, las mejillas y los brazos. Pelo, pestañas, el arete, las gafas y las estrellas del fondo quedan iguales. Tarda menos de 1 s en 1,6 MP. Es una mejora parcial: los gusanos más tenues siguen ahí. En el banco sintético (`synthetic.skin_and_hair` + `add_worms`) quita alrededor del 25 % del error de los gusanos en la piel, sin tocar el pelo; a la vista la mejora es mayor porque quita justamente los más visibles.

Descartado para fotos: separar por dirección (coherencia del tensor de estructura); el pelo y los gusanos dan valores parecidos. Y el filtro NL-means: borra los gusanos, pero deja la piel de plástico.

Siguiente paso natural: con cadenas como esta (versión 1 → versión N) se puede entrenar una red pequeña que aprenda a quitar exactamente esta degradación.

## 6. Cómo seguir (abierto a colaboración)

1. **Evitar escalones en degradados suaves.** Por ejemplo, detectar zonas de degradado suave y usar ahí menos fuerza, o un filtro bilateral "con pendiente" que conserve rampas.
2. **Nivel por zonas.** Medir el nivel de textura por regiones, para imágenes donde la textura solo aparece en partes.
3. **Fotos.** `--deridge` quita los gusanos más marcados; faltan los tenues y la mancha de fondo. Probablemente haga falta un modelo aprendido.
4. **Red pequeña entrenada con cadenas de edición.** Pares (versión 1, versión N) de la misma imagen. El objetivo es volver a la calidad de la primera generación, que también es una imagen de IA con sus marcas: el modelo aprende a quitar la degradación acumulada, no la procedencia.
5. **Velocidad.** 3 pasadas de bilateral tardan ~6 s en 1,6 MP en CPU; en 4K, más de 20 s.
6. **Imágenes reales de prueba.** Ver CONTRIBUTING.md: cadenas de edición con la versión 1 guardada son lo más valioso.

## 7. Límites éticos

El objetivo es calidad visual. No se diseñan ni se aceptan técnicas cuyo fin sea estimar o restar marcas de agua de procedencia (por ejemplo, promediar muchas imágenes para aislar un patrón de marca), ni hacer pasar imágenes de IA por reales.
