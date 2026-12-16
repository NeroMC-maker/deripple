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

## 5. Fotos: las líneas tipo gusano (`--deworm`)

Se analizó una cadena real: una foto de una persona y 6 ediciones seguidas en ChatGPT, alineadas entre sí. Es una sola cadena, así que las cifras son orientativas.

**Qué cambia entre ediciones**

| Medida | Resultado |
|---|---|
| Fuerza de la textura fina (0,7 a 3,4 px) en piel | casi no cambia: entre x0,8 y x1,3 de la edición 1 a la 6, según la zona |
| Forma | en la edición 1 es grano sin dirección; hacia la 3 se une en líneas curvas y en la 6 forma una red |
| Parecido entre una edición y la siguiente | correlación de 0,65 a 0,98: cada edición redibuja la textura anterior en vez de empezar de cero |
| Cuadrícula fija | periodos de 2 y 2,8 px ya desde la edición 1; no crece. La trata el filtro periódico |
| Color de la piel | se enrojece: rojo/verde en la mejilla 1,42 (foto), 1,55 (ed. 1), 1,72 (ed. 6) |

Es decir, el problema no es que haya más textura, sino que **el grano se ordena en líneas**. Bajar la intensidad no basta, y buscar líneas una a una deja las tenues.

**Algoritmo**

1. **Separar piel y detalle real por contraste relativo** (detalle / brillo local). En la foto de prueba la textura de la piel está en 1-2,5 %, y el pelo, la ceja y el marco de las gafas en 10-30 %. En zonas más oscuras que su entorno (cejas, barba) el umbral baja.
2. **Quitar la capa fina** donde no hay detalle real, con un filtro bilateral guiado por una versión suavizada de la imagen, para no mezclar colores a través de los bordes.
3. **Devolver grano** al azar con la misma fuerza local y los mismos tamaños (4 bandas). El grano al azar no forma líneas. Sin este paso la piel queda de plástico.

**Resultado en la foto** (parte del dibujo de la edición 6 que queda en la piel; la edición 1 sirve de referencia de lo que es parecido natural):

| Zona | Edición 1 | `--deridge` (0.4.0) | `--deworm 1` |
|---|---|---|---|
| Frente | 0,25 | 0,67 | 0,42 |
| Cejas y entrecejo | 0,32 | 0,65 | 0,51 |
| Dentro de los lentes | 0,31 | 0,70 | 0,63 |
| Mejillas | 0,33 | 0,79 | 0,46 |
| Brazo | 0,26 | 0,87 | 0,34 |

Parte de lo que queda es sombreado real, no gusanos. En el banco sintético (`skin_and_hair` + `add_worms`) queda un 37 % del dibujo.

**Límites.** El grano es sintético: no recupera los poros originales, y puede borrar pecas o lunares muy tenues. Los pelos que la IA dibujó en el borde de las cejas se conservan, porque tienen contraste de pelo real. Tarda unos 7 s en 1,6 MP.

**Descartado.** `--deridge` (versión 0.4.0) detectaba crestas con la matriz Hessiana y las rellenaba: dejaba las tenues y borraba el pliegue del párpado y pelos de la ceja. NL-means: quita los gusanos, pero deja la piel de plástico. Separar por dirección: el pelo y los gusanos dan valores parecidos.

### Color: corregir la desviación sin deshacer los cambios (`--reference`)

Igualar el color promedio de toda la imagen falla si una edición cambió cosas a propósito: en la cadena de prueba volvía naranjas unas cortinas rojas. El modo `scene` alinea la referencia con la imagen, marca lo que no cambió (diferencia de color ΔE < 16) y aprende de ahí cuánto se desvió cada color, en una tabla suave sobre el espacio Lab. Los colores sin ejemplos casi no se corrigen. Solo cambia el tono y la saturación, no la luz.

En la foto de prueba, con la edición 1 como referencia, el eje verde-rojo (a de Lab) de la mejilla pasa de 23 a 18 (referencia: 16), y el de las cortinas queda casi igual (de 20 a 19). Límite: si un objeto cambiado tiene el mismo color que la piel, recibe la misma corrección.

### Cuadrículas: comprobar que el patrón existe en la foto

Un objeto recto casi horizontal (la varilla de una cortina) deja en el espectro un pico parecido al de una cuadrícula. Hasta la versión 0.5.0 el filtro lo "quitaba", y eso dibujaba rayas en el techo y la pared. Ahora cada patrón detectado se busca en la imagen por zonas de 64 px: si en la zona típica no aparece al menos la mitad, se descarta (`min_presence`).

## 6. Cómo seguir (abierto a colaboración)

1. **Evitar escalones en degradados suaves.** Por ejemplo, detectar zonas de degradado suave y usar ahí menos fuerza, o un filtro bilateral "con pendiente" que conserve rampas.
2. **Nivel por zonas.** Medir el nivel de textura por regiones, para imágenes donde la textura solo aparece en partes.
3. **Fotos.** Probar `--deworm` con más cadenas, tonos de piel, resoluciones y modelos: los umbrales salen de una sola foto.
4. **Red pequeña entrenada con cadenas de edición.** Pares (versión 1, versión N) de la misma imagen. El objetivo es volver a la calidad de la primera generación, que también es una imagen de IA con sus marcas: el modelo aprende a quitar la degradación acumulada, no la procedencia.
5. **Velocidad.** 3 pasadas de bilateral tardan ~6 s en 1,6 MP en CPU; en 4K, más de 20 s.
6. **Imágenes reales de prueba.** Ver CONTRIBUTING.md: cadenas de edición con la versión 1 guardada son lo más valioso.

## 7. Límites éticos

El objetivo es calidad visual. No se diseñan ni se aceptan técnicas cuyo fin sea estimar o restar marcas de agua de procedencia (por ejemplo, promediar muchas imágenes para aislar un patrón de marca), ni hacer pasar imágenes de IA por reales.
