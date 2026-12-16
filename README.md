# deripple

**Quita las cuadrículas, ondulaciones y el moiré que aparecen en imágenes generadas por IA, sobre todo cuando se editan muchas veces seguidas.**

*English summary [below](#english).*

![Antes y después (ampliado 4x)](docs/antes_despues.png)

*Ejemplo sintético, ampliado 4 veces: cuadrícula de 8 px, rombos y una onda diagonal añadidos a propósito, y el resultado de `deripple clean`.*

## El problema

Si le pides a un modelo de imagen que edite una foto, y luego editas el resultado, y otra vez, y otra vez, la imagen se va ensuciando: aparece una trama de cuadritos, rombos u ondas finas que se nota sobre todo en zonas lisas y oscuras, más un tono verdoso o amarillento y ruido. Es un fallo conocido:

- Un estudio de abril de 2026 sobre edición en varias vueltas encontró que los pequeños errores de cada pasada se acumulan y que, tras 5 a 10 ediciones, los modelos empiezan a deformar el detalle fino y a meter ruido, puntos y un tinte verde en zonas que nadie pidió tocar ([arXiv 2604.03400](https://arxiv.org/abs/2604.03400)).
- Desarrolladores reportan una cuadrícula de rombos que crece con cada reedición ([foro de Google AI](https://discuss.ai.google.dev/t/bug-nano-banana-3-persistent-periodic-diamond-grid-artifacts-on-dark-matte-surfaces-during-outpainting-severely-amplifying-on-iterative-edits/212147)).
- La investigación sobre detección de imágenes sintéticas muestra el origen: el decodificador (VAE) de los modelos de difusión latente amplía la imagen en pasos de 2x, y eso deja patrones periódicos de 4, 8 o 16 px que se ven como picos en el espectro de frecuencias ([Ricker et al.](https://arxiv.org/abs/2210.14571), [Corvi et al.](https://arxiv.org/abs/2304.06408)). Cada edición vuelve a pasar la imagen por ese decodificador, así que el patrón se refuerza.

## Cómo lo resuelve

En el espectro de Fourier una imagen normal es suave, mientras que una trama repetida aparece como puntos brillantes aislados. `deripple`:

1. Separa cada canal en una parte periódica y una suave ([Moisan, 2011](https://doi.org/10.1007/s10851-010-0227-1)) para que los bordes de la imagen no inventen picos.
2. Mide cuánto sobresale cada punto del espectro respecto a su entorno y marca los picos aislados.
3. Distingue esos picos de las líneas que dejan los bordes rectos reales (marcos, edificios, texto). En los ejes del espectro confirma cada pico partiendo la imagen en mosaicos: una trama aparece en todos los mosaicos, un borde solo en unos pocos.
4. Baja la amplitud de esos picos hasta el nivel de su entorno, sin dejarlos en cero (así no aparecen halos).

Para la **textura moteada que no se repite** (la de "rulos" o grano sobre piel, fondos y superficies lisas) hay un segundo filtro, `--demottle`. Mide cuánta textura tiene la imagen y aplica un filtro bilateral calibrado con esa medida: promedia las manchas débiles y deja nítidas las líneas, los trazos y los bordes de sombra, que son mucho más fuertes. Si la imagen está limpia, no la toca. El diseño completo, con las mediciones y lo que se descartó, está en [docs/DISENO.md](docs/DISENO.md).

Opcionalmente, después: reducción de ruido, corrección del tono de color comparando con la imagen original, y un enfoque suave.

![Espectro con los picos detectados](docs/espectro.png)

*El espectro de la imagen de ejemplo: los círculos rojos son los patrones que se quitan.*

## Instalación

Necesitas Python 3.10 o más nuevo.

```bash
git clone https://github.com/NeroMC-maker/deripple.git
cd deripple
pip install -e .
```

## Uso

Limpiar una imagen (crea `foto_deripple.png` al lado):

```bash
deripple clean foto.png
```

Limpiar una carpeta entera y guardar en otra:

```bash
deripple clean mis_imagenes/ -o limpias/
```

Ver qué patrones tiene una imagen, sin tocarla, y guardar el espectro:

```bash
deripple analyze foto.png --spectrum espectro.png
```

Para dibujos y anime con manchas o remolinos sobre colores planos:

```bash
deripple clean ilustracion.png --preset anime

# fotos editadas varias veces (gusanitos en la piel)
deripple clean foto.png --preset photo

# lo mejor: si guardaste la primera versión, recupera su detalle real
deripple clean edicion_6.png --preset photo --reference edicion_1.png --restore
```

Si la imagen se fue poniendo verde, amarilla o rojiza con las ediciones, pásale la primera versión como referencia de color:

```bash
deripple clean edicion_10.png --reference original.png
```

### Opciones de `clean`

| Opción | Qué hace | Por defecto |
|---|---|---|
| `-p, --preset` | `light`, `normal`, `anime`, `photo` o `strong` | `normal` |
| `--threshold` | sensibilidad; más bajo detecta más (y arriesga más) | 2.0 |
| `--strength` | cuánto bajar cada pico; 1 = hasta el fondo | 1.0 |
| `--passes` | veces que se repite el filtro | 1 |
| `--max-period` | ignora patrones más grandes que esto (px) | 40 |
| `--demottle` | quita la textura moteada, 3 (suave) a 7 (fuerte); `anime` usa 5 | 0 |
| `--deworm` | fotos: cambia las líneas tipo gusano de la piel por grano normal, 0.7 a 1.5; `photo` usa 1 | 0 |
| `--grain` | grano que deja `--deworm`: 1 = igual que la textura quitada, 0 = piel lisa | 1 |
| `--flatten` | alternativa anterior con filtro guiado; borra líneas finas | 0 |
| `--denoise` | reducción de ruido, 0 a 10 | 0 |
| `--sharpen` | enfoque final, 0 a 1 | 0 |
| `--reference` | imagen original para corregir el color | — |
| `--restore` | con `--reference`: recupera el detalle real de esa versión donde la escena no cambió | no |
| `--keep` | zona `X,Y,ANCHO,ALTO` que `--restore` no debe tocar; se puede repetir | — |
| `--color-strength` | cuánto acercar el color a la referencia | 1.0 |
| `--color-mode` | `scene` aprende la desviación de lo que no cambió entre versiones y respeta lo que sí pediste cambiar; `global` iguala toda la imagen; `auto` elige | `auto` |
| `-o, --output` | archivo o carpeta de salida | junto al original |

Se conservan la transparencia, el perfil de color ICC y los datos EXIF. Acepta PNG, JPG, WebP, BMP y TIFF.

### Desde Python

```python
from deripple import clean, analyze
from deripple.imageio import load, save

img = load("foto.png")
for p in analyze(img.rgb).peaks:
    print(f"patrón de {p.period:.1f} px a {p.angle:.0f} grados")
save("foto_limpia.png", clean(img.rgb), img)
```

## Límites conocidos

- **Texturas reales repetidas** (telas finas, rejas, ladrillos, pantallas) también son periódicas y pueden suavizarse. Si pasa, usa `--preset light` o mira primero con `analyze`.
- **`--demottle` está pensado para dibujos, anime e ilustración.** En fotos usa `--preset photo` (`--deworm`): quita los gusanos de la piel y respeta pelo, ojos y bordes, pero el grano que deja es sintético y puede borrar poros, pecas y lunares muy tenues. No lo uses en una foto que ya está limpia. Con fuerza alta, los resplandores y degradados muy suaves pueden quedar escalonados. Los bordes ondulados todavía no tienen solución.
- Probado con imágenes sintéticas y con pocas imágenes reales. Necesitamos más ejemplos: ver [CONTRIBUTING.md](CONTRIBUTING.md).
- Una imagen 4K tarda unos 10 segundos.

## Qué no hace

`deripple` arregla calidad visual. No está hecho para quitar marcas de agua invisibles de procedencia (como SynthID) ni para hacer pasar una imagen de IA por una foto real, y no se aceptarán cambios con ese objetivo. Los metadatos C2PA no se conservan al guardar (cualquier edición los invalida de todos modos). Si publicas imágenes generadas con IA, dilo.

## Contribuir

Todo aporte es bienvenido: ejemplos reales de imágenes degradadas, métodos nuevos, mejoras de velocidad, traducciones. Lee [CONTRIBUTING.md](CONTRIBUTING.md). Ideas abiertas:

- Mejorar `--demottle` (ver [docs/DISENO.md](docs/DISENO.md)): sin escalones en degradados, nivel por zonas, y que sirva en fotos.
- Corregir los bordes ondulados.
- Patrones que solo cubren una parte de la imagen (filtrado por zonas).
- Un set de imágenes reales con su versión original para medir mejoras.
- Acelerar con `scipy.fft` o GPU.
- Interfaz gráfica sencilla.

## Licencia

[MIT](LICENSE).

---

## English

**deripple removes the grids, ripples and moiré that AI image models leave behind, especially after an image is edited many times in a row.**

Latent-diffusion decoders upsample in 2x steps and leave periodic patterns (often 4, 8 or 16 px) that show up as isolated peaks in the Fourier spectrum; every re-edit runs the picture through the decoder again and the pattern builds up. deripple finds those peaks, tells them apart from the spectral lines of real straight edges (using a tile-median spectrum on the axes), and lowers them to the local background level. A second filter, `--demottle` (or `--preset anime`), measures the texture level of the picture and runs a bilateral filter calibrated to it: weak blotches are averaged away, strong outlines and strokes stay sharp, and clean pictures are left alone. For photos, `--deworm` (or `--preset photo`) handles the curvy worm-like lines on skin: over an edit chain the fine grain barely gets stronger, it gets organised into lines, so the filter swaps the fine layer of low-contrast areas for random grain of the same local strength and leaves hair, eyes and edges alone. Design and measurements: [docs/DISENO.md](docs/DISENO.md). Optional steps: denoising, colour-drift correction against the original picture, and light sharpening.

```bash
pip install -e .
deripple analyze photo.png --spectrum spectrum.png   # see what is there
deripple clean photo.png                              # writes photo_deripple.png
deripple clean edit_10.png --reference original.png  # also fix colour drift
deripple clean edit_10.png --preset photo --reference edit_1.png --restore  # best: bring back real detail
```

It is meant for visual quality only: it does not target invisible provenance watermarks such as SynthID, and pull requests aimed at that will not be accepted. Contributions, especially real before/after examples, are very welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
