# Cómo contribuir / Contributing

Gracias por querer ayudar. Cualquiera puede aportar, sepa o no programar. Issues and pull requests in English are welcome too.

## Sin programar: comparte ejemplos

Lo que más falta son **imágenes reales** con el problema. Abre un issue con la plantilla "Ejemplo de imagen" e incluye:

- La imagen con artefactos (sin recomprimir, PNG si se puede).
- Si la tienes, la primera versión antes de las ediciones.
- Qué modelo o app usaste y cuántas veces la editaste.
- La salida de `deripple analyze tu_imagen.png`.

Sube solo imágenes que sean tuyas o que tengas permiso de compartir, y nada con datos personales de otras personas.

## Programando

```bash
git clone https://github.com/NeroMC-maker/deripple.git
cd deripple
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

1. Abre un issue antes de un cambio grande, para hablarlo.
2. Crea una rama desde `main`.
3. Si cambias el detector, corre las pruebas: comprueban que quita los artefactos sintéticos **y** que no toca imágenes limpias. Las dos cosas importan igual.
4. Añade una prueba para lo que arreglas o agregas.
5. Abre el pull request explicando qué cambia y, si es visual, con un antes y después.

### Estructura

- `src/deripple/periodic.py`: detección y eliminación de patrones periódicos (el núcleo).
- `src/deripple/filters.py`: ruido, enfoque y color.
- `src/deripple/pipeline.py`: orden de los pasos y presets.
- `src/deripple/cli.py`: la línea de comandos.
- `src/deripple/synthetic.py`: imágenes de prueba con artefactos simulados.
- `examples/demo.py`: genera las imágenes del README.

## Qué no aceptamos

Cambios cuyo objetivo sea borrar marcas de agua de procedencia (SynthID, C2PA y similares) o hacer indetectable que una imagen es de IA. El proyecto es para recuperar calidad visual.

## Trato

Sé amable y paciente. Críticas al código sí, a las personas no.
