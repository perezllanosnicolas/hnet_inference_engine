# Memoria del TFG (LaTeX)

Memoria redactada en LaTeX sobre la plantilla oficial de la ETSII (URJC). Se edita en Overleaf y se mantiene una copia versionada en esta carpeta.

## Estructura

| Elemento | Contenido |
|---|---|
| `tfg.tex` | Documento principal (plantilla de la universidad con título y grado ya fijados) |
| `bibliografia.bib` | Referencias (estilo `IEEEtran`) |
| `generado/` | Ficheros producidos por los scripts: tablas `.tex` y figuras. No se editan a mano |

Pendiente de completar en `tfg.tex`: `\nombreautor`, `\nombretutor`, `\fecha` y `\curso`.

## Uso con Overleaf

1. Comprimir el contenido de esta carpeta (`zip -r memoria.zip memoria`) y subirlo con *New Project > Upload Project*, o enlazar el repositorio de GitHub.
2. Seleccionar `tfg.tex` como documento principal y el compilador pdfLaTeX.
3. Tras una nueva ejecución de la batería, regenerar y copiar a `generado/`:
   - tabla de la frontera de Pareto: `docs/pareto/pareto_tabla.tex` (se incluye con `\input{generado/pareto_tabla}`);
   - figuras: las `.svg` de `docs/` se convierten a PDF (`inkscape fig.svg --export-type=pdf`) antes de incluirlas con `\includegraphics`.

## Relación con el resto del repositorio

- `diario/`: registro de intentos, incluidos los descartados; fuente para la sección de trabajo realizado y respaldo ante preguntas del tribunal.
- `anotaciones/` (local): decisiones de diseño con su justificación.
- `scripts/ejecutar_suite.sh`: reproduce todas las mediciones citadas en la memoria.
