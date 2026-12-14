# 006. Checkpoint de H-Net para código y paradas de MBPP por conjunto

- **Fecha:** 2026-12-14
- **Desenlace:** adoptado
- **Commit / resultados:** `results/suite_portatil_20261128-192245/quality.json` (suite anterior), `results/suite_portatil_20261214-093239/`

## Hipótesis
Los checkpoints `hnet_1stage_L` y `hnet_2stage_L` están entrenados con texto general, por lo que su pass@1 en generación de código no refleja la capacidad de la arquitectura. La variante `hnet_2stage_XL_code` de Cartesia, entrenada con código, debería obtener un pass@1 distinto de cero y situar a H-Net en la frontera de Pareto o cerca de ella.

## Qué se hizo
1. Suite completa del perfil `portatil` con los cuatro modelos iniciales (interrumpida una vez en la etapa de calidad al cerrarse la sesión; completada con `SALIDA=<directorio> scripts/ejecutar_suite.sh portatil calidad pareto`, opción añadida al script para reanudar en el mismo directorio).
2. Descarga de `cartesia-ai/hnet_2stage_XL_code` (6,62 GB en fp32) y prueba de carga y generación en la RTX 4060 Laptop (8 GB, bf16).
3. Humo de calidad (`--limit 5`) con el nuevo checkpoint.
4. Corrección del protocolo de MBPP en `scripts/eval_quality.py` (paradas por conjunto, `PARADAS`).
5. Incorporación de `hnet_2stage_XL_code` a los perfiles `portatil` y `dgx` y a los modelos por defecto de los tres scripts de evaluación; nueva suite completa con cinco modelos.

## Resultado
- Suite anterior (164 problemas por conjunto, voraz): `hnet_1stage_L` y `hnet_2stage_L` obtienen 0/164 en HumanEval y en MBPP; Qwen2.5-0.5B 47/164 y 38/164; Qwen2.5-1.5B 57/164 y 65/164. Frontera: los dos Qwen; ambos H-Net quedan dominados por Qwen2.5-0.5B.
- `hnet_2stage_XL_code`: 1654 M parámetros, 3204 MiB tras la carga, pico de 3,5 GiB al generar 38 B, prefill de 95 ms con 82 B y decodificación de unos 42 B/s. Compresión del prefill de 1,9 y 1,65 B/chunk por etapa. Genera Python sintácticamente válido.
- Primer humo: 0/5 en MBPP con todas las soluciones vacías. El prompt de MBPP termina en la docstring; el modelo emite primero una línea en blanco y después `def ...`, y `"\ndef "` figuraba entre las paradas comunes, de modo que la generación se cortaba en el quinto byte. En la suite anterior ningún modelo produjo soluciones vacías en MBPP (todos escriben `def` sin línea en blanco previa), pero sus soluciones sí se cortaban al definir funciones auxiliares.
- Tras la corrección: soluciones completas y coherentes en MBPP, aunque 0/5 en ambos conjuntos con cinco problemas (lógica incorrecta y algún bucle de repetición).
- Suite completa con cinco modelos (`results/suite_portatil_20261214-093239/`, perfil `portatil`, 164 problemas por conjunto, voraz; 09:32–13:47, unas 4 h 15 min, de ellas 4 h de calidad):

  | Modelo | HumanEval | MBPP | Velocidad (B/s) | Memoria (MiB) | Frontera |
  |---|---|---|---|---|---|
  | `hnet_1stage_L` | 0/164 | 0/164 | 50,3 | 1544 | no (Qwen2.5-0.5B) |
  | `hnet_2stage_L` | 0/164 | 0/164 | 37,9 | 1967 | no (`hnet_1stage_L`, Qwen2.5-0.5B) |
  | `hnet_2stage_XL_code` | 8/164 (0,049) | 9/164 (0,055) | 46,8 | 3573 | no (ambos Qwen) |
  | Qwen2.5-0.5B | 47/164 (0,287) | 40/164 (0,244) | 80,3 | 970 | sí |
  | Qwen2.5-1.5B | 57/164 (0,348) | 69/164 (0,421) | 58,8 | 2975 | sí |

  Calidad en la frontera = media de ambos conjuntos. Las paradas por conjunto elevan MBPP de 38 a 40 en Qwen2.5-0.5B y de 65 a 69 en Qwen2.5-1.5B. Los fallos de `hnet_2stage_XL_code` son sobre todo `NameError` (funciones auxiliares o importaciones que no escribe), errores de sangría y aserciones.

## Conclusión
El checkpoint de código confirma la hipótesis solo en parte: obtiene un pass@1 distinto de cero (≈5 %), pero muy por debajo de Qwen2.5-0.5B, con más del triple de memoria, y queda dominado por ambos Qwen. Se adopta `hnet_2stage_XL_code` como quinto modelo de la evaluación y se adoptan paradas por conjunto: HumanEval conserva las anteriores; MBPP prescinde de `"\ndef "` y `"\n#"`, como en bigcode-evaluation-harness, porque la función la escribe el modelo. Las cifras de MBPP de la suite del 2026-11-28 quedan sustituidas por las de la nueva suite. Queda abierto si se evalúan también checkpoints XL de texto general para separar el efecto del tamaño del efecto de los datos de entrenamiento.
