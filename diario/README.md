# Diario de intentos

Registro cronológico de las implementaciones y experimentos probados, con independencia de su resultado. Sirve de fuente para la memoria y de respaldo ante preguntas del tribunal sobre alternativas exploradas. A diferencia de `anotaciones/` (decisiones de diseño, local), el diario se versiona con el código.

Cada entrada indica la hipótesis, lo realizado, el resultado medido y el desenlace: **adoptado**, **descartado**, **pendiente** o **parcial**. Los descartes se conservan con su motivo.

## Índice

| N.º | Fecha | Intento | Desenlace |
|---|---|---|---|
| [001](001-shims-compatibilidad.md) | 2026-10 | Shims frente a actualizar librerías | Adoptado |
| [002](002-cache-qwen-estatica-dinamica.md) | 2026-10-18 | Caché KV estática frente a dinámica en Qwen | Parcial |
| [003](003-recorte-rope-qwen.md) | 2026-10-18 | Recorte de las tablas RoPE de Qwen | Adoptado |
| [004](004-cuda-graphs-decodificacion-hnet.md) | 2026-10-18 | CUDA graphs en la decodificación de H-Net | Pendiente |
| [005](005-batching-hnet.md) | 2026-10-18 | Batching con `step()` limitado a batch = 1 | Pendiente |
| [006](006-hnet-codigo-y-paradas-mbpp.md) | 2026-12-14 | Checkpoint de H-Net para código y paradas de MBPP por conjunto | Adoptado |
| [007](007-memoria-uso-frente-a-reserva.md) | 2026-12-14 | Memoria utilizada frente a reservada | Adoptado |

## Plantilla

```markdown
# NNN. Título

- **Fecha:** AAAA-MM-DD
- **Desenlace:** adoptado | descartado | pendiente | parcial
- **Commit / resultados:** `abcdef0`, `results/...json`

## Hipótesis
Qué se esperaba conseguir y por qué.

## Qué se hizo
Implementación o experimento, con la configuración.

## Resultado
Mediciones o evidencia, incluidos los fallos.

## Conclusión
Qué se decide y qué queda abierto.
```
