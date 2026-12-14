# 003. Recorte de las tablas RoPE de Qwen

- **Fecha:** 2026-10-18
- **Desenlace:** adoptado
- **Commit / resultados:** `36d47dd`, `results/memory_peak_20261018-141542.json`

## Hipótesis
El consumo de memoria del baseline está inflado por un detalle de `transformers` 4.44.2 y no refleja el coste real de la arquitectura.

## Qué se hizo
Se midió el desglose de la carga en parámetros y buffers. Cada capa de Qwen2 precalcula las tablas `cos_cached` y `sin_cached` para `max_position_embeddings` posiciones. Se implementó `compact_rope=True`: tablas recortadas a `max_seqlen` y compartidas entre capas.

## Resultado
Buffers de 192 MiB (0,5B) y 1792 MiB (1,5B) antes del cambio. Carga tras el recorte: 951 y 2945 MiB; pico con 4 KB de prompt: 1005 y 3043 MiB (antes 1196 y 4834 MiB). Las tablas son idénticas bit a bit y la generación no cambia (tests).

## Conclusión
Sin esta corrección la comparación de espacio habría penalizado injustamente al baseline. `compact_rope=False` conserva el comportamiento original para contrastar en la memoria.
