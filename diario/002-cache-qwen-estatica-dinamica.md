# 002. Caché KV estática frente a dinámica en Qwen

- **Fecha:** 2026-10-18
- **Desenlace:** parcial
- **Commit / resultados:** `a356a60`

## Hipótesis
Una caché KV preasignada (como la de H-Net) reduce la sobrecarga de la decodificación del baseline frente a la caché dinámica de `transformers`.

## Qué se hizo
`QwenWrapper` admite `cache_implementation="dynamic"` (por defecto) y `"static"`. La estática exige atención `sdpa` o `eager`, de modo que deja de usar los mismos kernels FlashAttention que H-Net.

## Resultado
Con `Qwen2.5-0.5B`: ≈17 tok/s con caché dinámica y FlashAttention 2, y ≈20 tok/s con caché estática y SDPA. La comparación mezcla dos factores (tipo de caché y kernel de atención), por lo que no atribuye la mejora a uno solo.

## Conclusión
Queda pendiente el barrido completo con `--qwen-cache static` en las tres métricas, separando el efecto de la caché del de la atención. Se incluirá como variante adicional en la frontera de Pareto.
