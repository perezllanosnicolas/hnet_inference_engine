# 004. CUDA graphs en la decodificación de H-Net

- **Fecha:** 2026-10-18 (diagnóstico); implementación pendiente
- **Desenlace:** pendiente

## Hipótesis
La decodificación de H-Net (≈40-50 B/s) está limitada por CPU, no por GPU, y reducir los lanzamientos de kernels la acelera.

## Qué se hizo
Solo diagnóstico, sin implementación. Perfil de un paso de decodificación: `LayerNormFn` de Triton ≈260 µs de CPU por llamada, `causal_conv1d_update` ≈220 µs, unos 95 lanzamientos por paso, y las operaciones `nonzero` e indexación del chunking sincronizan con la GPU.

## Resultado
Sin medición de mejora todavía. Restricción identificada: el control de flujo dependiente de las fronteras impide capturar el `step` completo en un único grafo.

## Conclusión
Candidato principal de optimización: capturar por etapa las partes de forma estática (encoder, decoder) y reducir las sincronizaciones del chunking. Se registrará aquí el resultado, también si no mejora.
