# 001. Shims de compatibilidad frente a actualizar librerías

- **Fecha:** 2026-10
- **Desenlace:** adoptado
- **Commit / resultados:** `eb7af4b`, `b46d333`

## Hipótesis
Resolver las incompatibilidades de H-Net con el entorno fijado (PyTorch 2.5.1, Triton 3.1.0) sin modificar las librerías ni subir de versión.

## Qué se hizo
Intento 1: instalar versiones más recientes. `mamba-ssm` 2.3.x arrastra Mamba-3 y `quack` y exige PyTorch 2.6 o superior; `transformers` 5 elimina `GreedySearchDecoderOnlyOutput`. Un `pip install` sin `--no-deps` actualizó torch y triton a compilaciones de CUDA 13 y rompió el entorno (`undefined symbol: ncclCommResume`).

Intento 2 (adoptado): fijar las versiones de `requirements.txt` y corregir tres incompatibilidades con parches en `hnet_compat.py`: `triton.set_allocator`, firma de `causal_conv1d_fwd` (7 frente a 8 argumentos) y alineación de strides de `xBC`.

## Resultado
El smoke test pasa en GPU. El parche de alineación no produce copias con los checkpoints oficiales (8 llamadas, 0 copias en `hnet_1stage_L`) y solo copia en configuraciones pequeñas (≈0,3 ms con L = 512).

## Conclusión
Los parches son más baratos y reversibles que mantener un entorno modificado. La regla del proyecto es no subir de versión ninguna librería fijada sin consulta.
