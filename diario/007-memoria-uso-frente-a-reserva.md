# 007. Memoria utilizada frente a memoria reservada

- **Fecha:** 2026-12-14
- **Desenlace:** adoptado
- **Commit / resultados:** `results/memory_peak_20261214-161920.json`, `results/suite_portatil_20261214-093239/memory_peak.json`

## Hipótesis
La métrica principal de espacio es `max_memory_allocated`, pero la huella real en despliegue la determina `max_memory_reserved`, que incluye la memoria retenida por el allocator de caché de PyTorch. La relación entre ambas (`peak_utilization`) indica cuánta memoria se pierde por fragmentación y redondeo de bloques, y puede diferir entre modelos con caché preasignada (H-Net) y modelos con caché dinámica (Qwen).

## Qué se hizo
`PeakMemory.as_dict` (`src/utils/metrics.py`) añade `peak_reserved_unused_mib` (reservada menos utilizada) y `peak_utilization` (utilizada / reservada); `eval_memory_peak.py` imprime la columna `uso/reserva`. Se ejecuta el benchmark con los cinco modelos, prompts de 64, 256, 1024 y 4096 B, 256 B generados, dos iteraciones de calentamiento y semilla 0 (RTX 4060 Laptop, bf16), y se compara con la ejecución de la suite del mismo día.

## Resultado
- Reproducibilidad: en los 15 casos comunes (64, 256 y 1024 B) los picos utilizados, los reservados y la fracción coinciden exactamente con la suite. Los picos con 4096 B (2085, 2610, 1005 y 3043 MiB para `hnet_1stage_L`, `hnet_2stage_L`, Qwen2.5-0.5B y Qwen2.5-1.5B) coinciden con las mediciones del 2026-10-18.
- Pico de generación (utilizada / reservada, MiB, y fracción):

  | Modelo | 64 B | 1024 B | 4096 B |
  |---|---|---|---|
  | `hnet_1stage_L` | 1370 / 1428 (95,9 %) | 1544 / 1672 (92,3 %) | 2085 / 2232 (93,4 %) |
  | `hnet_2stage_L` | 1763 / 1838 (95,9 %) | 1967 / 2122 (92,7 %) | 2610 / 2782 (93,8 %) |
  | `hnet_2stage_XL_code` | 3308 / 3340 (99,0 %) | 3573 / 3710 (96,3 %) | 4424 / 4606 (96,0 %) |
  | Qwen2.5-0.5B | 962 / 1256 (76,6 %) | 970 / 1260 (77,0 %) | 1005 / 1312 (76,6 %) |
  | Qwen2.5-1.5B | 2957 / 3158 (93,7 %) | 2975 / 3182 (93,5 %) | 3043 / 3272 (93,0 %) |

- Las variantes de H-Net y Qwen2.5-1.5B utilizan entre el 92 % y el 99 % de lo reservado. Qwen2.5-0.5B se queda en torno al 77 %: unos 300 MiB reservados sin uso, constantes con la longitud del prompt, lo que apunta a un efecto de la carga o del primer paso y no de la caché KV.

## Conclusión
Se adoptan ambas columnas como parte del protocolo: `max_memory_allocated` sigue siendo la métrica de la frontera de Pareto y la reservada se informa como huella de despliegue. La ordenación entre modelos no cambia con la reservada, aunque la ventaja de memoria de Qwen2.5-0.5B se reduce. Queda abierto identificar el origen de los ≈300 MiB sin uso de Qwen2.5-0.5B (candidatos: bloques liberados al recortar las tablas RoPE o la proyección del vocabulario de 151 936 entradas en el prefill).
