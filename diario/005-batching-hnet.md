# 005. Batching con `step()` limitado a batch = 1

- **Fecha:** 2026-10-18 (análisis); implementación pendiente
- **Desenlace:** pendiente

## Hipótesis
Servir varias peticiones a la vez aumenta el throughput agregado de H-Net.

## Qué se hizo
Análisis: `HNetForCausalLM.step` exige `B == 1` porque cada secuencia delimita sus chunks en posiciones distintas y la red interna avanza a ritmos distintos.

## Resultado
Estrategias candidatas: (a) varias instancias secuenciales, como referencia; (b) extender `step` a B > 1 con máscaras por secuencia para la red interna; (c) batching continuo a nivel de etapa. Sin implementación.

## Conclusión
Decisión de estrategia pendiente de acordar con el tutor. Cada estrategia probada se añadirá a la frontera de Pareto como una implementación más.
