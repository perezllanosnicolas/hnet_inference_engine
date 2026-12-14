#!/usr/bin/env bash
# Ejecuta la batería completa de evaluación (velocidad, espacio y calidad) y calcula
# la frontera de Pareto. Todas las salidas quedan en results/suite_<perfil>_<fecha>/.
#
# Uso:
#   scripts/ejecutar_suite.sh [perfil] [etapas...]
#
#   perfil   portatil (por defecto) o dgx. Se leen de configs/benchmarks/perfil_<perfil>.env.
#   etapas   subconjunto de: datos velocidad memoria calidad pareto (por defecto, todas).
#
# Ejemplos:
#   scripts/ejecutar_suite.sh
#   scripts/ejecutar_suite.sh dgx velocidad memoria
#
# Los perfiles solo definen variables (modelos, longitudes, repeticiones, semilla);
# el procedimiento es idéntico en cualquier máquina, de modo que los resultados
# sean reproducibles y comparables entre el portátil y un servidor.

set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAIZ"

PERFIL="${1:-portatil}"
shift || true
ETAPAS=("$@")
if [ "${#ETAPAS[@]}" -eq 0 ]; then
  ETAPAS=(datos velocidad memoria calidad pareto)
fi

FICHERO_PERFIL="configs/benchmarks/perfil_${PERFIL}.env"
if [ ! -f "$FICHERO_PERFIL" ]; then
  echo "No existe el perfil ${PERFIL} (${FICHERO_PERFIL})." >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$FICHERO_PERFIL"

PY=".venv/bin/python"
# SALIDA puede fijarse desde el entorno para completar una ejecución interrumpida
# (por ejemplo, SALIDA=results/suite_portatil_<fecha> scripts/ejecutar_suite.sh portatil calidad pareto).
SALIDA="${SALIDA:-results/suite_${PERFIL}_$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$SALIDA"
echo "Perfil: ${PERFIL}. Etapas: ${ETAPAS[*]}. Salidas en ${SALIDA}"

# Registro del entorno junto a los resultados (se añade si el directorio ya existía)
{ echo "== Etapas: ${ETAPAS[*]}"; date -Iseconds; git rev-parse --short HEAD; git status --short; nvidia-smi 2>/dev/null || true; } >> "${SALIDA}/entorno.txt"

debe_ejecutar() {
  for e in "${ETAPAS[@]}"; do [ "$e" = "$1" ] && return 0; done
  return 1
}

if debe_ejecutar datos; then
  $PY scripts/descargar_datasets.py
fi

if debe_ejecutar velocidad; then
  # shellcheck disable=SC2086
  $PY scripts/eval_throughput.py --models $MODELOS --prompt-bytes $PROMPT_BYTES \
    --gen-bytes "$GEN_BYTES" --repeats "$REPETICIONES" --warmup "$CALENTAMIENTO" \
    --seed "$SEMILLA" --output "${SALIDA}/throughput.json"
fi

if debe_ejecutar memoria; then
  # shellcheck disable=SC2086
  $PY scripts/eval_memory_peak.py --models $MODELOS --prompt-bytes $PROMPT_BYTES \
    --gen-bytes "$GEN_BYTES" --warmup "$CALENTAMIENTO" --seed "$SEMILLA" \
    --output "${SALIDA}/memory_peak.json"
fi

if debe_ejecutar calidad; then
  # shellcheck disable=SC2086
  $PY scripts/eval_quality.py --models $MODELOS --datasets $CONJUNTOS_CALIDAD \
    --limit "$LIMITE_PROBLEMAS" --warmup "$CALENTAMIENTO" --seed "$SEMILLA" \
    --output "${SALIDA}/quality.json"
fi

if debe_ejecutar pareto; then
  ARGS=()
  [ -f "${SALIDA}/throughput.json" ] && ARGS+=(--throughput "${SALIDA}/throughput.json")
  [ -f "${SALIDA}/memory_peak.json" ] && ARGS+=(--memoria "${SALIDA}/memory_peak.json")
  [ -f "${SALIDA}/quality.json" ] && ARGS+=(--calidad "${SALIDA}/quality.json")
  $PY scripts/pareto.py "${ARGS[@]}" --prompt-bytes "${PROMPT_BYTES_PARETO}" \
    --gen-bytes "$GEN_BYTES" --salida "${SALIDA}/pareto"
fi

echo "Suite terminada. Resultados en ${SALIDA}"
