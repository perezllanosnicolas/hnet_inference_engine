"""
Descarga los conjuntos de evaluación de código (HumanEval y MBPP) a ``configs/benchmarks/``.

Los ficheros se guardan en JSONL sin dependencias adicionales (solo biblioteca
estándar). La descarga es idempotente: si el fichero existe, no se repite.

Fuentes:
- HumanEval: https://github.com/openai/human-eval (164 problemas).
- MBPP: https://github.com/google-research/google-research/tree/master/mbpp
  (974 problemas; la partición de prueba habitual son los ``task_id`` 11 a 510).

Ejemplo:
    .venv/bin/python scripts/descargar_datasets.py
"""

import gzip
import shutil
import sys
import urllib.request
from pathlib import Path

DESTINO = Path(__file__).resolve().parents[1] / "configs" / "benchmarks"
FUENTES = {
    "HumanEval.jsonl": (
        "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz",
        True,
    ),
    "mbpp.jsonl": (
        "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
        False,
    ),
}


def descargar(nombre: str, url: str, comprimido: bool) -> None:
    destino = DESTINO / nombre
    if destino.exists() and destino.stat().st_size > 0:
        print(f"Ya existe {destino}; se omite la descarga.")
        return
    DESTINO.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(destino.suffix + ".tmp")
    print(f"Descargando {url}")
    with urllib.request.urlopen(url, timeout=60) as respuesta, open(temporal, "wb") as salida:
        shutil.copyfileobj(respuesta, salida)
    if comprimido:
        with gzip.open(temporal, "rb") as origen, open(destino, "wb") as salida:
            shutil.copyfileobj(origen, salida)
        temporal.unlink()
    else:
        temporal.replace(destino)
    print(f"Guardado {destino} ({destino.stat().st_size / 1024:.0f} KiB)")


def main() -> None:
    for nombre, (url, comprimido) in FUENTES.items():
        try:
            descargar(nombre, url, comprimido)
        except OSError as error:
            sys.exit(f"No se pudo descargar {nombre}: {error}")


if __name__ == "__main__":
    main()
