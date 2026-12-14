"""
Evaluación de la calidad de la salida en generación de código (pass@1).

Para cada modelo se genera, con decodificación voraz, una solución por problema
de HumanEval y/o MBPP y se ejecutan las pruebas unitarias del problema sobre el
código generado. La métrica es pass@1 (fracción de problemas resueltos con un
único intento). Con decodificación voraz el resultado es determinista, por lo
que una repetición basta; con muestreo se debería estimar pass@k con n > k.

Seguridad: el código generado por el modelo se ejecuta en un subproceso aislado
(``python -I``, directorio temporal, límite de tiempo y de memoria). No es un
sandbox completo; se recomienda ejecutarlo solo en el entorno de desarrollo.

Los conjuntos de datos se obtienen con ``scripts/descargar_datasets.py``.

Ejemplo:
    .venv/bin/python scripts/eval_quality.py \\
        --models hnet_1stage_L Qwen2.5-0.5B --datasets humaneval mbpp --limit 20
"""

import argparse
import json
import os

# Evita el aviso de tokenizers al crear subprocesos tras haberlo usado
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.models.wrappers.base import GenerationConfig  # noqa: E402
from src.utils import metrics  # noqa: E402

DATOS = Path(ROOT) / "configs" / "benchmarks"
DEFAULT_MODELS = ["hnet_1stage_L", "hnet_2stage_L", "hnet_2stage_XL_code", "Qwen2.5-0.5B", "Qwen2.5-1.5B"]
# Cadenas que indican el final de la función solicitada, por conjunto. En HumanEval el prompt
# ya contiene la firma, de modo que una nueva definición marca el final; en MBPP la función
# la escribe el modelo (precedida o no de una línea en blanco) y puede necesitar funciones
# auxiliares, por lo que "\ndef " y "\n#" no son paradas (criterio de bigcode-evaluation-harness).
PARADAS = {
    "humaneval": ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\nassert ", "\n#", '\n"""'],
    "mbpp": ["\nclass ", "\nif __name__", "\nprint(", "\nassert ", '\n"""', "\n```"],
}
LIMITE_MEMORIA_B = 2 * 1024 ** 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluación de calidad (pass@1) en HumanEval y MBPP.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--datasets", nargs="+", choices=["humaneval", "mbpp"], default=["humaneval", "mbpp"])
    parser.add_argument("--limit", type=int, default=None, help="Máximo de problemas por conjunto.")
    parser.add_argument("--max-new-bytes", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=10.0, help="Segundos por ejecución de pruebas.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1, help="Iteraciones de calentamiento (mínimo 1).")
    parser.add_argument("--qwen-cache", choices=["dynamic", "static"], default="dynamic")
    parser.add_argument("--qwen-attn", choices=["flash_attention_2", "sdpa", "eager"], default=None)
    parser.add_argument("--output", default=None, help="Ruta del JSON (por defecto, results/).")
    args = parser.parse_args()
    if args.warmup < 1:
        parser.error("--warmup debe ser al menos 1: el calentamiento es obligatorio.")
    return args


# ----------------------------------------------------------------------
# Problemas
# ----------------------------------------------------------------------


def cargar_jsonl(nombre: str) -> list[dict]:
    ruta = DATOS / nombre
    if not ruta.exists():
        sys.exit(f"Falta {ruta}. Ejecutar antes scripts/descargar_datasets.py.")
    with open(ruta, encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


def problemas_humaneval() -> list[dict]:
    """Cada problema aporta el prompt (firma y docstring) y el programa de prueba."""
    return [
        {
            "id": p["task_id"],
            "prompt": p["prompt"],
            "prueba": lambda codigo, p=p: f"{p['prompt']}{codigo}\n\n{p['test']}\n\ncheck({p['entry_point']})\n",
        }
        for p in cargar_jsonl("HumanEval.jsonl")
    ]


def problemas_mbpp() -> list[dict]:
    """Partición de prueba habitual (task_id 11 a 510); el prompt incluye un test de ejemplo."""
    problemas = []
    for p in cargar_jsonl("mbpp.jsonl"):
        if not 11 <= p["task_id"] <= 510:
            continue
        prompt = f'"""\n{p["text"]}\n{p["test_list"][0]}\n"""\n'
        pruebas = "\n".join(p["test_list"])
        preludio = "\n".join(p.get("test_setup_code", "").splitlines())
        problemas.append({
            "id": f"MBPP/{p['task_id']}",
            "prompt": prompt,
            "prueba": lambda codigo, pre=preludio, t=pruebas: f"{pre}\n{codigo}\n\n{t}\n",
        })
    return problemas


# ----------------------------------------------------------------------
# Ejecución aislada
# ----------------------------------------------------------------------


def _limitar_recursos() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (LIMITE_MEMORIA_B, LIMITE_MEMORIA_B))


def recortar(completado: str, paradas: list[str]) -> str:
    """Corta la salida en la primera cadena de parada, como hace el protocolo habitual."""
    corte = len(completado)
    for parada in paradas:
        pos = completado.find(parada)
        if pos != -1:
            corte = min(corte, pos)
    return completado[:corte]


def ejecutar_prueba(programa: str, timeout: float) -> tuple[bool, str]:
    """Ejecuta el programa en un subproceso y devuelve (aprobado, motivo)."""
    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp) / "solucion.py"
        ruta.write_text(programa, encoding="utf-8")
        try:
            r = subprocess.run(
                [sys.executable, "-I", str(ruta)], cwd=tmp, capture_output=True, text=True,
                timeout=timeout, stdin=subprocess.DEVNULL, preexec_fn=_limitar_recursos,
            )
        except subprocess.TimeoutExpired:
            return False, "tiempo_agotado"
    if r.returncode == 0:
        return True, "aprobado"
    ultima = (r.stderr.strip().splitlines() or ["error"])[-1]
    return False, ultima[:200]


# ----------------------------------------------------------------------
# Evaluación
# ----------------------------------------------------------------------


def evaluar(wrapper, problemas: list[dict], paradas: list[str], args: argparse.Namespace) -> dict:
    config = GenerationConfig(
        max_new_bytes=args.max_new_bytes, temperature=0.0, ignore_eos=False,
        seed=args.seed, measure_time=True, stop_sequences=paradas,
    )
    metrics.set_seed(args.seed)
    metrics.warmup(wrapper, problemas[0]["prompt"], config, args.warmup)

    registros, aprobados = [], 0
    bytes_generados, tiempo_decodificacion = 0, 0.0
    for i, problema in enumerate(problemas, 1):
        resultado = wrapper.generate(problema["prompt"], config)
        codigo = recortar(resultado.text, paradas)
        ok, motivo = ejecutar_prueba(problema["prueba"](codigo), args.timeout)
        aprobados += ok
        bytes_generados += resultado.n_new_bytes
        tiempo_decodificacion += resultado.decode_time_s or 0.0
        registros.append({"id": problema["id"], "aprobado": ok, "motivo": motivo,
                          "n_new_bytes": resultado.n_new_bytes, "codigo": codigo})
        print(f"  [{i}/{len(problemas)}] {problema['id']}: {'OK' if ok else motivo}", flush=True)

    return {
        "n_problemas": len(problemas),
        "n_aprobados": aprobados,
        "pass_at_1": aprobados / len(problemas),
        "bytes_generados": bytes_generados,
        "problemas": registros,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("Se requiere una GPU CUDA para ejecutar el benchmark.")

    device = "cuda"
    dtype = metrics.default_dtype()
    conjuntos = {"humaneval": problemas_humaneval, "mbpp": problemas_mbpp}
    payload = {
        "benchmark": "quality",
        "environment": metrics.collect_environment(device),
        "config": {**vars(args), "dtype": str(dtype), "batch_size": 1, "decoding": "greedy",
                   "metric": "pass@1", "stop_sequences": PARADAS},
        "results": [],
    }
    output = args.output or metrics.default_output_path("quality")

    for spec in args.models:
        print(f"Cargando {spec}...", flush=True)
        metrics.release_memory(device)
        wrapper = metrics.build_wrapper(
            spec, device=device, dtype=dtype, track_boundaries=False,
            qwen_attn=args.qwen_attn, qwen_cache=args.qwen_cache,
        )
        for nombre in args.datasets:
            problemas = conjuntos[nombre]()[: args.limit]
            print(f"{spec} sobre {nombre} ({len(problemas)} problemas)", flush=True)
            entrada = {"model": spec, "dataset": nombre, **evaluar(wrapper, problemas, PARADAS[nombre], args)}
            payload["results"].append(entrada)
            metrics.save_results(output, payload)
        del wrapper
        metrics.release_memory(device)

    print()
    print(metrics.format_table(
        ["modelo", "conjunto", "problemas", "aprobados", "pass@1"],
        [[r["model"], r["dataset"], r["n_problemas"], r["n_aprobados"], f"{r['pass_at_1']:.3f}"]
         for r in payload["results"]],
    ))
    print(f"\nResultados guardados en {output}")


if __name__ == "__main__":
    main()
