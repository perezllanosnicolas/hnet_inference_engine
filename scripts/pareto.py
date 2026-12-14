"""
Frontera de Pareto de las implementaciones evaluadas (velocidad, espacio y calidad).

Combina los JSON de ``eval_throughput.py``, ``eval_memory_peak.py`` y
``eval_quality.py``. Cada implementación (modelo más variante de configuración)
se resume en tres objetivos:

- velocidad: mediana de bytes/s de decodificación (maximizar);
- espacio: pico de memoria de la generación en MiB (minimizar), con
  ``max_memory_allocated`` (memoria realmente utilizada) o
  ``max_memory_reserved`` (memoria retenida por el proceso);
- calidad: pass@1 medio de los conjuntos evaluados (maximizar).

Una implementación pertenece a la frontera si ninguna otra es al menos tan buena
en los tres objetivos y estrictamente mejor en alguno. Si falta algún JSON, el
objetivo correspondiente se omite y la dominancia se calcula con los restantes.

Salidas (en ``--salida``): ``pareto.json``, ``pareto.csv``, ``pareto_tabla.tex``
(tabla para la memoria) y un SVG por cada par de objetivos.

Ejemplo:
    .venv/bin/python scripts/pareto.py \\
        --throughput results/throughput_*.json --memoria results/memory_peak_*.json \\
        --calidad results/quality_*.json --prompt-bytes 1024 --gen-bytes 256
"""

import argparse
import csv
import json
import os
from itertools import combinations
from xml.sax.saxutils import escape

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# nombre -> (etiqueta del eje, True si se maximiza)
OBJETIVOS = {
    "velocidad": ("Decodificación (bytes/s)", True),
    "memoria": ("Pico de memoria (MiB)", False),
    "calidad": ("pass@1", True),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frontera de Pareto de velocidad, espacio y calidad.")
    parser.add_argument("--throughput", nargs="*", default=[])
    parser.add_argument("--memoria", nargs="*", default=[])
    parser.add_argument("--calidad", nargs="*", default=[])
    parser.add_argument("--prompt-bytes", type=int, default=1024, help="Longitud de prompt de velocidad y memoria.")
    parser.add_argument("--gen-bytes", type=int, default=256)
    parser.add_argument("--memoria-metrica", choices=["allocated", "reserved"], default="allocated")
    parser.add_argument("--salida", default=os.path.join(ROOT, "docs", "pareto"))
    args = parser.parse_args()
    if not (args.throughput or args.memoria or args.calidad):
        parser.error("Se necesita al menos un JSON de resultados.")
    return args


def etiqueta(modelo: str, config: dict) -> str:
    """Identifica la implementación: el modelo más la variante de caché o de atención de Qwen."""
    if modelo.lower().startswith("hnet"):
        return modelo
    partes = []
    if config.get("qwen_cache", "dynamic") != "dynamic":
        partes.append(f"cache {config['qwen_cache']}")
    if config.get("qwen_attn"):
        partes.append(config["qwen_attn"])
    return f"{modelo} [{', '.join(partes)}]" if partes else modelo


def cargar(ruta: str) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def extraer(args: argparse.Namespace) -> dict[str, dict[str, float]]:
    """Devuelve ``{implementacion: {objetivo: valor}}``; si hay varios JSON, prevalece el último."""
    datos: dict[str, dict[str, float]] = {}

    for ruta in args.throughput:
        payload = cargar(ruta)
        for r in payload["results"]:
            if r["prompt_bytes"] != args.prompt_bytes:
                continue
            mediana = r["summary"]["decode_bytes_per_s"]["median"]
            datos.setdefault(etiqueta(r["model"], payload["config"]), {})["velocidad"] = mediana

    clave = f"peak_{args.memoria_metrica}_mib"
    for ruta in args.memoria:
        payload = cargar(ruta)
        for modelo in payload["results"]:
            for c in modelo["configs"]:
                if c["prompt_bytes"] == args.prompt_bytes and c["gen_bytes"] == args.gen_bytes:
                    datos.setdefault(etiqueta(modelo["model"], payload["config"]), {})["memoria"] = c["generate"][clave]

    for ruta in args.calidad:
        payload = cargar(ruta)
        por_modelo: dict[str, list[float]] = {}
        for r in payload["results"]:
            por_modelo.setdefault(etiqueta(r["model"], payload["config"]), []).append(r["pass_at_1"])
        for nombre, valores in por_modelo.items():
            datos.setdefault(nombre, {})["calidad"] = sum(valores) / len(valores)
    return datos


def domina(a: dict, b: dict, objetivos: list[str]) -> bool:
    """``a`` domina a ``b``: no peor en ningún objetivo y estrictamente mejor en alguno."""
    mejor = False
    for o in objetivos:
        maximizar = OBJETIVOS[o][1]
        va, vb = (a[o], b[o]) if maximizar else (-a[o], -b[o])
        if va < vb:
            return False
        if va > vb:
            mejor = True
    return mejor


def frontera(datos: dict, objetivos: list[str]) -> dict[str, list[str]]:
    """Devuelve, por implementación, la lista de implementaciones que la dominan."""
    completas = {n: v for n, v in datos.items() if all(o in v for o in objetivos)}
    return {n: [m for m, w in completas.items() if m != n and domina(w, v, objetivos)]
            for n, v in completas.items()}


def dispersion_svg(ruta: str, datos: dict, dominadores: dict, ox: str, oy: str) -> None:
    """Diagrama de dispersión de dos objetivos con la frontera resaltada y unida por una línea."""
    ancho, alto, izq, der, arriba, abajo = 720, 440, 80, 30, 50, 60
    puntos = {n: (datos[n][ox], datos[n][oy]) for n in dominadores}
    xs, ys = [p[0] for p in puntos.values()], [p[1] for p in puntos.values()]

    def escala(valores, tam, invertir):
        lo, hi = min(valores), max(valores)
        margen = (hi - lo) * 0.1 or abs(hi) * 0.1 or 1.0
        lo, hi = lo - margen, hi + margen
        return lambda v: (tam - (v - lo) / (hi - lo) * tam) if invertir else (v - lo) / (hi - lo) * tam

    fx = escala(xs, ancho - izq - der, False)
    fy = escala(ys, alto - arriba - abajo, True)
    sx = lambda v: izq + fx(v)  # noqa: E731
    sy = lambda v: arriba + fy(v)  # noqa: E731
    # Línea de la frontera, ordenada por el primer objetivo
    optimos = sorted((n for n, d in dominadores.items() if not d), key=lambda n: puntos[n][0])

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {ancho} {alto}" font-family="sans-serif" font-size="12">',
         f'<rect width="{ancho}" height="{alto}" fill="#ffffff"/>',
         f'<text x="{ancho / 2}" y="28" text-anchor="middle" font-size="15" font-weight="bold">'
         f'{escape(OBJETIVOS[oy][0])} frente a {escape(OBJETIVOS[ox][0])}</text>',
         f'<rect x="{izq}" y="{arriba}" width="{ancho - izq - der}" height="{alto - arriba - abajo}" fill="none" stroke="#999"/>',
         f'<text x="{(izq + ancho - der) / 2}" y="{alto - 15}" text-anchor="middle">{escape(OBJETIVOS[ox][0])}</text>',
         f'<text x="18" y="{(arriba + alto - abajo) / 2}" text-anchor="middle" '
         f'transform="rotate(-90 18 {(arriba + alto - abajo) / 2})">{escape(OBJETIVOS[oy][0])}</text>']
    if len(optimos) > 1:
        trazo = " ".join(f"{sx(puntos[n][0]):.1f},{sy(puntos[n][1]):.1f}" for n in optimos)
        o.append(f'<polyline points="{trazo}" fill="none" stroke="#2a6fb0" stroke-dasharray="5 4"/>')
    for n, (x, y) in puntos.items():
        color = "#2a6fb0" if not dominadores[n] else "#b0413e"
        o.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="6" fill="{color}"/>')
        o.append(f'<text x="{sx(x) + 9:.1f}" y="{sy(y) + 4:.1f}">{escape(n)}</text>')
    o.append(f'<text x="{izq + 8}" y="{arriba + 16}" fill="#2a6fb0">Azul: no dominada (frontera)</text>')
    o.append(f'<text x="{izq + 8}" y="{arriba + 32}" fill="#b0413e">Rojo: dominada</text>')
    o.append("</svg>")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(o))


def tabla_latex(datos: dict, dominadores: dict, objetivos: list[str]) -> str:
    cabecera = {"velocidad": "Velocidad (B/s)", "memoria": "Memoria (MiB)", "calidad": "pass@1"}
    formato = {"velocidad": "{:.1f}", "memoria": "{:.0f}", "calidad": "{:.3f}"}
    lineas = [r"\begin{tabular}{l" + "r" * len(objetivos) + "c}", r"\hline",
              "Implementaci\\'on & " + " & ".join(cabecera[o] for o in objetivos) + r" & Pareto \\", r"\hline"]
    for n in dominadores:
        celdas = " & ".join(formato[o].format(datos[n][o]) for o in objetivos)
        marca = "S\\'i" if not dominadores[n] else "No"
        lineas.append(f"{n.replace('_', chr(92) + '_')} & {celdas} & {marca} \\\\")
    lineas += [r"\hline", r"\end{tabular}"]
    return "\n".join(lineas) + "\n"


def main() -> None:
    args = parse_args()
    datos = extraer(args)
    objetivos = [o for o in OBJETIVOS if sum(o in v for v in datos.values()) >= 2]
    if len(objetivos) < 2:
        raise SystemExit("Se necesitan al menos dos objetivos con datos de varias implementaciones.")
    dominadores = frontera(datos, objetivos)
    if not dominadores:
        raise SystemExit(f"Ninguna implementación tiene todos los objetivos {objetivos}.")

    os.makedirs(args.salida, exist_ok=True)
    resumen = [{"implementacion": n, **{o: datos[n][o] for o in objetivos},
                "en_frontera": not d, "dominada_por": d} for n, d in dominadores.items()]
    with open(os.path.join(args.salida, "pareto.json"), "w", encoding="utf-8") as f:
        json.dump({"objetivos": objetivos, "prompt_bytes": args.prompt_bytes, "gen_bytes": args.gen_bytes,
                   "memoria_metrica": args.memoria_metrica, "implementaciones": resumen}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.salida, "pareto.csv"), "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(["implementacion", *objetivos, "en_frontera"])
        for r in resumen:
            escritor.writerow([r["implementacion"], *[r[o] for o in objetivos], r["en_frontera"]])
    with open(os.path.join(args.salida, "pareto_tabla.tex"), "w", encoding="utf-8") as f:
        f.write(tabla_latex(datos, dominadores, objetivos))
    for ox, oy in combinations(objetivos, 2):
        dispersion_svg(os.path.join(args.salida, f"pareto_{ox}_{oy}.svg"), datos, dominadores, ox, oy)

    print(f"Objetivos: {', '.join(objetivos)}")
    for r in resumen:
        estado = "frontera" if r["en_frontera"] else f"dominada por {', '.join(r['dominada_por'])}"
        valores = ", ".join(f"{o}={r[o]:.3f}" for o in objetivos)
        print(f"  {r['implementacion']}: {valores} -> {estado}")
    print(f"Salidas en {args.salida}")


if __name__ == "__main__":
    main()
