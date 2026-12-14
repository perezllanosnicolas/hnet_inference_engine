"""Panel de progreso en terminal para una ejecución de ``scripts/ejecutar_suite.sh``.

Lee el log de la suite (``suite.log`` o ``suite_calidad.log`` del directorio de resultados)
y el perfil correspondiente, y redibuja periódicamente el avance de cada etapa, el pass@1
parcial por modelo y conjunto, una estimación del tiempo restante y el estado de la GPU.
Solo lee archivos y consulta ``nvidia-smi``: no interfiere con la ejecución.

Uso:
    .venv/bin/python scripts/progreso_suite.py [directorio] [--intervalo 5] [--una-vez]

Sin directorio, se toma el ``results/suite_*`` modificado más recientemente.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ETAPAS_POR_DEFECTO = ["datos", "velocidad", "memoria", "calidad", "pareto"]
FICHERO_DE_ETAPA = {"throughput.json": "velocidad", "memory_peak.json": "memoria", "quality.json": "calidad"}
TAMANO_CONJUNTO = {"humaneval": 164, "mbpp": 500}

VERDE, AMARILLO, ROJO, GRIS, NEGRITA, FIN = "\033[32m", "\033[33m", "\033[31m", "\033[90m", "\033[1m", "\033[0m"

RE_CABECERA = re.compile(r"^Perfil: (\w+)\.(?: Etapas: ([\w ]+)\.)?")
RE_CARGANDO = re.compile(r"^Cargando (\S+)\.\.\.")
RE_VELOCIDAD = re.compile(r"^  prompt de \d+ B: calentamiento")
RE_MEMORIA = re.compile(r"^  prompt de \d+ B, generación de")
RE_CONJUNTO = re.compile(r"^(\S+) sobre (\w+) \((\d+) problemas\)")
RE_PROBLEMA = re.compile(r"^  \[(\d+)/(\d+)\] (\S+): (.*)$")
RE_GUARDADO = re.compile(r"^Resultados guardados en (\S+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Panel de progreso de la suite de evaluación.")
    parser.add_argument("directorio", nargs="?", default=None, help="Directorio results/suite_*.")
    parser.add_argument("--intervalo", type=float, default=5.0, help="Segundos entre actualizaciones.")
    parser.add_argument("--una-vez", action="store_true", help="Dibuja el panel una vez y termina.")
    return parser.parse_args()


def directorio_reciente() -> Path:
    candidatos = sorted((ROOT / "results").glob("suite_*"), key=lambda p: p.stat().st_mtime)
    if not candidatos:
        sys.exit("No hay ningún directorio results/suite_*.")
    return candidatos[-1]


def leer_perfil(perfil: str) -> dict[str, str]:
    """Lee las variables KEY="valor" del perfil de la suite."""
    valores = {}
    ruta = ROOT / "configs" / "benchmarks" / f"perfil_{perfil}.env"
    if ruta.exists():
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            m = re.match(r'^(\w+)="?([^"]*)"?\s*$', linea.strip())
            if m:
                valores[m.group(1)] = m.group(2)
    return valores


def log_de(directorio: Path) -> Path | None:
    logs = [p for p in (directorio / "suite.log", directorio / "suite_calidad.log") if p.exists()]
    return max(logs, key=lambda p: p.stat().st_mtime) if logs else None


def analizar(directorio: Path) -> dict:
    """Extrae del log el estado de cada etapa."""
    log = log_de(directorio)
    lineas = log.read_text(encoding="utf-8", errors="replace").splitlines() if log else []
    estado = {
        "log": log, "perfil": "portatil", "etapas": list(ETAPAS_POR_DEFECTO), "terminada": False,
        "hechas": set(), "actual": None, "modelo": None,
        "velocidad": 0, "memoria": 0, "calidad": {}, "orden_calidad": [], "ultimos": [],
        "errores": [],
    }
    for linea in lineas:
        if m := RE_CABECERA.match(linea):
            estado["perfil"] = m.group(1)
            if m.group(2):
                estado["etapas"] = m.group(2).split()
            pendientes = [e for e in estado["etapas"] if e != "datos"]
            estado["actual"] = pendientes[0] if pendientes else None
        elif m := RE_CARGANDO.match(linea):
            estado["modelo"] = m.group(1)
        elif RE_VELOCIDAD.match(linea):
            estado["velocidad"] += 1
        elif RE_MEMORIA.match(linea):
            estado["memoria"] += 1
        elif m := RE_CONJUNTO.match(linea):
            clave = (m.group(1), m.group(2))
            estado["calidad"][clave] = {"hechos": 0, "total": int(m.group(3)), "aprobados": 0}
            estado["orden_calidad"].append(clave)
        elif (m := RE_PROBLEMA.match(linea)) and estado["orden_calidad"]:
            datos = estado["calidad"][estado["orden_calidad"][-1]]
            datos["hechos"] = int(m.group(1))
            datos["aprobados"] += m.group(4) == "OK"
            estado["ultimos"].append((m.group(3), m.group(4)))
        elif m := RE_GUARDADO.match(linea):
            etapa = FICHERO_DE_ETAPA.get(Path(m.group(1)).name)
            if etapa:
                estado["hechas"].add(etapa)
                resto = [e for e in estado["etapas"] if e not in ("datos", *estado["hechas"])]
                estado["actual"] = resto[0] if resto else None
        elif linea.startswith("Salidas en ") and linea.rstrip().endswith("pareto"):
            estado["hechas"].add("pareto")
        elif linea.startswith("Suite terminada"):
            estado["terminada"] = True
        elif linea.startswith("Traceback") or "Error" in linea.split(":")[0]:
            estado["errores"].append(linea)
    estado["ultimos"] = estado["ultimos"][-6:]
    return estado


def barra(fraccion: float, ancho: int, color: str) -> str:
    fraccion = max(0.0, min(1.0, fraccion))
    llenos = int(round(fraccion * ancho))
    return f"{color}{'█' * llenos}{GRIS}{'░' * (ancho - llenos)}{FIN}"


def duracion(segundos: float) -> str:
    segundos = int(max(0, segundos))
    h, resto = divmod(segundos, 3600)
    m, s = divmod(resto, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


def estado_gpu() -> str:
    try:
        salida = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()[0]
        nombre, uso, usada, total, temp, potencia = [c.strip() for c in salida.split(",")]
        return (f"{nombre}: uso {uso} %, memoria {int(usada)} / {int(total)} MiB, "
                f"{temp} °C, {potencia} W")
    except Exception:  # noqa: BLE001
        return "nvidia-smi no disponible"


def proceso_activo() -> bool:
    resultado = subprocess.run(["pgrep", "-f", "ejecutar_suite.sh"], capture_output=True)
    return resultado.returncode == 0


def dibujar(directorio: Path) -> str:
    estado = analizar(directorio)
    perfil = leer_perfil(estado["perfil"])
    modelos = perfil.get("MODELOS", "").split()
    prompts = perfil.get("PROMPT_BYTES", "").split()
    conjuntos = perfil.get("CONJUNTOS_CALIDAD", "humaneval mbpp").split()
    limite = int(perfil.get("LIMITE_PROBLEMAS", "0") or 0)
    ancho_barra = max(20, min(50, shutil.get_terminal_size((100, 30)).columns - 50))
    ahora = time.time()
    entorno = directorio / "entorno.txt"
    inicio = entorno.stat().st_mtime if entorno.exists() else ahora
    activo = proceso_activo()

    lineas = [f"{NEGRITA}Suite de evaluación{FIN}  {directorio.relative_to(ROOT)}",
              f"Perfil {estado['perfil']} · {len(modelos)} modelos · transcurrido {duracion(ahora - inicio)}"
              f" · {time.strftime('%H:%M:%S')}", ""]

    def fila(nombre: str, hechos: int, total: int, detalle: str = "") -> None:
        if nombre in estado["hechas"] or estado["terminada"] and nombre in estado["etapas"]:
            color, marca, hechos = VERDE, "hecha    ", total
        elif nombre == estado["actual"]:
            color, marca = AMARILLO, "en curso "
        elif nombre not in estado["etapas"]:
            color, marca = GRIS, "omitida  "
        else:
            color, marca = GRIS, "pendiente"
        fr = hechos / total if total else (1.0 if color == VERDE else 0.0)
        cuenta = f"{hechos}/{total}" if total else ""
        lineas.append(f"  {nombre:<10} {color}{marca}{FIN} {barra(fr, ancho_barra, color)} {cuenta:>9} {detalle}")

    total_cfg = len(modelos) * len(prompts)
    actual_vel = estado["actual"] == "velocidad"
    actual_mem = estado["actual"] == "memoria"
    fila("velocidad", max(0, estado["velocidad"] - actual_vel), total_cfg,
         estado["modelo"] if actual_vel else "")
    fila("memoria", max(0, estado["memoria"] - actual_mem), total_cfg,
         estado["modelo"] if actual_mem else "")

    tam = {c: min(limite, TAMANO_CONJUNTO.get(c, limite)) if limite else TAMANO_CONJUNTO.get(c, 0)
           for c in conjuntos}
    total_cal = sum(tam.values()) * len(modelos)
    hechos_cal = sum(d["hechos"] for d in estado["calidad"].values())
    detalle_cal = ""
    if estado["actual"] == "calidad" and hechos_cal:
        marca_memoria = directorio / "memory_peak.json"
        t0 = marca_memoria.stat().st_mtime if marca_memoria.exists() and marca_memoria.stat().st_mtime >= inicio else inicio
        ritmo = (ahora - t0) / hechos_cal
        detalle_cal = f"{ritmo:.1f} s/problema · quedan ~{duracion(ritmo * (total_cal - hechos_cal))}"
    fila("calidad", hechos_cal, total_cal, detalle_cal)
    fila("pareto", 0, 0)

    lineas += ["", f"{NEGRITA}Calidad (pass@1 parcial){FIN}"]
    for modelo in modelos:
        for conjunto in conjuntos:
            d = estado["calidad"].get((modelo, conjunto))
            total = d["total"] if d else tam[conjunto]
            if d is None:
                lineas.append(f"  {modelo:<20} {conjunto:<9} {barra(0, ancho_barra // 2, GRIS)} {GRIS}pendiente{FIN}")
                continue
            completo = d["hechos"] >= total
            color = VERDE if completo else AMARILLO
            p1 = d["aprobados"] / d["hechos"] if d["hechos"] else 0.0
            lineas.append(f"  {modelo:<20} {conjunto:<9} {barra(d['hechos'] / total, ancho_barra // 2, color)} "
                          f"{d['hechos']:>3}/{total:<3}  aprobados {d['aprobados']:>3}  pass@1 {p1:.3f}")

    if estado["ultimos"] and estado["actual"] == "calidad":
        lineas += ["", f"{NEGRITA}Últimos problemas{FIN}"]
        for ident, motivo in estado["ultimos"]:
            color = VERDE if motivo == "OK" else ROJO
            lineas.append(f"  {ident:<16} {color}{motivo[:70]}{FIN}")

    lineas += ["", f"{NEGRITA}GPU{FIN}  {estado_gpu()}"]
    if estado["terminada"]:
        lineas.append(f"{VERDE}{NEGRITA}Suite terminada.{FIN} Resultados en {directorio.relative_to(ROOT)}")
    elif not activo:
        lineas.append(f"{ROJO}{NEGRITA}La suite no está en ejecución y no ha terminado: revisar el log.{FIN}")
    for error in estado["errores"][-3:]:
        lineas.append(f"{ROJO}{error[:110]}{FIN}")
    return "\n".join(lineas)


def main() -> None:
    args = parse_args()
    directorio = Path(args.directorio).resolve() if args.directorio else directorio_reciente()
    if args.una_vez:
        print(dibujar(directorio))
        return
    try:
        while True:
            panel = dibujar(directorio)
            sys.stdout.write("\033[H\033[2J" + panel + f"\n\n{GRIS}Ctrl+C para cerrar el panel (la suite continúa).{FIN}\n")
            sys.stdout.flush()
            time.sleep(args.intervalo)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
