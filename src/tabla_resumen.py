#!/usr/bin/env python
"""
Genera una tabla HTML con F1 Macro (media ± std) para todos los modelos,
ventanas y diagnósticos encontrados en la carpeta de resultados.

Uso:
    python src/tabla_resumen.py
    python src/tabla_resumen.py --dx ansiedad
    python src/tabla_resumen.py --salida mi_tabla.html
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg


METRICAS = ["f1_macro", "accuracy", "precision_macro", "recall_macro", "auc_macro"]

ORDEN_MODELOS = [
    "mobilenet", "vgg19", "resnet50", "efficientnet",
    "wav2vec2_base", "wav2vec2_xlsr",
]

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#f4f6fb;color:#222;padding:32px 24px}
h1{font-size:1.6rem;color:#1a237e;margin-bottom:6px}
h2{font-size:1.1rem;color:#283593;margin:28px 0 10px;border-left:4px solid #3949ab;padding-left:10px}
.subtitle{color:#666;font-size:.88rem;margin-bottom:24px}
table{width:100%;border-collapse:collapse;background:white;border-radius:8px;
      overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,.08);margin-bottom:32px}
th{background:#3949ab;color:white;padding:9px 14px;font-size:.82rem;text-align:center;white-space:nowrap}
th.left{text-align:left}
td{padding:8px 14px;font-size:.83rem;border-bottom:1px solid #eee;text-align:center}
td.left{text-align:left;font-weight:500}
tr:last-child td{border-bottom:none}
tr:hover td{background:#f0f4ff}
.best{font-weight:700;color:#1a237e}
.footer{text-align:center;color:#aaa;font-size:.75rem;margin-top:24px}
@page{size:A4 landscape;margin:1.5cm}
@media print{
  body{background:white;padding:0}
  table{box-shadow:none;font-size:.72rem}
  th{padding:6px 8px;font-size:.72rem}
  td{padding:5px 8px;font-size:.72rem}
  tr:hover td{background:none}
}
"""


def leer_csv(ruta):
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def vals_metrica(rows, col):
    return [float(r[col]) for r in rows if r.get(col, "nan") not in ("nan", "")]


def semaforo(v):
    if np.isnan(v):   return "#f0f0f0"
    if v >= 0.75:     return "#c8f7c5"
    if v >= 0.60:     return "#fef9c3"
    return "#fcd5d5"


def recopilar(dx_filter=None):
    filas = []
    base  = cfg.RUTA_RESULTADOS

    if not base.exists():
        return filas

    for dx_dir in sorted(base.iterdir()):
        if not dx_dir.is_dir():
            continue
        dx = dx_dir.name
        if dx_filter and dx != dx_filter:
            continue

        for modelo_dir in sorted(dx_dir.iterdir()):
            if not modelo_dir.is_dir():
                continue

            csvs = list(modelo_dir.glob("*.csv"))
            csvs = [c for c in csvs if c.stem != "oof_predictions"]
            if not csvs:
                continue

            ruta_csv = csvs[0]
            try:
                rows = leer_csv(ruta_csv)
            except Exception:
                continue
            if not rows:
                continue

            nombre = ruta_csv.stem
            partes = nombre.rsplit("_", 1)
            window = partes[-1].replace("s", "") if len(partes) > 1 else "?"
            model  = partes[0] if len(partes) > 1 else nombre

            metricas = {}
            for col in METRICAS:
                vals = vals_metrica(rows, col)
                metricas[col] = (np.mean(vals), np.std(vals), len(vals)) if vals else (float("nan"), float("nan"), 0)

            dur_vals = [float(r["duration_sec"]) for r in rows if r.get("duration_sec", "")]
            dur_total_min = round(sum(dur_vals) / 60, 1) if dur_vals else float("nan")

            filas.append({
                "dx":      dx,
                "model":   model,
                "window":  int(window) if window.isdigit() else window,
                "folds":       metricas["f1_macro"][2],
                "total":       cfg.N_SPLITS * cfg.N_REPEATS,
                "dur_total_min": dur_total_min,
                **{f"{col}_mean": metricas[col][0] for col in METRICAS},
                **{f"{col}_std":  metricas[col][1] for col in METRICAS},
            })

    return filas


def orden_modelo(m):
    try:
        return ORDEN_MODELOS.index(m)
    except ValueError:
        return 99


def tabla_dx(filas, dx):
    filas_dx = sorted(
        [f for f in filas if f["dx"] == dx],
        key=lambda x: (orden_modelo(x["model"]), x["window"])
    )
    if not filas_dx:
        return ""

    mejor_f1 = max(f["f1_macro_mean"] for f in filas_dx if not np.isnan(f["f1_macro_mean"]))

    encabezados = ["Modelo", "Ventana", "Folds", "Tiempo total", "F1 Macro", "Accuracy", "Precision", "Recall", "AUC"]
    ths = "".join(f'<th{"" if i else " class=left"}>{h}</th>' for i, h in enumerate(encabezados))

    filas_html = ""
    for f in filas_dx:
        f1_mean = f["f1_macro_mean"]
        f1_std  = f["f1_macro_std"]
        es_mejor = not np.isnan(f1_mean) and abs(f1_mean - mejor_f1) < 1e-9

        def celda(mean, std):
            if np.isnan(mean):
                return f'<td style="background:#f0f0f0">—</td>'
            return f'<td style="background:{semaforo(mean)}">{mean:.3f} ± {std:.3f}</td>'

        folds_str = f'{f["folds"]}/{f["total"]}'
        dur = f'{f["dur_total_min"]} min' if not np.isnan(f["dur_total_min"]) else "—"
        cls_mejor = ' class="best"' if es_mejor else ""
        filas_html += (
            f'<tr>'
            f'<td class="left"{cls_mejor}>{f["model"]}</td>'
            f'<td>{f["window"]}s</td>'
            f'<td>{folds_str}</td>'
            f'<td>{dur}</td>'
            f'{celda(f1_mean, f1_std)}'
            f'{celda(f["accuracy_mean"], f["accuracy_std"])}'
            f'{celda(f["precision_macro_mean"], f["precision_macro_std"])}'
            f'{celda(f["recall_macro_mean"], f["recall_macro_std"])}'
            f'{celda(f["auc_macro_mean"], f["auc_macro_std"])}'
            f'</tr>\n'
        )

    return f"<table><thead><tr>{ths}</tr></thead><tbody>{filas_html}</tbody></table>"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dx",     choices=list(cfg.DX_CARPETAS), help="Filtrar por diagnóstico")
    parser.add_argument("--salida", help="Ruta HTML de salida (default: resultados/tabla_resumen.html)")
    args = parser.parse_args()

    filas = recopilar(args.dx)
    if not filas:
        raise SystemExit("No se encontraron resultados en la carpeta de resultados.")

    dxs = sorted(set(f["dx"] for f in filas))

    secciones = ""
    for dx in dxs:
        secciones += f"<h2>{dx.capitalize()}</h2>\n"
        secciones += tabla_dx(filas, dx)

    html = f"""<!DOCTYPE html>
<html lang="es">
<head><meta charset="UTF-8"><title>Tabla Resumen</title><style>{CSS}</style></head>
<body>
  <h1>Tabla Resumen — Todos los Modelos</h1>
  <p class="subtitle">Media ± std sobre {cfg.N_SPLITS}×{cfg.N_REPEATS} folds ·
     Verde ≥0.75 · Amarillo ≥0.60 · Rojo &lt;0.60 · <b>Negrita</b> = mejor F1 por diagnóstico</p>
  {secciones}
  <div class="footer">Generado con tabla_resumen.py &nbsp;|&nbsp; {datetime.now().strftime("%Y-%m-%d %H:%M")}</div>
</body></html>"""

    ruta_out = Path(args.salida) if args.salida else cfg.RUTA_RESULTADOS / "tabla_resumen.html"
    ruta_out.parent.mkdir(parents=True, exist_ok=True)
    ruta_out.write_text(html, encoding="utf-8")
    print(f"Tabla guardada: {ruta_out.resolve()}")


if __name__ == "__main__":
    main()
