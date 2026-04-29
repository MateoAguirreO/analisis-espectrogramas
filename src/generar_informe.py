#!/usr/bin/env python
"""
Genera un informe HTML por modelo: métricas, boxplots, matriz de confusión y curva ROC.

Uso:
    python src/generar_informe.py --csv resultados/mobilenet_2s/mobilenet_2s.csv \
                                   --oof resultados/mobilenet_2s/oof_predictions.csv
    python src/generar_informe.py --csv ... --oof ... --abrir
"""

import argparse
import base64
import csv
import io
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc as sk_auc
from sklearn.preprocessing import label_binarize

sys.path.insert(0, str(Path(__file__).parent))
try:
    import config as cfg
except ImportError:
    raise SystemExit("Crea src/config.py con tus rutas.")

METRICAS_COLS  = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro"]
METRICAS_LABEL = ["Accuracy", "Precision Macro", "Recall Macro", "F1 Macro", "AUC Macro"]
COLORES        = ["#4e73df", "#1cc88a", "#f6c23e", "#e74a3b", "#36b9cc"]


def fig_a_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def leer_csv(ruta):
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def grafica_boxplots(rows):
    n = len(METRICAS_COLS)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    for ax, col, label, color in zip(axes, METRICAS_COLS, METRICAS_LABEL, COLORES):
        por_repeat = {}
        for r in rows:
            if col not in r or r[col] in ("nan", ""):
                continue
            v = float(r[col])
            if np.isnan(v):
                continue
            k = int(r["repeat"])
            por_repeat.setdefault(k, []).append(v)
        if not por_repeat or all(len(vs) == 0 for vs in por_repeat.values()):
            ax.set_visible(False)
            continue
        valores = [por_repeat[k] for k in sorted(por_repeat)]
        xlabels = [f"R{k+1}" for k in sorted(por_repeat)]
        bp = ax.boxplot(valores, labels=xlabels, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 2})
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        vals_all = [v for vs in valores for v in vs]
        ax.axhline(np.mean(vals_all), linestyle="--", color="gray", linewidth=1, alpha=0.7)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylim(max(0, min(vals_all) - 0.05), min(1.05, max(vals_all) + 0.05))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("Distribución de métricas por ronda", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig_a_b64(fig)


def grafica_confusion(y_true, y_pred, class_names):
    cm  = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Matriz de Confusión (OOF global)", fontsize=12, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    fig.tight_layout()
    return fig_a_b64(fig)


def grafica_roc(y_true, y_proba, class_names):
    n_clases    = len(class_names)
    y_bin       = label_binarize(y_true, classes=list(range(n_clases)))
    fig, ax     = plt.subplots(figsize=(6, 5))
    colores_roc = plt.cm.Set1(np.linspace(0, 0.8, n_clases))

    for i, (name, color) in enumerate(zip(class_names, colores_roc)):
        if y_bin.shape[1] == 1:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{name} (AUC={sk_auc(fpr, tpr):.3f})")

    all_fpr = np.unique(np.concatenate([
        roc_curve(y_bin[:, i], y_proba[:, i])[0]
        for i in range(n_clases) if y_bin.shape[1] > 1
    ]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_clases):
        if y_bin.shape[1] == 1:
            continue
        fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
    mean_tpr /= n_clases
    ax.plot(all_fpr, mean_tpr, color="black", linewidth=2.5, linestyle="--",
            label=f"Macro promedio (AUC={sk_auc(all_fpr, mean_tpr):.3f})")

    ax.plot([0, 1], [0, 1], "k:", linewidth=1)
    ax.set_xlabel("Tasa de Falsos Positivos", fontsize=10)
    ax.set_ylabel("Tasa de Verdaderos Positivos", fontsize=10)
    ax.set_title("Curvas ROC por clase (OOF global)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    fig.tight_layout()
    return fig_a_b64(fig)


def tabla_html(rows):
    cols_presentes = [c for c in METRICAS_COLS if c in (rows[0] if rows else {})]
    encabezados = ["Ronda", "Fold"] + [c.replace("_", " ").title() for c in cols_presentes]
    filas = ""
    for r in rows:
        repeat = int(r["repeat"]) + 1
        fold   = int(r["fold"])   + 1
        celdas = "".join(
            f'<td style="background:{_semaforo(float(r.get(c, 0)))}">{float(r.get(c, 0)):.4f}</td>'
            for c in cols_presentes
        )
        filas += f"<tr><td>{repeat}</td><td>{fold}</td>{celdas}</tr>\n"
    ths = "".join(f"<th>{h}</th>" for h in encabezados)
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{filas}</tbody></table>"


def _semaforo(v):
    if np.isnan(v):  return "#f0f0f0"
    if v >= 0.75:    return "#c8f7c5"
    if v >= 0.55:    return "#fef9c3"
    return "#fcd5d5"


CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#f4f6fb;color:#222}
.page{max-width:1100px;margin:0 auto;padding:32px 24px}
h1{font-size:1.9rem;color:#1a237e;margin-bottom:4px}
h2{font-size:1.2rem;color:#283593;margin:30px 0 12px;border-left:4px solid #3949ab;padding-left:10px}
.subtitle{color:#555;font-size:.95rem;margin-bottom:24px}
.cards{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:16px}
.card{background:white;border-radius:10px;padding:16px 20px;flex:1;min-width:140px;
      box-shadow:0 2px 8px rgba(0,0,0,.08);text-align:center}
.card .valor{font-size:1.9rem;font-weight:700;color:#1a237e}
.card .etiqueta{font-size:.78rem;color:#666;margin-top:4px}
.card .sub{font-size:.82rem;color:#888}
img.grafica{width:100%;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,.1);margin-bottom:20px}
.graficas-2{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:20px}
table{width:100%;border-collapse:collapse;background:white;border-radius:8px;
      overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,.08)}
th{background:#3949ab;color:white;padding:9px 12px;font-size:.85rem;text-align:center}
td{padding:7px 12px;text-align:center;font-size:.83rem;border-bottom:1px solid #eee}
tr:last-child td{border-bottom:none}
.footer{text-align:center;color:#aaa;font-size:.78rem;margin-top:40px}
.nota{background:#fff8e1;border-left:4px solid #f6c23e;padding:10px 14px;border-radius:6px;
      font-size:.82rem;color:#555;margin-top:8px;margin-bottom:4px}
@media print{body{background:white}.page{padding:0}}
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head><meta charset="UTF-8"><title>{titulo}</title><style>{css}</style></head>
<body><div class="page">
  <h1>{titulo}</h1>
  <p class="subtitle">{subtitulo}</p>

  <h2>Resumen de métricas (media ± std sobre {n_folds} folds)</h2>
  <div class="cards">{cards}</div>
  {nota_nan}

  <h2>Distribución de métricas por ronda (Boxplot)</h2>
  <img class="grafica" src="data:image/png;base64,{img_boxplots}">

  <h2>Análisis OOF global</h2>
  <div class="graficas-2">
    <div><img class="grafica" src="data:image/png;base64,{img_confusion}"></div>
    <div><img class="grafica" src="data:image/png;base64,{img_roc}"></div>
  </div>

  <h2>Tabla de resultados por fold</h2>
  {tabla}

  <div class="footer">Generado con generar_informe.py &nbsp;|&nbsp; {fecha}</div>
</div></body></html>"""


def _card(label, media, std, mn, mx):
    return (
        f'<div class="card">'
        f'<div class="valor">{media:.3f}</div>'
        f'<div class="etiqueta">{label}</div>'
        f'<div class="sub">±{std:.3f} &nbsp;|&nbsp; [{mn:.3f}–{mx:.3f}]</div>'
        f'</div>'
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",    required=True)
    parser.add_argument("--oof",    required=True)
    parser.add_argument("--salida", help="Ruta del HTML de salida")
    parser.add_argument("--abrir",  action="store_true")
    args = parser.parse_args()

    ruta_csv = Path(args.csv)
    ruta_oof = Path(args.oof)
    if not ruta_csv.exists():
        raise SystemExit(f"No se encuentra: {ruta_csv}")
    if not ruta_oof.exists():
        raise SystemExit(f"No se encuentra: {ruta_oof}")

    rows     = leer_csv(ruta_csv)
    rows_oof = leer_csv(ruta_oof)

    if not rows:
        raise SystemExit("El CSV de métricas está vacío.")

    window       = int(rows[0]["window_sec"])
    model_tag    = rows[0].get("model", "")
    nombre_model = ruta_csv.stem

    n_prob_cols = sum(1 for k in rows_oof[0] if k.startswith("proba_"))
    y_true_oof  = np.array([int(r["y_true"]) for r in rows_oof])
    y_proba_oof = np.array([[float(r[f"proba_{i}"]) for i in range(n_prob_cols)] for r in rows_oof])
    y_pred_oof  = y_proba_oof.argmax(axis=1)

    ruta_img_dur = cfg.RUTA_IMAGENES / f"{window}s"
    if ruta_img_dur.exists():
        class_names = sorted(d.name for d in ruta_img_dur.iterdir() if d.is_dir())
    else:
        class_names = [f"clase_{i}" for i in range(n_prob_cols)]

    cards_html = ""
    for col, label in zip(METRICAS_COLS, METRICAS_LABEL):
        if col not in rows[0]:
            continue
        vals = [float(r[col]) for r in rows if r[col] not in ("nan", "")]
        if not vals:
            continue
        cards_html += _card(label, np.mean(vals), np.std(vals), np.min(vals), np.max(vals))

    n_nan_auc = sum(1 for r in rows if r.get("auc_macro", "") in ("nan", ""))
    if n_nan_auc:
        nota_nan = (
            f'<p class="nota">⚠️ <b>AUC no disponible en {n_nan_auc} fold(s):</b> '
            f'ocurre cuando la clase minoritaria no tiene ejemplos en el test de ese fold. '
            f'El promedio de AUC se calcula solo sobre los folds donde sí pudo computarse.</p>'
        )
    else:
        nota_nan = ""

    img_boxplots  = grafica_boxplots(rows)
    img_confusion = grafica_confusion(y_true_oof, y_pred_oof, class_names)
    img_roc       = grafica_roc(y_true_oof, y_proba_oof, class_names)

    html = TEMPLATE.format(
        css           = CSS,
        titulo        = f"Informe: {nombre_model.replace('_', ' ').title()}",
        subtitulo     = (f"Modelo: {model_tag.upper()} · Ventana: {window}s · "
                         f"CV: {cfg.N_REPEATS}×{cfg.N_SPLITS} · Multiclase"),
        n_folds       = len(rows),
        cards         = cards_html,
        nota_nan      = nota_nan,
        img_boxplots  = img_boxplots,
        img_confusion = img_confusion,
        img_roc       = img_roc,
        tabla         = tabla_html(rows),
        fecha         = datetime.now().strftime("%Y-%m-%d %H:%M"),
    )

    ruta_html = Path(args.salida) if args.salida else ruta_csv.with_suffix(".html")
    ruta_html.write_text(html, encoding="utf-8")
    print(f"Informe guardado: {ruta_html.resolve()}")

    if args.abrir:
        import webbrowser
        webbrowser.open(ruta_html.resolve().as_uri())


if __name__ == "__main__":
    main()
