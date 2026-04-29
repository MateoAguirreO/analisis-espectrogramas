import csv
import numpy as np
import openpyxl
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import (
    f1_score, roc_auc_score,
    accuracy_score, precision_score, recall_score,
)


IDX_DX = {"DEPRESION": 54, "ANSIEDAD": 55}


def normalizar_etiqueta(texto, modo):
    t = str(texto).strip().lower().replace("riego leve", "riesgo leve")
    if modo == "binario":
        return "sin_riesgo" if "sin riesgo" in t else "con_riesgo"
    if "sin riesgo" in t:         return "sin_riesgo"
    if "moderadamente alto" in t: return "riesgo_moderadamente_alto"
    if "moderado" in t:           return "riesgo_moderado"
    if "alto riesgo" in t:        return "alto_riesgo"
    if "leve" in t:               return "riesgo_leve"
    return "sin_clasificar"


def leer_participantes(ruta_excel, ruta_muestras, dx_columna, modo):
    wb   = openpyxl.load_workbook(str(ruta_excel), read_only=True, data_only=True)
    ws   = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    idx_dx = IDX_DX[dx_columna]
    participantes = []
    for row in rows[1:]:
        if not row or not row[0] or str(row[0]).strip() == "":
            continue
        if len(row) <= idx_dx or row[idx_dx] is None:
            continue
        participantes.append({
            "codigo": str(row[0]).strip().zfill(3),
            "dx_raw": str(row[idx_dx]).strip(),
            "clase":  normalizar_etiqueta(row[idx_dx], modo),
        })

    for p in participantes:
        carpetas = list(ruta_muestras.glob(p["codigo"] + "_*"))
        if not carpetas:
            continue
        wavs = [f for f in carpetas[0].glob("*.wav") if not f.name.startswith("._")]
        if wavs:
            p["audio"] = wavs[0]
        else:
            mp4s = [f for f in carpetas[0].glob("*.mp4") if not f.name.startswith("._")]
            if mp4s:
                p["audio"] = mp4s[0]

    return [p for p in participantes if "audio" in p]


def construir_registros_imagenes(ruta_imagenes_dur, label2idx):
    """Agrupa imágenes por participante. Retorna lista de {codigo, label_idx, rutas}."""
    grupos = defaultdict(list)
    for clase, idx in label2idx.items():
        carpeta = ruta_imagenes_dur / clase
        if not carpeta.exists():
            continue
        for img in sorted(carpeta.glob("*.png")):
            codigo = img.stem.rsplit("_w", 1)[0]
            grupos[codigo].append((str(img), idx))

    registros = []
    for codigo, items in sorted(grupos.items()):
        rutas  = [it[0] for it in items]
        labels = [it[1] for it in items]
        assert len(set(labels)) == 1, f"Participante {codigo} tiene etiquetas mixtas"
        registros.append({"codigo": codigo, "label_idx": labels[0], "rutas": rutas})
    return registros


def calcular_metricas(y_true, y_pred, y_proba, n_clases):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    try:
        if n_clases == 2:
            auc = roc_auc_score(y_true, y_proba[:, 1])
        else:
            clases_presentes = sorted(np.unique(y_true))
            auc = roc_auc_score(
                y_true, y_proba[:, clases_presentes],
                multi_class="ovr", average="macro",
                labels=clases_presentes,
            )
    except ValueError:
        auc = float("nan")
    return {
        "accuracy":        float(acc),
        "precision_macro": float(prec),
        "recall_macro":    float(rec),
        "f1_macro":        float(f1),
        "auc_macro":       float(auc),
    }


def guardar_resultado(ruta_csv, fila: dict):
    ruta_csv = Path(ruta_csv)
    existe   = ruta_csv.exists()
    with open(ruta_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fila.keys()))
        if not existe:
            writer.writeheader()
        writer.writerow(fila)


def folds_completados(ruta_csv):
    ruta_csv = Path(ruta_csv)
    if not ruta_csv.exists():
        return set()
    completados = set()
    with open(ruta_csv, newline="") as f:
        for row in csv.DictReader(f):
            completados.add((int(row["repeat"]), int(row["fold"])))
    return completados


def leer_resultados_csv(ruta_csv):
    with open(ruta_csv, newline="") as f:
        return list(csv.DictReader(f))
