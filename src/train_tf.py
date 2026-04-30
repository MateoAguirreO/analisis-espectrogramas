#!/usr/bin/env python
"""
Entrena modelos CNN sobre imágenes de forma de onda (waveform) — PyTorch.
Clasificación binaria (0 vs 1) por dx, con RepeatedStratifiedKFold.

Modelos: mobilenet | vgg19 | resnet50 | efficientnet

Uso:
    python src/train_tf.py --dx ansiedad --window 2 --model mobilenet
    python src/train_tf.py --dx depresion --window 10 --model efficientnet --verbose
"""

import argparse
import csv
import subprocess
import sys
import time
import numpy as np
from collections import Counter
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
import torchvision.models as tv_models
import torchvision.transforms as T
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split as skl_split
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg
from utils_cv import (
    construir_registros_imagenes, calcular_metricas,
    guardar_resultado, folds_completados, leer_resultados_csv,
)

MODELOS_DISPONIBLES = ["mobilenet", "vgg19", "resnet50", "efficientnet"]
METRICAS_COLS       = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro"]
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


class ImageDataset(Dataset):
    def __init__(self, rutas, labels, transform):
        self.rutas = rutas; self.labels = labels; self.transform = transform

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, idx):
        img = Image.open(self.rutas[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def build_model(nombre, n_clases):
    configs = {
        "mobilenet":    (tv_models.mobilenet_v2,   {"weights": "DEFAULT"}, 30),
        "vgg19":        (tv_models.vgg19,           {"weights": "DEFAULT"},  8),
        "resnet50":     (tv_models.resnet50,        {"weights": "DEFAULT"}, 60),
        "efficientnet": (tv_models.efficientnet_b0, {"weights": "DEFAULT"}, 40),
    }
    cls, kwargs, n_unfreeze = configs[nombre]
    model = cls(**kwargs)
    for p in model.parameters():
        p.requires_grad = False

    if nombre == "mobilenet":
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_f, n_clases))
    elif nombre == "vgg19":
        in_f = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_f, n_clases)
    elif nombre == "resnet50":
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, n_clases)
    elif nombre == "efficientnet":
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_f, n_clases))

    return model, n_unfreeze


def unfreeze_last(model, n):
    params = list(model.parameters())
    for p in params[max(0, len(params) - n):]:
        p.requires_grad = True


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            loss = criterion(model(imgs), labels)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
    return total_loss / len(loader)


def entrenar_fase(model, dl_tr, dl_val, optimizer, criterion, epochs, device, verbose, patience=5):
    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        run_epoch(model, dl_tr, criterion, optimizer, device, train=True)
        if dl_val:
            val_loss = run_epoch(model, dl_val, criterion, optimizer, device, train=False)
            if verbose:
                print(f"    epoch {epoch+1}/{epochs}  val_loss={val_loss:.4f}")
            if val_loss < best_loss:
                best_loss  = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    if verbose: print(f"    Early stop época {epoch+1}")
                    break
    if best_state:
        model.load_state_dict(best_state)


def guardar_oof(ruta_oof, repeat, fold, y_true, y_proba):
    ruta_oof = Path(ruta_oof)
    n_clases = y_proba.shape[1]
    cols = ["repeat", "fold", "y_true"] + [f"proba_{i}" for i in range(n_clases)]
    existe = ruta_oof.exists()
    with open(ruta_oof, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not existe: w.writeheader()
        for yt, yp in zip(y_true, y_proba):
            row = {"repeat": repeat, "fold": fold, "y_true": int(yt)}
            row.update({f"proba_{i}": round(float(yp[i]), 6) for i in range(n_clases)})
            w.writerow(row)


def entrenar_fold(registros_train, registros_test, n_clases, nombre_modelo, args):
    _t0    = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W   = cfg.IMG_SIZE

    tf_train = T.Compose([T.Resize((H, W)), T.RandomHorizontalFlip(),
                           T.ColorJitter(brightness=0.15, contrast=0.15),
                           T.ToTensor(), T.Normalize(MEAN, STD)])
    tf_val   = T.Compose([T.Resize((H, W)), T.ToTensor(), T.Normalize(MEAN, STD)])

    labels_split = [r["label_idx"] for r in registros_train]
    try:
        idx_tr, idx_val = skl_split(range(len(registros_train)), test_size=0.2,
                                     stratify=labels_split, random_state=cfg.RANDOM_STATE)
        regs_tr  = [registros_train[i] for i in idx_tr]
        regs_val = [registros_train[i] for i in idx_val]
    except ValueError:
        regs_tr, regs_val = registros_train, []

    def aplanar(regs):
        rutas, labels = [], []
        for r in regs:
            rutas.extend(r["rutas"]); labels.extend([r["label_idx"]] * len(r["rutas"]))
        return rutas, labels

    rutas_tr,   lab_tr   = aplanar(regs_tr)
    rutas_val,  lab_val  = aplanar(regs_val) if regs_val else ([], [])
    rutas_test, lab_test = aplanar(registros_test)

    nw = 2
    dl_tr   = DataLoader(ImageDataset(rutas_tr,   lab_tr,   tf_train), batch_size=cfg.BATCH_SIZE, shuffle=True,  num_workers=nw, pin_memory=True)
    dl_val  = DataLoader(ImageDataset(rutas_val,  lab_val,  tf_val),   batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=nw, pin_memory=True) if rutas_val else None
    dl_test = DataLoader(ImageDataset(rutas_test, lab_test, tf_val),   batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=nw, pin_memory=True)

    pesos     = compute_class_weight("balanced", classes=np.unique(lab_tr), y=np.array(lab_tr))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32).to(device))

    model, n_unfreeze = build_model(nombre_modelo, n_clases)
    model = model.to(device)

    opt1 = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    entrenar_fase(model, dl_tr, dl_val, opt1, criterion, args.epochs_fase1, device, args.verbose)

    unfreeze_last(model, n_unfreeze)
    opt2 = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
    entrenar_fase(model, dl_tr, dl_val, opt2, criterion, args.epochs_fase2, device, args.verbose)

    model.eval()
    all_proba = []
    with torch.no_grad():
        for imgs, _ in dl_test:
            all_proba.append(torch.softmax(model(imgs.to(device)), dim=-1).cpu().numpy())
    all_proba = np.concatenate(all_proba, axis=0)

    y_true_part, y_proba_part = [], []
    offset = 0
    for r in registros_test:
        n = len(r["rutas"])
        y_proba_part.append(all_proba[offset: offset + n].mean(axis=0))
        y_true_part.append(r["label_idx"])
        offset += n

    y_true_part  = np.array(y_true_part)
    y_proba_part = np.array(y_proba_part)
    metricas     = calcular_metricas(y_true_part, y_proba_part.argmax(axis=1), y_proba_part, n_clases)
    metricas["duration_sec"] = round(time.time() - _t0, 1)
    torch.cuda.empty_cache()
    return metricas, y_true_part, y_proba_part


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dx",           required=True, choices=list(cfg.DX_CARPETAS))
    parser.add_argument("--window",       type=int, required=True, choices=cfg.DURACIONES_VENTANA)
    parser.add_argument("--model",        required=True, choices=MODELOS_DISPONIBLES)
    parser.add_argument("--epochs-fase1", type=int, default=cfg.EPOCHS_FASE1)
    parser.add_argument("--epochs-fase2", type=int, default=cfg.EPOCHS_FASE2)
    parser.add_argument("--verbose",      action="store_true")
    args = parser.parse_args()

    ruta_imgs = cfg.RUTA_WAVEFORM / args.dx / f"{args.window}s"
    if not ruta_imgs.exists():
        raise SystemExit(f"No existe {ruta_imgs} — ejecuta preprocesar_waveform.py primero.")

    clases_presentes = sorted(d.name for d in ruta_imgs.iterdir() if d.is_dir())
    label2idx = {c: int(c) for c in clases_presentes}
    n_clases  = len(label2idx)

    print(f"DX      : {args.dx}")
    print(f"Modelo  : {args.model}")
    print(f"Ventana : {args.window}s")
    print(f"Device  : {'cuda' if torch.cuda.is_available() else 'cpu'}")

    registros = construir_registros_imagenes(ruta_imgs, label2idx)
    print(f"Participantes: {len(registros)}")
    dist = Counter(r["label_idx"] for r in registros)
    for idx, n in sorted(dist.items()):
        print(f"  clase {idx}: {n}")

    carpeta  = cfg.RUTA_RESULTADOS / args.dx / f"{args.model}_{args.window}s"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_csv = carpeta / f"{args.model}_{args.window}s.csv"
    ruta_oof = carpeta / "oof_predictions.csv"

    ya_hechos = folds_completados(ruta_csv)
    if ya_hechos:
        print(f"Reanudando — {len(ya_hechos)}/{cfg.N_SPLITS * cfg.N_REPEATS} folds ya completados")

    codigos = [r["codigo"] for r in registros]
    labels  = [r["label_idx"] for r in registros]
    rkf     = RepeatedStratifiedKFold(n_splits=cfg.N_SPLITS, n_repeats=cfg.N_REPEATS, random_state=cfg.RANDOM_STATE)

    for global_fold, (train_idx, test_idx) in enumerate(rkf.split(codigos, labels)):
        repeat = global_fold // cfg.N_SPLITS
        fold   = global_fold % cfg.N_SPLITS

        if (repeat, fold) in ya_hechos:
            print(f"[R{repeat+1} F{fold+1}] saltando")
            continue

        registros_train = [registros[i] for i in train_idx]
        registros_test  = [registros[i] for i in test_idx]
        n_imgs_train    = sum(len(r["rutas"]) for r in registros_train)
        n_imgs_test     = sum(len(r["rutas"]) for r in registros_test)

        print(f"[R{repeat+1} F{fold+1}] train={len(registros_train)} part. ({n_imgs_train} imgs) | "
              f"test={len(registros_test)} part. ({n_imgs_test} imgs)", flush=True)

        metricas, y_true_oof, y_proba_oof = entrenar_fold(
            registros_train, registros_test, n_clases, args.model, args
        )
        print(f"         acc={metricas['accuracy']:.4f}  prec={metricas['precision_macro']:.4f}  "
              f"rec={metricas['recall_macro']:.4f}  F1={metricas['f1_macro']:.4f}  AUC={metricas['auc_macro']:.4f}")

        guardar_resultado(ruta_csv, {
            "model": args.model, "dx": args.dx, "window_sec": args.window,
            "repeat": repeat, "fold": fold,
            **{k: round(metricas[k], 6) for k in METRICAS_COLS},
            "duration_sec": metricas["duration_sec"],
        })
        guardar_oof(ruta_oof, repeat, fold, y_true_oof, y_proba_oof)

    rows = leer_resultados_csv(ruta_csv)
    print(f"\n{'='*60}")
    print(f"Resultados — {args.model} — {args.dx} — ventana {args.window}s")
    print(f"Folds: {len(rows)} / {cfg.N_SPLITS * cfg.N_REPEATS}")
    for col in METRICAS_COLS:
        vals = [float(r[col]) for r in rows if r.get(col, "nan") != "nan"]
        if vals:
            print(f"  {col:<18} {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    ruta_html = carpeta / f"{args.model}_{args.window}s.html"
    subprocess.run(
        [sys.executable, str(Path(__file__).parent / "generar_informe.py"),
         "--csv", str(ruta_csv), "--oof", str(ruta_oof), "--salida", str(ruta_html)],
        check=False,
    )
    print(f"HTML: {ruta_html}")


if __name__ == "__main__":
    main()
