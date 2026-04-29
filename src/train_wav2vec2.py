#!/usr/bin/env python
"""
Fine-tuning de Wav2Vec2 para clasificación multiclase de riesgo.
Opera sobre audio crudo (1D).

Uso:
    python src/train_wav2vec2.py --window 2
    python src/train_wav2vec2.py --window 10 --batch 16
    python src/train_wav2vec2.py --window 3 --verbose
"""

import argparse
import csv
import subprocess
import sys
import numpy as np
from collections import Counter
from pathlib import Path
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split as skl_split
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).parent))
try:
    import config as cfg
except ImportError:
    raise SystemExit("Crea src/config.py con tus rutas.")

from utils_audio import cargar_audio, segmentar
from utils_cv import (
    leer_participantes,
    calcular_metricas,
    guardar_resultado,
    folds_completados,
    leer_resultados_csv,
)

MODEL_NAME    = "facebook/wav2vec2-base"
METRICAS_COLS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro"]


def cargar_registros(participantes, duracion, label2idx):
    registros = []
    for p in participantes:
        if p["clase"] not in label2idx:
            continue
        try:
            signal, sr = cargar_audio(p["audio"], sr=cfg.SR)
            ventanas   = segmentar(signal, sr, duracion, cfg.SOLAPAMIENTO)
            if not ventanas:
                print(f"  SKIP {p['codigo']}: audio muy corto para {duracion}s")
                continue
            registros.append({
                "codigo":    p["codigo"],
                "label_idx": label2idx[p["clase"]],
                "ventanas":  [v.astype(np.float32) for v in ventanas],
            })
        except Exception as e:
            print(f"  ERROR {p['codigo']}: {e}")
    return registros


class AudioDataset:
    def __init__(self, ventanas, labels, feature_extractor, max_length):
        self.ventanas   = ventanas
        self.labels     = labels
        self.fx         = feature_extractor
        self.max_length = max_length

    def __len__(self):
        return len(self.ventanas)

    def __getitem__(self, idx):
        import torch
        inp = self.fx(
            self.ventanas[idx],
            sampling_rate=cfg.SR,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_values": inp.input_values.squeeze(0),
            "labels":       torch.tensor(self.labels[idx], dtype=torch.long),
        }


def guardar_oof(ruta_oof, repeat, fold, y_true, y_proba):
    ruta_oof = Path(ruta_oof)
    n_clases = y_proba.shape[1]
    cols     = ["repeat", "fold", "y_true"] + [f"proba_{i}" for i in range(n_clases)]
    existe   = ruta_oof.exists()
    with open(ruta_oof, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not existe:
            w.writeheader()
        for yt, yp in zip(y_true, y_proba):
            row = {"repeat": repeat, "fold": fold, "y_true": int(yt)}
            row.update({f"proba_{i}": round(float(yp[i]), 6) for i in range(n_clases)})
            w.writerow(row)


def entrenar_fold(regs_train, regs_test, n_clases, duracion, args):
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from torch.nn.functional import cross_entropy
    from transformers import (
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForSequenceClassification,
        get_linear_schedule_with_warmup,
    )

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_length = int(duracion * cfg.SR)

    labels_split = [r["label_idx"] for r in regs_train]
    try:
        idx_tr, idx_val = skl_split(
            range(len(regs_train)), test_size=0.2,
            stratify=labels_split, random_state=cfg.RANDOM_STATE,
        )
        regs_tr  = [regs_train[i] for i in idx_tr]
        regs_val = [regs_train[i] for i in idx_val]
    except ValueError:
        regs_tr, regs_val = regs_train, []

    def aplanar(regs):
        ventanas, labels = [], []
        for r in regs:
            ventanas.extend(r["ventanas"])
            labels.extend([r["label_idx"]] * len(r["ventanas"]))
        return ventanas, labels

    vent_tr,   lab_tr   = aplanar(regs_tr)
    vent_val,  lab_val  = aplanar(regs_val) if regs_val else ([], [])
    vent_test, _        = aplanar(regs_test)

    fx = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)

    ds_train = AudioDataset(vent_tr,   lab_tr,  fx, max_length)
    ds_val   = AudioDataset(vent_val,  lab_val, fx, max_length) if vent_val else None
    ds_test  = AudioDataset(vent_test, [0] * len(vent_test), fx, max_length)

    nw = 2
    dl_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True,
                          num_workers=nw, pin_memory=True)
    dl_val   = DataLoader(ds_val,   batch_size=args.batch, shuffle=False,
                          num_workers=nw, pin_memory=True) if ds_val else None
    dl_test  = DataLoader(ds_test,  batch_size=args.batch, shuffle=False,
                          num_workers=nw, pin_memory=True)

    pesos        = compute_class_weight("balanced", classes=np.unique(lab_tr), y=np.array(lab_tr))
    class_weight = torch.tensor(pesos, dtype=torch.float32).to(device)

    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=n_clases,
        problem_type="single_label_classification",
        ignore_mismatched_sizes=True,
    )
    model.freeze_feature_encoder()
    model = model.to(device)

    optimizer   = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(dl_train) * args.epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    best_val_loss = float("inf")
    best_state    = None
    patience_cnt  = 0

    for epoch in range(args.epochs):
        model.train()
        for bd in dl_train:
            iv  = bd["input_values"].to(device, non_blocking=True)
            lbl = bd["labels"].to(device, non_blocking=True)
            logits = model(input_values=iv).logits
            loss   = cross_entropy(logits, lbl, weight=class_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        if dl_val:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for bd in dl_val:
                    iv  = bd["input_values"].to(device, non_blocking=True)
                    lbl = bd["labels"].to(device, non_blocking=True)
                    val_loss += cross_entropy(
                        model(input_values=iv).logits, lbl, weight=class_weight
                    ).item()
            val_loss /= len(dl_val)
            if args.verbose:
                print(f"    epoch {epoch+1}/{args.epochs}  val_loss={val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_cnt  = 0
            else:
                patience_cnt += 1
                if patience_cnt >= 5:
                    if args.verbose:
                        print(f"    Early stop en época {epoch+1}")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    all_proba = []
    with torch.no_grad():
        for bd in dl_test:
            iv     = bd["input_values"].to(device, non_blocking=True)
            logits = model(input_values=iv).logits
            all_proba.append(torch.softmax(logits, dim=-1).cpu().numpy())
    all_proba = np.concatenate(all_proba, axis=0)

    y_true_part, y_proba_part = [], []
    offset = 0
    for r in regs_test:
        n = len(r["ventanas"])
        y_proba_part.append(all_proba[offset: offset + n].mean(axis=0))
        y_true_part.append(r["label_idx"])
        offset += n

    y_true_part  = np.array(y_true_part)
    y_proba_part = np.array(y_proba_part)
    y_pred_part  = y_proba_part.argmax(axis=1)

    metricas = calcular_metricas(y_true_part, y_pred_part, y_proba_part, n_clases)

    del model
    torch.cuda.empty_cache()
    return metricas, y_true_part, y_proba_part


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window",  type=int, required=True, choices=cfg.DURACIONES_VENTANA)
    parser.add_argument("--batch",   type=int, default=8)
    parser.add_argument("--epochs",  type=int, default=20)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    participantes    = leer_participantes(cfg.RUTA_EXCEL, cfg.RUTA_MUESTRAS, cfg.DX_COLUMNA, cfg.MODO)
    clases_presentes = sorted(set(p["clase"] for p in participantes))
    label2idx = {clase: i for i, clase in enumerate(clases_presentes)}
    idx2label = {v: k for k, v in label2idx.items()}
    n_clases  = len(label2idx)

    print(f"Modelo  : Wav2Vec2-base (1D audio crudo)")
    print(f"Ventana : {args.window}s  |  Batch: {args.batch}  |  Épocas máx: {args.epochs}")
    print(f"Clases  : {label2idx}")

    print("Cargando y segmentando audio...")
    registros = cargar_registros(participantes, args.window, label2idx)
    print(f"Participantes: {len(registros)}")
    dist = Counter(r["label_idx"] for r in registros)
    for idx, n in sorted(dist.items()):
        print(f"  {idx2label[idx]:<35} {n} participantes | "
              f"{sum(len(registros[i]['ventanas']) for i in range(len(registros)) if registros[i]['label_idx']==idx)} ventanas")

    carpeta  = cfg.RUTA_RESULTADOS / f"wav2vec2_{args.window}s"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_csv = carpeta / f"wav2vec2_{args.window}s.csv"
    ruta_oof = carpeta / "oof_predictions.csv"

    ya_hechos = folds_completados(ruta_csv)
    if ya_hechos:
        print(f"Reanudando — {len(ya_hechos)}/{cfg.N_SPLITS * cfg.N_REPEATS} folds ya completados")

    codigos = [r["codigo"] for r in registros]
    labels  = [r["label_idx"] for r in registros]
    rkf     = RepeatedStratifiedKFold(
        n_splits=cfg.N_SPLITS, n_repeats=cfg.N_REPEATS, random_state=cfg.RANDOM_STATE
    )

    for global_fold, (train_idx, test_idx) in enumerate(rkf.split(codigos, labels)):
        repeat = global_fold // cfg.N_SPLITS
        fold   = global_fold % cfg.N_SPLITS

        if (repeat, fold) in ya_hechos:
            print(f"[R{repeat+1} F{fold+1}] saltando")
            continue

        regs_train = [registros[i] for i in train_idx]
        regs_test  = [registros[i] for i in test_idx]
        n_v_train  = sum(len(r["ventanas"]) for r in regs_train)
        n_v_test   = sum(len(r["ventanas"]) for r in regs_test)

        print(
            f"[R{repeat+1} F{fold+1}] "
            f"train={len(regs_train)} part. ({n_v_train} ventanas) | "
            f"test={len(regs_test)} part. ({n_v_test} ventanas)",
            flush=True,
        )

        metricas, y_true_oof, y_proba_oof = entrenar_fold(
            regs_train, regs_test, n_clases, args.window, args
        )

        print(
            f"         acc={metricas['accuracy']:.4f}  "
            f"prec={metricas['precision_macro']:.4f}  "
            f"rec={metricas['recall_macro']:.4f}  "
            f"F1={metricas['f1_macro']:.4f}  "
            f"AUC={metricas['auc_macro']:.4f}"
        )

        guardar_resultado(ruta_csv, {
            "model": "wav2vec2", "window_sec": args.window,
            "repeat": repeat, "fold": fold,
            **{k: round(metricas[k], 6) for k in METRICAS_COLS},
        })
        guardar_oof(ruta_oof, repeat, fold, y_true_oof, y_proba_oof)

    rows = leer_resultados_csv(ruta_csv)
    print(f"\n{'='*60}")
    print(f"Resultados — Wav2Vec2 — ventana {args.window}s")
    print(f"Folds: {len(rows)} / {cfg.N_SPLITS * cfg.N_REPEATS}")
    for col in METRICAS_COLS:
        vals = [float(r[col]) for r in rows if r.get(col, "nan") != "nan"]
        print(f"  {col:<18} {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    ruta_html = carpeta / f"wav2vec2_{args.window}s.html"
    subprocess.run(
        [sys.executable, str(Path(__file__).parent / "generar_informe.py"),
         "--csv", str(ruta_csv), "--oof", str(ruta_oof),
         "--salida", str(ruta_html)],
        check=False,
    )
    print(f"HTML: {ruta_html}")


if __name__ == "__main__":
    main()
