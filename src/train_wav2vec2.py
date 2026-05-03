#!/usr/bin/env python
"""
Fine-tuning de Wav2Vec2 para clasificación binaria de riesgo.
Opera sobre audio crudo (1D).

Modelos:
    base  → facebook/wav2vec2-base
    xlsr  → facebook/wav2vec2-large-xlsr-53  (multilingüe, incluye español)

Uso:
    python src/train_wav2vec2.py --dx ansiedad  --window 2 --modelo base
    python src/train_wav2vec2.py --dx depresion --window 4 --modelo xlsr --batch 8
    python src/train_wav2vec2.py --dx ansiedad  --window 2 --modelo base --verbose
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
import config as cfg
from utils_audio import cargar_audio, segmentar
from utils_cv import (
    leer_participantes_carpetas,
    calcular_metricas,
    guardar_resultado,
    folds_completados,
    leer_resultados_csv,
)

MODELOS = {
    "base": "facebook/wav2vec2-base",
    "xlsr": "facebook/wav2vec2-large-xlsr-53",
}
METRICAS_COLS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro"]


def cargar_registros(participantes, duracion):
    registros = []
    for p in participantes:
        try:
            signal, sr = cargar_audio(p["audio"], sr=cfg.SR)
            ventanas   = segmentar(signal, sr, duracion, cfg.SOLAPAMIENTO)
            if not ventanas:
                print(f"  SKIP {p['codigo']}: audio muy corto para {duracion}s")
                continue
            registros.append({
                "codigo":    p["codigo"],
                "label_idx": p["label_idx"],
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


def entrenar_fold(regs_train, regs_test, n_clases, model_name, duracion, args):
    import time
    import torch
    _t0 = time.time()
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

    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_name)

    ds_train = AudioDataset(vent_tr,   lab_tr,  fx, max_length)
    ds_val   = AudioDataset(vent_val,  lab_val, fx, max_length) if vent_val else None
    ds_test  = AudioDataset(vent_test, [0] * len(vent_test), fx, max_length)

    nw = 2
    dl_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True,  num_workers=nw, pin_memory=True)
    dl_val   = DataLoader(ds_val,   batch_size=args.batch, shuffle=False, num_workers=nw, pin_memory=True) if ds_val else None
    dl_test  = DataLoader(ds_test,  batch_size=args.batch, shuffle=False, num_workers=nw, pin_memory=True)

    pesos        = compute_class_weight("balanced", classes=np.unique(lab_tr), y=np.array(lab_tr))
    class_weight = torch.tensor(pesos, dtype=torch.float32).to(device)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_name,
        num_labels=n_clases,
        problem_type="single_label_classification",
        ignore_mismatched_sizes=True,
        torch_dtype=amp_dtype if device.type == "cuda" else torch.float32,
    )
    model.freeze_feature_encoder()
    model = model.to(device)

    scaler      = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and not use_bf16)
    optimizer   = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(dl_train) * args.epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    best_val_loss, best_state, patience_cnt = float("inf"), None, 0

    for epoch in range(args.epochs):
        model.train()
        for bd in dl_train:
            iv  = bd["input_values"].to(device, non_blocking=True)
            lbl = bd["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                loss = cross_entropy(model(input_values=iv).logits, lbl, weight=class_weight)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        if dl_val:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for bd in dl_val:
                    iv  = bd["input_values"].to(device, non_blocking=True)
                    lbl = bd["labels"].to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                        val_loss += cross_entropy(model(input_values=iv).logits, lbl, weight=class_weight).item()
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
            iv = bd["input_values"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                all_proba.append(torch.softmax(model(input_values=iv).logits, dim=-1).cpu().numpy())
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
    metricas     = calcular_metricas(y_true_part, y_pred_part, y_proba_part, n_clases)

    metricas["duration_sec"] = round(time.time() - _t0, 1)
    del model
    torch.cuda.empty_cache()
    return metricas, y_true_part, y_proba_part


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dx",      required=True, choices=list(cfg.DX_CARPETAS))
    parser.add_argument("--window",  type=int, required=True, choices=cfg.DURACIONES_VENTANA)
    parser.add_argument("--modelo",  required=True, choices=list(MODELOS))
    parser.add_argument("--batch",   type=int, default=16)
    parser.add_argument("--epochs",  type=int, default=20)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    model_name    = MODELOS[args.modelo]
    ruta_wav      = cfg.DX_CARPETAS[args.dx]
    participantes = leer_participantes_carpetas(ruta_wav)
    n_clases      = 2

    print(f"DX      : {args.dx}")
    print(f"Modelo  : {args.modelo} ({model_name})")
    print(f"Ventana : {args.window}s  |  Batch: {args.batch}  |  Épocas máx: {args.epochs}")

    print("Cargando y segmentando audio...")
    registros = cargar_registros(participantes, args.window)
    print(f"Participantes: {len(registros)}")
    dist = Counter(r["label_idx"] for r in registros)
    for idx, n in sorted(dist.items()):
        n_vent = sum(len(r["ventanas"]) for r in registros if r["label_idx"] == idx)
        print(f"  clase {idx}: {n} participantes | {n_vent} ventanas")

    tag      = f"wav2vec2_{args.modelo}"
    carpeta  = cfg.RUTA_RESULTADOS / args.dx / f"{tag}_{args.window}s"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_csv = carpeta / f"{tag}_{args.window}s.csv"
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

        regs_train = [registros[i] for i in train_idx]
        regs_test  = [registros[i] for i in test_idx]
        n_v_train  = sum(len(r["ventanas"]) for r in regs_train)
        n_v_test   = sum(len(r["ventanas"]) for r in regs_test)

        print(f"[R{repeat+1} F{fold+1}] train={len(regs_train)} part. ({n_v_train} ventanas) | "
              f"test={len(regs_test)} part. ({n_v_test} ventanas)", flush=True)

        metricas, y_true_oof, y_proba_oof = entrenar_fold(
            regs_train, regs_test, n_clases, model_name, args.window, args
        )
        print(f"         acc={metricas['accuracy']:.4f}  prec={metricas['precision_macro']:.4f}  "
              f"rec={metricas['recall_macro']:.4f}  F1={metricas['f1_macro']:.4f}  AUC={metricas['auc_macro']:.4f}")

        guardar_resultado(ruta_csv, {
            "model": tag, "dx": args.dx, "window_sec": args.window,
            "repeat": repeat, "fold": fold,
            **{k: round(metricas[k], 6) for k in METRICAS_COLS},
            "duration_sec": metricas["duration_sec"],
        })
        guardar_oof(ruta_oof, repeat, fold, y_true_oof, y_proba_oof)

    rows = leer_resultados_csv(ruta_csv)
    print(f"\n{'='*60}")
    print(f"Resultados — {tag} — {args.dx} — ventana {args.window}s")
    print(f"Folds: {len(rows)} / {cfg.N_SPLITS * cfg.N_REPEATS}")
    for col in METRICAS_COLS:
        vals = [float(r[col]) for r in rows if r.get(col, "nan") != "nan"]
        if vals:
            print(f"  {col:<18} {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    ruta_html = carpeta / f"{tag}_{args.window}s.html"
    subprocess.run(
        [sys.executable, str(Path(__file__).parent / "generar_informe.py"),
         "--csv", str(ruta_csv), "--oof", str(ruta_oof), "--salida", str(ruta_html)],
        check=False,
    )
    print(f"HTML: {ruta_html}")


if __name__ == "__main__":
    main()
