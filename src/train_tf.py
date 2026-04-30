#!/usr/bin/env python
"""
Entrena modelos CNN sobre imágenes de forma de onda (waveform).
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
import numpy as np
from collections import Counter
from pathlib import Path
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split as skl_split
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg
from utils_cv import construir_registros_imagenes, calcular_metricas, guardar_resultado, folds_completados, leer_resultados_csv

MODELOS_DISPONIBLES = ["mobilenet", "vgg19", "resnet50", "efficientnet"]
METRICAS_COLS       = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro"]


def build_model(nombre_modelo, n_clases, img_size):
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras import applications as apps

    IMG_H, IMG_W = img_size
    configs = {
        "mobilenet":    (apps.MobileNetV2,   {"alpha": 1.0}, 30),
        "vgg19":        (apps.VGG19,          {},              4),
        "resnet50":     (apps.ResNet50,       {},             30),
        "efficientnet": (apps.EfficientNetB0, {},             20),
    }
    cls, extra_kwargs, n_unfreeze = configs[nombre_modelo]
    base = cls(input_shape=(IMG_H, IMG_W, 3), include_top=False, weights="imagenet", **extra_kwargs)
    base.trainable = False

    inputs  = tf.keras.Input(shape=(IMG_H, IMG_W, 3))
    x       = base(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.Dropout(0.4)(x)
    outputs = layers.Dense(n_clases, activation="softmax")(x)
    return Model(inputs, outputs), base, n_unfreeze


def make_dataset(rutas, labels, img_size, batch_size, augment=False, shuffle=False):
    import tensorflow as tf

    IMG_H, IMG_W = img_size

    def cargar(ruta, label):
        img  = tf.io.read_file(ruta)
        img  = tf.image.decode_png(img, channels=3)
        img  = tf.image.resize(img, [IMG_H, IMG_W])
        img  = tf.cast(img, tf.float32) / 255.0
        mean = tf.constant([0.485, 0.456, 0.406])
        std  = tf.constant([0.229, 0.224, 0.225])
        return (img - mean) / std, label

    def augmentar(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.15)
        img = tf.image.random_contrast(img, 0.85, 1.15)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((rutas, labels))
    if shuffle:
        ds = ds.shuffle(len(rutas), seed=cfg.RANDOM_STATE)
    ds = ds.map(cargar, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(augmentar, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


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


def entrenar_fold(registros_train, registros_test, n_clases, nombre_modelo, args):
    import time
    import tensorflow as tf
    _t0 = time.time()

    labels_split = [r["label_idx"] for r in registros_train]
    try:
        idx_tr, idx_val = skl_split(
            range(len(registros_train)), test_size=0.2,
            stratify=labels_split, random_state=cfg.RANDOM_STATE,
        )
        regs_tr  = [registros_train[i] for i in idx_tr]
        regs_val = [registros_train[i] for i in idx_val]
    except ValueError:
        regs_tr, regs_val = registros_train, []

    def aplanar(regs):
        rutas, labels = [], []
        for r in regs:
            rutas.extend(r["rutas"])
            labels.extend([r["label_idx"]] * len(r["rutas"]))
        return np.array(rutas), np.array(labels, dtype=np.int32)

    rutas_tr,   labels_tr   = aplanar(regs_tr)
    rutas_val,  labels_val  = aplanar(regs_val) if regs_val else (np.array([]), np.array([], dtype=np.int32))
    rutas_test, labels_test = aplanar(registros_test)

    ds_train = make_dataset(rutas_tr, labels_tr, cfg.IMG_SIZE, cfg.BATCH_SIZE, augment=True, shuffle=True)
    ds_val   = make_dataset(rutas_val, labels_val, cfg.IMG_SIZE, cfg.BATCH_SIZE) if len(rutas_val) else None
    ds_test  = make_dataset(rutas_test, labels_test, cfg.IMG_SIZE, cfg.BATCH_SIZE)

    pesos        = compute_class_weight("balanced", classes=np.unique(labels_tr), y=labels_tr)
    class_weight = {i: float(pesos[i]) for i in range(len(pesos))}

    model, base, n_unfreeze = build_model(nombre_modelo, n_clases, cfg.IMG_SIZE)
    verbosity  = 1 if args.verbose else 0
    callbacks  = []
    fit_kwargs = dict(class_weight=class_weight, callbacks=callbacks, verbose=verbosity)
    if ds_val is not None:
        callbacks += [
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, monitor="val_loss", verbose=0),
        ]
        fit_kwargs["validation_data"] = ds_val

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(ds_train, epochs=args.epochs_fase1, **fit_kwargs)

    base.trainable = True
    for layer in base.layers[:-n_unfreeze]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(ds_train, epochs=args.epochs_fase2, **fit_kwargs)

    y_proba_imgs = model.predict(ds_test, verbose=0)

    y_true_part, y_proba_part = [], []
    offset = 0
    for r in registros_test:
        n = len(r["rutas"])
        y_proba_part.append(y_proba_imgs[offset: offset + n].mean(axis=0))
        y_true_part.append(r["label_idx"])
        offset += n

    y_true_part  = np.array(y_true_part)
    y_proba_part = np.array(y_proba_part)
    y_pred_part  = y_proba_part.argmax(axis=1)
    metricas     = calcular_metricas(y_true_part, y_pred_part, y_proba_part, n_clases)

    metricas["duration_sec"] = round(time.time() - _t0, 1)
    tf.keras.backend.clear_session()
    return metricas, y_true_part, y_proba_part


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dx",          required=True, choices=list(cfg.DX_CARPETAS))
    parser.add_argument("--window",      type=int, required=True, choices=cfg.DURACIONES_VENTANA)
    parser.add_argument("--model",       required=True, choices=MODELOS_DISPONIBLES)
    parser.add_argument("--epochs-fase1", type=int, default=cfg.EPOCHS_FASE1)
    parser.add_argument("--epochs-fase2", type=int, default=cfg.EPOCHS_FASE2)
    parser.add_argument("--verbose",     action="store_true")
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
    print(f"Clases  : {label2idx}")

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
