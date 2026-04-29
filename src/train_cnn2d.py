#!/usr/bin/env python
"""
Entrena MobileNetV2 con RepeatedStratifiedKFold (5 rondas x 5 folds).
La división es a nivel de participante para evitar fuga de datos entre ventanas.

Uso:
    python src/train_cnn2d.py --window 2
    python src/train_cnn2d.py --window 10 --epochs-fase2 20
    python src/train_cnn2d.py --window 3 --verbose   # muestra progreso por época
"""

import argparse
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
    raise SystemExit("Crea src/config.py copiando src/config.example.py y completando tus rutas.")

from utils_cv import (
    construir_registros_imagenes,
    calcular_metricas,
    guardar_resultado,
    folds_completados,
    leer_resultados_csv,
)


def build_model(n_clases, img_size):
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import MobileNetV2

    IMG_H, IMG_W = img_size
    base = MobileNetV2(input_shape=(IMG_H, IMG_W, 3), include_top=False, weights="imagenet")
    base.trainable = False

    inputs  = tf.keras.Input(shape=(IMG_H, IMG_W, 3))
    x       = base(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(128, activation="relu")(x)
    x       = layers.Dropout(0.4)(x)
    outputs = layers.Dense(n_clases, activation="softmax")(x)
    return Model(inputs, outputs), base


def make_dataset(rutas, labels, img_size, batch_size, augment=False, shuffle=False):
    import tensorflow as tf

    IMG_H, IMG_W = img_size

    def cargar(ruta, label):
        img = tf.io.read_file(ruta)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, [IMG_H, IMG_W])
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    def augmentar(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.15)
        img = tf.image.random_contrast(img, 0.85, 1.15)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((rutas, labels))
    if shuffle:
        ds = ds.shuffle(len(rutas), seed=42)
    ds = ds.map(cargar, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(augmentar, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def entrenar_fold(registros_train, registros_test, n_clases, args):
    import tensorflow as tf

    # Separar validación interna del fold (20% de participantes train)
    labels_para_split = [r["label_idx"] for r in registros_train]
    try:
        idx_tr, idx_val = skl_split(
            range(len(registros_train)), test_size=0.2,
            stratify=labels_para_split, random_state=cfg.RANDOM_STATE,
        )
        registros_tr  = [registros_train[i] for i in idx_tr]
        registros_val = [registros_train[i] for i in idx_val]
    except ValueError:
        registros_tr  = registros_train
        registros_val = []

    def aplanar(regs):
        rutas, labels = [], []
        for r in regs:
            rutas.extend(r["rutas"])
            labels.extend([r["label_idx"]] * len(r["rutas"]))
        return np.array(rutas), np.array(labels, dtype=np.int32)

    rutas_tr,   labels_tr   = aplanar(registros_tr)
    rutas_val,  labels_val  = aplanar(registros_val) if registros_val else (np.array([]), np.array([], dtype=np.int32))
    rutas_test, labels_test_imgs = aplanar(registros_test)

    ds_train = make_dataset(rutas_tr, labels_tr, cfg.IMG_SIZE, cfg.BATCH_SIZE, augment=True, shuffle=True)
    ds_val   = make_dataset(rutas_val, labels_val, cfg.IMG_SIZE, cfg.BATCH_SIZE) if len(rutas_val) else None
    ds_test  = make_dataset(rutas_test, labels_test_imgs, cfg.IMG_SIZE, cfg.BATCH_SIZE)

    pesos        = compute_class_weight("balanced", classes=np.unique(labels_tr), y=labels_tr)
    class_weight = {i: float(pesos[i]) for i in range(len(pesos))}

    model, base = build_model(n_clases, cfg.IMG_SIZE)
    verbosity   = 1 if args.verbose else 0

    callbacks = []
    if ds_val is not None:
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, monitor="val_loss", verbose=0),
        ]

    fit_kwargs = dict(class_weight=class_weight, callbacks=callbacks, verbose=verbosity)
    if ds_val is not None:
        fit_kwargs["validation_data"] = ds_val

    # Fase 1 — cabeza con base congelada
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(ds_train, epochs=args.epochs_fase1, **fit_kwargs)

    # Fase 2 — fine-tuning de las últimas 30 capas
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(ds_train, epochs=args.epochs_fase2, **fit_kwargs)

    # Predicción sobre imágenes del test
    y_proba_imgs = model.predict(ds_test, verbose=0)

    # Agregar predicciones por participante (promedio de probabilidades)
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

    f1, auc = calcular_metricas(y_true_part, y_pred_part, y_proba_part, n_clases)

    tf.keras.backend.clear_session()
    return f1, auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, required=True, choices=cfg.DURACIONES_VENTANA,
                        help="Duración de ventana en segundos")
    parser.add_argument("--epochs-fase1", type=int, default=cfg.EPOCHS_FASE1)
    parser.add_argument("--epochs-fase2", type=int, default=cfg.EPOCHS_FASE2)
    parser.add_argument("--verbose", action="store_true",
                        help="Mostrar progreso de épocas por fold")
    args = parser.parse_args()

    ruta_imagenes_dur = cfg.RUTA_IMAGENES / f"{args.window}s"
    if not ruta_imagenes_dur.exists():
        raise SystemExit(f"No existe {ruta_imagenes_dur} — ejecuta preprocesar.py primero.")

    clases_presentes = sorted(d.name for d in ruta_imagenes_dur.iterdir() if d.is_dir())
    label2idx = {clase: i for i, clase in enumerate(clases_presentes)}
    idx2label = {v: k for k, v in label2idx.items()}
    n_clases  = len(label2idx)

    print(f"Ventana   : {args.window}s")
    print(f"Clases    : {label2idx}")

    registros = construir_registros_imagenes(ruta_imagenes_dur, label2idx)
    print(f"Participantes: {len(registros)}")
    dist = Counter(r["label_idx"] for r in registros)
    for idx, n in sorted(dist.items()):
        print(f"  {idx2label[idx]:<35} {n}")

    cfg.RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    ruta_csv  = cfg.RUTA_RESULTADOS / f"mobilenet_{args.window}s.csv"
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
            print(f"[R{repeat+1} F{fold+1}] saltando (ya completado)")
            continue

        registros_train = [registros[i] for i in train_idx]
        registros_test  = [registros[i] for i in test_idx]
        n_imgs_train    = sum(len(r["rutas"]) for r in registros_train)
        n_imgs_test     = sum(len(r["rutas"]) for r in registros_test)

        print(
            f"[R{repeat+1} F{fold+1}] "
            f"participantes train={len(registros_train)} test={len(registros_test)} | "
            f"imágenes train={n_imgs_train} test={n_imgs_test}",
            flush=True,
        )

        f1, auc = entrenar_fold(registros_train, registros_test, n_clases, args)
        print(f"         F1 macro={f1:.4f}  AUC macro={auc:.4f}")

        guardar_resultado(ruta_csv, {
            "window_sec": args.window,
            "repeat":     repeat,
            "fold":       fold,
            "f1_macro":   round(f1, 6),
            "auc_macro":  round(auc, 6),
        })

    # Resumen final leyendo todo el CSV (incluye folds de sesiones anteriores)
    rows     = leer_resultados_csv(ruta_csv)
    all_f1   = [float(r["f1_macro"])  for r in rows]
    all_auc  = [float(r["auc_macro"]) for r in rows]

    print(f"\n{'='*50}")
    print(f"Resultados finales — MobileNetV2 — ventana {args.window}s")
    print(f"Folds completados : {len(rows)} / {cfg.N_SPLITS * cfg.N_REPEATS}")
    print(f"F1  macro         : {np.mean(all_f1):.4f} ± {np.std(all_f1):.4f}")
    print(f"AUC macro         : {np.mean(all_auc):.4f} ± {np.std(all_auc):.4f}")
    print(f"Guardado en       : {ruta_csv}")


if __name__ == "__main__":
    main()
