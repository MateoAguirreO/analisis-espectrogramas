#!/usr/bin/env python
"""
Genera imágenes de forma de onda (amplitud vs tiempo) para CNN.
Sin filtros — señal cruda normalizada, fondo blanco, línea negra.

Uso:
    python src/preprocesar_waveform.py --dx ansiedad
    python src/preprocesar_waveform.py --dx depresion --window 2
    python src/preprocesar_waveform.py --dx ansiedad --limpiar
"""

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg
from utils_audio import cargar_audio, segmentar, ventana_a_waveform_imagen
from utils_cv import leer_participantes_carpetas


def procesar_duracion(participantes, duracion, ruta_out):
    for lbl in [0, 1]:
        (ruta_out / str(lbl)).mkdir(parents=True, exist_ok=True)

    n_total, errores = 0, []
    print(f"\n=== Ventana {duracion}s ===")
    for p in tqdm(participantes, desc=f"{duracion}s"):
        try:
            signal, sr = cargar_audio(p["audio"], sr=cfg.SR)
            ventanas   = segmentar(signal, sr, duracion, cfg.SOLAPAMIENTO)
            if not ventanas:
                errores.append(f"{p['codigo']}: audio muy corto")
                continue
            for i, v in enumerate(ventanas):
                img    = ventana_a_waveform_imagen(v, cfg.IMG_SIZE)
                nombre = f"{p['codigo']}_w{str(i).zfill(2)}.png"
                img.save(ruta_out / str(p["label_idx"]) / nombre)
                n_total += 1
        except Exception as e:
            errores.append(f"{p['codigo']}: {e}")

    print(f"  Imágenes generadas: {n_total}")
    for e in errores:
        print(f"  ERROR: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dx",      required=True, choices=list(cfg.DX_CARPETAS))
    parser.add_argument("--window",  type=int, choices=cfg.DURACIONES_VENTANA)
    parser.add_argument("--limpiar", action="store_true")
    args = parser.parse_args()

    ruta_wav      = cfg.DX_CARPETAS[args.dx]
    participantes = leer_participantes_carpetas(ruta_wav)
    duraciones    = [args.window] if args.window else cfg.DURACIONES_VENTANA

    print(f"DX: {args.dx}  |  Participantes: {len(participantes)}")
    dist = Counter(p["label_idx"] for p in participantes)
    for lbl, n in sorted(dist.items()):
        print(f"  clase {lbl}: {n}")

    for dur in duraciones:
        ruta_out = cfg.RUTA_WAVEFORM / args.dx / f"{dur}s"
        if args.limpiar and ruta_out.exists():
            shutil.rmtree(ruta_out)
            print(f"Limpiado: {ruta_out}")
        procesar_duracion(participantes, dur, ruta_out)

    print("\nPreprocesamiento completo.")


if __name__ == "__main__":
    main()
