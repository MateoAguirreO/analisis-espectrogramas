#!/usr/bin/env python
"""
Genera espectrogramas Mel para las duraciones de ventana configuradas.

Uso:
    python src/preprocesar.py                 # todas las duraciones
    python src/preprocesar.py --window 2      # solo 2 segundos
    python src/preprocesar.py --limpiar       # borra imágenes existentes primero
"""

import argparse
import shutil
import sys
from pathlib import Path
from collections import Counter
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).parent))

try:
    import config as cfg
except ImportError:
    raise SystemExit("Crea src/config.py con tus rutas.")

from utils_audio import cargar_audio, segmentar, ventana_a_imagen
from utils_cv import leer_participantes


def procesar_duracion(participantes, duracion, clases_presentes):
    ruta_dur = cfg.RUTA_IMAGENES / f"{duracion}s"
    for clase in clases_presentes:
        (ruta_dur / clase).mkdir(parents=True, exist_ok=True)

    n_total, errores = 0, []
    print(f"\n=== Ventana {duracion}s ===")
    for p in tqdm(participantes, desc=f"{duracion}s"):
        try:
            signal, sr = cargar_audio(p["audio"], sr=cfg.SR)
            ventanas   = segmentar(signal, sr, duracion, cfg.SOLAPAMIENTO)
            if not ventanas:
                errores.append(f"{p['codigo']}: audio muy corto para {duracion}s")
                continue
            for i, v in enumerate(ventanas):
                img    = ventana_a_imagen(
                    v, sr,
                    n_mels=cfg.N_MELS, n_fft=cfg.N_FFT, hop_length=cfg.HOP_LENGTH,
                    f_min=cfg.F_MIN, f_max=cfg.F_MAX,
                    img_size=cfg.IMG_SIZE, colormap=cfg.COLORMAP,
                )
                nombre = f"{p['codigo']}_w{str(i).zfill(2)}.png"
                img.save(ruta_dur / p["clase"] / nombre)
                n_total += 1
        except Exception as e:
            errores.append(f"{p['codigo']}: {e}")

    print(f"  Imágenes generadas: {n_total}")
    for e in errores:
        print(f"  ERROR: {e}")
    return n_total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, choices=cfg.DURACIONES_VENTANA)
    parser.add_argument("--limpiar", action="store_true")
    args = parser.parse_args()

    duraciones = [args.window] if args.window else cfg.DURACIONES_VENTANA

    participantes    = leer_participantes(cfg.RUTA_EXCEL, cfg.RUTA_MUESTRAS, cfg.DX_COLUMNA, cfg.MODO)
    clases_presentes = sorted(set(p["clase"] for p in participantes))

    print(f"Participantes: {len(participantes)}")
    print(f"Clases: {clases_presentes}")
    dist = Counter(p["clase"] for p in participantes)
    for clase, n in sorted(dist.items()):
        print(f"  {clase:<35} {n}")

    for dur in duraciones:
        ruta_dur = cfg.RUTA_IMAGENES / f"{dur}s"
        if args.limpiar and ruta_dur.exists():
            shutil.rmtree(ruta_dur)
            print(f"Limpiado: {ruta_dur}")
        procesar_duracion(participantes, dur, clases_presentes)

    print("\nPreprocesamiento completo.")


if __name__ == "__main__":
    main()
