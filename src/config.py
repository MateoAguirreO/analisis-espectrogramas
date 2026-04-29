from pathlib import Path

_ROOT = Path(__file__).parent.parent  # src/ -> raíz del proyecto

RUTA_EXCEL    = _ROOT / ".MUESTRAS_SAMANÁ" / "Base de Datos Trabajo de campo RESULTADOS.xlsx"
RUTA_MUESTRAS = _ROOT / ".MUESTRAS_SAMANÁ" / "Muestras"

DX_COLUMNA = "DEPRESION"   # "DEPRESION" o "ANSIEDAD"
MODO       = "multiclase"  # "multiclase" o "binario"

DURACIONES_VENTANA = [2, 3, 4, 10]  # segundos
SOLAPAMIENTO       = 0.5

SR         = 16000
N_MELS     = 128
N_FFT      = 1024
HOP_LENGTH = 512
F_MIN      = 50
F_MAX      = 8000
IMG_SIZE   = (224, 224)
COLORMAP   = "magma"

import os as _os
RUTA_IMAGENES = (
    Path("/home/mateoa/imagenes_espectrogramas")
    if _os.name == "posix" and Path("/home/mateoa/imagenes_espectrogramas").exists()
    else _ROOT / "imagenes_espectrogramas"
)
RUTA_MODELOS    = _ROOT / "modelos"
RUTA_RESULTADOS = _ROOT / "resultados"

BATCH_SIZE   = 16
EPOCHS_FASE1 = 5
EPOCHS_FASE2 = 15

N_SPLITS     = 5
N_REPEATS    = 3
RANDOM_STATE = 42
