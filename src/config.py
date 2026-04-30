from pathlib import Path

_ROOT = Path(__file__).parent.parent

RUTA_CLASIFICACION = Path.home() / "Proyectos" / "Psiquiatria Mateo" / "Clasificación Final"

DX_CARPETAS = {
    "ansiedad":  RUTA_CLASIFICACION / "Ansiedad"  / "wav",
    "depresion": RUTA_CLASIFICACION / "Depresión" / "wav",
}

RUTA_WAVEFORM   = Path.home() / "imagenes_waveform"
RUTA_RESULTADOS = _ROOT / "resultados"
RUTA_MODELOS    = _ROOT / "modelos"

SR                 = 16000
SOLAPAMIENTO       = 0.5
DURACIONES_VENTANA = [2, 3, 4, 10]

IMG_SIZE = (224, 224)

BATCH_SIZE   = 16
EPOCHS_FASE1 = 5
EPOCHS_FASE2 = 15
N_SPLITS     = 5
N_REPEATS    = 5
RANDOM_STATE = 42
