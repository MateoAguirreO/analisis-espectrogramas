import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
from PIL import Image

warnings.filterwarnings("ignore")


def cargar_audio(ruta, sr=16000):
    return librosa.load(str(ruta), sr=sr, mono=True)


def segmentar(signal, sr, duracion, solapamiento=0.5):
    n    = int(duracion * sr)
    paso = int(n * (1 - solapamiento))
    ventanas, i = [], 0
    while i + n <= len(signal):
        ventanas.append(signal[i: i + n])
        i += paso
    return ventanas


def ventana_a_imagen(
    ventana, sr,
    n_mels=128, n_fft=1024, hop_length=512,
    f_min=50, f_max=8000,
    img_size=(224, 224), colormap="magma",
):
    mel  = librosa.feature.melspectrogram(
        y=ventana, sr=sr,
        n_mels=n_mels, n_fft=n_fft, hop_length=hop_length,
        fmin=f_min, fmax=f_max,
    )
    db   = librosa.power_to_db(mel, ref=np.max)
    norm = (db - db.min()) / (db.max() - db.min() + 1e-8)
    rgb  = (plt.get_cmap(colormap)(norm)[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize(img_size, Image.LANCZOS)
