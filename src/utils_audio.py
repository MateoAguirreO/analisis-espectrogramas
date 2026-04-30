import io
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


def ventana_a_waveform_imagen(ventana, img_size=(224, 224)):
    w, h = img_size
    fig, ax = plt.subplots(figsize=(w / 100, h / 100), dpi=100)
    norm = ventana / (np.abs(ventana).max() + 1e-8)
    ax.plot(norm, color="black", linewidth=0.6)
    ax.set_xlim(0, len(norm) - 1)
    ax.set_ylim(-1.05, 1.05)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", pad_inches=0,
                facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize(img_size, Image.LANCZOS)
