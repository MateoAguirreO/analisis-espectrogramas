# Analisis Espectrogramas

Pipeline de clasificacion binaria de riesgo (ansiedad / depresion) a partir de audio clinico.

## Estructura

```
src/
  config.py                  Rutas y parametros globales
  preprocesar_waveform.py    Genera imagenes de forma de onda desde audio
  train_tf.py                Entrena CNN (MobileNet, VGG19, ResNet50, EfficientNet)
  train_wav2vec2.py          Entrena Wav2Vec2 (base / xlsr-53)
  generar_informe.py         Genera informe HTML por modelo
  tabla_resumen.py           Genera tabla comparativa de todos los modelos
  utils_audio.py             Carga y segmentacion de audio
  utils_cv.py                Cross-validation y metricas

imagenes_waveform/           Imagenes generadas por preprocesar_waveform.py (ignorado en git)
resultados/                  Metricas y reportes de entrenamiento
train_all.sh                 Lanza el pipeline completo
```

## Resultados

```
resultados/
  tabla_resumen.html         Comparativa de todos los modelos (abrir en navegador)
  tabla_resumen.pdf          Version PDF de la tabla
  ansiedad/
    mobilenet_2s/            Informe HTML + CSV + OOF por modelo y ventana
    mobilenet_3s/
    mobilenet_4s/
    mobilenet_10s/
    vgg19_{2,3,4,10}s/
    resnet50_{2,3,4,10}s/
    efficientnet_{2,3,4,10}s/
    wav2vec2_base_{2,3,4,10}s/
    wav2vec2_xlsr_{2,3,4,10}s/
  depresion/
    (misma estructura que ansiedad)
```

Cada carpeta contiene:
- `{modelo}_{ventana}s.csv` — metricas por fold (accuracy, F1, AUC, etc.)
- `oof_predictions.csv` — predicciones out-of-fold acumuladas
- `{modelo}_{ventana}s.html` — informe detallado con graficas
- `{modelo}_{ventana}s.pdf` — version PDF del informe

## Reproducir

```bash
# 1. Crear entorno
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Generar imagenes de forma de onda
python src/preprocesar_waveform.py --dx ansiedad
python src/preprocesar_waveform.py --dx depresion

# 3. Lanzar entrenamiento completo
tmux new-session -d -s entrenamiento 'bash train_all.sh > /tmp/train.log 2>&1'
tail -f /tmp/train.log

# 4. Tabla resumen
python src/tabla_resumen.py
```

## Configuracion

Editar `src/config.py` para ajustar rutas de datos, numero de folds, ventanas y batch size.

## Modelos

| Modelo | Tipo | Parametros |
|--------|------|-----------|
| MobileNetV2 | CNN sobre waveform | 3.4M |
| VGG19 | CNN sobre waveform | 143M |
| ResNet50 | CNN sobre waveform | 25M |
| EfficientNetB0 | CNN sobre waveform | 5.3M |
| Wav2Vec2-base | Transformer 1D | 95M |
| Wav2Vec2-XLSR-53 | Transformer 1D multilingue | 317M |

Evaluacion: RepeatedStratifiedKFold 5x5 (25 folds), split a nivel de participante.
