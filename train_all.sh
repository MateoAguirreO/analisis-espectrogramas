#!/bin/bash
# Corre el pipeline completo: CNN (waveform) + Wav2Vec2 (base + xlsr)
# para Ansiedad y Depresión, todas las ventanas.
#
# Antes de correr:
#   1. Genera imágenes: python src/preprocesar_waveform.py --dx ansiedad
#                       python src/preprocesar_waveform.py --dx depresion
#   2. Lanza en tmux:   tmux new-session -d -s entrenamiento 'bash train_all.sh > /tmp/train.log 2>&1'

PROJ=$(cd "$(dirname "$0")" && pwd)
LOG=/tmp/train_all.log
NTFY=ntfy.sh/entrenamiento-mateo
cd "$PROJ"

notify() {
  curl -s -H "Title: $1" -d "$2" $NTFY > /dev/null
}

trap 'notify "ERROR — entrenamiento" "El script falló en: $BASH_COMMAND (línea $LINENO) — $(date)"; exit 1' ERR

run() {
  echo "" | tee -a $LOG
  echo "====== INICIO: $* — $(date) ======" | tee -a $LOG
  python3 "$@" 2>&1 | tee -a $LOG
  echo "====== FIN: $* — $(date) ======" | tee -a $LOG
}

for dx in ansiedad depresion; do
  for model in mobilenet vgg19 resnet50 efficientnet; do
    for window in 2 3 4 10; do
      run src/train_tf.py --dx $dx --window $window --model $model
    done
  done

  for window in 2 3 4 10; do
    run src/train_wav2vec2.py --dx $dx --window $window --modelo base  --batch 32
    run src/train_wav2vec2.py --dx $dx --window $window --modelo xlsr  --batch 16
  done
done

echo "" | tee -a $LOG
echo "====== ENTRENAMIENTO COMPLETO — $(date) ======" | tee -a $LOG

python3 src/tabla_resumen.py 2>&1 | tee -a $LOG

notify "Entrenamiento completo" "Pipeline finalizado — $(date). Revisa tabla_resumen.html"
