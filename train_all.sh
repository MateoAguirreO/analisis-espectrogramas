#!/bin/bash
# Entrena todos los modelos TF + Wav2Vec2 para todas las ventanas.
# Ajusta PROJ y LOG según tu entorno antes de correr.
#
# WSL (Windows):  PROJ=/mnt/c/Users/USUARIO/Documents/Maestria/analisis-espectrogramas
# Linux nativo:   PROJ=$(cd "$(dirname "$0")" && pwd)

PROJ=$(cd "$(dirname "$0")" && pwd)
LOG=/tmp/train_all.log

# ── GPU setup (solo necesario en WSL; en Linux nativo con CUDA propio omitir) ──
if grep -qi microsoft /proc/version 2>/dev/null; then
  PY_PKGS=$(python3 -c "import site; print(site.getusersitepackages())" 2>/dev/null || echo "")
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib:\
${PY_PKGS}/nvidia/cublas/lib:\
${PY_PKGS}/nvidia/cuda_cupti/lib:\
${PY_PKGS}/nvidia/cuda_nvrtc/lib:\
${PY_PKGS}/nvidia/cuda_runtime/lib:\
${PY_PKGS}/nvidia/cudnn/lib:\
${PY_PKGS}/nvidia/cufft/lib:\
${PY_PKGS}/nvidia/curand/lib:\
${PY_PKGS}/nvidia/cusolver/lib:\
${PY_PKGS}/nvidia/cusparse/lib:\
${PY_PKGS}/nvidia/nccl/lib:\
${PY_PKGS}/nvidia/nvjitlink/lib
fi

cd "$PROJ"

# ── Modelos TF (Mel spectrograms + CNN) ───────────────────────────────────────
for model in mobilenet vgg19 resnet50 efficientnet; do
  for window in 2 3 4 10; do
    echo "" | tee -a $LOG
    echo "======================================" | tee -a $LOG
    echo "INICIO: $model ventana ${window}s  $(date)" | tee -a $LOG
    echo "======================================" | tee -a $LOG
    python3 src/train_tf.py --window $window --model $model 2>&1 \
      | grep -v "^I0000\|^W0000\|^E0000\|absl\|AVX2\|XLA\|cuDNN\|MLIR\|Merging\|Delay\|Compiled" \
      | tee -a $LOG
    echo "FIN: $model ${window}s  $(date)" | tee -a $LOG
  done
done

echo "" | tee -a $LOG
echo "====== TF COMPLETO $(date) ======" | tee -a $LOG

# ── Wav2Vec2 (1D audio crudo, PyTorch/HuggingFace) ───────────────────────────
for window in 2 3 4 10; do
  echo "" | tee -a $LOG
  echo "======================================" | tee -a $LOG
  echo "INICIO: wav2vec2 ventana ${window}s  $(date)" | tee -a $LOG
  echo "======================================" | tee -a $LOG
  python3 src/train_wav2vec2.py --window $window --batch 16 2>&1 | tee -a $LOG
  echo "FIN: wav2vec2 ${window}s  $(date)" | tee -a $LOG
done

echo "" | tee -a $LOG
echo "====== ENTRENAMIENTO COMPLETO $(date) ======" | tee -a $LOG
