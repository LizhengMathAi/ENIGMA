export P3_CACHE="${P3_CACHE:-$HOME/.cache/gradient-agent/p3}"
export PYTHONPATH="$P3_CACHE/dinov2-7764ea0f912e53c92e82eb78a2a1631e92725fc8:$P3_CACHE/mmcv-1.6.1:$P3_CACHE/mmsegmentation-0.27.0:$P3_CACHE/python"
export XFORMERS_DISABLED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
if [[ -z "${CUDACXX:-}" && -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]];then export CUDACXX="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc";fi
