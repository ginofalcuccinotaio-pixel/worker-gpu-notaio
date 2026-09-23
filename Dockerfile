# 1. BASE: Imagen oficial de PyTorch 2.4.0 con CUDA 12.1, cuDNN 9 y Python 3.11 nativo
# Optimizada para GPUs Nvidia T4 en Google Cloud Compute Engine.
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

# 2. METADATA: Evita bloqueos interactivos durante la instalación
ENV DEBIAN_FRONTEND=noninteractive

# 3. DIRECTORIO DE TRABAJO
WORKDIR /app

# 4. DEPENDENCIAS DE SISTEMA:
# FFmpeg: Procesamiento, corte y sincronización de audio.
# Git: Necesario para dependencias y modelos de HuggingFace.
# libsndfile1: Decodificación de audio PCM/WAV para WhisperX.
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# 5. CONFIGURACIÓN NVIDIA: Habilita visibilidad total de GPU CUDA en el contenedor
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# 6. INSTALACIÓN DE LIBRERÍAS DE IA:
# Copiamos requirements primero para aprovechar la caché de capas de Docker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y torchvision

# 7. PRE-CACHE DE MODELOS EN EL BUILD:
# Guarda modelos en /app/models para evitar descargas en tiempo de ejecución en la VM
ENV HF_HOME=/app/models
ENV TORCH_HOME=/app/models
RUN mkdir -p /app/models

# Pre-descarga Whisper large-v3 y modelo de alineación wav2vec2 para español
RUN python3 -c 'from faster_whisper import WhisperModel; WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")'
RUN python3 -c 'import whisperx; whisperx.load_align_model("es", "cpu")'

# Pre-descarga opcional de Pyannote en build-time si se provee HF_TOKEN
ARG HF_TOKEN=""
RUN if [ -n "$HF_TOKEN" ]; then \
      python3 -c "import torch; \
try: \
    from torch.serialization import add_safe_globals; from torch.torch_version import TorchVersion; add_safe_globals([TorchVersion]); \
except Exception: pass; \
_orig = torch.load; torch.load = lambda *a, **k: _orig(*a, **{**k, 'weights_only': False}); \
from pyannote.audio import Pipeline; Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', use_auth_token='$HF_TOKEN')"; \
      echo "✅ Modelo Pyannote pre-cacheado con éxito."; \
    else \
      echo "ℹ️ HF_TOKEN no provisto en build-arg; Pyannote se descargará en el primer arranque de la VM o persistirá en la Gold Image."; \
    fi

# 8. CÓDIGO FUENTE: Copiamos el paquete del worker y el script de entrada
COPY worker/ ./worker/
COPY gpu_worker.py .

# 9. EJECUCIÓN: Inicia el bucle continuo del worker GPU
CMD ["python", "gpu_worker.py"]
