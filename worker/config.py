import os
import sys

# Compatibilidad UTF-8 para consolas de logging y Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ==========================================
# CONFIGURACIÓN Y VARIABLES DE ENTORNO
# ==========================================

BUCKET_NAME = os.environ.get("BUCKET_NAME", "notaio-clinical-sessions")
BACKEND_URL = os.environ.get("BACKEND_URL", "https://notaio-backend-1007838680332.us-central1.run.app").rstrip("/")
INTERNAL_WORKER_SECRET = os.environ.get("INTERNAL_WORKER_SECRET")

# Tokens de IA y modelos
HUGGINGFACE_TOKEN = os.environ.get("HUGGINGFACE_TOKEN")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
GEMINI_MODEL = (os.environ.get("GEMINI_MODEL") or "gemini-3-flash-preview").strip()
GCP_PROJECT = (os.environ.get("GCP_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or "webnotaio").strip()
ENABLE_SEMANTIC_CORRECTOR = os.environ.get("ENABLE_SEMANTIC_CORRECTOR", "true").lower() == "true"

# Rutas temporales y comportamiento
TEMP_DIR = os.environ.get("TEMP_DIR", "/tmp/notaio_worker")
HEARTBEAT_INTERVAL_SECONDS = int(os.environ.get("HEARTBEAT_INTERVAL_SECONDS", "45"))
WARMUP_MODE = os.environ.get("WARMUP_MODE", "false").lower() == "true"

# ====================================================================
# CONFIGURACIÓN DIARIZACIÓN PRESENCIAL (PYANNOTE 3.1 CALIBRADO 1 A 1)
# ====================================================================
# - method='complete' (enlace máximo con distancia coseno) evita el efecto cadena
#   ('mass drag') de 'centroid', donde la nube densa del paciente absorbe al terapeuta.
# - min_cluster_size=6 permite detectar al hablante minoritario sin capturar ruidos breves
#   (el default 12 de Pyannote colapsa a 1 solo hablante cuando uno interviene poco).
# - min_duration_off=0.04 preserva micro-pausas en cambios rápidos de turno.
DIARIZATION_PRESENCIAL_CONFIG = {
    "clustering": {
        "method": os.environ.get("DIARIZATION_CLUSTERING_METHOD", "complete"),
        "threshold": float(os.environ.get("DIARIZATION_CLUSTERING_THRESHOLD", "0.52")),
        "min_cluster_size": int(os.environ.get("DIARIZATION_MIN_CLUSTER_SIZE", "6")),
    },
    "segmentation": {
        "min_duration_off": float(os.environ.get("DIARIZATION_MIN_DURATION_OFF", "0.04")),
    },
    "pipeline_call": {
        "num_speakers": int(os.environ.get("DIARIZATION_NUM_SPEAKERS", "2")),
        "min_speakers": int(os.environ.get("DIARIZATION_MIN_SPEAKERS", "2")),
        "max_speakers": int(os.environ.get("DIARIZATION_MAX_SPEAKERS", "2")),
    },
    "assign_word_speakers": {
        # True asigna palabras cortas al hablante acústico más cercano en vez de dejarlas sin etiqueta
        "fill_nearest": os.environ.get("DIARIZATION_FILL_NEAREST", "true").lower() == "true",
    },
    "alignment": {
        "interpolate_method": os.environ.get("DIARIZATION_INTERPOLATE_METHOD", "nearest"),
        "return_char_alignments": os.environ.get("DIARIZATION_RETURN_CHAR_ALIGNMENTS", "false").lower() == "true",
    },
}

def validate_config(is_warmup: bool = False):
    """Valida que los secretos y endpoints requeridos estén presentes."""
    if is_warmup:
        return
        
    if not INTERNAL_WORKER_SECRET:
        print("❌ ERROR CRÍTICO: INTERNAL_WORKER_SECRET no está configurado.")
        print("   El worker no puede autenticarse contra el backend.")
        sys.exit(1)
        
    print("=" * 60)
    print("🚀 NOTAIO GPU WORKER - INICIALIZANDO (QUEUE MODE)")
    print("=" * 60)
    print(f"📡 Backend URL: {BACKEND_URL}")
    print(f"📂 Storage Bucket: {BUCKET_NAME}")
    print(f"🧠 Whisper Model: {WHISPER_MODEL} ({WHISPER_DEVICE})")
    print(f"🤖 Gemini Fallback Model: {GEMINI_MODEL}")
    print(f"🤗 HuggingFace Token: {'Configurado' if HUGGINGFACE_TOKEN else 'No configurado (Pyannote requerirá fallback)'}")
    print(f"📁 Directorio temporal: {TEMP_DIR}")
    print(f"⚙️ Diarización Presencial: Método={DIARIZATION_PRESENCIAL_CONFIG['clustering'].get('method', 'default')} | "
          f"Umbral={DIARIZATION_PRESENCIAL_CONFIG['clustering'].get('threshold', 'default')} | "
          f"MinCluster={DIARIZATION_PRESENCIAL_CONFIG['clustering'].get('min_cluster_size', 'default')} | "
          f"fill_nearest={DIARIZATION_PRESENCIAL_CONFIG['assign_word_speakers']['fill_nearest']} | "
          f"Speakers={DIARIZATION_PRESENCIAL_CONFIG['pipeline_call']['num_speakers']}")
    print("=" * 60)
