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
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
GCP_PROJECT = os.environ.get("GCP_PROJECT", "webnotaio")

# Rutas temporales y comportamiento
TEMP_DIR = os.environ.get("TEMP_DIR", "/tmp/notaio_worker")
HEARTBEAT_INTERVAL_SECONDS = int(os.environ.get("HEARTBEAT_INTERVAL_SECONDS", "45"))
WARMUP_MODE = os.environ.get("WARMUP_MODE", "false").lower() == "true"

# ====================================================================
# CONFIGURACIÓN DIARIZACIÓN PRESENCIAL (ANTI-ANISOTROPÍA Y CLÍNICA 1 A 1)
# ====================================================================
# Calibrada para evitar el colapso cónico por respuesta de sala/parlante y
# romper el arrastre de masa (mass drag) del paciente sobre el terapeuta.
DIARIZATION_PRESENCIAL_CONFIG = {
    "clustering": {
        # 'complete' (enlace máximo) evita que la nube densa del paciente absorba al terapeuta
        "method": os.environ.get("DIARIZATION_CLUSTERING_METHOD", "complete"),
        # 0.52 comprime el radio de tolerancia intra-clase, forzando repulsión entre timbres
        "threshold": float(os.environ.get("DIARIZATION_CLUSTERING_THRESHOLD", "0.52")),
        "metric": os.environ.get("DIARIZATION_CLUSTERING_METRIC", "cosine"),
        "min_cluster_size": int(os.environ.get("DIARIZATION_MIN_CLUSTER_SIZE", "6")) if os.environ.get("DIARIZATION_MIN_CLUSTER_SIZE") else None,
    },
    "segmentation": {
        # 0.40 no descarta voces suaves o más lejanas a la cápsula de captura
        "threshold": float(os.environ.get("DIARIZATION_SEGMENTATION_THRESHOLD", "0.40")),
        # 0.06s reconoce monosílabos breves ("sí", "no", "bien") sin descartarlos como ruido
        "min_duration_on": float(os.environ.get("DIARIZATION_MIN_DURATION_ON", "0.06")),
        # 0.04s corta el turno en micro-pausas, evitando contaminar el vector del terapeuta
        "min_duration_off": float(os.environ.get("DIARIZATION_MIN_DURATION_OFF", "0.04")),
    },
    "pipeline_call": {
        # Forzar topología binaria estricta de 2 raíces en el árbol aglomerativo
        "num_speakers": int(os.environ.get("DIARIZATION_NUM_SPEAKERS", "2")),
        "min_speakers": int(os.environ.get("DIARIZATION_MIN_SPEAKERS", "2")),
        "max_speakers": int(os.environ.get("DIARIZATION_MAX_SPEAKERS", "2")),
    },
    "assign_word_speakers": {
        # False respeta fronteras acústicas y evita reasignar palabras cortas al turno adyacente
        "fill_nearest": os.environ.get("DIARIZATION_FILL_NEAREST", "false").lower() == "true",
        "tolerance": float(os.environ.get("DIARIZATION_TOLERANCE", "0.08")) if os.environ.get("DIARIZATION_TOLERANCE") else None,
    },
    "alignment": {
        "interpolate_method": os.environ.get("DIARIZATION_INTERPOLATE_METHOD", "nearest"),
        "return_char_alignments": os.environ.get("DIARIZATION_RETURN_CHAR_ALIGNMENTS", "false").lower() == "true",
    },
    "anomaly_detection": {
        # Si el hablante minoritario representa < 5% del tiempo, se activa el rescate semántico
        "min_speaker_ratio": float(os.environ.get("DIARIZATION_MIN_SPEAKER_RATIO", "0.05")),
    }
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
    print(f"⚙️ Diarización Presencial: Método={DIARIZATION_PRESENCIAL_CONFIG['clustering']['method']} | "
          f"Umbral={DIARIZATION_PRESENCIAL_CONFIG['clustering']['threshold']} | "
          f"Speakers={DIARIZATION_PRESENCIAL_CONFIG['pipeline_call']['num_speakers']}")
    print("=" * 60)
