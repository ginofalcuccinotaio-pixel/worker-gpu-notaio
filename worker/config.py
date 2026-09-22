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
    print("=" * 60)
