import sys
import traceback
from worker.config import validate_config, WARMUP_MODE, HUGGINGFACE_TOKEN
from worker.client import BackendClient
from worker.heartbeat import HeartbeatManager
from worker.transcription import WhisperEngine
from worker.diarization import PyannoteDiarizer
from worker.pipeline import process_session_job

def run_warmup():
    """Modo warmup: Pre-descarga y precarga modelos en memoria/disco."""
    print("🔥 Ejecutando Warmup de modelos de IA...")
    whisper = WhisperEngine()
    whisper.load_model()
    if HUGGINGFACE_TOKEN:
        try:
            diarizer = PyannoteDiarizer()
            diarizer.load_pipeline()
        except Exception as e:
            print(f"⚠️ Warmup de Pyannote omitido o falló: {e}")
    print("✅ Warmup finalizado con éxito.")
    sys.exit(0)

def run_worker_loop():
    """
    Bucle principal de ejecución del worker GPU en modo cola continua.
    Reclama trabajos del backend, procesa la sesión, envía latidos y se autodestruye
    limpiamente cuando la cola queda vacía.
    """
    validate_config(is_warmup=WARMUP_MODE)
    
    if WARMUP_MODE:
        run_warmup()
        
    client = BackendClient()
    
    # 1. Precarga de modelos Singleton en GPU VRAM
    print("\n🧠 Inicializando motores de IA en GPU VRAM...")
    whisper_engine = WhisperEngine()
    whisper_engine.load_model()
    
    diarizer = PyannoteDiarizer()
    if HUGGINGFACE_TOKEN:
        try:
            diarizer.load_pipeline()
        except Exception as e:
            print(f"⚠️ Pyannote no pudo precargarse al inicio ({e}). Se reintentará bajo demanda.")
            
    # 2. Bucle continuo de atención a la cola
    sessions_processed = 0
    print("\n🚀 Worker GPU listo y a la escucha de la cola de sesiones.")
    
    while True:
        print("\n" + "=" * 60)
        print("🔍 Consultando cola de procesamiento en el backend...")
        job = client.claim_next_job()
        
        # Si no hay más sesiones en la cola, el worker concluye su labor
        if not job or not job.get("has_job"):
            print("💤 No hay más sesiones pendientes en la cola.")
            print(f"🎉 Ciclo completado. Total de sesiones procesadas en esta ejecución: {sessions_processed}")
            print("=" * 60)
            # Salir con código 0 permite que el script de inicio de la VM ejecute el DELETE de Compute Engine
            sys.exit(0)
            
        session_id = job["session_id"]
        sessions_processed += 1
        print(f"💼 Trabajo reclamado: Sesión {session_id} (Procesamiento #{sessions_processed})")
        
        # 3. Iniciar heartbeat en background para esta sesión
        heartbeat = HeartbeatManager(client, session_id)
        heartbeat.start()
        
        try:
            # 4. Procesar la sesión (Virtual o Presencial)
            duration = process_session_job(job, whisper_engine, diarizer)
            
            # 5. Detener heartbeat y notificar finalización
            heartbeat.stop()
            client.notify_transcription_ready(session_id, duration)
            print(f"✅ Sesión {session_id} completada exitosamente.")
            
        except Exception as e:
            heartbeat.stop()
            err_msg = str(e)
            print(f"\n❌ ERROR PROCESANDO SESIÓN {session_id}: {err_msg}")
            traceback.print_exc()
            
            # Reportar falla granular al backend para reintento o alerta
            client.report_failure(session_id, err_msg)
            print(f"⚠️ Fallo de sesión {session_id} registrado. Continuando con la siguiente sesión en cola...")
