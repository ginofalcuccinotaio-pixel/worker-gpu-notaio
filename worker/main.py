import sys
import gc
import time
import traceback
from worker.config import validate_config, WARMUP_MODE, HUGGINGFACE_TOKEN
from worker.client import BackendClient
from worker.heartbeat import HeartbeatManager
from worker.transcription import WhisperEngine
from worker.pipeline_virtual import process_virtual_session
from worker.pipeline_presencial import process_presencial_session
from worker.diarization import PyannoteDiarizer

def cleanup_vram_between_sessions():
    """
    Libera memoria no referenciada y vacía la caché de CUDA entre sesiones
    para evitar fragmentación y OOM tras procesar múltiples sesiones.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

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
    Bucle principal de ejecución del worker GPU.
    Reclama trabajos del backend vía /claim-next, despacha al pipeline
    correspondiente (Virtual o Presencial) y se autodestruye limpiamente (exit 0)
    cuando no quedan sesiones pendientes en la cola.
    """
    validate_config(is_warmup=WARMUP_MODE)
    
    if WARMUP_MODE:
        run_warmup()
        
    client = BackendClient()
    
    # 1. Precarga de Whisper en GPU VRAM desde disco local
    print("\n🧠 Inicializando motores de IA en GPU VRAM...")
    whisper_engine = WhisperEngine()
    whisper_engine.load_model()
    
    # 2. Pyannote en lazy-loading (ahorra ~2GB VRAM si solo hay sesiones virtuales)
    diarizer = PyannoteDiarizer()
    
    # 3. Bucle continuo de atención a la cola
    sessions_processed = 0
    print("\n🚀 Worker GPU listo y a la escucha de la cola de sesiones.")
    
    while True:
        print("\n" + "=" * 60)
        print("🔍 Consultando cola de procesamiento en el backend...")
        job = None
        for attempt in range(1, 4):
            job = client.claim_next_job()
            if job and job.get("error") and attempt < 3:
                wait_s = attempt * 3
                print(f"⏳ Error transitorio reclamando trabajo ({job.get('error')}). Reintentando en {wait_s}s ({attempt}/3)...")
                time.sleep(wait_s)
                continue
            break
        
        # Si no hay más sesiones en la cola, el worker concluye su labor
        if not job or not job.get("has_job"):
            print("💤 No hay más sesiones pendientes en la cola.")
            print(f"🎉 Ciclo completado. Total de sesiones procesadas en esta ejecución: {sessions_processed}")
            print("=" * 60)
            # Exit 0 permite que el script de inicio de la VM ejecute el DELETE de Compute Engine
            sys.exit(0)
            
        session_id = job["session_id"]
        is_presential = job.get("is_presential", False)
        sessions_processed += 1
        
        modality_label = "PRESENCIAL" if is_presential else "VIRTUAL"
        print(f"💼 Trabajo reclamado: Sesión {session_id} [{modality_label}] (Procesamiento #{sessions_processed})")
        
        # Iniciar heartbeat en background para esta sesión
        heartbeat = HeartbeatManager(client, session_id)
        heartbeat.start()
        
        try:
            # Despacho al pipeline correspondiente
            if is_presential:
                print(f"🎤 [Sesión {session_id}] Modo PRESENCIAL detectado.")
                
                # Carga lazy de Pyannote con heartbeats preventivos (no bloqueante: si falla, Gemini etiqueta)
                if diarizer.pipeline is None:
                    print("🎯 Cargando Pyannote Audio 3.1 en GPU VRAM por primera vez...")
                    client.send_heartbeat(session_id)
                    try:
                        diarizer.load_pipeline()
                        print("✅ Pyannote Audio 3.1 cargado en GPU VRAM con éxito.")
                    except Exception as load_err:
                        print(f"⚠️ No se pudo precargar Pyannote ({load_err}). Se usará etiquetado semántico con Gemini.")
                    client.send_heartbeat(session_id)
                    
                duration = process_presencial_session(job, whisper_engine, diarizer)
            else:
                print(f"💻 [Sesión {session_id}] Modo VIRTUAL detectado (Host / Guest)...")
                duration = process_virtual_session(job, whisper_engine)
                
            # Detener heartbeat y notificar finalización exitosa (con reintentos ante fallos transitorios)
            heartbeat.stop()
            notified = False
            for attempt in range(1, 4):
                if client.notify_transcription_ready(session_id, duration):
                    notified = True
                    break
                if attempt < 3:
                    wait_s = attempt * 5
                    print(f"⏳ Reintentando webhook transcription-ready para sesión {session_id} en {wait_s}s ({attempt}/3)...")
                    time.sleep(wait_s)

            if notified:
                print(f"✅ Sesión {session_id} completada exitosamente ({duration}s).")
            else:
                err_msg = "No se pudo confirmar transcription-ready con el backend tras 3 intentos."
                print(f"❌ [Sesión {session_id}] {err_msg}")
                client.report_failure(session_id, err_msg)
            
        except Exception as e:
            heartbeat.stop()
            err_msg = str(e)
            print(f"\n❌ ERROR PROCESANDO SESIÓN {session_id}: {err_msg}")
            traceback.print_exc()
            
            # Reportar falla al backend para reintento o alerta
            client.report_failure(session_id, err_msg)
            print(f"⚠️ Fallo de sesión {session_id} registrado. Continuando con la siguiente sesión en cola...")
            
        finally:
            # Limpieza de VRAM entre sesiones para prevenir fragmentación / OOM
            cleanup_vram_between_sessions()
