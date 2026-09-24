import os
import json
import shutil
from typing import Dict, Any
from worker.config import BUCKET_NAME, TEMP_DIR
from worker.storage import download_blob, upload_blob
from worker.audio import convert_webm_to_wav, convert_audio_to_mp3
from worker.transcription import WhisperEngine
from worker.diarization import PyannoteDiarizer, diarize_with_gemini_fallback

def process_presencial_session(
    job: Dict[str, Any],
    whisper_engine: WhisperEngine,
    diarizer: PyannoteDiarizer
) -> int:
    """
    Ejecuta el pipeline de sesión presencial:
    1. Descarga el audio WebM del micrófono desde GCS.
    2. Convierte a WAV mono 16kHz y a MP3 con FFmpeg.
    3. Transcribe con Whisper.
    4. Diariza con Pyannote (o fallback Gemini).
    5. Sube los artefactos a GCS y limpia temporales locales.
    """
    session_id = job["session_id"]
    tracks = job.get("tracks", [])
    session_dir = os.path.join(TEMP_DIR, f"session_{session_id}")
    os.makedirs(session_dir, exist_ok=True)
    
    try:
        track = next((t for t in tracks if t.get("track_type") == "presential_audio"), None)
        if not track and tracks:
            track = tracks[0]
        if not track:
            raise ValueError(f"Sesión presencial {session_id} no tiene tracks disponibles")
            
        local_webm = os.path.join(session_dir, "presential.webm")
        local_wav = os.path.join(session_dir, "presential.wav")
        local_mp3 = os.path.join(session_dir, "audio.mp3")
        output_json = os.path.join(session_dir, "diarized_transcript.json")
        
        # 1. Descarga de GCS
        print(f"📥 [Sesión {session_id}] Descargando audio presencial...")
        download_blob(BUCKET_NAME, track["gcs_path"], local_webm)
        
        # 2. Conversión a WAV y MP3
        print(f"🎧 [Sesión {session_id}] Preparando formatos de audio (WAV 16kHz y MP3)...")
        convert_webm_to_wav(local_webm, local_wav)
        convert_audio_to_mp3(local_webm, local_mp3)
        
        # 3. Transcripción con Whisper
        print(f"🎙️ [Sesión {session_id}] Transcribiendo audio presencial...")
        segments = whisper_engine.transcribe(local_wav, "Presencial")
        
        # 4. Diarización acústica con Pyannote calibrada contra anisotropía
        diarization_config = job.get("diarization_config") or job.get("diarization_params")
        if diarization_config:
            print(f"⚙️ [Sesión {session_id}] Overrides de diarización detectados en job: {diarization_config}")
            
        print(f"🔍 [Sesión {session_id}] Ejecutando diarización acústica...")
        try:
            dialogo = diarizer.diarize(local_wav, segments, custom_config=diarization_config)
        except Exception as e:
            print(f"⚠️ Pipeline de diarización falló para sesión {session_id} ({e}). Recurriendo a fallback de Gemini.")
            dialogo = diarize_with_gemini_fallback(segments)
            
        # 5. Guardado local del JSON
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(dialogo, f, ensure_ascii=False, indent=2)
            
        # 6. Subida de artefactos a GCS
        print(f"☁️ [Sesión {session_id}] Subiendo artefactos a GCS...")
        upload_blob(BUCKET_NAME, output_json, f"transcripts/{session_id}/diarized_transcript.json")
        upload_blob(BUCKET_NAME, local_mp3, f"processed/{session_id}/audio.mp3")
        
        duration = int(dialogo[-1].get("segundos_exactos", 0)) if dialogo else 0
        return duration
        
    finally:
        if os.path.exists(session_dir):
            shutil.rmtree(session_dir, ignore_errors=True)
            print(f"🧹 Temporales de sesión {session_id} eliminados de {session_dir}")
