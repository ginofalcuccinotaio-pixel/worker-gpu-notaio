import os
import json
import shutil
from typing import Dict, Any, Tuple
from worker.config import BUCKET_NAME, TEMP_DIR
from worker.storage import download_blob, upload_blob
from worker.audio import (
    merge_ogg_to_flac,
    split_stereo_channels,
    convert_audio_to_mp3,
    convert_webm_to_wav
)
from worker.transcription import WhisperEngine
from worker.diarization import (
    whisper_segments_to_diarization,
    PyannoteDiarizer,
    diarize_with_gemini_fallback
)

def process_virtual_session(
    job: Dict[str, Any],
    whisper_engine: WhisperEngine,
    session_dir: str
) -> Tuple[list, int]:
    """
    Ejecuta el pipeline completo para sesiones virtuales (2 tracks separados).
    """
    session_id = job["session_id"]
    tracks = job.get("tracks", [])
    
    t_track = next((t for t in tracks if t.get("track_type") == "therapist_track"), None)
    p_track = next((t for t in tracks if t.get("track_type") == "patient_track"), None)
    
    # Fallback si no vinieron con ese track_type exacto pero hay 2 tracks
    if not t_track or not p_track:
        if len(tracks) >= 2:
            t_track = tracks[0]
            p_track = tracks[1]
        else:
            raise ValueError(f"Sesión virtual {session_id} requiere al menos 2 tracks (encontrados: {len(tracks)})")
            
    local_t_ogg = os.path.join(session_dir, "terapeuta.ogg")
    local_p_ogg = os.path.join(session_dir, "paciente.ogg")
    local_flac = os.path.join(session_dir, "session_merged.flac")
    local_mp3 = os.path.join(session_dir, "audio.mp3")
    left_wav = os.path.join(session_dir, "left.wav")
    right_wav = os.path.join(session_dir, "right.wav")
    output_json = os.path.join(session_dir, "diarized_transcript.json")
    
    # 1. Descargas de GCS
    print(f"\n📥 [Sesión {session_id}] Descargando tracks virtuales...")
    download_blob(BUCKET_NAME, t_track["gcs_path"], local_t_ogg)
    download_blob(BUCKET_NAME, p_track["gcs_path"], local_p_ogg)
    
    # 2. Fusión estéreo sincronizada con FFmpeg
    t_start = t_track.get("started_at", 0)
    p_start = p_track.get("started_at", 0)
    merge_ogg_to_flac(local_t_ogg, local_p_ogg, t_start, p_start, local_flac)
    
    # 3. Conversión a MP3 para frontend
    convert_audio_to_mp3(local_flac, local_mp3)
    
    # 4. Separación de canales mono para Whisper
    split_stereo_channels(local_flac, left_wav, right_wav)
    
    # 5. Transcripción con Whisper
    terapeuta_segments = whisper_engine.transcribe(left_wav, "Terapeuta")
    paciente_segments = whisper_engine.transcribe(right_wav, "Paciente")
    
    # 6. Diarización
    dialogo = whisper_segments_to_diarization(terapeuta_segments, paciente_segments)
    
    # 7. Guardar JSON local
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(dialogo, f, ensure_ascii=False, indent=2)
        
    # 8. Subida de artefactos a GCS
    dest_blob_json = f"transcripts/{session_id}/diarized_transcript.json"
    dest_blob_mp3 = f"processed/{session_id}/audio.mp3"
    upload_blob(BUCKET_NAME, output_json, dest_blob_json)
    upload_blob(BUCKET_NAME, local_mp3, dest_blob_mp3)
    
    duration = int(dialogo[-1].get("segundos_exactos", 0)) if dialogo else 0
    return dialogo, duration

def process_presencial_session(
    job: Dict[str, Any],
    whisper_engine: WhisperEngine,
    diarizer: PyannoteDiarizer,
    session_dir: str
) -> Tuple[list, int]:
    """
    Ejecuta el pipeline completo para sesiones presenciales (1 track único de micrófono).
    """
    session_id = job["session_id"]
    tracks = job.get("tracks", [])
    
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
    print(f"\n📥 [Sesión {session_id}] Descargando audio presencial...")
    download_blob(BUCKET_NAME, track["gcs_path"], local_webm)
    
    # 2. Conversión a WAV mono 16kHz para Whisper/Pyannote
    convert_webm_to_wav(local_webm, local_wav)
    
    # 3. Conversión a MP3 para reproducción en frontend
    convert_audio_to_mp3(local_webm, local_mp3)
    
    # 4. Transcripción con Whisper
    segments = whisper_engine.transcribe(local_wav, "Presencial")
    
    # 5. Diarización acústica con Pyannote (o fallback a Gemini)
    try:
        dialogo = diarizer.diarize(local_wav, segments)
    except Exception as e:
        print(f"⚠️ Pyannote falló para sesión {session_id} ({e}). Recurriendo a fallback de Gemini.")
        dialogo = diarize_with_gemini_fallback(segments)
        
    # 6. Guardar JSON local
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(dialogo, f, ensure_ascii=False, indent=2)
        
    # 7. Subida de artefactos a GCS
    dest_blob_json = f"transcripts/{session_id}/diarized_transcript.json"
    dest_blob_mp3 = f"processed/{session_id}/audio.mp3"
    upload_blob(BUCKET_NAME, output_json, dest_blob_json)
    upload_blob(BUCKET_NAME, local_mp3, dest_blob_mp3)
    
    duration = int(dialogo[-1].get("segundos_exactos", 0)) if dialogo else 0
    return dialogo, duration

def process_session_job(
    job: Dict[str, Any],
    whisper_engine: WhisperEngine,
    diarizer: PyannoteDiarizer
) -> int:
    """
    Coordina la ejecución de una sesión puntual y garantiza la limpieza de temporales.
    Retorna la duración de la sesión en segundos.
    """
    session_id = job["session_id"]
    is_presential = job.get("is_presential", False)
    session_dir = os.path.join(TEMP_DIR, f"session_{session_id}")
    os.makedirs(session_dir, exist_ok=True)
    
    try:
        if is_presential:
            print(f"🎤 Procesando Sesión {session_id} en MODO PRESENCIAL...")
            _, duration = process_presencial_session(job, whisper_engine, diarizer, session_dir)
        else:
            print(f"💻 Procesando Sesión {session_id} en MODO VIRTUAL...")
            _, duration = process_virtual_session(job, whisper_engine, session_dir)
        return duration
    finally:
        # Limpieza absoluta de archivos pesados en disco local
        if os.path.exists(session_dir):
            shutil.rmtree(session_dir, ignore_errors=True)
            print(f"🧹 Temporales de sesión {session_id} eliminados de {session_dir}")
