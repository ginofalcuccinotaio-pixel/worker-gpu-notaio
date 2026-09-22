import os
import json
import shutil
from typing import Dict, Any, Tuple, List
from worker.config import BUCKET_NAME, TEMP_DIR
from worker.storage import download_blob, upload_blob
from worker.audio import (
    merge_ogg_to_flac,
    convert_audio_to_mp3,
    split_stereo_channels
)
from worker.transcription import WhisperEngine

def is_therapist_track(track: Dict[str, Any]) -> bool:
    """Detecta si un track corresponde al terapeuta (host)."""
    t_type = (track.get("track_type") or "").lower()
    fname = os.path.basename(track.get("gcs_path") or "").lower()
    return any(k in t_type or k in fname for k in ("host", "therapist", "terapeuta"))

def is_patient_track(track: Dict[str, Any]) -> bool:
    """Detecta si un track corresponde al paciente (guest)."""
    t_type = (track.get("track_type") or "").lower()
    fname = os.path.basename(track.get("gcs_path") or "").lower()
    return any(k in t_type or k in fname for k in ("guest", "patient", "paciente"))

def resolve_virtual_tracks(tracks: List[Dict[str, Any]], session_id: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Identifica con precisión los tracks del Host (Terapeuta) y Guest (Paciente)."""
    t_track = next((t for t in tracks if is_therapist_track(t)), None)
    p_track = next((t for t in tracks if is_patient_track(t)), None)
    
    if not t_track or not p_track:
        if len(tracks) >= 2:
            print(f"ℹ️ [Sesión {session_id}] Asignando tracks por orden por defecto: Track 0 -> Terapeuta, Track 1 -> Paciente")
            t_track = tracks[0]
            p_track = tracks[1]
        else:
            raise ValueError(f"Sesión virtual {session_id} requiere al menos 2 tracks (encontrados: {len(tracks)})")
            
    return t_track, p_track

def build_virtual_dialogue(terapeuta_segments: List[Any], paciente_segments: List[Any]) -> List[Dict[str, Any]]:
    """Combina los segmentos de Whisper de ambos canales en un diálogo cronológico ordenado con detalle palabra por palabra."""
    dialogo = []
    
    for seg in terapeuta_segments:
        if not seg.text or not seg.text.strip():
            continue
        start_time = seg.words[0].start if getattr(seg, 'words', None) else seg.start
        words_list = [
            w.to_dict() if hasattr(w, 'to_dict') else {
                "word": getattr(w, 'word', ''),
                "start": getattr(w, 'start', 0.0),
                "end": getattr(w, 'end', 0.0)
            }
            for w in getattr(seg, 'words', [])
        ]
        dialogo.append({
            "tiempo": f"{int(start_time // 60):02}:{int(start_time % 60):02}",
            "hablante": "Terapeuta",
            "texto": seg.text.strip(),
            "segundos_exactos": round(start_time, 2),
            "palabras": words_list
        })
        
    for seg in paciente_segments:
        if not seg.text or not seg.text.strip():
            continue
        start_time = seg.words[0].start if getattr(seg, 'words', None) else seg.start
        words_list = [
            w.to_dict() if hasattr(w, 'to_dict') else {
                "word": getattr(w, 'word', ''),
                "start": getattr(w, 'start', 0.0),
                "end": getattr(w, 'end', 0.0)
            }
            for w in getattr(seg, 'words', [])
        ]
        dialogo.append({
            "tiempo": f"{int(start_time // 60):02}:{int(start_time % 60):02}",
            "hablante": "Paciente",
            "texto": seg.text.strip(),
            "segundos_exactos": round(start_time, 2),
            "palabras": words_list
        })
        
    dialogo.sort(key=lambda x: x["segundos_exactos"])
    return dialogo

def process_virtual_session(job: Dict[str, Any], whisper_engine: WhisperEngine) -> int:
    """
    Ejecuta el pipeline de sesión virtual:
    1. Descarga tracks OGG de Host y Guest desde GCS.
    2. Sincroniza y fusiona en estéreo con FFmpeg.
    3. Convierte a MP3 para frontend.
    4. Separa en canales mono y transcribe con Whisper.
    5. Genera el diálogo cronológico y sube artefactos a GCS.
    6. Limpia los temporales locales.
    """
    session_id = job["session_id"]
    tracks = job.get("tracks", [])
    session_dir = os.path.join(TEMP_DIR, f"session_{session_id}")
    os.makedirs(session_dir, exist_ok=True)
    
    try:
        t_track, p_track = resolve_virtual_tracks(tracks, session_id)
        
        local_t_ogg = os.path.join(session_dir, "terapeuta.ogg")
        local_p_ogg = os.path.join(session_dir, "paciente.ogg")
        local_flac = os.path.join(session_dir, "session_merged.flac")
        local_mp3 = os.path.join(session_dir, "audio.mp3")
        left_wav = os.path.join(session_dir, "left.wav")
        right_wav = os.path.join(session_dir, "right.wav")
        output_json = os.path.join(session_dir, "diarized_transcript.json")
        
        # 1. Descarga desde GCS
        print(f"📥 [Sesión {session_id}] Descargando tracks virtuales (Terapeuta / Paciente)...")
        download_blob(BUCKET_NAME, t_track["gcs_path"], local_t_ogg)
        download_blob(BUCKET_NAME, p_track["gcs_path"], local_p_ogg)
        
        # 2. Sincronización y fusión FFmpeg
        print(f"🎛️ [Sesión {session_id}] Sincronizando y fusionando tracks en FLAC estéreo...")
        t_start = t_track.get("started_at", 0)
        p_start = p_track.get("started_at", 0)
        merge_ogg_to_flac(local_t_ogg, local_p_ogg, t_start, p_start, local_flac)
        
        # 3. Conversión a MP3 para frontend
        print(f"🎵 [Sesión {session_id}] Convirtiendo a MP3 para frontend...")
        convert_audio_to_mp3(local_flac, local_mp3)
        
        # 4. Separación de canales mono para Whisper
        print(f"✂️ [Sesión {session_id}] Separando canales mono para Whisper...")
        split_stereo_channels(local_flac, left_wav, right_wav)
        
        # 5. Transcripción acelerada con Whisper (BatchedInference)
        print(f"🎙️ [Sesión {session_id}] Transcribiendo canal izquierdo (Terapeuta) en lotes...")
        t_segs = whisper_engine.transcribe(left_wav, "Terapeuta", batch_size=16)
        print(f"🎙️ [Sesión {session_id}] Transcribiendo canal derecho (Paciente) en lotes...")
        p_segs = whisper_engine.transcribe(right_wav, "Paciente", batch_size=16)
        
        # 6. Generación de diálogo cronológico
        dialogo = build_virtual_dialogue(t_segs, p_segs)
        print(f"✅ [Sesión {session_id}] Diarización virtual completada: {len(dialogo)} intervenciones.")
        
        # 7. Guardado local del JSON
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(dialogo, f, ensure_ascii=False, indent=2)
            
        # 8. Subida de artefactos a GCS
        print(f"☁️ [Sesión {session_id}] Subiendo artefactos a GCS...")
        upload_blob(BUCKET_NAME, output_json, f"transcripts/{session_id}/diarized_transcript.json")
        upload_blob(BUCKET_NAME, local_mp3, f"processed/{session_id}/audio.mp3")
        
        duration = int(dialogo[-1].get("segundos_exactos", 0)) if dialogo else 0
        return duration
        
    finally:
        if os.path.exists(session_dir):
            shutil.rmtree(session_dir, ignore_errors=True)
            print(f"🧹 Temporales de sesión {session_id} eliminados de {session_dir}")
