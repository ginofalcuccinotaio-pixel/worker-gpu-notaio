import os
import subprocess
from typing import Tuple

def merge_ogg_to_flac(
    terapeuta_path: str,
    paciente_path: str,
    t_start_ns: int,
    p_start_ns: int,
    output_path: str
):
    """
    Fusiona dos archivos .ogg en un .flac estéreo sincronizado.
    - Canal L (izq): Terapeuta (Host)
    - Canal R (der): Paciente (Guest)
    Aplica compensación de retardo (adelay) según timestamps de inicio.
    """
    try:
        t_start = int(t_start_ns) if t_start_ns is not None else 0
        p_start = int(p_start_ns) if p_start_ns is not None else 0
    except (ValueError, TypeError):
        t_start, p_start = 0, 0
        
    diff = abs(t_start - p_start)
    delay_ms = int(diff / 1_000_000)
    
    if t_start < p_start:
        filter_complex = (
            f"[1:a]adelay={delay_ms}|{delay_ms}[p_delayed];"
            f"[0:a]pan=stereo|c0=c0[left];"
            f"[p_delayed]pan=stereo|c1=c0[right];"
            f"[left][right]amix=inputs=2:duration=longest[a]"
        )
    elif p_start < t_start:
        filter_complex = (
            f"[0:a]adelay={delay_ms}|{delay_ms}[t_delayed];"
            f"[t_delayed]pan=stereo|c0=c0[left];"
            f"[1:a]pan=stereo|c1=c0[right];"
            f"[left][right]amix=inputs=2:duration=longest[a]"
        )
    else:
        filter_complex = (
            f"[0:a]pan=stereo|c0=c0[left];"
            f"[1:a]pan=stereo|c1=c0[right];"
            f"[left][right]amix=inputs=2:duration=longest[a]"
        )
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    command = [
        "ffmpeg", "-y",
        "-i", terapeuta_path,
        "-i", paciente_path,
        "-filter_complex", filter_complex,
        "-map", "[a]",
        "-ac", "2",
        "-ar", "16000",
        output_path
    ]
    res = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Error FFmpeg merge OGG -> FLAC: {err}")

def split_stereo_channels(input_file: str, left_path: str, right_path: str) -> Tuple[str, str]:
    """Separa un archivo estéreo en dos mono: izquierdo (Terapeuta) y derecho (Paciente)."""
    os.makedirs(os.path.dirname(left_path), exist_ok=True)
    os.makedirs(os.path.dirname(right_path), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", input_file,
        "-map_channel", "0.0.0", left_path,
        "-map_channel", "0.0.1", right_path
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Error FFmpeg separando canales: {err}")
    return left_path, right_path

def convert_audio_to_mp3(input_audio: str, output_mp3: str):
    """Convierte cualquier audio (FLAC, WebM, WAV) a MP3 estándar con libmp3lame."""
    os.makedirs(os.path.dirname(output_mp3), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", input_audio,
        "-codec:a", "libmp3lame",
        "-qscale:a", "2",
        output_mp3
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Error FFmpeg a MP3: {err}")

def convert_webm_to_wav(input_webm: str, output_wav: str):
    """Convierte WebM presencial a WAV mono 16kHz para Whisper y Pyannote."""
    os.makedirs(os.path.dirname(output_wav), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", input_webm,
        "-ar", "16000",
        "-ac", "1",
        output_wav
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Error FFmpeg WebM a WAV: {err}")
