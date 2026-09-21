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
    - Canal L (izquierda): Terapeuta
    - Canal R (derecha): Paciente
    Aplica compensación de retardo (adelay) según los timestamps de inicio.
    """
    print("🔧 === FUSIÓN DE AUDIO (VIRTUAL) ===")
    
    # Calcular offset temporal (nanosegundos -> milisegundos)
    try:
        t_start = int(t_start_ns) if t_start_ns is not None else 0
        p_start = int(p_start_ns) if p_start_ns is not None else 0
    except (ValueError, TypeError):
        print("⚠️ Timestamps de inicio no válidos, usando sincronización sin retardo")
        t_start = 0
        p_start = 0
        
    diff = abs(t_start - p_start)
    delay_ms = int(diff / 1_000_000)  # nanosegundos a ms
    print(f"⏱️ Retardo calculado: {delay_ms}ms")
    
    if t_start < p_start:
        print("💡 Terapeuta comenzó primero. Retrasando audio de Paciente.")
        filter_complex = (
            f"[1:a]adelay={delay_ms}|{delay_ms}[p_delayed];"
            f"[0:a]pan=stereo|c0=c0[left];"
            f"[p_delayed]pan=stereo|c1=c0[right];"
            f"[left][right]amix=inputs=2:duration=longest[a]"
        )
    elif p_start < t_start:
        print("💡 Paciente comenzó primero. Retrasando audio de Terapeuta.")
        filter_complex = (
            f"[0:a]adelay={delay_ms}|{delay_ms}[t_delayed];"
            f"[t_delayed]pan=stereo|c0=c0[left];"
            f"[1:a]pan=stereo|c1=c0[right];"
            f"[left][right]amix=inputs=2:duration=longest[a]"
        )
    else:
        print("💡 Sincronización exacta sin retardo.")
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
        "-ac", "2",       # Forzar estéreo
        "-ar", "16000",   # 16kHz estándar de voz
        output_path
    ]
    
    print("🛠️ Ejecutando FFmpeg merge...")
    res = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        print(f"❌ Error FFmpeg al fusionar FLAC: {err}")
        raise RuntimeError(f"Error FFmpeg merge: {err}")
    print(f"✅ Fusión completada con éxito: {output_path}")

def split_stereo_channels(input_file: str, left_path: str, right_path: str) -> Tuple[str, str]:
    """
    Separa un archivo estéreo en dos archivos mono.
    - left_path: Canal izquierdo (Terapeuta)
    - right_path: Canal derecho (Paciente)
    """
    print(f"✂️ Separando canales estéreo: {input_file}")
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
        print(f"❌ Error FFmpeg separando canales: {err}")
        raise RuntimeError(f"Error FFmpeg split: {err}")
    print(f"✅ Canales separados: {left_path}, {right_path}")
    return left_path, right_path

def convert_audio_to_mp3(input_audio: str, output_mp3: str):
    """
    Convierte cualquier archivo de audio (FLAC, WebM, WAV) a MP3 estándar
    usando libmp3lame (VBR qscale 2) para consumo en el frontend.
    """
    print(f"🎵 Convirtiendo a MP3: {input_audio} -> {output_mp3}")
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
        print(f"❌ Error convirtiendo a MP3: {err}")
        raise RuntimeError(f"Error FFmpeg MP3: {err}")
    print(f"✅ Conversión a MP3 completada: {output_mp3}")

def convert_webm_to_wav(input_webm: str, output_wav: str):
    """
    Convierte un audio WebM presencial a WAV mono a 16kHz para Whisper y Pyannote.
    """
    print(f"🎧 Convirtiendo WebM a WAV mono 16kHz: {input_webm} -> {output_wav}")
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
        print(f"❌ Error convirtiendo WebM a WAV: {err}")
        raise RuntimeError(f"Error FFmpeg WebM to WAV: {err}")
    print(f"✅ Conversión a WAV completada: {output_wav}")
