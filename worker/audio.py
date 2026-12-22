import os
import subprocess
from typing import List, Tuple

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

def mix_tracks_to_mono_wav(tracks_with_start: List[Tuple[str, int]], output_wav: str) -> int:
    """
    Combina múltiples pistas de un mismo participante (ej. tras reconexión o cambio de micrófono)
    en un único WAV mono 16kHz alineado al menor timestamp de inicio del grupo.
    Usa normalize=0 (con fallback volume=N) para no reducir el volumen al mezclar pistas con silencios.
    Retorna el timestamp mínimo (started_at en ns) resultante para sincronizar contra el otro rol.
    """
    if not tracks_with_start:
        raise ValueError("mix_tracks_to_mono_wav requiere al menos 1 track.")

    os.makedirs(os.path.dirname(output_wav), exist_ok=True)
    cleaned = []
    for path, raw_start in tracks_with_start:
        try:
            st = int(raw_start) if raw_start is not None else 0
        except (ValueError, TypeError):
            st = 0
        cleaned.append((path, max(0, st)))

    positive_starts = [st for _, st in cleaned if st > 0]
    base_start = min(positive_starts) if positive_starts else 0

    if len(cleaned) == 1:
        cmd = ["ffmpeg", "-y", "-i", cleaned[0][0], "-ac", "1", "-ar", "16000", output_wav]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"Error FFmpeg normalizando track único: {err}")
        return base_start

    n = len(cleaned)
    inputs = []
    filter_parts = []
    mix_labels = []
    for idx, (path, st) in enumerate(cleaned):
        inputs.extend(["-i", path])
        delay_ms = int((st - base_start) / 1_000_000) if (base_start > 0 and st > base_start) else 0
        lbl = f"a{idx}"
        if delay_ms > 0:
            filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms}[{lbl}]")
        else:
            filter_parts.append(f"[{idx}:a]anull[{lbl}]")
        mix_labels.append(f"[{lbl}]")

    prefix = ";".join(filter_parts) + ";" + "".join(mix_labels)

    # Intento 1: FFmpeg 4.4+ con normalize=0 (suma directa sin atenuar 1/N)
    fc_norm0 = f"{prefix}amix=inputs={n}:duration=longest:dropout_transition=0:normalize=0[out]"
    cmd_norm0 = ["ffmpeg", "-y", *inputs, "-filter_complex", fc_norm0, "-map", "[out]", "-ac", "1", "-ar", "16000", output_wav]
    res = subprocess.run(cmd_norm0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if res.returncode == 0:
        return base_start

    # Intento 2: Fallback para FFmpeg < 4.4 compensando la atenuación 1/N con volume=N
    fc_legacy = f"{prefix}amix=inputs={n}:duration=longest:dropout_transition=0,volume={n}[out]"
    cmd_legacy = ["ffmpeg", "-y", *inputs, "-filter_complex", fc_legacy, "-map", "[out]", "-ac", "1", "-ar", "16000", output_wav]
    res2 = subprocess.run(cmd_legacy, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if res2.returncode != 0:
        err = res2.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Error FFmpeg mezclando {n} tracks del mismo rol: {err}")
    return base_start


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
    """
    Convierte WebM presencial a WAV mono 16kHz para Whisper y Pyannote.
    Aplica:
    1. highpass=f=85: Elimina retumbes de sala y ruidos mecánicos subsónicos.
    2. dynaudnorm=p=0.95:m=10:s=12: Normalización dinámica inteligente que
       iguala la energía del terapeuta (lejano/bajo) con la del paciente (cercano/fuerte)
       sin distorsionar formantes ni inflar silencios.
    """
    os.makedirs(os.path.dirname(output_wav), exist_ok=True)
    filter_chain = "highpass=f=85,dynaudnorm=p=0.95:m=10:s=12"
    cmd = [
        "ffmpeg", "-y", "-i", input_webm,
        "-af", filter_chain,
        "-ar", "16000",
        "-ac", "1",
        output_wav
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Error FFmpeg WebM a WAV: {err}")
