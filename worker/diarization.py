import os
import json
from typing import List, Dict, Any, Optional
from worker.config import HUGGINGFACE_TOKEN, GEMINI_MODEL, GCP_PROJECT

def whisper_segments_to_diarization(terapeuta_segments: List[Any], paciente_segments: List[Any]) -> List[Dict[str, Any]]:
    """
    Combina segmentos de Whisper de canales separados (Virtual) en un diálogo
    ordenado cronológicamente.
    """
    print("🧩 Generando diarización para sesión virtual (por canal)...")
    dialogo = []
    
    # Procesar terapeuta (canal izquierdo)
    for seg in terapeuta_segments:
        if not seg.text or not seg.text.strip():
            continue
        start_time = seg.words[0].start if getattr(seg, 'words', None) else seg.start
        dialogo.append({
            "tiempo": f"{int(start_time // 60):02}:{int(start_time % 60):02}",
            "hablante": "Terapeuta",
            "texto": seg.text.strip(),
            "segundos_exactos": round(start_time, 2)
        })
        
    # Procesar paciente (canal derecho)
    for seg in paciente_segments:
        if not seg.text or not seg.text.strip():
            continue
        start_time = seg.words[0].start if getattr(seg, 'words', None) else seg.start
        dialogo.append({
            "tiempo": f"{int(start_time // 60):02}:{int(start_time % 60):02}",
            "hablante": "Paciente",
            "texto": seg.text.strip(),
            "segundos_exactos": round(start_time, 2)
        })
        
    dialogo.sort(key=lambda x: x["segundos_exactos"])
    print(f"✅ Diarización virtual completada: {len(dialogo)} intervenciones.")
    return dialogo

class PyannoteDiarizer:
    """
    Singleton que gestiona el pipeline de Pyannote Audio 3.1 en GPU.
    Realiza diarización acústica con 2 hablantes forzados para modo presencial.
    """
    def __init__(self, hf_token: Optional[str] = HUGGINGFACE_TOKEN):
        self.hf_token = hf_token
        self.pipeline = None

    def load_pipeline(self):
        """Carga el pipeline de Pyannote en GPU si no está instanciado."""
        if self.pipeline is not None:
            return
            
        if not self.hf_token:
            raise ValueError("HUGGINGFACE_TOKEN no configurado en entorno.")
            
        print("🎯 Cargando pipeline de pyannote.audio en GPU...")
        from pyannote.audio import Pipeline
        import torch
        
        try:
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=self.hf_token
            )
        except TypeError:
            # Fallback para versiones viejas de huggingface-hub
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token
            )
            
        if torch.cuda.is_available():
            self.pipeline.to(torch.device("cuda"))
            print("   ✅ Pyannote cargado con éxito en GPU CUDA.")
        else:
            print("   ⚠️ GPU no disponible, Pyannote corriendo en CPU.")

    def diarize(self, audio_wav_path: str, segments: List[Any]) -> List[Dict[str, Any]]:
        """
        Ejecuta la diarización acústica, mapea los hablantes a Terapeuta/Paciente
        y asigna los segmentos de texto de Whisper.
        """
        if self.pipeline is None:
            self.load_pipeline()
            
        print("   🔍 Analizando acústica con Pyannote (forzando 2 hablantes)...")
        diarization = self.pipeline(audio_wav_path, num_speakers=2)
        
        # Extraer segmentos de speaker
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                "speaker": speaker,
                "start": turn.start,
                "end": turn.end
            })
            
        print(f"   ✅ Detectados {len(speaker_segments)} segmentos acústicos.")
        
        # Conteo de intervenciones por speaker
        speaker_counts = {}
        for s in speaker_segments:
            spk = s["speaker"]
            speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
            
        print(f"   📊 Intervenciones por hablante: {speaker_counts}")
        
        # Heurística clínica validada: En terapia, el terapeuta habla sustancialmente menos
        if len(speaker_counts) < 2:
            print("   ⚠️ Se detectó solo un hablante acústico, asignación por defecto.")
            speaker_to_role = {list(speaker_counts.keys())[0]: "Terapeuta"}
        else:
            sorted_spk = sorted(speaker_counts.items(), key=lambda x: x[1])
            terapeuta_spk = sorted_spk[0][0]  # El que tiene menos intervenciones
            paciente_spk = sorted_spk[1][0]   # El que tiene más intervenciones
            speaker_to_role = {
                terapeuta_spk: "Terapeuta",
                paciente_spk: "Paciente"
            }
            print(f"   🎭 Asignación: {terapeuta_spk} -> Terapeuta | {paciente_spk} -> Paciente")
            
        # Mapear segmentos de Whisper a los roles
        dialogo = []
        for seg in segments:
            if not seg.text or not seg.text.strip():
                continue
            start_time = seg.words[0].start if getattr(seg, 'words', None) else seg.start
            
            # Buscar coincidencia temporal
            assigned_role = "Desconocido"
            for p_seg in speaker_segments:
                if p_seg["start"] <= start_time <= p_seg["end"]:
                    assigned_role = speaker_to_role.get(p_seg["speaker"], "Desconocido")
                    break
                    
            # Fallback al segmento acústico más cercano
            if assigned_role == "Desconocido" and speaker_segments:
                closest = min(
                    speaker_segments,
                    key=lambda x: min(abs(x["start"] - start_time), abs(x["end"] - start_time))
                )
                assigned_role = speaker_to_role.get(closest["speaker"], "Desconocido")
                
            dialogo.append({
                "tiempo": f"{int(start_time // 60):02}:{int(start_time % 60):02}",
                "hablante": assigned_role if assigned_role != "Desconocido" else "Paciente",
                "texto": seg.text.strip(),
                "segundos_exactos": round(start_time, 2)
            })
            
        dialogo.sort(key=lambda x: x["segundos_exactos"])
        print(f"   ✅ Diarización presencial completada: {len(dialogo)} intervenciones.")
        return dialogo

def diarize_with_gemini_fallback(segments: List[Any]) -> List[Dict[str, Any]]:
    """
    Fallback usando Gemini Flash para identificar interlocutores si Pyannote falla.
    """
    print(f"🤖 Diarización de emergencia con {GEMINI_MODEL}...")
    from google import genai
    
    client = genai.Client(vertexai=True, project=GCP_PROJECT, location="global")
    
    transcript_lines = []
    for seg in segments:
        st = seg.start
        t_fmt = f"{int(st // 60):02}:{int(st % 60):02}"
        transcript_lines.append(f"[{t_fmt}] {seg.text.strip()}")
    transcript_text = "\n".join(transcript_lines)
    
    prompt = f"""Eres un asistente de diarización especializado en sesiones clínicas de salud mental.
Identifica quién habla en cada línea de esta transcripción:
- "Terapeuta": El profesional de salud mental
- "Paciente": La persona que busca ayuda

Transcripción:
{transcript_text}

Responde SOLO con un array JSON válido sin bloques markdown:
[
  {{"tiempo": "00:01", "hablante": "Terapeuta", "texto": "...", "segundos_exactos": 1.23}},
  {{"tiempo": "00:05", "hablante": "Paciente", "texto": "...", "segundos_exactos": 5.67}}
]"""
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            text = text.rsplit("```", 1)[0]
        diarized = json.loads(text)
        print(f"✅ Gemini diarizó {len(diarized)} intervenciones con éxito.")
        return diarized
    except Exception as e:
        print(f"⚠️ Fallback Gemini falló ({e}). Aplicando fallback alternado.")
        dialogo = []
        for i, seg in enumerate(segments):
            st = seg.start
            dialogo.append({
                "tiempo": f"{int(st // 60):02}:{int(st % 60):02}",
                "hablante": "Terapeuta" if i % 2 == 0 else "Paciente",
                "texto": seg.text.strip(),
                "segundos_exactos": round(st, 2)
            })
        return dialogo
