import os
import json
import traceback
from typing import List, Dict, Any, Optional

import torch

# Parche PyTorch 2.6+ para deserialización segura de checkpoints en Pyannote / Lightning Fabric
try:
    from torch.serialization import add_safe_globals
    from torch.torch_version import TorchVersion
    add_safe_globals([TorchVersion])
    try:
        import pyannote.audio.core.task
        add_safe_globals([pyannote.audio.core.task.Specifications])
    except Exception:
        pass
except Exception:
    pass

if not getattr(torch, "_notaio_patched", False):
    _orig_torch_load = torch.load

    def _safe_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)

    torch.load = _safe_torch_load
    torch._notaio_patched = True

from worker.config import HUGGINGFACE_TOKEN, GEMINI_MODEL, GCP_PROJECT, WHISPER_DEVICE
from worker.transcription import sanitize_word_tokens, WordToken

class WhisperXDiarizer:
    """
    Gestor del pipeline de WhisperX para sesiones presenciales.
    Integra:
    1. Forced Alignment (wav2vec2 en español) para timestamps sub-50ms por palabra.
    2. Diarización acústica con Pyannote Audio 3.1 (min_speakers=2, max_speakers=2).
    3. Asignación directa palabra -> hablante (assign_word_speakers con fill_nearest=True).
    4. Mapeo clínico inteligente: el interlocutor con menor duración acumulada = Terapeuta.
    """
    def __init__(self, hf_token: Optional[str] = HUGGINGFACE_TOKEN, device: str = WHISPER_DEVICE):
        self.hf_token = hf_token
        self.device = device
        self.align_model = None
        self.align_metadata = None
        self.diarize_model = None
        self.use_whisperx = False

    @property
    def pipeline(self):
        """Propiedad de conveniencia para chequear si el modelo está cargado."""
        return self.diarize_model

    def load_pipeline(self):
        """Carga en GPU el modelo de alineación wav2vec2 y el diarizador Pyannote."""
        if self.diarize_model is not None:
            return
            
        if not self.hf_token:
            raise ValueError("HUGGINGFACE_TOKEN no configurado en entorno para diarización.")
            
        print("🎯 Inicializando componentes de WhisperX en GPU...")
        try:
            import whisperx
            from whisperx.diarize import DiarizationPipeline
            import torch
            
            target_device = "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            
            # 1. Cargar modelo de alineación fonética para español
            print("   🔤 Cargando modelo de alineación wav2vec2 (español)...")
            self.align_model, self.align_metadata = whisperx.load_align_model(
                language_code="es",
                device=target_device
            )
            
            # 2. Cargar pipeline de diarización de Pyannote a través de WhisperX
            print("   👥 Cargando pipeline de diarización Pyannote...")
            try:
                self.diarize_model = DiarizationPipeline(
                    model_name="pyannote/speaker-diarization-3.1",
                    use_auth_token=self.hf_token,
                    device=target_device
                )
            except TypeError:
                self.diarize_model = DiarizationPipeline(
                    model_name="pyannote/speaker-diarization-3.1",
                    token=self.hf_token,
                    device=target_device
                )
            self.use_whisperx = True
            print("   ✅ WhisperX listo en GPU.")
            
        except ImportError as e:
            print(f"   ⚠️ WhisperX no disponible ({e}), usando Pyannote nativo como fallback...")
            self.use_whisperx = False
            self._load_pyannote_native()

    def _load_pyannote_native(self):
        """Fallback a Pyannote nativo si whisperx no está disponible."""
        from pyannote.audio import Pipeline
        import torch
        
        try:
            self.diarize_model = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=self.hf_token
            )
        except TypeError:
            self.diarize_model = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token
            )
        if torch.cuda.is_available():
            self.diarize_model.to(torch.device("cuda"))

    def diarize(self, audio_wav_path: str, segments: List[Any]) -> List[Dict[str, Any]]:
        """
        Ejecuta la alineación fonética y la diarización acústica de WhisperX.
        Asigna palabras con precisión sub-50ms a Terapeuta y Paciente.
        """
        if self.diarize_model is None:
            self.load_pipeline()

        # Si WhisperX no estaba disponible en la carga, ir directo al fallback nativo
        if not self.use_whisperx:
            return self._diarize_fallback_native(audio_wav_path, segments)
            
        try:
            import whisperx
            from whisperx.diarize import assign_word_speakers
            import torch
            
            target_device = "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            
            # Cargar audio en formato WhisperX (16kHz mono numpy array)
            audio = whisperx.load_audio(audio_wav_path)
            
            # Convertir segmentos al formato dict de WhisperX
            formatted_segments = []
            for seg in segments:
                text_clean = getattr(seg, 'text', '').strip()
                if not text_clean:
                    continue
                formatted_segments.append({
                    "start": seg.start,
                    "end": seg.end,
                    "text": text_clean,
                    "words": [
                        {"word": w.word, "start": w.start, "end": w.end, "score": getattr(w, 'probability', 1.0)}
                        for w in getattr(seg, 'words', []) or []
                    ]
                })
                
            # 1. Forced Alignment (wav2vec2)
            print("   📐 Alineando fonemas con wav2vec2 para timestamps exactos...")
            if self.align_model is not None:
                aligned_result = whisperx.align(
                    formatted_segments,
                    self.align_model,
                    self.align_metadata,
                    audio,
                    target_device,
                    interpolate_method="nearest",
                    return_char_alignments=False,
                    print_progress=False
                )
                segments_to_diarize = aligned_result.get("segments", formatted_segments)
            else:
                segments_to_diarize = formatted_segments
                
            # 2. Diarización acústica con Pyannote fijando exactamente 2 interlocutores
            print("   🔍 Analizando voces con Pyannote (min_speakers=2, max_speakers=2)...")
            diarize_segments = self.diarize_model(
                audio_wav_path,
                min_speakers=2,
                max_speakers=2
            )
            
            # 3. Asignación directa palabra -> hablante con fill_nearest=True
            result = assign_word_speakers(
                diarize_segments,
                {"segments": segments_to_diarize},
                fill_nearest=True
            )
            final_segments = result.get("segments", segments_to_diarize)
            
            # 4. Mapeo clínico robusto: el interlocutor con menor tiempo de habla acumulado = Terapeuta
            speaker_durations = {}
            for s in final_segments:
                spk = s.get("speaker", "Desconocido")
                if spk == "Desconocido":
                    continue
                dur = max(0.0, s.get("end", 0.0) - s.get("start", 0.0))
                speaker_durations[spk] = speaker_durations.get(spk, 0.0) + dur
                
            valid_speakers = list(speaker_durations.keys())
            if len(valid_speakers) < 2:
                speaker_to_role = {valid_speakers[0]: "Terapeuta"} if valid_speakers else {}
            else:
                # El paciente expone su situación (70-80% del tiempo); el terapeuta interviene puntualmente (20-30%)
                sorted_spk = sorted(speaker_durations.items(), key=lambda x: x[1])
                terapeuta_spk = sorted_spk[0][0]
                paciente_spk = sorted_spk[1][0]
                speaker_to_role = {
                    terapeuta_spk: "Terapeuta",
                    paciente_spk: "Paciente"
                }
                print(f"   🎭 Asignación WhisperX: {terapeuta_spk} ({sorted_spk[0][1]:.1f}s) -> Terapeuta | {paciente_spk} ({sorted_spk[1][1]:.1f}s) -> Paciente")
                
            dialogo = []
            for seg in final_segments:
                text = seg.get("text", "").strip()
                if not text:
                    continue
                start_time = seg.get("start", 0.0)
                spk = seg.get("speaker", "Desconocido")
                
                # Asignación de rol binaria estricta: O Terapeuta o Paciente (default Paciente)
                assigned_role = speaker_to_role.get(spk, "Paciente")
                
                # Sanitizar palabras del segmento para asegurar puntuación adherida
                raw_words = seg.get("words", [])
                word_tokens = [
                    WordToken(
                        word=w.get("word", ""),
                        start=round(float(w.get("start", start_time)), 2),
                        end=round(float(w.get("end", start_time)), 2),
                        probability=round(float(w.get("score", 1.0)), 3)
                    )
                    for w in raw_words if w.get("word")
                ]
                sanitized_words = sanitize_word_tokens(word_tokens)
                
                dialogo.append({
                    "tiempo": f"{int(start_time // 60):02}:{int(start_time % 60):02}",
                    "hablante": assigned_role,
                    "texto": text,
                    "segundos_exactos": round(start_time, 2),
                    "palabras": [w.to_dict() for w in sanitized_words] if sanitized_words else [
                        {"word": w.get("word", ""), "start": round(w.get("start", 0.0), 2), "end": round(w.get("end", 0.0), 2)}
                        for w in raw_words
                    ]
                })
                
            dialogo.sort(key=lambda x: x["segundos_exactos"])
            print(f"   ✅ Diarización WhisperX completada: {len(dialogo)} intervenciones.")
            return dialogo
            
        except Exception as e:
            # En producción esto debe loggearse como ERROR ruidoso con traceback completo, no advertencia silenciosa
            print(f"🚨 [ERROR CRÍTICO] Falla en ejecución de WhisperX:\n{traceback.format_exc()}")
            print("   🔄 Activando fallback nativo de emergencia...")
            return self._diarize_fallback_native(audio_wav_path, segments)

    def _diarize_fallback_native(self, audio_wav_path: str, segments: List[Any]) -> List[Dict[str, Any]]:
        """
        Fallback tradicional si falla el pipeline de WhisperX.
        Utiliza el mismo criterio de duración acumulada y min/max_speakers=2
        para garantizar consistencia estricta en los resultados.
        """
        if hasattr(self.diarize_model, "__call__"):
            print("   🔍 Ejecutando diarización nativa Pyannote (min_speakers=2, max_speakers=2)...")
            try:
                diarization = self.diarize_model(audio_wav_path, min_speakers=2, max_speakers=2)
            except TypeError:
                diarization = self.diarize_model(audio_wav_path, num_speakers=2)

            speaker_segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speaker_segments.append({"speaker": speaker, "start": turn.start, "end": turn.end})
                
            # Heurística idéntica por DURACIÓN ACUMULADA (segundos de habla)
            durations = {}
            for s in speaker_segments:
                dur = s["end"] - s["start"]
                durations[s["speaker"]] = durations.get(s["speaker"], 0.0) + dur
                
            valid_speakers = list(durations.keys())
            if len(valid_speakers) < 2:
                mapping = {valid_speakers[0]: "Terapeuta"} if valid_speakers else {}
            else:
                sorted_spk = sorted(durations.items(), key=lambda x: x[1])
                terapeuta_spk = sorted_spk[0][0]  # Menor duración -> Terapeuta
                paciente_spk = sorted_spk[1][0]   # Mayor duración -> Paciente
                mapping = {
                    terapeuta_spk: "Terapeuta",
                    paciente_spk: "Paciente"
                }
                print(f"   🎭 Asignación Fallback Pyannote: {terapeuta_spk} ({sorted_spk[0][1]:.1f}s) -> Terapeuta | {paciente_spk} ({sorted_spk[1][1]:.1f}s) -> Paciente")
            
            dialogo = []
            for seg in segments:
                text_clean = getattr(seg, 'text', '').strip()
                if not text_clean:
                    continue
                st = seg.start
                role = None
                for p_seg in speaker_segments:
                    if p_seg["start"] <= st <= p_seg["end"]:
                        role = mapping.get(p_seg["speaker"])
                        break
                        
                if role is None:
                    # En caso de pausa o borde acústico, asociar al turno acústico más cercano
                    if speaker_segments:
                        closest = min(speaker_segments, key=lambda p: min(abs(p["start"] - st), abs(p["end"] - st)))
                        role = mapping.get(closest["speaker"], "Paciente")
                    else:
                        role = "Paciente"

                raw_words = getattr(seg, 'words', []) or []
                dialogo.append({
                    "tiempo": f"{int(st // 60):02}:{int(st % 60):02}",
                    "hablante": role,
                    "texto": text_clean,
                    "segundos_exactos": round(st, 2),
                    "palabras": [
                        w.to_dict() if hasattr(w, 'to_dict') else {
                            "word": getattr(w, 'word', ''),
                            "start": round(getattr(w, 'start', 0.0), 2),
                            "end": round(getattr(w, 'end', 0.0), 2)
                        }
                        for w in raw_words
                    ]
                })
            dialogo.sort(key=lambda x: x["segundos_exactos"])
            return dialogo
        raise RuntimeError("No hay motor de diarización disponible.")

# Alias para compatibilidad total con main.py y pipeline_presencial.py
PyannoteDiarizer = WhisperXDiarizer

def diarize_with_gemini_fallback(segments: List[Any]) -> List[Dict[str, Any]]:
    """Fallback usando Gemini Flash para identificar interlocutores si Pyannote/WhisperX falla."""
    print(f"🤖 Diarización de emergencia con {GEMINI_MODEL}...")
    from google import genai
    
    client = genai.Client(vertexai=True, project=GCP_PROJECT, location="global")
    transcript_lines = [
        f"[{int(s.start // 60):02}:{int(s.start % 60):02}] {s.text.strip()}"
        for s in segments
    ]
    prompt = f"""Eres un asistente de diarización especializado en sesiones clínicas de salud mental.
Identifica quién habla en cada línea: "Terapeuta" o "Paciente".
Transcripción:
{chr(10).join(transcript_lines)}

Responde SOLO con un array JSON válido:
[
  {{"tiempo": "00:01", "hablante": "Terapeuta", "texto": "...", "segundos_exactos": 1.23}}
]"""
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(text)
    except Exception as e:
        print(f"⚠️ Fallback Gemini falló ({e}). Aplicando alternancia simple.")
        return [
            {
                "tiempo": f"{int(seg.start // 60):02}:{int(seg.start % 60):02}",
                "hablante": "Terapeuta" if i % 2 == 0 else "Paciente",
                "texto": seg.text.strip(),
                "segundos_exactos": round(seg.start, 2)
            }
            for i, seg in enumerate(segments)
        ]

# Alias de compatibilidad hacia atrás
PyannoteDiarizer = WhisperXDiarizer
