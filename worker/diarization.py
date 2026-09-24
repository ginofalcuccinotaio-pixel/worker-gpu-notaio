import os
import json
import copy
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

from worker.config import (
    HUGGINGFACE_TOKEN,
    GEMINI_MODEL,
    GCP_PROJECT,
    WHISPER_DEVICE,
    DIARIZATION_PRESENCIAL_CONFIG,
)
from worker.transcription import sanitize_word_tokens, WordToken


def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Combina recursivamente dos diccionarios de configuración."""
    if not override:
        return copy.deepcopy(base)
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and k in result and isinstance(result[k], dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


class WhisperXDiarizer:
    """
    Gestor del pipeline de WhisperX para sesiones presenciales.
    Integra:
    1. Forced Alignment (wav2vec2 en español) para timestamps sub-50ms por palabra.
    2. Diarización acústica con Pyannote Audio 3.1 calibrada contra anisotropía:
       - Linkage 'complete' para romper el arrastre de masa del paciente sobre el terapeuta.
       - Umbral de repulsión estricto (threshold: 0.52) y micro-cortes (min_duration_off: 0.04s).
       - Topología rígida forzada a num_speakers=2.
    3. Asignación palabra -> hablante respetando fronteras acústicas (fill_nearest=False).
    4. Detector de anomalías acústicas con Rescate Semántico inteligente (Gemini Flash)
       que preserva los timestamps exactos de WhisperX si la acústica colapsa.
    5. Mapeo clínico por duración acumulada cuando la acústica es exitosa (menor tiempo = Terapeuta).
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

    def apply_pipeline_params(self, config: Dict[str, Any]):
        """
        Aplica hiperparámetros de clustering y segmentación en Pyannote 3.1
        mediante la API oficial `.instantiate()`.
        """
        if self.diarize_model is None:
            return

        underlying = getattr(self.diarize_model, "model", self.diarize_model)
        if not hasattr(underlying, "instantiate"):
            print("   ℹ️ El objeto del pipeline no expone .instantiate(), omitiendo parámetros dinámicos.")
            return

        clustering_cfg = config.get("clustering", {})
        segmentation_cfg = config.get("segmentation", {})
        instantiate_payload = {}

        if clustering_cfg:
            c_dict = {}
            if "threshold" in clustering_cfg and clustering_cfg["threshold"] is not None:
                c_dict["threshold"] = float(clustering_cfg["threshold"])
            if "method" in clustering_cfg and clustering_cfg["method"]:
                c_dict["method"] = str(clustering_cfg["method"])
            if "min_cluster_size" in clustering_cfg and clustering_cfg["min_cluster_size"] is not None:
                c_dict["min_cluster_size"] = int(clustering_cfg["min_cluster_size"])
            if c_dict:
                instantiate_payload["clustering"] = c_dict

        if segmentation_cfg:
            s_dict = {}
            if "threshold" in segmentation_cfg and segmentation_cfg["threshold"] is not None:
                s_dict["threshold"] = float(segmentation_cfg["threshold"])
            if "min_duration_on" in segmentation_cfg and segmentation_cfg["min_duration_on"] is not None:
                s_dict["min_duration_on"] = float(segmentation_cfg["min_duration_on"])
            if "min_duration_off" in segmentation_cfg and segmentation_cfg["min_duration_off"] is not None:
                s_dict["min_duration_off"] = float(segmentation_cfg["min_duration_off"])
            if s_dict:
                instantiate_payload["segmentation"] = s_dict

        if not instantiate_payload:
            return

        try:
            print(f"   ⚙️ Calibrando Pyannote Audio: {instantiate_payload}")
            underlying.instantiate(instantiate_payload)
            print("   ✅ Hiperparámetros de Pyannote aplicados con éxito.")
        except Exception as e:
            print(f"   ⚠️ Excepción aplicando instantiate global ({e}). Intentando por componente...")
            for sec_name, sec_dict in instantiate_payload.items():
                try:
                    underlying.instantiate({sec_name: sec_dict})
                    print(f"      ✅ Sección '{sec_name}' aplicada.")
                except Exception as sec_e:
                    print(f"      ⚠️ No se pudo aplicar '{sec_name}': {sec_e}")

    def diarize(
        self,
        audio_wav_path: str,
        segments: List[Any],
        custom_config: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Ejecuta la alineación fonética y la diarización acústica de WhisperX calibrada.
        Asigna palabras con precisión sub-50ms a Terapeuta y Paciente.
        Si detecta colapso de masa acústica o anomalía, activa el rescate semántico con Gemini.
        """
        if self.diarize_model is None:
            self.load_pipeline()

        config = deep_merge(DIARIZATION_PRESENCIAL_CONFIG, custom_config)
        self.apply_pipeline_params(config)

        # Si WhisperX no estaba disponible en la carga, ir directo al fallback nativo
        if not self.use_whisperx:
            return self._diarize_fallback_native(audio_wav_path, segments, config)
            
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
            align_cfg = config.get("alignment", {})
            interp_method = align_cfg.get("interpolate_method", "nearest")
            ret_chars = align_cfg.get("return_char_alignments", False)
            print(f"   📐 Alineando fonemas con wav2vec2 (interp={interp_method}, char_align={ret_chars})...")
            if self.align_model is not None:
                aligned_result = whisperx.align(
                    formatted_segments,
                    self.align_model,
                    self.align_metadata,
                    audio,
                    target_device,
                    interpolate_method=interp_method,
                    return_char_alignments=ret_chars,
                    print_progress=False
                )
                segments_to_diarize = aligned_result.get("segments", formatted_segments)
            else:
                segments_to_diarize = formatted_segments
                
            # 2. Diarización acústica con Pyannote forzando topología binaria
            pipe_cfg = config.get("pipeline_call", {})
            num_spk = pipe_cfg.get("num_speakers", 2)
            min_spk = pipe_cfg.get("min_speakers", 2)
            max_spk = pipe_cfg.get("max_speakers", 2)

            try:
                if num_spk is not None:
                    print(f"   🔍 Analizando voces con Pyannote (num_speakers={num_spk})...")
                    diarize_segments = self.diarize_model(audio_wav_path, num_speakers=num_spk)
                else:
                    print(f"   🔍 Analizando voces con Pyannote (min_speakers={min_spk}, max_speakers={max_spk})...")
                    diarize_segments = self.diarize_model(audio_wav_path, min_speakers=min_spk, max_speakers=max_spk)
            except TypeError:
                print("   ℹ️ Reintentando llamada Pyannote con min_speakers/max_speakers...")
                diarize_segments = self.diarize_model(audio_wav_path, min_speakers=min_spk, max_speakers=max_spk)
            
            # 3. Asignación directa palabra -> hablante
            assign_cfg = config.get("assign_word_speakers", {})
            fill_nearest = assign_cfg.get("fill_nearest", False)
            print(f"   🔗 Asignando palabras a interlocutores (fill_nearest={fill_nearest})...")
            try:
                result = assign_word_speakers(
                    diarize_segments,
                    {"segments": segments_to_diarize},
                    fill_nearest=fill_nearest
                )
            except TypeError:
                result = assign_word_speakers(
                    diarize_segments,
                    {"segments": segments_to_diarize}
                )
            final_segments = result.get("segments", segments_to_diarize)
            
            # 4. Cálculo de duraciones acumuladas para análisis y detección de anomalías
            speaker_durations = {}
            for s in final_segments:
                spk = s.get("speaker", "Desconocido")
                if spk == "Desconocido":
                    continue
                dur = max(0.0, s.get("end", 0.0) - s.get("start", 0.0))
                speaker_durations[spk] = speaker_durations.get(spk, 0.0) + dur

            total_speech_time = sum(speaker_durations.values())
            valid_speakers = list(speaker_durations.keys())
            min_ratio = config.get("anomaly_detection", {}).get("min_speaker_ratio", 0.05)

            # Detector de anomalías: colapso cónico o arrastre de masa
            is_anomalous = False
            anomaly_reason = ""
            if len(valid_speakers) < 2:
                is_anomalous = True
                anomaly_reason = f"Detectado(s) solo {len(valid_speakers)} hablante(s) acústico(s)"
            elif total_speech_time > 0:
                min_dur = min(speaker_durations.values())
                actual_ratio = min_dur / total_speech_time
                if actual_ratio < min_ratio:
                    is_anomalous = True
                    anomaly_reason = (
                        f"Arrastre de masa acústico: hablante minoritario solo tiene {actual_ratio:.1%} "
                        f"del tiempo ({min_dur:.1f}s / {total_speech_time:.1f}s, mín requerido: {min_ratio:.1%})"
                    )

            if is_anomalous:
                print(f"⚠️ [ANOMALÍA ACÚSTICA] {anomaly_reason}.")
                print("🤖 Activando Rescate Semántico con Gemini Flash (preservando timestamps de WhisperX)...")
                return diarize_with_gemini_semantic_rescue(final_segments)

            # Si la acústica separó correctamente dos clústeres balanceados:
            sorted_spk = sorted(speaker_durations.items(), key=lambda x: x[1])
            terapeuta_spk = sorted_spk[0][0]
            paciente_spk = sorted_spk[1][0]
            t_pct = (sorted_spk[0][1] / total_speech_time) * 100 if total_speech_time else 0
            p_pct = (sorted_spk[1][1] / total_speech_time) * 100 if total_speech_time else 0
            speaker_to_role = {
                terapeuta_spk: "Terapeuta",
                paciente_spk: "Paciente"
            }
            print(f"   🎭 Asignación WhisperX: {terapeuta_spk} ({sorted_spk[0][1]:.1f}s, {t_pct:.1f}%) -> Terapeuta | {paciente_spk} ({sorted_spk[1][1]:.1f}s, {p_pct:.1f}%) -> Paciente")
            
            dialogo = []
            for seg in final_segments:
                text = seg.get("text", "").strip()
                if not text:
                    continue
                start_time = seg.get("start", 0.0)
                spk = seg.get("speaker", "Desconocido")
                
                # Asignación de rol binaria estricta: Terapeuta o Paciente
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
            print(f"🚨 [ERROR CRÍTICO] Falla en ejecución de WhisperX:\n{traceback.format_exc()}")
            print("   🔄 Activando fallback nativo de emergencia...")
            return self._diarize_fallback_native(audio_wav_path, segments, config)

    def _diarize_fallback_native(
        self,
        audio_wav_path: str,
        segments: List[Any],
        config: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Fallback tradicional si falla el pipeline de WhisperX.
        Utiliza el mismo criterio de duración acumulada y rescate semántico ante colapso.
        """
        cfg = config or DIARIZATION_PRESENCIAL_CONFIG
        self.apply_pipeline_params(cfg)

        if hasattr(self.diarize_model, "__call__"):
            pipe_cfg = cfg.get("pipeline_call", {})
            num_spk = pipe_cfg.get("num_speakers", 2)
            min_spk = pipe_cfg.get("min_speakers", 2)
            max_spk = pipe_cfg.get("max_speakers", 2)

            print(f"   🔍 Ejecutando diarización nativa Pyannote (num_speakers={num_spk})...")
            try:
                if num_spk is not None:
                    diarization = self.diarize_model(audio_wav_path, num_speakers=num_spk)
                else:
                    diarization = self.diarize_model(audio_wav_path, min_speakers=min_spk, max_speakers=max_spk)
            except TypeError:
                diarization = self.diarize_model(audio_wav_path, min_speakers=min_spk, max_speakers=max_spk)

            speaker_segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speaker_segments.append({"speaker": speaker, "start": turn.start, "end": turn.end})
                
            durations = {}
            for s in speaker_segments:
                dur = s["end"] - s["start"]
                durations[s["speaker"]] = durations.get(s["speaker"], 0.0) + dur
                
            valid_speakers = list(durations.keys())
            total_speech_time = sum(durations.values())
            min_ratio = cfg.get("anomaly_detection", {}).get("min_speaker_ratio", 0.05)

            is_anomalous = False
            if len(valid_speakers) < 2:
                is_anomalous = True
            elif total_speech_time > 0 and (min(durations.values()) / total_speech_time) < min_ratio:
                is_anomalous = True

            if is_anomalous:
                print(f"⚠️ [ANOMALÍA ACÚSTICA EN FALLBACK] Colapso detectado ({len(valid_speakers)} hablantes).")
                print("🤖 Activando Rescate Semántico con Gemini...")
                return diarize_with_gemini_semantic_rescue(segments)

            sorted_spk = sorted(durations.items(), key=lambda x: x[1])
            terapeuta_spk = sorted_spk[0][0]
            paciente_spk = sorted_spk[1][0]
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


def diarize_with_gemini_semantic_rescue(segments: List[Any]) -> List[Dict[str, Any]]:
    """
    Rescate semántico con Gemini Flash cuando la acústica sufre colapso o anisotropía.
    Analiza la lingüística y el sentido del diálogo de salud mental para asignar
    'Terapeuta' o 'Paciente', PRESERVANDO INTACTOS los timestamps sub-50ms y palabras de WhisperX.
    """
    print(f"🤖 Ejecutando Rescate Semántico con {GEMINI_MODEL}...")
    from google import genai

    # Normalizar segmentos a una lista homogénea de dicts
    normalized_items = []
    for idx, seg in enumerate(segments):
        if isinstance(seg, dict):
            text = seg.get("text", "").strip()
            st = float(seg.get("start", 0.0))
            words = seg.get("words", [])
        else:
            text = getattr(seg, "text", "").strip()
            st = float(getattr(seg, "start", 0.0))
            words = getattr(seg, "words", [])

        if not text:
            continue

        normalized_items.append({
            "index": idx,
            "start": st,
            "text": text,
            "words": words,
        })

    if not normalized_items:
        return []

    # Construir transcripción indexada para el LLM
    transcript_lines = [
        f"[{item['index']}] [{int(item['start'] // 60):02}:{int(item['start'] % 60):02}] {item['text']}"
        for item in normalized_items
    ]

    prompt = f"""Eres un experto supervisor clínico en psicoterapia y psiquiatría.
Analiza el siguiente diálogo transcrito de una sesión 1 a 1 entre un Terapeuta y un Paciente.
Debes determinar quién habla en CADA intervención basándote estrictamente en el sentido lingüístico, rol clínico y estilo de intervención:
- Terapeuta: Hace preguntas abiertas, encuadre, escucha activa, señalamientos, validación o interjecciones breves ("ajá", "claro", "¿y qué sentiste?").
- Paciente: Relata su vivencia personal, motivos de consulta, síntomas emocionales o físicos, responde preguntas ("me sentí mal", "tuve un bajón", "en la semana no dormí").

Transcripción:
{chr(10).join(transcript_lines)}

Responde ÚNICAMENTE con un objeto JSON plano que asocie el índice con su rol:
{{
  "0": "Terapeuta",
  "1": "Paciente"
}}"""

    speaker_mapping = {}
    try:
        client = genai.Client(vertexai=True, project=GCP_PROJECT, location="global")
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        raw_text = response.text.strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[1].rsplit("```", 1)[0]
        parsed = json.loads(raw_text)
        speaker_mapping = {int(k): str(v) for k, v in parsed.items()}
        print(f"   ✅ Rescate Semántico exitoso: {len(speaker_mapping)} intervenciones etiquetadas.")
    except Exception as e:
        print(f"   ⚠️ Rescate Semántico con Gemini falló ({e}). Aplicando heurística de alternancia.")
        for idx, item in enumerate(normalized_items):
            # Alternancia preventiva
            speaker_mapping[item["index"]] = "Terapeuta" if idx % 2 == 0 else "Paciente"

    dialogo = []
    for item in normalized_items:
        assigned_role = speaker_mapping.get(item["index"], "Paciente")
        if assigned_role not in ("Terapeuta", "Paciente"):
            assigned_role = "Terapeuta" if "terap" in assigned_role.lower() else "Paciente"

        raw_words = item["words"]
        word_tokens = []
        for w in raw_words:
            if isinstance(w, dict):
                w_str = w.get("word", "")
                w_start = round(float(w.get("start", item["start"])), 2)
                w_end = round(float(w.get("end", item["start"])), 2)
                w_prob = round(float(w.get("score", 1.0)), 3)
            else:
                w_str = getattr(w, "word", "")
                w_start = round(float(getattr(w, "start", item["start"])), 2)
                w_end = round(float(getattr(w, "end", item["start"])), 2)
                w_prob = round(float(getattr(w, "probability", 1.0)), 3)

            if w_str:
                word_tokens.append(WordToken(w_str, w_start, w_end, w_prob))

        sanitized_words = sanitize_word_tokens(word_tokens)

        dialogo.append({
            "tiempo": f"{int(item['start'] // 60):02}:{int(item['start'] % 60):02}",
            "hablante": assigned_role,
            "texto": item["text"],
            "segundos_exactos": round(item["start"], 2),
            "palabras": [w.to_dict() for w in sanitized_words] if sanitized_words else [
                {
                    "word": (w.get("word") if isinstance(w, dict) else getattr(w, "word", "")),
                    "start": round(float(w.get("start", 0.0) if isinstance(w, dict) else getattr(w, "start", 0.0)), 2),
                    "end": round(float(w.get("end", 0.0) if isinstance(w, dict) else getattr(w, "end", 0.0)), 2)
                }
                for w in raw_words
            ]
        })

    dialogo.sort(key=lambda x: x["segundos_exactos"])
    return dialogo


# Alias retrocompatibles
PyannoteDiarizer = WhisperXDiarizer
diarize_with_gemini_fallback = diarize_with_gemini_semantic_rescue
