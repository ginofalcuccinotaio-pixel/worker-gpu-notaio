import copy
import traceback
from typing import List, Dict, Any, Optional

import torch

# Parche PyTorch 2.6+ para deserialización de checkpoints en Pyannote / Lightning Fabric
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


def _format_dialogue_entry(start_time: float, speaker: str, text: str, raw_words: List[Any]) -> Dict[str, Any]:
    """Construye un bloque estandarizado de diálogo preservando timestamps y palabras sanitizadas."""
    word_tokens = []
    for w in raw_words or []:
        if isinstance(w, dict):
            w_str = w.get("word", "")
            w_start = round(float(w.get("start", start_time)), 2)
            w_end = round(float(w.get("end", start_time)), 2)
            w_prob = round(float(w.get("score", w.get("probability", 1.0))), 3)
        else:
            w_str = getattr(w, "word", "")
            w_start = round(float(getattr(w, "start", start_time)), 2)
            w_end = round(float(getattr(w, "end", start_time)), 2)
            w_prob = round(float(getattr(w, "probability", getattr(w, "score", 1.0))), 3)

        if w_str:
            word_tokens.append(WordToken(w_str, w_start, w_end, w_prob))

    sanitized_words = sanitize_word_tokens(word_tokens)
    palabras = [w.to_dict() for w in sanitized_words] if sanitized_words else [
        {
            "word": w.get("word", "") if isinstance(w, dict) else getattr(w, "word", ""),
            "start": round(float(w.get("start", 0.0) if isinstance(w, dict) else getattr(w, "start", 0.0)), 2),
            "end": round(float(w.get("end", 0.0) if isinstance(w, dict) else getattr(w, "end", 0.0)), 2),
        }
        for w in (raw_words or [])
    ]

    return {
        "tiempo": f"{int(start_time // 60):02}:{int(start_time % 60):02}",
        "hablante": speaker,
        "texto": text,
        "segundos_exactos": round(float(start_time), 2),
        "palabras": palabras,
    }


def _extract_speaker_segments(diarization: Any) -> List[Dict[str, Any]]:
    """Extrae turnos acústicos desde Annotation (Pyannote) o DataFrame (WhisperX)."""
    turns: List[Dict[str, Any]] = []
    if hasattr(diarization, "itertracks"):
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            turns.append({"speaker": str(speaker), "start": float(turn.start), "end": float(turn.end)})
    elif hasattr(diarization, "iterrows"):
        for _, row in diarization.iterrows():
            turns.append({
                "speaker": str(row["speaker"]),
                "start": float(row["start"]),
                "end": float(row["end"]),
            })
    else:
        raise RuntimeError(f"Formato de diarización no soportado: {type(diarization).__name__}")
    return turns


def _find_nearest_turn_speaker(
    start: float,
    end: float,
    turns: List[Dict[str, Any]],
    default: str = "SPEAKER_00",
) -> str:
    """
    Asigna el hablante acústico a un intervalo [start, end] sin el bug de suma negativa de WhisperX:
    1. Si existe superposición temporal positiva con uno o más turnos, suma SOLO las intersecciones > 0
       por hablante y elige el de mayor solapamiento.
    2. Si cae en un hueco sin solapamiento, elige el ÚNICO turno cronológicamente más cercano.
    """
    if not turns:
        return default
    st = float(start)
    en = max(st, float(end))

    pos_overlap: Dict[str, float] = {}
    for t in turns:
        ov = min(en, t["end"]) - max(st, t["start"])
        if ov > 0.0:
            spk = t["speaker"]
            pos_overlap[spk] = pos_overlap.get(spk, 0.0) + ov

    if pos_overlap:
        return max(pos_overlap.items(), key=lambda kv: kv[1])[0]

    closest = min(turns, key=lambda t: max(st - t["end"], t["start"] - en))
    return closest["speaker"]


class WhisperXDiarizer:
    """
    Diarizador acústico para sesiones presenciales:
    1. Alineación fonética (wav2vec2 en español vía WhisperX) para timestamps precisos por palabra.
    2. Separación de voces con Pyannote Audio 3.1 (defaults nativos, num_speakers=2).
       Mantiene fallback a pyannote.audio.Pipeline nativo si WhisperX falla.
    3. Devuelve únicamente etiquetas acústicas ('SPEAKER_00', 'SPEAKER_01').
       La asignación semántica a 'Terapeuta' / 'Paciente' se realiza luego en corrector_semantico_presencial.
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
        return self.diarize_model

    def load_pipeline(self):
        """Carga en GPU el modelo wav2vec2 (español) y el diarizador Pyannote 3.1."""
        if self.diarize_model is not None:
            return

        if not self.hf_token:
            raise ValueError("HUGGINGFACE_TOKEN no configurado en entorno para diarización.")

        print("🎯 Inicializando componentes de WhisperX en GPU...")
        try:
            import whisperx
            from whisperx.diarize import DiarizationPipeline

            target_device = "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"

            print("   🔤 Cargando modelo de alineación wav2vec2 (español)...")
            self.align_model, self.align_metadata = whisperx.load_align_model(
                language_code="es",
                device=target_device,
            )

            print("   👥 Cargando pipeline de diarización Pyannote 3.1...")
            try:
                self.diarize_model = DiarizationPipeline(
                    model_name="pyannote/speaker-diarization-3.1",
                    use_auth_token=self.hf_token,
                    device=target_device,
                )
            except TypeError:
                self.diarize_model = DiarizationPipeline(
                    model_name="pyannote/speaker-diarization-3.1",
                    token=self.hf_token,
                    device=target_device,
                )
            self.use_whisperx = True
            print("   ✅ WhisperX listo en GPU.")
        except ImportError as e:
            print(f"   ⚠️ WhisperX no disponible ({e}), usando Pyannote nativo como fallback...")
            self.use_whisperx = False
            self._load_pyannote_native()

    def _load_pyannote_native(self):
        """Fallback a Pyannote nativo si WhisperX no está disponible."""
        from pyannote.audio import Pipeline

        try:
            self.diarize_model = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=self.hf_token,
            )
        except TypeError:
            self.diarize_model = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )
        if self.device == "cuda" and torch.cuda.is_available():
            self.diarize_model.to(torch.device("cuda"))

    def apply_pipeline_params(self, config: Dict[str, Any]):
        """
        Aplica hiperparámetros de clustering/segmentación en Pyannote 3.1 fusionándolos
        sobre `parameters(instantiated=True)` y filtrando solo claves soportadas por el modelo.
        """
        if self.diarize_model is None:
            return

        underlying = getattr(self.diarize_model, "model", self.diarize_model)
        if not hasattr(underlying, "instantiate"):
            return

        supported_tree: Dict[str, Any] = {}
        current_params: Dict[str, Any] = {}
        if hasattr(underlying, "parameters"):
            try:
                supported_tree = underlying.parameters() or {}
                current_params = copy.deepcopy(underlying.parameters(instantiated=True) or {})
            except Exception:
                supported_tree = {}
                current_params = {}

        payload: Dict[str, Dict[str, Any]] = copy.deepcopy(current_params) if current_params else {}
        applied_any = False

        for section, allowed in (
            ("clustering", ("threshold", "method", "min_cluster_size")),
            ("segmentation", ("min_duration_off", "min_duration_on", "threshold")),
        ):
            sec_cfg = config.get(section) or {}
            supported_sec = supported_tree.get(section) if isinstance(supported_tree, dict) else None
            for k in allowed:
                val = sec_cfg.get(k)
                if val is None:
                    continue
                if isinstance(supported_sec, dict) and k not in supported_sec:
                    continue
                payload.setdefault(section, {})[k] = val
                applied_any = True

        if not applied_any:
            print("   ℹ️ Usando hiperparámetros nativos por defecto de Pyannote 3.1.")
            return

        try:
            underlying.instantiate(payload)
            verified = underlying.parameters(instantiated=True) if hasattr(underlying, "parameters") else payload
            print(f"   ⚙️ Parámetros activos en Pyannote 3.1: {verified}")
        except Exception as e:
            print(f"   ⚠️ Falló instantiate global en Pyannote ({e}). Reintentando por sección...")
            for sec_name, sec_dict in payload.items():
                try:
                    underlying.instantiate({sec_name: sec_dict})
                except Exception as sec_e:
                    print(f"      ℹ️ No se pudo aplicar sección '{sec_name}': {sec_e}")

    def _run_diarize_model(self, audio_wav_path: str, pipe_cfg: Dict[str, Any]) -> Any:
        num_spk = pipe_cfg.get("num_speakers", 2)
        min_spk = pipe_cfg.get("min_speakers", 2)
        max_spk = pipe_cfg.get("max_speakers", 2)

        try:
            if num_spk is not None:
                print(f"   🔍 Analizando voces con Pyannote (num_speakers={num_spk})...")
                return self.diarize_model(audio_wav_path, num_speakers=num_spk)
            print(f"   🔍 Analizando voces con Pyannote (min_speakers={min_spk}, max_speakers={max_spk})...")
            return self.diarize_model(audio_wav_path, min_speakers=min_spk, max_speakers=max_spk)
        except TypeError:
            print("   ℹ️ Reintentando llamada Pyannote con min_speakers/max_speakers...")
            return self.diarize_model(audio_wav_path, min_speakers=min_spk, max_speakers=max_spk)

    def _segments_as_single_speaker(self, segments: List[Any], label: str = "SPEAKER_00") -> List[Dict[str, Any]]:
        dialogo = []
        for seg in segments:
            if isinstance(seg, dict):
                text = (seg.get("text") or "").strip()
                st = float(seg.get("start", 0.0))
                raw_words = seg.get("words") or []
            else:
                text = (getattr(seg, "text", "") or "").strip()
                st = float(getattr(seg, "start", 0.0))
                raw_words = getattr(seg, "words", None) or []
            if text:
                dialogo.append(_format_dialogue_entry(st, label, text, raw_words))
        dialogo.sort(key=lambda x: x["segundos_exactos"])
        return dialogo

    def _diarize_fallback_native(
        self,
        audio_wav_path: str,
        segments: List[Any],
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Fallback compacto cuando falla WhisperX: asigna cada segmento al turno acústico más cercano."""
        diarization = self._run_diarize_model(audio_wav_path, config.get("pipeline_call") or {})
        turns = _extract_speaker_segments(diarization)
        if not turns:
            return self._segments_as_single_speaker(segments)

        dialogo = []
        for seg in segments:
            text = (getattr(seg, "text", "") or "").strip()
            if not text:
                continue
            st = float(getattr(seg, "start", 0.0))
            matched = next((t["speaker"] for t in turns if t["start"] <= st <= t["end"]), None)
            if matched is None:
                closest = min(turns, key=lambda t: min(abs(t["start"] - st), abs(t["end"] - st)))
                matched = closest["speaker"]
            dialogo.append(_format_dialogue_entry(st, matched, text, getattr(seg, "words", None) or []))

        dialogo.sort(key=lambda x: x["segundos_exactos"])
        return dialogo

    def diarize(
        self,
        audio_wav_path: str,
        segments: List[Any],
        custom_config: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Ejecuta alineación fonética y separación acústica de hablantes.
        Siempre retorna una lista ordenada con etiquetas acústicas (ej. 'SPEAKER_00', 'SPEAKER_01').
        Ante cualquier fallo irrecuperable, devuelve todos los bloques como 'SPEAKER_00'
        para que el corrector semántico pueda etiquetarlos sin perder la sesión.
        """
        if not segments:
            return []

        config = deep_merge(DIARIZATION_PRESENCIAL_CONFIG, custom_config)

        try:
            if self.diarize_model is None:
                self.load_pipeline()
            self.apply_pipeline_params(config)
        except Exception as load_err:
            print(f"⚠️ No se pudo inicializar el diarizador acústico ({load_err}). Continuando con SPEAKER_00 único.")
            return self._segments_as_single_speaker(segments)

        if not self.use_whisperx:
            try:
                return self._diarize_fallback_native(audio_wav_path, segments, config)
            except Exception as fb_err:
                print(f"⚠️ Fallback nativo de Pyannote falló ({fb_err}). Continuando con SPEAKER_00 único.")
                return self._segments_as_single_speaker(segments)

        try:
            import whisperx
            from whisperx.diarize import assign_word_speakers

            target_device = "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            audio = whisperx.load_audio(audio_wav_path)

            formatted_segments = []
            for seg in segments:
                text_clean = (getattr(seg, "text", "") or "").strip()
                if not text_clean:
                    continue
                formatted_segments.append({
                    "start": seg.start,
                    "end": seg.end,
                    "text": text_clean,
                    "words": [
                        {"word": w.word, "start": w.start, "end": w.end, "score": getattr(w, "probability", 1.0)}
                        for w in (getattr(seg, "words", None) or [])
                    ],
                })

            align_cfg = config.get("alignment") or {}
            if self.align_model is not None:
                print("   📐 Alineando fonemas con wav2vec2...")
                aligned = whisperx.align(
                    formatted_segments,
                    self.align_model,
                    self.align_metadata,
                    audio,
                    target_device,
                    interpolate_method=align_cfg.get("interpolate_method", "nearest"),
                    return_char_alignments=align_cfg.get("return_char_alignments", False),
                    print_progress=False,
                )
                segments_to_diarize = aligned.get("segments", formatted_segments)
            else:
                segments_to_diarize = formatted_segments

            diarize_segments = self._run_diarize_model(audio_wav_path, config.get("pipeline_call") or {})
            raw_turns: List[Dict[str, Any]] = []
            try:
                raw_turns = _extract_speaker_segments(diarize_segments)
                raw_dur: Dict[str, float] = {}
                for t in raw_turns:
                    raw_dur[t["speaker"]] = round(raw_dur.get(t["speaker"], 0.0) + max(0.0, t["end"] - t["start"]), 1)
                print(f"   📊 Turnos acústicos crudos Pyannote (seg): {raw_dur}")
            except Exception:
                raw_turns = []

            fill_nearest = (config.get("assign_word_speakers") or {}).get("fill_nearest", True)
            # IMPORTANTE: Siempre pasamos fill_nearest=False a WhisperX porque en whisperx==3.7.5
            # fill_nearest=True omite el filtro `intersection > 0` y suma distancias negativas de todo el audio,
            # colapsando todos los segmentos al hablante con menos turnos. El relleno de huecos lo hacemos acá.
            print(f"   🔗 Asignando palabras por intersección positiva (gap_fill_nearest={fill_nearest})...")
            try:
                result = assign_word_speakers(
                    diarize_segments,
                    {"segments": segments_to_diarize},
                    fill_nearest=False,
                )
            except TypeError:
                result = assign_word_speakers(diarize_segments, {"segments": segments_to_diarize})

            final_segments = result.get("segments", segments_to_diarize)
            dialogo = []
            direct_count = 0
            nearest_filled_count = 0
            for seg in final_segments:
                text = (seg.get("text") or "").strip()
                if not text:
                    continue
                seg_st = float(seg.get("start", 0.0))
                seg_en = float(seg.get("end", seg_st))
                words_list = seg.get("words") or []

                if fill_nearest and raw_turns:
                    for w in words_list:
                        if isinstance(w, dict) and not w.get("speaker") and "start" in w:
                            w_st = float(w.get("start", seg_st))
                            w_en = float(w.get("end", w_st))
                            w["speaker"] = _find_nearest_turn_speaker(w_st, w_en, raw_turns)

                raw_spk = seg.get("speaker")
                if raw_spk:
                    spk = str(raw_spk)
                    direct_count += 1
                elif fill_nearest and raw_turns:
                    spk = _find_nearest_turn_speaker(seg_st, seg_en, raw_turns)
                    nearest_filled_count += 1
                else:
                    spk = "SPEAKER_00"

                dialogo.append(_format_dialogue_entry(seg_st, spk, text, words_list))

            dialogo.sort(key=lambda x: x["segundos_exactos"])
            block_counts: Dict[str, int] = {}
            for d in dialogo:
                block_counts[d["hablante"]] = block_counts.get(d["hablante"], 0) + 1
            print(
                f"   ✅ Diarización acústica completada: {len(dialogo)} intervenciones "
                f"(directas={direct_count}, cercanía={nearest_filled_count}) | Distribución: {block_counts}"
            )
            return dialogo

        except Exception:
            print(f"⚠️ Falla en pipeline WhisperX:\n{traceback.format_exc()}")
            print("   🔄 Reintentando con fallback nativo de Pyannote...")
            try:
                return self._diarize_fallback_native(audio_wav_path, segments, config)
            except Exception as fb_err:
                print(f"⚠️ Fallback nativo también falló ({fb_err}). Continuando con SPEAKER_00 único.")
                return self._segments_as_single_speaker(segments)


# Alias retrocompatible
PyannoteDiarizer = WhisperXDiarizer
