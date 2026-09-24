import re
from typing import List, Any, Optional
from faster_whisper import WhisperModel
from worker.config import WHISPER_MODEL, WHISPER_DEVICE

# ====================================================================
# PROMPT DE TRANSCRIPCIÓN CON SUTILEZAS, PUNTUACIÓN Y TONO CONVERSACIONAL
# ====================================================================
# No es solo un listado de sustantivos médicos: Whisper necesita ver oraciones
# reales para calibrar signos de interrogación (¿?), exclamación (¡!),
# pausas emocionales (...), comas de entonación y mayúsculas tras punto.
PROMPT_TRANSCRIPCION = (
    "Sesión terapéutica en español, contexto rioplatense y latinoamericano. "
    "Diálogo natural, coloquial, con voseo argentino y vocabulario clínico común en LatAm. "
    "—Buenas tardes, ¿cómo te sentís esta semana? "
    "—Hola. La verdad, tuve un bajón. Mucha ansiedad, angustia, y me costó dormir. "
    "No puedo parar la cabeza, ¿viste? Me abrumo con cualquier cosa. "
    "—Contame, ¿qué pensamientos aparecían? "
    "—Culpa, tristeza, bronca conmigo mismo. Me bloqueaba y no podía reaccionar. ¡Fue desesperante! "
    "—¿Pudiste aplicar algo de lo que hablamos? "
    "—Más o menos. Traté de respirar hondo, pero me cuesta no engancharme. "
    "A veces siento que no doy más. "
    "—¿Has tenido pensamientos de lastimarte? "
    "—No, pero me siento solo, lloro sin motivo, no tengo ganas de salir. "
    "—¿Desde cuándo te pasa? "
    "—Hace un par de meses, después de perder el laburo. Me siento un fracaso. "
    "—¿Cómo te afecta en el día a día? "
    "—No me concentro, todo me abruma, estoy re cansado. "
    "—¿Qué te gustaría lograr? "
    "—Sentirme mejor, tener energía, dormir de corrido, salir un poco del quilombo mental. "
    "—Vamos a trabajar en eso. ¿Anotás los pensamientos esta semana? "
    "—Dale, sí. Gracias."
)

PROMPT_CLINICO = PROMPT_TRANSCRIPCION  # Alias retrocompatible

# Signos de puntuación que Whisper a veces emite como tokens huérfanos
PUNCT_CLOSING = {".", ",", "?", "!", "...", ":", ";", ")", "]", "}", '"', "—", "…"}

class WordToken:
    """Representa una palabra individual con marcas temporales exactas y confianza."""
    def __init__(self, word: str, start: float, end: float, probability: float = 1.0):
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "start": self.start,
            "end": self.end,
            "probability": self.probability
        }

    def __repr__(self) -> str:
        return f"{self.word} [{self.start:.2f}-{self.end:.2f}]"

class CleanSegment:
    """Segmento de transcripción con texto consolidado y lista de palabras sanitizadas."""
    def __init__(self, text: str, start: float, end: float, words: List[WordToken]):
        self.text = text
        self.start = start
        self.end = end
        self.words = words

    def __repr__(self) -> str:
        return f"[{self.start:.2f} -> {self.end:.2f}] {self.text}"

def sanitize_word_tokens(raw_words: List[Any]) -> List[WordToken]:
    """
    Sanitiza la lista de palabras generada por Whisper:
    - Si Whisper emite un punto o signo de puntuación aislado (ej: '.', ',', '?', '...'),
      y está precedido por otra palabra, lo anexa a la palabra anterior y extiende
      su timestamp de finalización ('end').
    - Normaliza espacios y redondea tiempos a 2 decimales.
    """
    cleaned: List[WordToken] = []
    
    for w in raw_words:
        raw_token = getattr(w, 'word', '') or ''
        token = raw_token.strip()
        if not token:
            continue
            
        start_t = round(float(getattr(w, 'start', 0.0)), 2)
        end_t = round(float(getattr(w, 'end', 0.0)), 2)
        prob = round(float(getattr(w, 'probability', 1.0)), 3)
        
        # Detecta si el token es puramente puntuación de cierre o puntos suspensivos
        is_punct = token in PUNCT_CLOSING or bool(re.fullmatch(r'[\.\,\?\!\:\;\—\…]+', token))
        
        if is_punct:
            if cleaned:
                # Pegar el signo huérfano a la palabra anterior y extender su tiempo de fin
                cleaned[-1].word = cleaned[-1].word.rstrip() + token
                cleaned[-1].end = max(cleaned[-1].end, end_t)
            # Si no hay palabra previa (ej. punto espurio en silencio), se ignora
            continue
        else:
            cleaned.append(WordToken(
                word=token,
                start=start_t,
                end=end_t,
                probability=prob
            ))
            
    return cleaned

class WhisperEngine:
    """
    Singleton que mantiene el modelo Faster-Whisper precargado en la VRAM de la GPU.
    Soporta inferencia por lotes (BatchedInferencePipeline) y guardrails estrictos
    anti-alucinación y anti-bucles infinitos.
    """
    _instance = None

    def __init__(self, model_name: str = WHISPER_MODEL, device: str = WHISPER_DEVICE):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.batched_pipeline = None

    def load_model(self):
        """Carga el modelo Whisper en VRAM y prepara el pipeline batched si está disponible."""
        if self.model is None:
            print(f"🧠 Cargando modelo Whisper '{self.model_name}' en '{self.device}'...")
            compute_type = "float16" if self.device == "cuda" else "int8"
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=compute_type
            )
            print(f"✅ Whisper '{self.model_name}' listo en VRAM.")
            
            try:
                from faster_whisper import BatchedInferencePipeline
                self.batched_pipeline = BatchedInferencePipeline(model=self.model)
                print("   ⚡ BatchedInferencePipeline habilitado para inferencia acelerada.")
            except Exception as e:
                print(f"   ℹ️ BatchedInferencePipeline no disponible ({e}), usando modo estándar.")
                self.batched_pipeline = None

    def transcribe(
        self,
        audio_path: str,
        role_name: str = "Audio",
        batch_size: Optional[int] = None
    ) -> List[CleanSegment]:
        """
        Transcribe audio mono aplicando los guardrails estrictos de NOTAIO:
        - condition_on_previous_text=False (previene bucles infinitos en silencios o repeticiones)
        - vad_filter=True con min_silence_duration_ms=500
        - word_timestamps=True con post-procesamiento anti-puntuación huérfana
        - initial_prompt calibrado con sutilezas y puntuación completa
        """
        if self.model is None:
            self.load_model()
            
        use_batched = batch_size is not None and self.batched_pipeline is not None
        mode_label = f"en lotes (batch_size={batch_size})" if use_batched else "secuencial"
        print(f"🎙️ Transcribiendo {role_name} con Whisper {self.model_name} [{mode_label}]...")
        
        # Guardrails aplicados rigurosamente en ambos modos
        common_kwargs = {
            "language": "es",
            "beam_size": 5,
            "vad_filter": True,
            "vad_parameters": {
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 250,
            },
            "word_timestamps": True,
            "condition_on_previous_text": False,     # CRÍTICO anti-loop
            "compression_ratio_threshold": 2.0,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.4,
            "initial_prompt": PROMPT_CLINICO,
            "repetition_penalty": 1.1,               # Penaliza bucles repetitivos a nivel decodificador
        }
        
        if use_batched:
            raw_segments, info = self.batched_pipeline.transcribe(
                audio_path,
                batch_size=batch_size,
                **common_kwargs
            )
        else:
            raw_segments, info = self.model.transcribe(
                audio_path,
                temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                **common_kwargs
            )
            
        print(f"   Idioma detectado: {info.language} (probabilidad: {info.language_probability:.2f})")
        
        # Post-procesamiento, filtrado anti-bucle y rescate con fallback de temperatura
        clean_segments = []
        audio_cache = {}
        
        for seg in raw_segments:
            # 1. Filtro de silencio / alucinación de fondo (clave en modo batch)
            if (
                getattr(seg, 'no_speech_prob', 0.0) > common_kwargs["no_speech_threshold"]
                and getattr(seg, 'avg_logprob', 0.0) < common_kwargs["log_prob_threshold"]
            ):
                continue

            # 2. Detección de bucle infinito (compression_ratio > umbral) en modo batch
            comp_ratio = getattr(seg, 'compression_ratio', 1.0) or 1.0
            if use_batched and comp_ratio > common_kwargs["compression_ratio_threshold"]:
                print(f"   ⚠️ Bucle detectado en [{seg.start:.2f}s - {seg.end:.2f}s] (compression_ratio={comp_ratio:.2f}). Rescatando con fallback de temperatura...")
                healed = self._retranscribe_segment_with_fallback(
                    audio_path=audio_path,
                    start=seg.start,
                    end=seg.end,
                    audio_cache=audio_cache,
                    common_kwargs=common_kwargs
                )
                if healed:
                    clean_segments.extend(healed)
                continue

            raw_words = getattr(seg, 'words', None) or []
            sanitized_words = sanitize_word_tokens(raw_words)
            
            # Reconstruir texto a partir de las palabras sanitizadas si están disponibles
            if sanitized_words:
                seg_text = " ".join(w.word for w in sanitized_words)
                seg_start = sanitized_words[0].start
                seg_end = sanitized_words[-1].end
            else:
                seg_text = seg.text.strip()
                seg_start = round(seg.start, 2)
                seg_end = round(seg.end, 2)
                
            if seg_text:
                clean_segments.append(CleanSegment(
                    text=seg_text,
                    start=seg_start,
                    end=seg_end,
                    words=sanitized_words
                ))
                
        print(f"✅ {role_name}: {len(clean_segments)} segmentos consolidados y sanitizados.")
        return clean_segments

    def _retranscribe_segment_with_fallback(
        self,
        audio_path: str,
        start: float,
        end: float,
        audio_cache: dict,
        common_kwargs: dict
    ) -> List[CleanSegment]:
        """
        Parche de Fallback de Temperatura para modo Batch:
        BatchedInferencePipeline fuerza internamente temperature=[0.0] ignorando la lista
        de temperaturas de fallback. Cuando un segmento excede el compression_ratio_threshold,
        este método aísla la porción de audio [start, end] y la re-transcribe de manera
        secuencial usando temperature=[0.2, 0.4, 0.6, 0.8, 1.0] para romper el bucle.
        """
        try:
            from faster_whisper.audio import decode_audio
            if "data" not in audio_cache:
                audio_cache["data"] = decode_audio(audio_path, sampling_rate=16000)
                
            audio_arr = audio_cache["data"]
            sr = 16000
            
            # Margen de 0.2s para no recortar fonemas en los extremos
            pad = 0.2
            start_s = max(0.0, start - pad)
            end_s = min(len(audio_arr) / sr, end + pad)
            
            chunk = audio_arr[int(start_s * sr):int(end_s * sr)]
            if len(chunk) < int(0.5 * sr):
                return []
                
            # Re-inferencia secuencial con fallback dinámico de temperaturas
            fallback_segs, _ = self.model.transcribe(
                chunk,
                temperature=[0.2, 0.4, 0.6, 0.8, 1.0],
                language=common_kwargs["language"],
                beam_size=common_kwargs["beam_size"],
                vad_filter=False,
                word_timestamps=True,
                condition_on_previous_text=False,
                compression_ratio_threshold=common_kwargs["compression_ratio_threshold"],
                log_prob_threshold=common_kwargs["log_prob_threshold"],
                no_speech_threshold=common_kwargs["no_speech_threshold"],
                initial_prompt=common_kwargs.get("initial_prompt"),
                repetition_penalty=common_kwargs.get("repetition_penalty", 1.1)
            )
            
            healed = []
            for fb_seg in fallback_segs:
                if getattr(fb_seg, 'compression_ratio', 1.0) > common_kwargs["compression_ratio_threshold"]:
                    continue
                    
                fb_words = getattr(fb_seg, 'words', []) or []
                shifted_words = []
                for w in fb_words:
                    shifted_words.append(WordToken(
                        word=w.word,
                        start=round(w.start + start_s, 2),
                        end=round(w.end + start_s, 2),
                        probability=round(float(getattr(w, 'probability', 1.0)), 3)
                    ))
                    
                sanitized = sanitize_word_tokens(shifted_words)
                if sanitized:
                    healed.append(CleanSegment(
                        text=" ".join(w.word for w in sanitized),
                        start=sanitized[0].start,
                        end=sanitized[-1].end,
                        words=sanitized
                    ))
            return healed
        except Exception as e:
            print(f"   ⚠️ Error en fallback de temperatura: {e}")
            return []
