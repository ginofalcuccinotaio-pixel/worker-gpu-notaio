import os
from typing import List, Any
from faster_whisper import WhisperModel
from worker.config import WHISPER_MODEL, WHISPER_DEVICE

PROMPT_CLINICO = (
    "Psicología clínica, psicoanálisis, terapia cognitivo-conductual, psiquiatría. "
    "Terapeuta, paciente, sesión, consultorio, encuadre, setting. "
    "Angustia, ansiedad, depresión, melancolía, duelo, trauma, acting out. "
    "Transferencia, contratransferencia, inconsciente, represión, sublimación, resistencia. "
    "Superyó, yo, ello, pulsión, deseo, goce, fantasma, síntoma. "
    "Asociación libre, interpretación, señalamiento, intervención, corte de sesión. "
    "Che, vos, dale, mirá, sabés, te digo, no sé, es que, o sea, igual, "
    "capaz, tipo, re, posta, ni idea, onda, obvio, nada que ver. "
    "Buenos Aires, Argentina. Hablan dos personas: un terapeuta y su paciente."
)

class WhisperEngine:
    """
    Singleton que mantiene el modelo Faster-Whisper precargado en la VRAM de la GPU.
    Reutiliza la misma instancia para todas las sesiones de la cola.
    """
    _instance = None

    def __init__(self, model_name: str = WHISPER_MODEL, device: str = WHISPER_DEVICE):
        self.model_name = model_name
        self.device = device
        self.model = None

    def load_model(self):
        """Carga el modelo en memoria si aún no está cargado."""
        if self.model is None:
            print(f"🧠 Cargando modelo Whisper '{self.model_name}' en '{self.device}'...")
            # compute_type float16 para GPU T4, fallback a int8 si se corre en CPU
            compute_type = "float16" if self.device == "cuda" else "int8"
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=compute_type
            )
            print(f"✅ Whisper '{self.model_name}' listo en VRAM.")

    def transcribe(self, audio_path: str, role_name: str = "Audio") -> List[Any]:
        """
        Transcribe un archivo WAV mono aplicando guardrails anti-alucinación
        y timestamps a nivel de palabra para posterior diarización.
        """
        if self.model is None:
            self.load_model()
            
        print(f"🎙️ Transcribiendo {role_name} con Whisper {self.model_name}...")
        
        segments, info = self.model.transcribe(
            audio_path,
            language="es",
            beam_size=5,
            word_timestamps=True,                         # CRÍTICO para diarización
            vad_filter=True,                              # Detección de actividad vocal
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],  # Fallback progresivo
            condition_on_previous_text=False,             # CRÍTICO: Previene loops en silencios
            compression_ratio_threshold=2.0,              # Descarta texto repetitivo
            log_prob_threshold=-1.0,                      # Descarta baja confianza
            no_speech_threshold=0.4,                      # Filtra ruidos de fondo
            initial_prompt=PROMPT_CLINICO                 # Calibración clínica rioplatense
        )
        
        print(f"   Idioma detectado: {info.language} (probabilidad: {info.language_probability:.2f})")
        segments_list = list(segments)
        print(f"✅ {role_name}: {len(segments_list)} segmentos transcritos.")
        return segments_list
