import json
import time
from typing import List, Dict, Any, Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from worker.config import (
    GEMINI_MODEL,
    GCP_PROJECT,
    ENABLE_SEMANTIC_CORRECTOR,
)

# Sesiones hasta 1400 bloques (~90-120 min) se envían completas en 1 sola llamada
# (~15k-20k tokens de entrada, holgadamente dentro de la ventana de 1M tokens de Gemini).
# Solo grabaciones extraordinariamente largas se dividen en ventanas grandes con overlap.
MAX_SINGLE_CALL_BLOCKS = 1400
CHUNK_SIZE = 900
CHUNK_OVERLAP = 50

SYSTEM_PROMPT = """Sos un auditor experto en análisis del discurso en sesiones de psicoterapia 1 a 1 (Terapeuta y Paciente).
Recibirás la transcripción indexada de una sesión con formato:
[ID] (pausa_previa_seg) ETIQUETA: texto

LA RELACIÓN DISCURSIVA:
- Paciente: despliega su propia vivencia, síntomas, historia, emociones y responde preguntas.
- Terapeuta: escucha, pregunta, señala, devuelve, encuadra o explica sobre lo que el paciente trae. Sus intervenciones pueden ser breves ("ajá", "claro", "¿y qué sentiste?") o extensas (devoluciones o análisis). La clave es la posición discursiva, NO la longitud.

REGLAS ESTRICTAS:
1. No modifiques ni resumas el texto. Trabajá solo sobre los IDs.
2. En `a_terapeuta`, devolvé ÚNICAMENTE los IDs actualmente etiquetados como 'Paciente' que en realidad dijo el Terapeuta.
3. En `a_paciente`, devolvé ÚNICAMENTE los IDs actualmente etiquetados como 'Terapeuta' que en realidad dijo el Paciente.
4. Continuidad sintáctica: si una misma oración fue partida en dos o tres IDs consecutivos (especialmente con pausa 0.0s-0.3s y continuación gramatical directa), todos esos fragmentos pertenecen al MISMO hablante; no dejes media oración en un hablante y la otra mitad en el otro.
5. Intercambios rápidos (apertura, agenda/horarios al cierre, preguntas y respuestas cortas): verificá línea por línea quién formula la pregunta o propuesta ("¿el viernes que viene?", "¿a la misma hora?") y quién responde ("dale", "perfecto", "nos vemos").
6. Si un bloque ya tiene el rol correcto, NO lo incluyas en ninguna lista."""


class CompactRoleCorrections(BaseModel):
    a_terapeuta: List[int] = Field(
        default_factory=list,
        description="IDs actualmente marcados como 'Paciente' que deben cambiar a 'Terapeuta'.",
    )
    a_paciente: List[int] = Field(
        default_factory=list,
        description="IDs actualmente marcados como 'Terapeuta' que deben cambiar a 'Paciente'.",
    )


def _get_genai_client() -> genai.Client:
    """Inicializa cliente GenAI usando ADC en GCP, gcloud local o API key."""
    try:
        import google.auth
        creds, _ = google.auth.default()
        return genai.Client(vertexai=True, project=GCP_PROJECT, location="global", credentials=creds)
    except Exception:
        pass

    try:
        import subprocess
        from google.oauth2.credentials import Credentials
        token = subprocess.check_output("gcloud auth print-access-token", shell=True, timeout=10).decode().strip()
        if token:
            creds = Credentials(token)
            return genai.Client(vertexai=True, project=GCP_PROJECT, location="global", credentials=creds)
    except Exception:
        pass

    return genai.Client()


def _estimate_block_duration(item: Dict[str, Any], next_item: Dict[str, Any] = None) -> float:
    st = float(item.get("segundos_exactos", 0.0))
    words = item.get("palabras") or []
    if words and isinstance(words[-1], dict) and "end" in words[-1]:
        return max(0.0, float(words[-1]["end"]) - st)
    if next_item is not None:
        return max(0.0, float(next_item.get("segundos_exactos", st)) - st)
    return 1.0


def _fallback_map_by_duration(dialogo: List[Dict[str, Any]], tag: str = "") -> List[Dict[str, Any]]:
    """
    Traduce etiquetas acústicas ('SPEAKER_00'/'SPEAKER_01') a roles clínicos
    ('Terapeuta' / 'Paciente') por duración acumulada:
    menor duración -> 'Terapeuta', mayor -> 'Paciente'.
    Garantiza que nunca salgan etiquetas 'SPEAKER_XX' hacia Gemini ni hacia el frontend.
    """
    durations: Dict[str, float] = {}
    for i, item in enumerate(dialogo):
        spk = str(item.get("hablante") or "SPEAKER_00")
        if spk in ("Terapeuta", "Paciente"):
            continue
        next_item = dialogo[i + 1] if i + 1 < len(dialogo) else None
        durations[spk] = durations.get(spk, 0.0) + _estimate_block_duration(item, next_item)

    mapping: Dict[str, str] = {}
    if len(durations) == 1:
        only_spk = next(iter(durations))
        mapping[only_spk] = "Paciente"
    elif len(durations) >= 2:
        sorted_spk = sorted(durations.items(), key=lambda x: x[1])
        mapping[sorted_spk[0][0]] = "Terapeuta"
        for spk, _ in sorted_spk[1:]:
            mapping[spk] = "Paciente"
        if tag is not None:
            resumen = " | ".join(f"{spk} ({dur:.1f}s) -> {mapping[spk]}" for spk, dur in sorted_spk)
            print(f"   🎭 {tag}Pre-mapeo acústico por duración: {resumen}")

    for item in dialogo:
        spk = str(item.get("hablante") or "SPEAKER_00")
        if spk not in ("Terapeuta", "Paciente"):
            item["hablante"] = mapping.get(spk, "Paciente")
    return dialogo


def _build_compact_transcript(dialogo: List[Dict[str, Any]], start_idx: int, end_idx: int) -> str:
    """Genera texto compacto indexado: `[ID] (0.4s) ETIQUETA: texto`."""
    lines: List[str] = []
    for i in range(start_idx, end_idx):
        item = dialogo[i]
        st = float(item.get("segundos_exactos", 0.0))
        if i > 0:
            prev = dialogo[i - 1]
            prev_words = prev.get("palabras") or []
            if prev_words and isinstance(prev_words[-1], dict) and "end" in prev_words[-1]:
                prev_end = float(prev_words[-1]["end"])
            else:
                prev_end = float(prev.get("segundos_exactos", st))
            pausa = max(0.0, round(st - prev_end, 1))
        else:
            pausa = 0.0
        lines.append(f"[{i}] ({pausa}s) {item.get('hablante', 'SPEAKER_00')}: {item.get('texto', '')}")
    return "\n".join(lines)


def _parse_compact_json_response(raw_text: str) -> Dict[str, Any]:
    """Parsea la respuesta JSON compacta con rescate por regex si viniera truncada."""
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        import re
        out: Dict[str, List[int]] = {"a_terapeuta": [], "a_paciente": []}
        for key in ("a_terapeuta", "a_paciente"):
            m = re.search(rf'"{key}"\s*:\s*\[([^\]]*)', raw_text)
            if m:
                out[key] = [int(x) for x in re.findall(r"\d+", m.group(1))]
        if out["a_terapeuta"] or out["a_paciente"]:
            return out
        raise


def _call_gemini_structured(client: genai.Client, prompt: str, schema: Any, tag: str) -> Dict[str, Any]:
    """Ejecuta una llamada estructurada a Gemini con thinking LOW, 65k tokens y reintentos ante 429."""
    cfg_kwargs: Dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "response_schema": schema,
        "temperature": 0.0,
        "max_output_tokens": 65536,
    }
    if "3-flash" in (GEMINI_MODEL or "").lower() and hasattr(types, "ThinkingConfig"):
        try:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
        except Exception:
            pass

    for intento in range(3):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            if response and response.text:
                return _parse_compact_json_response(response.text)
            return {}
        except Exception as e:
            if "thinking_config" in cfg_kwargs and ("thinking" in str(e).lower() or "INVALID_ARGUMENT" in str(e)):
                cfg_kwargs.pop("thinking_config", None)
                continue
            if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) and intento < 2:
                espera = 3 * (intento + 1)
                print(f"   ⏳ {tag}Límite de cuota (429). Esperando {espera}s (intento {intento + 1}/3)...")
                time.sleep(espera)
            else:
                raise
    return {}


def _apply_compact_corrections(
    dialogo: List[Dict[str, Any]],
    a_terapeuta: List[int],
    a_paciente: List[int],
    locked_ids: set,
    tag: str,
) -> tuple:
    total_blocks = len(dialogo)
    t_to_p = 0
    p_to_t = 0
    for nuevo_rol, id_list in (("Terapeuta", a_terapeuta or []), ("Paciente", a_paciente or [])):
        for idx in id_list:
            if not isinstance(idx, int) or not (0 <= idx < total_blocks) or idx in locked_ids:
                continue
            anterior = dialogo[idx].get("hablante")
            if anterior != nuevo_rol:
                dialogo[idx]["hablante"] = nuevo_rol
                locked_ids.add(idx)
                if anterior == "Terapeuta" and nuevo_rol == "Paciente":
                    t_to_p += 1
                elif anterior == "Paciente" and nuevo_rol == "Terapeuta":
                    p_to_t += 1
                tiempo = dialogo[idx].get("tiempo", "N/A")
                print(f"   📝 {tag}ID {idx} ({tiempo}): '{anterior}' -> '{nuevo_rol}'")
    return t_to_p, p_to_t


def corregir_diarizacion_presencial(
    dialogo: List[Dict[str, Any]],
    session_id: Any = None,
) -> List[Dict[str, Any]]:
    """
    1. Convierte las etiquetas acústicas de Pyannote ('SPEAKER_00'/'SPEAKER_01')
       a 'Terapeuta'/'Paciente' por duración acumulada ANTES de llamar a Gemini.
    2. Envía la sesión ya etiquetada como 'Terapeuta'/'Paciente' a Gemini en 1 sola llamada
       (hasta 1400 bloques) para corregir únicamente los IDs con rol incorrecto.
    """
    if not dialogo:
        return dialogo

    tag = f"[Sesión {session_id}] " if session_id is not None else ""

    unique_labels = sorted({str(d.get("hablante") or "SPEAKER_00") for d in dialogo})
    single_speaker = len(unique_labels) == 1

    # Traducir SIEMPRE SPEAKER_XX -> 'Terapeuta' / 'Paciente' antes de invocar a Gemini
    _fallback_map_by_duration(dialogo, tag=tag)

    if not ENABLE_SEMANTIC_CORRECTOR:
        print(f"ℹ️ {tag}Corrector semántico desactivado. Se mantiene pre-mapeo acústico.")
        return dialogo

    total_blocks = len(dialogo)
    windows: List[tuple] = []
    if total_blocks <= MAX_SINGLE_CALL_BLOCKS:
        windows.append((0, total_blocks))
    else:
        step = CHUNK_SIZE - CHUNK_OVERLAP
        start = 0
        while start < total_blocks:
            end = min(start + CHUNK_SIZE, total_blocks)
            windows.append((start, end))
            if end >= total_blocks:
                break
            start += step

    print(
        f"🤖 {tag}Iniciando revisión semántica con {GEMINI_MODEL} "
        f"({total_blocks} bloques, {len(windows)} llamada(s))..."
    )

    try:
        client = _get_genai_client()
        locked_ids: set = set()
        total_t_to_p = 0
        total_p_to_t = 0

        for w_idx, (w_start, w_end) in enumerate(windows, 1):
            if w_idx > 1:
                time.sleep(0.5)

            transcript_text = _build_compact_transcript(dialogo, w_start, w_end)

            if single_speaker:
                extra_note = (
                    "Nota: no hubo separación acústica previa (todos los bloques dicen 'Paciente'). "
                    "Devolvé en `a_terapeuta` los IDs que corresponden al 'Terapeuta'.\n"
                )
            else:
                extra_note = (
                    "Las etiquetas iniciales 'Terapeuta' y 'Paciente' provienen de diarización acústica previa. "
                    "Revisá toda la conversación y devolvé únicamente los IDs que deben cambiar de rol "
                    "(`a_terapeuta` para los marcados como Paciente que dijo el Terapeuta; "
                    "`a_paciente` para los marcados como Terapeuta que dijo el Paciente).\n"
                )

            prompt = (
                f"Analizá esta transcripción (bloques {w_start} a {w_end - 1}).\n"
                f"{extra_note}\n"
                f"{transcript_text}"
            )
            data = _call_gemini_structured(client, prompt, CompactRoleCorrections, tag)
            tp, pt = _apply_compact_corrections(
                dialogo,
                data.get("a_terapeuta", []),
                data.get("a_paciente", []),
                locked_ids,
                tag,
            )
            total_t_to_p += tp
            total_p_to_t += pt

        total_corregidos = total_t_to_p + total_p_to_t
        print(
            f"✅ {tag}Revisión semántica completada: {total_corregidos} bloque(s) corregido(s) "
            f"(T->P: {total_t_to_p}, P->T: {total_p_to_t})."
        )
        return dialogo

    except Exception as e:
        print(f"⚠️ {tag}Error en revisión semántica con Gemini ({e}). Manteniendo pre-mapeo acústico.")
        return dialogo
