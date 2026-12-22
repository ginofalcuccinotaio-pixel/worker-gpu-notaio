import json
import re
import time
import traceback
from typing import List, Dict, Any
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
GEMINI_HTTP_TIMEOUT_MS = 180_000
VERTEX_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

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


def _get_genai_client(tag: str = "") -> genai.Client:
    """
    Inicializa cliente GenAI en Vertex AI (location='global') igual que el backend:
    1. ADC en GCP (VM metadata / Service Account) delegando refresh y scopes al SDK.
    2. Fallback local vía gcloud auth print-access-token.
    3. Fallback por API key (GEMINI_API_KEY / GOOGLE_API_KEY).
    """
    http_opts = types.HttpOptions(timeout=GEMINI_HTTP_TIMEOUT_MS) if hasattr(types, "HttpOptions") else None
    extra_kwargs: Dict[str, Any] = {"http_options": http_opts} if http_opts is not None else {}

    try:
        import google.auth
        _, detected_project = google.auth.default(scopes=VERTEX_SCOPES)
        project_id = GCP_PROJECT or detected_project
        print(f"   🔑 {tag}Cliente Gemini Vertex AI (ADC, project={project_id}, location=global)")
        return genai.Client(vertexai=True, project=project_id, location="global", **extra_kwargs)
    except Exception:
        pass

    try:
        import subprocess
        from google.oauth2.credentials import Credentials
        token = subprocess.check_output("gcloud auth print-access-token", shell=True, timeout=10).decode().strip()
        if token:
            creds = Credentials(token)
            print(f"   🔑 {tag}Cliente Gemini Vertex AI (gcloud token, project={GCP_PROJECT}, location=global)")
            return genai.Client(
                vertexai=True,
                project=GCP_PROJECT,
                location="global",
                credentials=creds,
                **extra_kwargs,
            )
    except Exception:
        pass

    print(f"   🔑 {tag}Cliente Gemini vía API Key (entorno local)")
    return genai.Client(**extra_kwargs)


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
        clean_text = " ".join(str(item.get("texto", "")).split())
        lines.append(f"[{i}] ({pausa}s) {item.get('hablante', 'SPEAKER_00')}: {clean_text}")
    return "\n".join(lines)


def _coerce_int_list(values: Any) -> List[int]:
    """Normaliza una lista de IDs a enteros únicos preservando el orden."""
    if not isinstance(values, list):
        return []
    out: List[int] = []
    seen: set = set()
    for v in values:
        try:
            idx = int(v)
        except (TypeError, ValueError):
            continue
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _strip_markdown_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return cleaned.strip()


def _extract_finish_reason(response: Any) -> str:
    try:
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            fr = getattr(candidates[0], "finish_reason", None)
            if fr is not None:
                return str(fr)
    except Exception:
        pass
    return "UNKNOWN"


def _parse_compact_json_response(raw_text: str, allow_regex_rescue: bool = True) -> Dict[str, List[int]]:
    """Parsea la respuesta JSON compacta limpiando fences y con rescate por regex si viniera truncada."""
    cleaned = _strip_markdown_fences(raw_text)
    if not cleaned:
        raise ValueError("Respuesta vacía de Gemini")

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and ("a_terapeuta" in parsed or "a_paciente" in parsed):
            return {
                "a_terapeuta": _coerce_int_list(parsed.get("a_terapeuta")),
                "a_paciente": _coerce_int_list(parsed.get("a_paciente")),
            }
        raise ValueError("JSON devuelto por Gemini sin claves 'a_terapeuta'/'a_paciente'")
    except json.JSONDecodeError:
        if not allow_regex_rescue:
            raise
        out: Dict[str, List[int]] = {"a_terapeuta": [], "a_paciente": []}
        matched_any = False
        for key in ("a_terapeuta", "a_paciente"):
            m = re.search(rf'"{key}"\s*:\s*\[([^\]]*)', cleaned)
            if m:
                matched_any = True
                out[key] = _coerce_int_list(re.findall(r"\d+", m.group(1)))
        if matched_any:
            return out
        raise


def _build_safety_settings() -> List[Any]:
    """Desactiva filtros de seguridad en transcripciones clínicas (solo devuelve IDs enteros)."""
    if not hasattr(types, "SafetySetting"):
        return []
    categories = (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
    )
    settings = []
    for cat in categories:
        try:
            settings.append(types.SafetySetting(category=cat, threshold="OFF"))
        except Exception:
            return []
    return settings


def _call_gemini_structured(client: genai.Client, prompt: str, schema: Any, tag: str) -> Dict[str, List[int]]:
    """
    Ejecuta una llamada estructurada a Gemini (JSON estricto por schema) con:
    - Temperatura por defecto (1.0) en Gemini 3/3.1 para evitar bucles y JSON roto.
    - ThinkingConfig(thinking_level='LOW') en toda la familia Gemini 3/3.1.
    - Safety settings en OFF para no bloquear contenido clínico sensible.
    - Lectura vía response.parsed + reintentos ante 429, errores transitorios o JSON malformado.
    """
    model_lower = (GEMINI_MODEL or "").lower()
    is_gemini_3 = "gemini-3" in model_lower

    cfg_kwargs: Dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "response_schema": schema,
        "max_output_tokens": 65536,
    }
    # En Gemini 3 / 3.1, Google recomienda mantener temperature=1.0 (default); 0.0 puede generar JSON roto/bucles.
    if not is_gemini_3:
        cfg_kwargs["temperature"] = 0.0

    if is_gemini_3 and hasattr(types, "ThinkingConfig"):
        try:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
        except Exception:
            pass

    safety_settings = _build_safety_settings()
    if safety_settings:
        cfg_kwargs["safety_settings"] = safety_settings

    max_attempts = 3
    attempt = 0
    config_adjustments = 0

    while attempt < max_attempts:
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            finish_reason = _extract_finish_reason(response)
            if finish_reason not in ("STOP", "FinishReason.STOP", "UNKNOWN"):
                print(f"   ⚠️ {tag}Gemini finalizó con finish_reason={finish_reason}")

            # 1. Usar response.parsed validado por Pydantic cuando esté disponible
            parsed_obj = None
            try:
                parsed_obj = getattr(response, "parsed", None)
            except Exception:
                parsed_obj = None

            if isinstance(parsed_obj, BaseModel):
                data = parsed_obj.model_dump()
                return {
                    "a_terapeuta": _coerce_int_list(data.get("a_terapeuta")),
                    "a_paciente": _coerce_int_list(data.get("a_paciente")),
                }
            if isinstance(parsed_obj, dict) and ("a_terapeuta" in parsed_obj or "a_paciente" in parsed_obj):
                return {
                    "a_terapeuta": _coerce_int_list(parsed_obj.get("a_terapeuta")),
                    "a_paciente": _coerce_int_list(parsed_obj.get("a_paciente")),
                }

            # 2. Parsear response.text; reintentar antes de recurrir a rescate parcial por regex
            raw_text = (getattr(response, "text", None) or "")
            is_last_attempt = (attempt == max_attempts - 1)
            try:
                return _parse_compact_json_response(raw_text, allow_regex_rescue=is_last_attempt)
            except (json.JSONDecodeError, ValueError) as parse_err:
                preview = raw_text[:180] if len(raw_text) <= 400 else f"{raw_text[:180]} ... {raw_text[-180:]}"
                print(
                    f"   ⚠️ {tag}JSON inválido de Gemini (intento {attempt + 1}/{max_attempts}, "
                    f"finish_reason={finish_reason}, len={len(raw_text)}): {parse_err} | raw={preview!r}"
                )
                raise

        except Exception as e:
            err_str = str(e)
            err_low = err_str.lower()

            # Fallbacks automáticos si algún parámetro opcional no es soportado por el modelo/API
            if config_adjustments < 3 and "invalid_argument" in err_low:
                if "thinking_config" in cfg_kwargs and "thinking" in err_low:
                    cfg_kwargs.pop("thinking_config", None)
                    config_adjustments += 1
                    print(f"   ℹ️ {tag}Modelo no acepta thinking_config; reintentando sin thinking_config.")
                    continue
                if "safety_settings" in cfg_kwargs and ("safety" in err_low or "harm" in err_low):
                    cfg_kwargs.pop("safety_settings", None)
                    config_adjustments += 1
                    print(f"   ℹ️ {tag}Modelo no acepta safety_settings='OFF'; reintentando con default.")
                    continue
                if "max_output_tokens" in cfg_kwargs and "max_output_tokens" in err_low:
                    cfg_kwargs.pop("max_output_tokens", None)
                    config_adjustments += 1
                    print(f"   ℹ️ {tag}Ajustando max_output_tokens al default del modelo.")
                    continue

            attempt += 1
            is_retryable = isinstance(e, (json.JSONDecodeError, ValueError)) or any(
                tok in err_str or tok in err_low
                for tok in (
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "503",
                    "504",
                    "UNAVAILABLE",
                    "DEADLINE_EXCEEDED",
                    "timeout",
                    "timed out",
                )
            )
            if is_retryable and attempt < max_attempts:
                espera = 3 * attempt
                print(
                    f"   ⏳ {tag}Error recuperable en Gemini ({type(e).__name__}). "
                    f"Reintentando en {espera}s ({attempt + 1}/{max_attempts})..."
                )
                time.sleep(espera)
                continue
            raise

    return {"a_terapeuta": [], "a_paciente": []}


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
        for raw_idx in id_list:
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                continue
            if not (0 <= idx < total_blocks) or idx in locked_ids:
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
        client = _get_genai_client(tag=tag)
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
        print(
            f"⚠️ {tag}Error en revisión semántica con Gemini ({type(e).__name__}: {e}). "
            f"Manteniendo pre-mapeo acústico."
        )
        traceback.print_exc()
        return dialogo
