import requests
from typing import Dict, Any, Optional
from worker.config import BACKEND_URL, INTERNAL_WORKER_SECRET

class BackendClient:
    """
    Cliente HTTP encargado de toda la interacción con los endpoints internos
    y webhooks del backend de NOTAIO.
    """
    def __init__(self, backend_url: str = BACKEND_URL, secret: str = INTERNAL_WORKER_SECRET):
        self.backend_url = backend_url.rstrip("/")
        self.secret = secret

    def claim_next_job(self) -> Dict[str, Any]:
        """
        Reclama la siguiente sesión en cola de procesamiento.
        Retorna un dict con 'has_job' (True/False) y los metadatos de la sesión.
        """
        url = f"{self.backend_url}/internal/processing/claim-next"
        payload = {"secret": self.secret}
        try:
            response = requests.post(url, json=payload, timeout=30)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"⚠️ Error reclamando trabajo: HTTP {response.status_code} - {response.text}")
                return {"has_job": False, "error": f"HTTP {response.status_code}"}
        except Exception as e:
            print(f"❌ Excepción conectando con backend en claim_next_job: {e}")
            return {"has_job": False, "error": str(e)}

    def send_heartbeat(self, session_id: int) -> bool:
        """
        Envía un latido al backend para actualizar 'last_retry' y evitar
        que el Reaper considere la sesión como colgada.
        """
        url = f"{self.backend_url}/internal/processing/heartbeat/{session_id}"
        payload = {"secret": self.secret}
        try:
            response = requests.post(url, json=payload, timeout=15)
            if response.status_code == 200:
                return True
            else:
                print(f"⚠️ Heartbeat respondió HTTP {response.status_code} para sesión {session_id}")
                return False
        except Exception as e:
            print(f"⚠️ Excepción en heartbeat para sesión {session_id}: {e}")
            return False

    def report_failure(self, session_id: int, error_message: str) -> Dict[str, Any]:
        """
        Notifica al backend que una sesión puntual falló para que incremente su retry_count
        o la marque como failed si superó el límite.
        """
        url = f"{self.backend_url}/internal/processing/report-failure/{session_id}"
        payload = {
            "secret": self.secret,
            "error": error_message[:1000]  # Limitar tamaño de mensaje
        }
        try:
            response = requests.post(url, json=payload, timeout=30)
            if response.status_code == 200:
                print(f"✅ Fallo reportado al backend para sesión {session_id}: {response.json()}")
                return response.json()
            else:
                print(f"⚠️ Error reportando fallo: HTTP {response.status_code} - {response.text}")
                return {"status": "error", "code": response.status_code}
        except Exception as e:
            print(f"❌ Excepción reportando fallo para sesión {session_id}: {e}")
            return {"status": "exception", "error": str(e)}

    def notify_transcription_ready(self, session_id: int, duration_seconds: int) -> bool:
        """
        Envía el webhook 'transcription-ready' que gatilla el guardado en base de datos,
        la generación del resumen clínico con Gemini y el encolado del grafo.
        """
        url = f"{self.backend_url}/webhook/transcription-ready/{session_id}"
        payload = {"duration": int(duration_seconds)}
        try:
            response = requests.post(url, json=payload, timeout=60)
            if response.status_code == 200:
                print(f"✅ Backend notificado de transcripción lista (Sesión {session_id}, Duración: {duration_seconds}s)")
                return True
            else:
                print(f"⚠️ Error en webhook transcription-ready: HTTP {response.status_code} - {response.text}")
                return False
        except Exception as e:
            print(f"❌ Excepción en webhook transcription-ready para sesión {session_id}: {e}")
            return False
