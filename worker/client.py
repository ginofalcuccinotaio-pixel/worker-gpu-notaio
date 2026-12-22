import requests
from typing import Dict, Any
from worker.config import BACKEND_URL, INTERNAL_WORKER_SECRET

class BackendClient:
    """
    Cliente HTTP encargado de interactuar exclusivamente con los endpoints
    internos y webhooks del backend de NOTAIO.
    """
    def __init__(self, backend_url: str = BACKEND_URL, secret: str = INTERNAL_WORKER_SECRET):
        self.backend_url = backend_url.rstrip("/")
        self.secret = secret

    def claim_next_job(self) -> Dict[str, Any]:
        """Reclama la siguiente sesión en cola de procesamiento."""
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
        """Envía un latido al backend para actualizar el last_retry de la sesión."""
        url = f"{self.backend_url}/internal/processing/heartbeat/{session_id}"
        payload = {"secret": self.secret}
        try:
            response = requests.post(url, json=payload, timeout=15)
            return response.status_code == 200
        except Exception as e:
            print(f"⚠️ Excepción en heartbeat para sesión {session_id}: {e}")
            return False

    def report_failure(self, session_id: int, error_message: str) -> Dict[str, Any]:
        """Notifica al backend que una sesión puntual falló."""
        url = f"{self.backend_url}/internal/processing/report-failure/{session_id}"
        payload = {
            "secret": self.secret,
            "error": error_message[:1000]
        }
        try:
            response = requests.post(url, json=payload, timeout=30)
            return response.json() if response.status_code == 200 else {"status": "error"}
        except Exception as e:
            print(f"❌ Excepción reportando fallo para sesión {session_id}: {e}")
            return {"status": "exception", "error": str(e)}

    def notify_transcription_ready(self, session_id: int, duration_seconds: int) -> bool:
        """Notifica al backend que la transcripción está lista para gatillar el resumen clínico."""
        url = f"{self.backend_url}/webhook/transcription-ready/{session_id}"
        payload = {
            "secret": self.secret,
            "duration": int(duration_seconds),
        }
        headers = {
            "x-internal-secret": self.secret or "",
        }
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=120)
            if response.status_code != 200:
                print(
                    f"⚠️ Webhook transcription-ready rechazado para sesión {session_id}: "
                    f"HTTP {response.status_code} - {response.text[:300]}"
                )
                return False
            return True
        except Exception as e:
            print(f"❌ Excepción en webhook transcription-ready para sesión {session_id}: {e}")
            return False
