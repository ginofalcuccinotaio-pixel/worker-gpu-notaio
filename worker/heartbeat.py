import threading
import time
from typing import Optional
from worker.client import BackendClient
from worker.config import HEARTBEAT_INTERVAL_SECONDS

class HeartbeatManager:
    """
    Gestiona un hilo secundario que envía latidos periódicos al backend
    mientras una sesión se encuentra en procesamiento activo.
    """
    def __init__(self, client: BackendClient, session_id: int, interval_seconds: int = HEARTBEAT_INTERVAL_SECONDS):
        self.client = client
        self.session_id = session_id
        self.interval = interval_seconds
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        """Inicia el envío periódico de latidos."""
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"heartbeat-session-{self.session_id}",
            daemon=True
        )
        self._thread.start()
        print(f"💓 Heartbeat iniciado para sesión {self.session_id} (cada {self.interval}s)")

    def stop(self):
        """Detiene el hilo de latidos."""
        if self._thread and self._thread.is_alive():
            self._stop_event.set()
            self._thread.join(timeout=2.0)
            print(f"🛑 Heartbeat detenido para sesión {self.session_id}")

    def _run(self):
        while not self._stop_event.is_set():
            # Espera el intervalo o despierta si se solicita parar
            if self._stop_event.wait(timeout=self.interval):
                break
            try:
                self.client.send_heartbeat(self.session_id)
            except Exception as e:
                print(f"⚠️ Error inesperado en hilo de heartbeat: {e}")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
