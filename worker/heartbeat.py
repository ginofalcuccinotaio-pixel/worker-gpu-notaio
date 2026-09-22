import time
import threading
from worker.config import HEARTBEAT_INTERVAL_SECONDS
from worker.client import BackendClient

class HeartbeatManager:
    """
    Hilo daemon que emite pulsos periódicos de actividad al backend
    mientras una sesión se encuentra en procesamiento.
    """
    def __init__(self, client: BackendClient, session_id: int, interval: int = HEARTBEAT_INTERVAL_SECONDS):
        self.client = client
        self.session_id = session_id
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)

    def _run(self):
        while not self.stop_event.is_set():
            time.sleep(self.interval)
            if self.stop_event.is_set():
                break
            success = self.client.send_heartbeat(self.session_id)
            status_emoji = "💓" if success else "💔"
            print(f"{status_emoji} [Sesión {self.session_id}] Heartbeat emitido al backend.")
